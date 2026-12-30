#!/usr/bin/env python3
"""V10/V10-2 text-to-video generation and FlowEdit video editing.

The existing ``infer_multi_attribute.py`` generation entrypoint is left
untouched.  This script reuses its checkpoint loader but adds an inversion-free
V2V path whose source condition is H(0) and target condition is H(scale).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
from pathlib import Path

import imageio.v2 as imageio
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from attribute_control.conditional_lora import AttributeConditioningItem


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MODEL_ROOT = Path("/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-1.3B")
SUPPORTED_VARIANTS = ("v10", "v10-2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("t2v", "v2v"), required=True)
    parser.add_argument("--variant", choices=SUPPORTED_VARIANTS, default="v10-2")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--context",
        default=None,
        help="De-attributed context; defaults to --prompt for V10/V10-2.",
    )
    parser.add_argument(
        "--attributes",
        nargs="+",
        required=True,
        help="Positive attribute phrases. Every phrase must occur in --prompt.",
    )
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=(-2.0, -1.0, 0.0, 1.0, 2.0),
        help="Scalar sweep. With multiple attributes the same scalar is applied to all.",
    )
    parser.add_argument(
        "--scale_vectors",
        action="append",
        default=None,
        help=(
            "Optional comma-separated vectors, one per output. Example for two "
            "attributes: --scale_vectors=-2,-1 --scale_vectors=0,0 "
            "--scale_vectors=2,1. Overrides --scales."
        ),
    )
    parser.add_argument("--input_video", type=Path)
    parser.add_argument("--negative_prompt", default=None)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num_frames", type=int, default=41)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--quality", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cfg_scale", type=float, default=5.0)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument(
        "--neutral_steps",
        type=int,
        default=0,
        help=(
            "Use H(0) as the target during the first K FlowEdit steps, "
            "then switch to the requested attribute scales."
        ),
    )
    parser.add_argument("--sigma_shift", type=float, default=5.0)
    parser.add_argument("--flowedit_n_avg", type=int, default=1)
    parser.add_argument("--flowedit_n_min", type=int, default=0)
    parser.add_argument("--flowedit_n_max", type=int, default=None)
    parser.add_argument("--gif_max_width", type=int, default=480)
    parser.add_argument(
        "--concat_panel_width",
        type=int,
        default=320,
        help="Width of each labeled scale panel in the automatic horizontal montage.",
    )
    parser.add_argument(
        "--no_concat",
        action="store_true",
        help="Disable automatic scales_concat.mp4 and scales_concat.gif output.",
    )
    parser.add_argument("--no_vram_management", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dit_path",
        type=Path,
        default=MODEL_ROOT / "diffusion_pytorch_model.safetensors",
    )
    parser.add_argument(
        "--text_encoder_path",
        type=Path,
        default=MODEL_ROOT / "models_t5_umt5-xxl-enc-bf16.pth",
    )
    parser.add_argument(
        "--vae_path", type=Path, default=MODEL_ROOT / "Wan2.1_VAE.pth"
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_shared_module():
    path = REPO_ROOT / "inference/core/attribute_loader.py"
    spec = importlib.util.spec_from_file_location("gen_edit_shared", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure_loader_args(args: argparse.Namespace) -> None:
    args.attribute = args.attributes[0]
    args.attribute_context_prompt = args.context or args.prompt
    args.pos_prompt = args.prompt
    args.attribute_token_masking = True
    args.v9_attribute_pooling = False
    args.v9_branch_combination = "additive"
    args.hierarchical_parity_variant = "none"
    args.hierarchical_gate_init = 0.01
    args.attribute_to_context = "none"
    args.attribute_context_dim = 256
    args.attribute_context_heads = 4
    args.attribute_context_alpha = 0.1
    args.transferable_control_variant = "none"
    args.transferable_router_dim = 128
    args.transferable_router_temperature = 1.0
    args.transferable_tau_min = 0.2
    args.transferable_tau_max = 3.0
    args.transferable_even_power_min = 0.5
    args.transferable_even_power_max = 2.0
    args.transferable_even_power_init = 1.0
    args.transferable_scale_anchor = 3.0
    args.transferable_semantic_basis_count = 8
    args.transferable_semantic_topk = 2
    args.transferable_semantic_basis_rank = None


def parse_scale_vectors(args: argparse.Namespace) -> list[tuple[float, ...]]:
    attribute_count = len(args.attributes)
    if args.scale_vectors:
        vectors = []
        for raw in args.scale_vectors:
            values = tuple(float(value) for value in raw.split(","))
            if len(values) != attribute_count:
                raise ValueError(
                    f"Scale vector {raw!r} has {len(values)} values for "
                    f"{attribute_count} attributes"
                )
            vectors.append(values)
    else:
        vectors = [tuple([float(scale)] * attribute_count) for scale in args.scales]
    if not vectors or any(not all(math.isfinite(v) for v in row) for row in vectors):
        raise ValueError("Scale vectors must be non-empty and finite")
    return vectors


def scale_slug(values: tuple[float, ...]) -> str:
    def one(value: float) -> str:
        return f"{value:g}".replace("-", "neg").replace(".", "p")

    return "__".join(one(value) for value in values)


def _resize_center_crop(frame: Image.Image, height: int, width: int) -> Image.Image:
    frame = frame.convert("RGB")
    source_width, source_height = frame.size
    scale = max(width / source_width, height / source_height)
    frame = frame.resize(
        (round(source_width * scale), round(source_height * scale)),
        Image.Resampling.BILINEAR,
    )
    left = max(0, (frame.width - width) // 2)
    top = max(0, (frame.height - height) // 2)
    return frame.crop((left, top, left + width, top + height))


def load_input_video(
    path: Path, *, num_frames: int, height: int, width: int
) -> list[Image.Image]:
    if not path.is_file():
        raise FileNotFoundError(path)
    reader = imageio.get_reader(str(path))
    try:
        try:
            total = int(reader.count_frames())
        except Exception:
            total = int(reader.get_length())
        if not math.isfinite(total) or total <= 0:
            frames = [Image.fromarray(frame) for frame in reader]
            total = len(frames)
            if total < num_frames:
                raise ValueError(f"{path} has only {total} frames")
            indices = [
                round(index * (total - 1) / max(1, num_frames - 1))
                for index in range(num_frames)
            ]
            selected = [frames[index] for index in indices]
        else:
            if total < num_frames:
                raise ValueError(
                    f"{path} has {total} frames, fewer than --num_frames={num_frames}"
                )
            indices = [
                round(index * (total - 1) / max(1, num_frames - 1))
                for index in range(num_frames)
            ]
            selected = [Image.fromarray(reader.get_data(index)) for index in indices]
    finally:
        reader.close()
    return [_resize_center_crop(frame, height, width) for frame in selected]


def save_gif(video, output: Path, fps: int, max_width: int) -> None:
    frames = [frame.convert("RGB") if isinstance(frame, Image.Image) else Image.fromarray(frame) for frame in video]
    if max_width > 0 and frames and frames[0].width > max_width:
        height = round(frames[0].height * max_width / frames[0].width)
        frames = [
            frame.resize((max_width, height), Image.Resampling.LANCZOS)
            for frame in frames
        ]
    if not frames:
        raise ValueError("Cannot save an empty GIF")
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=max(1, round(1000 / fps)),
        loop=0,
        optimize=False,
    )


def _format_scale_label(values: tuple[float, ...]) -> str:
    formatted = [f"{value:g}" for value in values]
    if len(formatted) == 1:
        return f"scale={formatted[0]}"
    return f"scale=({', '.join(formatted)})"


def _load_label_font(panel_width: int):
    size = max(14, panel_width // 16)
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def stitch_scale_videos(
    output_dir: Path,
    vectors: list[tuple[float, ...]],
    *,
    num_frames: int,
    fps: int,
    quality: int,
    panel_width: int,
    save_video_fn,
) -> tuple[Path, Path]:
    """Build a labeled horizontal montage in the requested scale order."""
    if panel_width <= 0:
        raise ValueError("--concat_panel_width must be positive")
    video_paths = [
        output_dir / f"scale_{scale_slug(values)}.mp4" for values in vectors
    ]
    missing = [str(path) for path in video_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot build scale montage; missing videos: " + ", ".join(missing)
        )

    readers = [imageio.get_reader(str(path)) for path in video_paths]
    font = _load_label_font(panel_width)
    montage_frames: list[Image.Image] = []
    panel_height = None
    try:
        for frame_index in range(num_frames):
            panels = []
            for reader, values, video_path in zip(readers, vectors, video_paths):
                try:
                    raw_frame = reader.get_data(frame_index)
                except (IndexError, RuntimeError, ValueError) as exc:
                    raise ValueError(
                        f"{video_path} has fewer than {num_frames} readable frames"
                    ) from exc
                frame = Image.fromarray(raw_frame).convert("RGB")
                if panel_height is None:
                    scaled = frame.height * panel_width / frame.width
                    panel_height = max(2, 2 * round(scaled / 2))
                panel = frame.resize(
                    (panel_width, panel_height), Image.Resampling.LANCZOS
                )
                label = _format_scale_label(values)
                draw = ImageDraw.Draw(panel)
                bbox = draw.textbbox((0, 0), label, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
                padding = max(3, panel_width // 100)
                x = max(padding, (panel_width - text_width) // 2)
                y = padding
                draw.rectangle(
                    (
                        x - padding,
                        y,
                        x + text_width + padding,
                        y + text_height + 2 * padding,
                    ),
                    fill=(0, 0, 0),
                )
                draw.text(
                    (x, y + padding - bbox[1]),
                    label,
                    font=font,
                    fill=(255, 255, 255),
                )
                panels.append(panel)
            montage = Image.new(
                "RGB", (panel_width * len(panels), panel_height), (0, 0, 0)
            )
            for panel_index, panel in enumerate(panels):
                montage.paste(panel, (panel_index * panel_width, 0))
            montage_frames.append(montage)
    finally:
        for reader in readers:
            reader.close()

    concat_video = output_dir / "scales_concat.mp4"
    concat_gif = output_dir / "scales_concat.gif"
    save_video_fn(
        montage_frames, str(concat_video), fps=fps, quality=quality
    )
    save_gif(
        montage_frames,
        concat_gif,
        fps,
        max_width=panel_width * len(vectors),
    )
    return concat_video, concat_gif


@torch.no_grad()
def build_conditions(pipe, shared, state, args):
    context_text = args.context or args.prompt
    context_tokens, context_mask = shared.encode_context(pipe, context_text)
    conditions = []
    for attribute in args.attributes:
        feature, feature_mask = shared.encode_attribute_tokens(pipe, attribute)
        conditions.append(
            AttributeConditioningItem(
                lambdas=torch.zeros(1, device=pipe.device, dtype=torch.float32),
                attribute_feature=feature,
                attribute_text=attribute,
                attribute_feature_mask=feature_mask,
                attribute_token_masking=True,
                attribute_context_tokens=context_tokens,
                attribute_context_mask=context_mask,
            )
        )
    state.attribute_conditions = conditions
    return conditions


def set_scales(conditions, values: tuple[float, ...], device) -> None:
    if len(conditions) != len(values):
        raise ValueError("Condition/scale count mismatch")
    for condition, value in zip(conditions, values):
        condition.lambdas = torch.tensor([value], device=device, dtype=torch.float32)


def conditional_prompt_unit(pipe):
    matches = [unit for unit in pipe.units if hasattr(unit, "output_adapter")]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one conditional prompt unit, found {len(matches)}"
        )
    return matches[0]


@torch.no_grad()
def encode_cfg_contexts(pipe, unit, prompt: str, negative_prompt: str, cfg_scale: float):
    shared = {"cfg_scale": cfg_scale}
    positive = {"prompt": prompt}
    negative = {"negative_prompt": negative_prompt}
    _, positive, negative = unit.process(pipe, shared, positive, negative)
    return positive["context"], negative.get("context")


def get_wan_sigmas(num_steps: int, shift: float, device) -> torch.Tensor:
    sigmas = torch.linspace(1.0, 0.0, num_steps + 1, device=device)[:-1]
    return shift * sigmas / (1.0 + (shift - 1.0) * sigmas)


@torch.no_grad()
def predict_velocity(pipe, latents, timestep, context, context_null, cfg_scale):
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    positive = pipe.model_fn(
        **models,
        latents=latents,
        timestep=timestep,
        context=context,
        cfg_merge=False,
    )
    if cfg_scale == 1.0 or context_null is None:
        return positive
    negative = pipe.model_fn(
        **models,
        latents=latents,
        timestep=timestep,
        context=context_null,
        cfg_merge=False,
    )
    return negative + cfg_scale * (positive - negative)


@torch.no_grad()
def flowedit(
    pipe,
    x_src,
    context_src,
    context_target,
    context_null,
    *,
    num_steps: int,
    n_avg: int,
    n_min: int,
    n_max: int,
    cfg_scale: float,
    sigma_shift: float,
    seed: int,
    neutral_steps: int = 0,
):
    if num_steps < 1 or n_avg < 1:
        raise ValueError("FlowEdit num_steps and n_avg must be positive")
    if not 0 <= n_min <= n_max <= num_steps:
        raise ValueError("FlowEdit requires 0 <= n_min <= n_max <= num_steps")
    if not 0 <= neutral_steps <= num_steps:
        raise ValueError("FlowEdit neutral_steps must be in [0, num_steps]")
    device, dtype = x_src.device, x_src.dtype
    sigmas = get_wan_sigmas(num_steps, sigma_shift, device)
    timesteps = sigmas * pipe.scheduler.num_train_timesteps
    z_edit = x_src.clone()
    generator = torch.Generator(device=device).manual_seed(seed)
    x_target = None

    for index in tqdm(range(num_steps), desc="FlowEdit"):
        if num_steps - index > n_max:
            continue
        step_context_target = (
            context_src if index < neutral_steps else context_target
        )
        sigma = sigmas[index]
        sigma_next = (
            sigmas[index + 1]
            if index + 1 < num_steps
            else torch.zeros((), device=device)
        )
        timestep = timesteps[index].reshape(1).to(dtype=dtype, device=device)
        if num_steps - index > n_min:
            delta_velocity = torch.zeros_like(x_src)
            for _ in range(n_avg):
                noise = torch.randn(
                    x_src.shape, generator=generator, device=device, dtype=dtype
                )
                z_src = (1.0 - sigma) * x_src + sigma * noise
                z_target = z_edit + z_src - x_src
                velocity_src = predict_velocity(
                    pipe, z_src, timestep, context_src, context_null, cfg_scale
                )
                velocity_target = predict_velocity(
                    pipe,
                    z_target,
                    timestep,
                    step_context_target,
                    context_null,
                    cfg_scale,
                )
                delta_velocity += (velocity_target - velocity_src) / n_avg
            z_edit = (
                z_edit.float()
                + (sigma_next - sigma).float() * delta_velocity.float()
            ).to(dtype)
        else:
            if index == num_steps - n_min:
                noise = torch.randn(
                    x_src.shape, generator=generator, device=device, dtype=dtype
                )
                z_src = (1.0 - sigma) * x_src + sigma * noise
                x_target = z_edit + z_src - x_src
            velocity_target = predict_velocity(
                pipe,
                x_target,
                timestep,
                step_context_target,
                context_null,
                cfg_scale,
            )
            x_target = (
                x_target.float()
                + (sigma_next - sigma).float() * velocity_target.float()
            ).to(dtype)
    return z_edit if n_min == 0 else x_target


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.num_frames % 4 != 1:
        raise ValueError(f"--num_frames must be 4n+1, got {args.num_frames}")
    if not 0 <= args.neutral_steps <= args.num_inference_steps:
        raise ValueError("--neutral_steps must be in [0, num_inference_steps]")
    if args.concat_panel_width <= 0:
        raise ValueError("--concat_panel_width must be positive")
    if args.task == "v2v" and args.input_video is None:
        raise ValueError("--input_video is required for --task v2v")
    vectors = parse_scale_vectors(args)
    configure_loader_args(args)
    shared = load_shared_module()
    negative_prompt = args.negative_prompt or shared.DEFAULT_NEGATIVE_PROMPT

    from diffsynth import save_video
    from diffsynth.pipelines.wan_video_new import (
        ModelConfig,
        WanVideoPipeline,
        WanVideoUnit_PromptEmbedder,
    )

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=[
            ModelConfig(path=str(args.dit_path)),
            ModelConfig(path=str(args.text_encoder_path)),
            ModelConfig(path=str(args.vae_path)),
        ],
    )
    pipe.text_encoder.is_train = True
    pipe.text_encoder.use_embedding_delta = False
    pipe.text_encoder.embedding_delta = None
    pipe.text_encoder.token_delta_mask = None
    pipe.text_encoder.pattern_target = None
    state, rank = shared.load_variant(
        pipe, args, args.checkpoint, WanVideoUnit_PromptEmbedder
    )
    if not args.no_vram_management:
        pipe.enable_vram_management()
    conditions = build_conditions(pipe, shared, state, args)
    output_dir = args.output_path / args.task
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Loaded {args.variant} rank={rank}; task={args.task}; "
        f"checkpoint={args.checkpoint}"
    )

    x_src = None
    source_context = None
    context_null = None
    unit = conditional_prompt_unit(pipe)
    if args.task == "v2v":
        frames = load_input_video(
            args.input_video,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
        )
        pipe.load_models_to_device(["vae"])
        x_src = pipe.vae.encode(
            pipe.preprocess_video(frames),
            device=pipe.device,
            tiled=True,
            tile_size=(30, 52),
            tile_stride=(15, 26),
        ).to(dtype=pipe.torch_dtype, device=pipe.device)
        set_scales(conditions, tuple([0.0] * len(conditions)), pipe.device)
        source_context, context_null = encode_cfg_contexts(
            pipe, unit, args.prompt, negative_prompt, args.cfg_scale
        )
        pipe.load_models_to_device(["dit"])

    manifests = []
    for values in vectors:
        stem = f"scale_{scale_slug(values)}"
        video_path = output_dir / f"{stem}.mp4"
        gif_path = output_dir / f"{stem}.gif"
        if not args.overwrite and video_path.is_file() and gif_path.is_file():
            print(f"Skip complete output: {video_path}")
            continue
        set_scales(conditions, values, pipe.device)
        pipe._conditional_adapter_calls = 0
        if args.task == "t2v":
            video = pipe(
                prompt=args.prompt,
                negative_prompt=negative_prompt,
                seed=args.seed,
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                num_inference_steps=args.num_inference_steps,
                sigma_shift=args.sigma_shift,
                cfg_scale=args.cfg_scale,
                cfg_merge=False,
                tiled=True,
            )
        else:
            target_context, target_null = encode_cfg_contexts(
                pipe, unit, args.prompt, negative_prompt, args.cfg_scale
            )
            if context_null is None:
                context_null = target_null
            pipe.load_models_to_device(["dit"])
            n_max = args.flowedit_n_max or args.num_inference_steps
            edited = flowedit(
                pipe,
                x_src,
                source_context,
                target_context,
                context_null,
                num_steps=args.num_inference_steps,
                n_avg=args.flowedit_n_avg,
                n_min=args.flowedit_n_min,
                n_max=n_max,
                cfg_scale=args.cfg_scale,
                sigma_shift=args.sigma_shift,
                seed=args.seed,
                neutral_steps=args.neutral_steps,
            )
            pipe.load_models_to_device(["vae"])
            decoded = pipe.vae.decode(
                edited,
                device=pipe.device,
                tiled=True,
                tile_size=(30, 52),
                tile_stride=(15, 26),
            )
            video = pipe.vae_output_to_video(decoded)
        if pipe._conditional_adapter_calls == 0:
            raise RuntimeError("Conditional adapter was not called")
        save_video(video, str(video_path), fps=args.fps, quality=args.quality)
        save_gif(video, gif_path, args.fps, args.gif_max_width)
        row = {
            "task": args.task,
            "variant": args.variant,
            "checkpoint": str(args.checkpoint.resolve()),
            "input_video": str(args.input_video.resolve()) if args.input_video else None,
            "prompt": args.prompt,
            "attributes": args.attributes,
            "scales": list(values),
            "seed": args.seed,
            "num_frames": args.num_frames,
            "neutral_steps": args.neutral_steps,
            "video": str(video_path.resolve()),
            "gif": str(gif_path.resolve()),
        }
        manifests.append(row)
        print(f"Saved: {video_path}")

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifests, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Manifest: {manifest_path}")
    if not args.no_concat and len(vectors) > 1:
        concat_video, concat_gif = stitch_scale_videos(
            output_dir,
            vectors,
            num_frames=args.num_frames,
            fps=args.fps,
            quality=args.quality,
            panel_width=args.concat_panel_width,
            save_video_fn=save_video,
        )
        print(f"Scale montage video: {concat_video}")
        print(f"Scale montage GIF: {concat_gif}")


if __name__ == "__main__":
    main()
