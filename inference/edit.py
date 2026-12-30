#!/usr/bin/env python3
"""Edit AnySlider-Bench source videos with a V10/V10-2 checkpoint.

This entrypoint is torchrun-aware. With ``--source_mode benchmark`` it reads
the source video referenced by each edit YAML, samples and resizes it once,
then runs inversion-free FlowEdit from H(0) to H(scale). ``generated`` mode is
retained for prompt-only YAMLs that do not contain source videos.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.core import edit_core as gen_edit  # noqa: E402


MODEL_ROOT = Path("/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-1.3B")
SUPPORTED_VARIANTS = ("v10", "v10-2")


@dataclass(frozen=True)
class EditCase:
    case_id: int
    tag: str
    config_path: str
    prompt_index: int
    prefix_index: int
    prompt_target: str
    prompt_positive: str
    attribute: str
    attribute_negative: str
    source_video: Path | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--variant", choices=SUPPORTED_VARIANTS, default="v10-2")
    parser.add_argument(
        "--case_configs",
        nargs="+",
        required=True,
        help=(
            "Attribute YAML paths/globs or the flat AnySlider-Bench case "
            "manifest, for example AnySlider-Bench/multi_edit_benchmark_200_v2v_cases.yaml"
        ),
    )
    parser.add_argument(
        "--benchmark_root",
        type=Path,
        default=REPO_ROOT / "AnySlider-Bench",
        help=(
            "AnySlider-Bench root. YAML paths such as "
            "AnySlider-Bench/tv2v-priority-originals/... are resolved here."
        ),
    )
    parser.add_argument(
        "--source_mode",
        choices=("auto", "benchmark", "generated"),
        default="auto",
        help=(
            "Use benchmark source videos, generate neutral Wan sources, or "
            "select benchmark sources when a YAML provides one."
        ),
    )
    parser.add_argument(
        "--prompt_indices",
        type=int,
        nargs="+",
        default=[0],
        help="Zero-based prompt indices to run. Use -1 alone for every prompt.",
    )
    parser.add_argument(
        "--case_limit",
        type=int,
        default=None,
        help="Optional global case limit after deterministic sorting.",
    )
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=[-4, -3, -2, -1, 1, 2, 3, 4],
        help="Nonzero edit scales. The base-Wan source is the scale-0 reference.",
    )
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed. Case i uses seed + i, independent of world size.",
    )
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--attribute_context_dim", type=int, default=256)
    parser.add_argument("--attribute_context_heads", type=int, default=4)
    parser.add_argument("--attribute_context_alpha", type=float, default=0.1)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument(
        "--num_frames",
        type=int,
        default=49,
        help="FlowEdit clip length; Wan requires a positive 4n+1 value.",
    )
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=5.0)
    parser.add_argument("--sigma_shift", type=float, default=5.0)
    parser.add_argument("--flowedit_n_avg", type=int, default=1)
    parser.add_argument("--flowedit_n_min", type=int, default=0)
    parser.add_argument("--flowedit_n_max", type=int, default=None)
    parser.add_argument("--negative_prompt", default=None)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--quality", type=int, default=5)
    parser.add_argument("--gif_max_width", type=int, default=480)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no_vram_management", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--plan_only",
        action="store_true",
        help="Validate and print the distributed plan without loading model weights.",
    )
    parser.add_argument(
        "--dit_path",
        type=Path,
        nargs="+",
        default=[MODEL_ROOT / "diffusion_pytorch_model.safetensors"],
        help="One or more DiT checkpoint files; use all Wan2.2 shard files in order.",
    )
    parser.add_argument(
        "--text_encoder_path",
        type=Path,
        default=MODEL_ROOT / "models_t5_umt5-xxl-enc-bf16.pth",
    )
    parser.add_argument(
        "--vae_path", type=Path, default=MODEL_ROOT / "Wan2.1_VAE.pth"
    )
    return parser.parse_args()


def resolve_config_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = [Path(value) for value in sorted(glob.glob(pattern))]
        if not matches:
            candidate = Path(pattern)
            if candidate.is_file():
                matches = [candidate]
        if not matches:
            raise FileNotFoundError(f"No attribute YAML matched: {pattern}")
        paths.extend(matches)
    unique = {str(path.resolve()): path.resolve() for path in paths}
    return [unique[key] for key in sorted(unique)]


def _safe_tag(tag: str, config_path: Path) -> str:
    tag = tag.strip()
    path = Path(tag)
    if (
        not tag
        or path.is_absolute()
        or ".." in path.parts
        or not re.fullmatch(r"[A-Za-z0-9_.\-/]+", tag)
    ):
        raise ValueError(f"{config_path}: unsafe tag {tag!r}")
    return tag


def _prefixed(prefix: str, value: str) -> str:
    return f"{prefix} {value}".strip() if prefix else value.strip()


def resolve_source_video(raw_value: object, benchmark_root: Path) -> Path | None:
    if not isinstance(raw_value, str) or not raw_value.strip():
        return None
    raw = Path(raw_value.strip())
    if raw.is_absolute():
        return raw.resolve()
    candidates = [REPO_ROOT / raw]
    if raw.parts and raw.parts[0] == "AnySlider-Bench":
        candidates.append(benchmark_root / Path(*raw.parts[1:]))
    candidates.append(benchmark_root / raw)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0].resolve()


def load_cases(
    config_paths: list[Path], prompt_indices: list[int], benchmark_root: Path
) -> list[EditCase]:
    if -1 in prompt_indices and prompt_indices != [-1]:
        raise ValueError("--prompt_indices -1 cannot be combined with other indices")
    if any(index < -1 for index in prompt_indices):
        raise ValueError("--prompt_indices accepts only -1 or non-negative indices")
    cases: list[EditCase] = []
    for config_path in config_paths:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            # AnySlider-Bench ships an already-expanded flat 200-case manifest.
            # Each row is one case, unlike the training YAMLs below, which group
            # five source videos under one attribute definition.
            if prompt_indices not in ([-1], [0]):
                raise ValueError(
                    f"{config_path}: the flat benchmark manifest accepts "
                    "--prompt_indices -1 (all rows)"
                )
            for row in payload:
                if not isinstance(row, dict):
                    raise ValueError(f"{config_path}: benchmark case must be a mapping")
                tag = _safe_tag(
                    str(row.get("source_tag") or row.get("tag", "")),
                    config_path,
                )
                prompt_target = str(row.get("neutral", "")).strip()
                prompt_positive = str(row.get("positive", "")).strip()
                attribute = str(row.get("attribute", "")).strip()
                attribute_negative = str(row.get("attribute_negative", "")).strip()
                if not prompt_target or not prompt_positive or not attribute:
                    raise ValueError(f"{config_path}: benchmark case {tag!r} has empty text")
                if attribute.lower() not in prompt_positive.lower():
                    raise ValueError(
                        f"{config_path}: attribute {attribute!r} is absent from "
                        f"positive prompt for {tag!r}"
                    )
                cases.append(
                    EditCase(
                        case_id=len(cases),
                        tag=tag,
                        config_path=str(config_path),
                        prompt_index=int(row.get("source_prompt_index", 0)),
                        prefix_index=0,
                        prompt_target=prompt_target,
                        prompt_positive=prompt_positive,
                        attribute=attribute,
                        attribute_negative=attribute_negative,
                        source_video=resolve_source_video(
                            row.get("input_video", row.get("source_video")),
                            benchmark_root,
                        ),
                    )
                )
            continue
        if not isinstance(payload, dict):
            raise ValueError(f"{config_path}: expected a YAML mapping or flat case list")
        tag = _safe_tag(str(payload.get("tag", config_path.stem)), config_path)
        prompts = payload.get("prompts")
        if not isinstance(prompts, list) or not prompts:
            raise ValueError(f"{config_path}: expected a non-empty prompts list")
        prefixes = payload.get("prefixes", [""])
        if not isinstance(prefixes, list) or not prefixes:
            raise ValueError(f"{config_path}: expected a non-empty prefixes list")
        selected_indices = (
            list(range(len(prompts))) if prompt_indices == [-1] else prompt_indices
        )
        for prompt_index in selected_indices:
            if prompt_index >= len(prompts):
                raise IndexError(
                    f"{config_path}: prompt index {prompt_index} outside "
                    f"[0, {len(prompts)})"
                )
            row = prompts[prompt_index]
            if not isinstance(row, dict):
                raise ValueError(
                    f"{config_path}: prompt {prompt_index} must be a mapping"
                )
            missing = {"prompt_target", "prompt_positive"} - set(row)
            if missing:
                raise ValueError(
                    f"{config_path}: prompt {prompt_index} missing {sorted(missing)}"
                )
            attribute = row.get("edit_attribute", row.get("edit_attribite"))
            if attribute is None:
                raise ValueError(
                    f"{config_path}: prompt {prompt_index} has no edit_attribute"
                )
            attribute = str(attribute).strip()
            attribute_negative = str(
                row.get("edit_attribute_negative", "")
            ).strip()
            for prefix_index, raw_prefix in enumerate(prefixes):
                prefix = str(raw_prefix).strip()
                prompt_target = _prefixed(prefix, str(row["prompt_target"]))
                prompt_positive = _prefixed(prefix, str(row["prompt_positive"]))
                if not prompt_target or not prompt_positive or not attribute:
                    raise ValueError(
                        f"{config_path}: prompt {prompt_index} contains empty text"
                    )
                if attribute.lower() not in prompt_positive.lower():
                    raise ValueError(
                        f"{config_path}: attribute {attribute!r} is absent from "
                        f"prompt_positive {prompt_positive!r}"
                    )
                cases.append(
                    EditCase(
                        case_id=len(cases),
                        tag=tag,
                        config_path=str(config_path),
                        prompt_index=prompt_index,
                        prefix_index=prefix_index,
                        prompt_target=prompt_target,
                        prompt_positive=prompt_positive,
                        attribute=attribute,
                        attribute_negative=attribute_negative,
                        source_video=resolve_source_video(
                            row.get("source_video", row.get("video_path")),
                            benchmark_root,
                        ),
                    )
                )
    if not cases:
        raise ValueError("No edit cases were selected")
    return cases


def validate_args(args: argparse.Namespace) -> None:
    dit_paths = args.dit_path if isinstance(args.dit_path, list) else [args.dit_path]
    required_files = (args.checkpoint, args.text_encoder_path, args.vae_path)
    missing = [str(path) for path in required_files if not path.is_file()]
    missing.extend(str(path) for path in dit_paths if not path.is_file())
    if missing:
        raise FileNotFoundError("Missing model file(s): " + ", ".join(missing))
    if args.num_frames < 1 or args.num_frames % 4 != 1:
        raise ValueError(f"--num_frames must be positive and 4n+1, got {args.num_frames}")
    if args.height <= 0 or args.width <= 0:
        raise ValueError("--height and --width must be positive")
    if args.num_inference_steps < 1:
        raise ValueError("--num_inference_steps must be positive")
    if args.flowedit_n_avg < 1:
        raise ValueError("--flowedit_n_avg must be positive")
    n_max = args.flowedit_n_max
    if n_max is not None and not 0 <= n_max <= args.num_inference_steps:
        raise ValueError("--flowedit_n_max must be in [0, num_inference_steps]")
    effective_n_max = args.num_inference_steps if n_max is None else n_max
    if not 0 <= args.flowedit_n_min <= effective_n_max:
        raise ValueError("--flowedit_n_min must be in [0, flowedit_n_max]")
    if args.case_limit is not None and args.case_limit < 1:
        raise ValueError("--case_limit must be positive")
    if not args.scales:
        raise ValueError("--scales must be non-empty")
    values = [float(value) for value in args.scales]
    if any(not math.isfinite(value) or value == 0.0 for value in values):
        raise ValueError("--scales must contain finite nonzero edit values")
    if len(set(values)) != len(values):
        raise ValueError("--scales contains duplicate values")
    if args.attribute_context_dim % args.attribute_context_heads != 0:
        raise ValueError(
            "--attribute_context_dim must be divisible by "
            "--attribute_context_heads"
        )
    args.benchmark_root = args.benchmark_root.resolve()


def configure_loader_args(args: argparse.Namespace, first_case: EditCase) -> None:
    args.prompt = first_case.prompt_positive
    args.context = first_case.prompt_target
    args.attributes = [first_case.attribute]
    args.attribute = first_case.attribute
    args.attribute_context_prompt = first_case.prompt_target
    args.pos_prompt = first_case.prompt_positive
    args.attribute_token_masking = True
    args.v9_attribute_pooling = False
    args.v9_branch_combination = "additive"
    args.hierarchical_parity_variant = "none"
    args.hierarchical_gate_init = 0.01
    args.attribute_to_context = "none"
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
    args.neutral_steps = 0


def model_output_root(args: argparse.Namespace) -> Path:
    return (
        args.output_root
        / args.checkpoint.parent.name
        / args.checkpoint.stem
        / "token_level_flowedit"
    ).resolve()


def case_output_dir(root: Path, case: EditCase, seed: int) -> Path:
    return (
        root
        / Path(case.tag)
        / f"p{case.prompt_index + 1:02d}_prefix{case.prefix_index + 1:02d}"
        / f"seed_{seed}"
    )


def edit_paths(output_dir: Path, scales: list[float]) -> dict[float, tuple[Path, Path]]:
    paths = {}
    for scale in scales:
        slug = gen_edit.scale_slug((float(scale),))
        paths[float(scale)] = (
            output_dir / f"edited_scale_{slug}.mp4",
            output_dir / f"edited_scale_{slug}.gif",
        )
    return paths


@contextmanager
def base_wan_mode(unit, state):
    """Temporarily bypass the prompt adapter and token matching."""
    output_adapter = unit.output_adapter
    token_masking = state.attribute_token_masking
    conditions = state.attribute_conditions
    unit.output_adapter = None
    state.attribute_token_masking = False
    state.attribute_conditions = []
    try:
        yield
    finally:
        unit.output_adapter = output_adapter
        state.attribute_token_masking = token_masking
        state.attribute_conditions = conditions


def atomic_save_video(save_video_fn, frames, path: Path, fps: int, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    save_video_fn(frames, str(temporary), fps=fps, quality=quality)
    temporary.replace(path)


def manifest_row(
    args: argparse.Namespace,
    case: EditCase,
    seed: int,
    output_dir: Path,
) -> dict:
    paths = edit_paths(output_dir, args.scales)
    normalized_source = source_output_path(args, output_dir)
    case_payload = asdict(case)
    if case_payload["source_video"] is not None:
        case_payload["source_video"] = str(case_payload["source_video"])
    return {
        **case_payload,
        "variant": args.variant,
        "checkpoint": str(args.checkpoint.resolve()),
        "seed": seed,
        "source_prompt": case.prompt_target,
        "edit_prompt": case.prompt_positive,
        "source_video": str(normalized_source.resolve()),
        "source_gif": str(normalized_source.with_suffix(".gif").resolve()),
        "input_video": (
            str(case.source_video.resolve()) if case.source_video is not None else None
        ),
        "source_mode": args.source_mode,
        "num_frames": args.num_frames,
        "height": args.height,
        "width": args.width,
        "num_inference_steps": args.num_inference_steps,
        "scales": [float(value) for value in args.scales],
        "edits": [
            {
                "scale": scale,
                "video": str(video.resolve()),
                "gif": str(gif.resolve()),
            }
            for scale, (video, gif) in paths.items()
        ],
    }


def source_output_path(args: argparse.Namespace, output_dir: Path) -> Path:
    name = "source_benchmark.mp4" if args.source_mode == "benchmark" else "source_wan.mp4"
    return output_dir / name


def all_outputs_complete(args: argparse.Namespace, output_dir: Path) -> bool:
    if not source_output_path(args, output_dir).is_file():
        return False
    return all(
        video.is_file() and gif.is_file()
        for video, gif in edit_paths(output_dir, args.scales).values()
    )


def generate_or_load_source(
    args: argparse.Namespace,
    pipe,
    unit,
    state,
    case: EditCase,
    seed: int,
    output_dir: Path,
    negative_prompt: str,
    save_video_fn,
):
    source_video = source_output_path(args, output_dir)
    source_gif = source_video.with_suffix(".gif")
    if args.source_mode == "benchmark":
        if case.source_video is None or not case.source_video.is_file():
            raise FileNotFoundError(
                f"Benchmark source video is missing for {case.tag}/p{case.prompt_index + 1:02d}: "
                f"{case.source_video}"
            )
        if source_video.is_file() and not args.overwrite:
            frames = gen_edit.load_input_video(
                source_video,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
            )
            if not source_gif.is_file():
                gen_edit.save_gif(frames, source_gif, args.fps, args.gif_max_width)
            print(f"Reuse normalized benchmark source: {source_video}")
            return frames
        frames = gen_edit.load_input_video(
            case.source_video,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
        )
        atomic_save_video(save_video_fn, frames, source_video, args.fps, args.quality)
        gen_edit.save_gif(frames, source_gif, args.fps, args.gif_max_width)
        print(f"Loaded AnySlider-Bench source: {case.source_video}")
        print(f"Saved normalized benchmark source: {source_video}")
        return frames
    if source_video.is_file() and not args.overwrite:
        frames = gen_edit.load_input_video(
            source_video,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
        )
        if not source_gif.is_file():
            gen_edit.save_gif(frames, source_gif, args.fps, args.gif_max_width)
        print(f"Reuse Wan source: {source_video}")
        return frames

    pipe._conditional_adapter_calls = 0
    with base_wan_mode(unit, state):
        frames = pipe(
            prompt=case.prompt_target,
            negative_prompt=negative_prompt,
            seed=seed,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
            sigma_shift=args.sigma_shift,
            cfg_scale=args.cfg_scale,
            cfg_merge=False,
            tiled=True,
        )
    if pipe._conditional_adapter_calls != 0:
        raise RuntimeError("Base Wan source unexpectedly called the edit adapter")
    atomic_save_video(save_video_fn, frames, source_video, args.fps, args.quality)
    gen_edit.save_gif(frames, source_gif, args.fps, args.gif_max_width)
    print(f"Saved Wan source: {source_video}")
    return frames


def edit_case(
    args: argparse.Namespace,
    pipe,
    unit,
    state,
    shared,
    case: EditCase,
    seed: int,
    output_dir: Path,
    negative_prompt: str,
    save_video_fn,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = generate_or_load_source(
        args,
        pipe,
        unit,
        state,
        case,
        seed,
        output_dir,
        negative_prompt,
        save_video_fn,
    )

    pipe.load_models_to_device(["vae"])
    source_latents = pipe.vae.encode(
        pipe.preprocess_video(frames),
        device=pipe.device,
        tiled=True,
        tile_size=(30, 52),
        tile_stride=(15, 26),
    ).to(dtype=pipe.torch_dtype, device=pipe.device)

    args.prompt = case.prompt_positive
    args.context = case.prompt_target
    args.attributes = [case.attribute]
    conditions = gen_edit.build_conditions(pipe, shared, state, args)
    gen_edit.set_scales(conditions, (0.0,), pipe.device)
    pipe._conditional_adapter_calls = 0
    # The benchmark source prompt is intentionally neutral and does not
    # contain the attribute phrase. Encode H(0) with the base Wan path so
    # token alignment is only required for the edited target prompt.
    with base_wan_mode(unit, state):
        source_context, context_null = gen_edit.encode_cfg_contexts(
            pipe, unit, case.prompt_target, negative_prompt, args.cfg_scale
        )
    if pipe._conditional_adapter_calls != 0:
        raise RuntimeError("H(0) source condition unexpectedly called the edit adapter")

    paths = edit_paths(output_dir, args.scales)
    n_max = (
        args.num_inference_steps
        if args.flowedit_n_max is None
        else args.flowedit_n_max
    )
    for scale, (video_path, gif_path) in paths.items():
        if (
            not args.overwrite
            and video_path.is_file()
            and gif_path.is_file()
        ):
            print(f"Skip complete edit: {video_path}")
            continue
        gen_edit.set_scales(conditions, (scale,), pipe.device)
        pipe._conditional_adapter_calls = 0
        target_context, target_null = gen_edit.encode_cfg_contexts(
            pipe, unit, case.prompt_positive, negative_prompt, args.cfg_scale
        )
        if pipe._conditional_adapter_calls == 0:
            raise RuntimeError(f"H({scale:g}) target did not call the edit adapter")
        if context_null is None:
            context_null = target_null
        pipe.load_models_to_device(["dit"])
        edited_latents = gen_edit.flowedit(
            pipe,
            source_latents,
            source_context,
            target_context,
            context_null,
            num_steps=args.num_inference_steps,
            n_avg=args.flowedit_n_avg,
            n_min=args.flowedit_n_min,
            n_max=n_max,
            cfg_scale=args.cfg_scale,
            sigma_shift=args.sigma_shift,
            seed=seed,
        )
        pipe.load_models_to_device(["vae"])
        decoded = pipe.vae.decode(
            edited_latents,
            device=pipe.device,
            tiled=True,
            tile_size=(30, 52),
            tile_stride=(15, 26),
        )
        video = pipe.vae_output_to_video(decoded)
        atomic_save_video(save_video_fn, video, video_path, args.fps, args.quality)
        gen_edit.save_gif(video, gif_path, args.fps, args.gif_max_width)
        print(f"Saved FlowEdit scale={scale:g}: {video_path}")
        del edited_latents, decoded, video, target_context

    row = manifest_row(args, case, seed, output_dir)
    (output_dir / "case_manifest.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    del source_latents, source_context, context_null, conditions, frames
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    validate_args(args)
    config_paths = resolve_config_paths(args.case_configs)
    cases = load_cases(config_paths, args.prompt_indices, args.benchmark_root)
    if args.source_mode == "benchmark":
        missing_sources = [
            f"{case.tag}/p{case.prompt_index + 1:02d}: {case.source_video}"
            for case in cases
            if case.source_video is None or not case.source_video.is_file()
        ]
        if missing_sources:
            raise FileNotFoundError(
                "AnySlider-Bench source videos are missing. First entries:\n"
                + "\n".join(missing_sources[:20])
            )
    elif args.source_mode == "auto" and any(case.source_video for case in cases):
        args.source_mode = "benchmark"
    if args.case_limit is not None:
        cases = cases[: args.case_limit]

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_cases = cases[rank::world_size]
    output_root = model_output_root(args)
    print(
        f"[rank {rank}/{world_size}] total_cases={len(cases)} "
        f"assigned={len(local_cases)} edits_per_case={len(args.scales)} "
        f"output={output_root}"
    )
    for case in local_cases:
        print(
            f"[rank {rank}] plan case={case.case_id} tag={case.tag} "
            f"prompt={case.prompt_index} seed={args.seed + case.case_id}"
        )
    if args.plan_only or not local_cases:
        return

    pending = []
    manifest_rows = []
    for case in local_cases:
        seed = args.seed + case.case_id
        output_dir = case_output_dir(output_root, case, seed)
        manifest_rows.append(manifest_row(args, case, seed, output_dir))
        if args.overwrite or not all_outputs_complete(args, output_dir):
            pending.append((case, seed, output_dir))
    output_root.mkdir(parents=True, exist_ok=True)
    if not pending:
        print(f"[rank {rank}] all assigned outputs already exist")
        manifest_path = output_root / f"manifest_rank_{rank:03d}_of_{world_size:03d}.jsonl"
        manifest_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest_rows),
            encoding="utf-8",
        )
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Wan generation and FlowEdit")
    device = args.device or f"cuda:{local_rank}"
    if device.startswith("cuda"):
        torch.cuda.set_device(local_rank if args.device is None else torch.device(device))
    args.device = device
    configure_loader_args(args, pending[0][0])
    shared = gen_edit.load_shared_module()
    negative_prompt = args.negative_prompt or shared.DEFAULT_NEGATIVE_PROMPT

    from diffsynth import save_video
    from diffsynth.pipelines.wan_video_new import (
        ModelConfig,
        WanVideoPipeline,
        WanVideoUnit_PromptEmbedder,
    )

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(path=[str(path.resolve()) for path in args.dit_path]),
            ModelConfig(path=str(args.text_encoder_path.resolve())),
            ModelConfig(path=str(args.vae_path.resolve())),
        ],
    )
    pipe.text_encoder.is_train = True
    pipe.text_encoder.use_embedding_delta = False
    pipe.text_encoder.embedding_delta = None
    pipe.text_encoder.token_delta_mask = None
    pipe.text_encoder.pattern_target = None
    state, inferred_rank = shared.load_variant(
        pipe,
        args,
        args.checkpoint.resolve(),
        WanVideoUnit_PromptEmbedder,
    )
    if not args.no_vram_management:
        pipe.enable_vram_management()
    unit = gen_edit.conditional_prompt_unit(pipe)
    print(
        f"[rank {rank}] loaded variant={args.variant} rank={inferred_rank} "
        f"checkpoint={args.checkpoint.resolve()} device={device}"
    )

    for index, (case, seed, output_dir) in enumerate(pending, start=1):
        print(
            f"\n[rank {rank}] case {index}/{len(pending)}: "
            f"{case.tag}/p{case.prompt_index + 1:02d}, seed={seed}"
        )
        edit_case(
            args,
            pipe,
            unit,
            state,
            shared,
            case,
            seed,
            output_dir,
            negative_prompt,
            save_video,
        )

    manifest_path = output_root / f"manifest_rank_{rank:03d}_of_{world_size:03d}.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest_rows),
        encoding="utf-8",
    )
    print(f"[rank {rank}] manifest: {manifest_path}")


if __name__ == "__main__":
    main()
