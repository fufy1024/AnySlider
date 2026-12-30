#!/usr/bin/env python3
"""Generate AnySlider attribute-control videos with the Wan pipeline.

Generation reuses the repository conditional-LoRA loader and WanVideoPipeline.
Prompt cases are supplied through configs/cases or an explicit YAML file.
"""

from __future__ import annotations

import argparse
import os
import gc
import importlib.util
import json
import pickle
import random
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MODEL_ROOT = Path(os.environ.get("WAN_MODEL_ROOT", "/mnt/bn/huggingface_models/Wan2.1-T2V-1.3B"))
DEFAULT_CHECKPOINT = REPO_ROOT / "models/train_attribute_lora/Wan2.1-T2V-1.3B-v6-loss-v1-neutral-consistency/epoch-40.safetensors"
DEFAULT_VICLIP = Path(os.environ["VICLIP_CHECKPOINT"]) if os.environ.get("VICLIP_CHECKPOINT") else None
DEFAULT_CLIP = Path("/mnt/bn/fufengy-lf/huggingface_models/clip-vit-large-patch14")
ATTRIBUTE_MANIFEST = REPO_ROOT / "configs/attribute_texts.json"
SUPPORTED_VARIANTS = (
    "t5_attribute_two_branch",
    "kv_attribute_three_branch",
    "t5_three_branch",
    "t5_attribute_three_branch",
    "v8-1",
    "v8-2",
    "v9-1",
    "v9-2",
    "v9-3",
    "v10",
    "v10-2",
)

# Make the copied ``evaluation`` package importable without shadowing DiffSynth.
sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class PromptTriple:
    tag: str
    neutral: str
    positive: str
    negative: str
    attribute: str
    batch_size: int = 1


def parse_bool_value(value) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"Expected a boolean value (1/0, true/false, yes/no), got {value!r}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--variant", default="v10-2", choices=SUPPORTED_VARIANTS)
    parser.add_argument("--prompt_kind", choices=("static", "dynamic", "all"), default="static")
    parser.add_argument("--prompt_index", type=int, default=0, help="-1 evaluates all selected prompts.")
    parser.add_argument("--static_prompts", type=Path, default=REPO_ROOT / "configs/cases/attribute_generation.yaml")
    parser.add_argument("--dynamic_prompts", type=Path, default=REPO_ROOT / "configs/cases/attribute_generation.yaml")
    parser.add_argument("--scales", type=float, nargs="+", default=[-3.0, 0.0, 3.0])
    parser.add_argument("--num_videos", type=int, default=1, help="Number of deterministic seeds per concept.")
    parser.add_argument("--seed", type=int, default=42, help="Seed used to draw deterministic seeds in [1, 5000].")
    parser.add_argument(
        "--generation_prompt",
        choices=("positive", "neutral", "negative"),
        default="positive",
        help="Prompt sent to DiffSynth. 'positive' matches the referenced CATBench inference path.",
    )
    parser.add_argument("--negative_prompt", default=None, help="Wan CFG negative prompt; defaults to DiffSynth's existing value.")
    parser.add_argument("--rank", type=int)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--hierarchical_parity_variant", choices=("none", "v1", "v2", "v3", "v4"), default="none")
    parser.add_argument("--hierarchical_gate_init", type=float, default=0.01)
    parser.add_argument("--transferable_control_variant", choices=("none", "v_A1", "v_A1_Dual", "v_A2", "v_B1", "v_C1", "v_D1"), default="none")
    parser.add_argument("--transferable_router_dim", type=int, default=128)
    parser.add_argument("--transferable_router_temperature", type=float, default=1.0)
    parser.add_argument("--transferable_tau_min", type=float, default=0.2)
    parser.add_argument("--transferable_tau_max", type=float, default=3.0)
    parser.add_argument("--transferable_even_power_min", type=float, default=0.5)
    parser.add_argument("--transferable_even_power_max", type=float, default=2.0)
    parser.add_argument("--transferable_even_power_init", type=float, default=1.0)
    parser.add_argument("--transferable_scale_anchor", type=float, default=3.0)
    parser.add_argument("--transferable_semantic_basis_count", type=int, default=8)
    parser.add_argument("--transferable_semantic_topk", type=int, default=2)
    parser.add_argument("--transferable_semantic_basis_rank", type=int, default=None)
    parser.add_argument("--attribute_to_context", choices=("none", "v1", "v2"), default="none")
    parser.add_argument("--attribute_token_masking", action="store_true")
    parser.add_argument("--attribute_context_dim", type=int, default=256)
    parser.add_argument("--attribute_context_heads", type=int, default=4)
    parser.add_argument("--attribute_context_alpha", type=float, default=0.1)
    parser.add_argument("--v9_attribute_pooling", type=parse_bool_value, default=True)
    parser.add_argument(
        "--v9_branch_combination",
        choices=("additive", "multiplicative"),
        default="additive",
    )
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument(
        "--num_frames", type=int, default=81,
        help="Final saved frame count. Wan inference automatically rounds up to a valid 4n+1 length.",
    )
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument(
        "--neutral_steps",
        type=int,
        default=0,
        help=(
            "Use scale=0 for the first K denoising steps, then switch to each "
            "requested scale. Zero exactly preserves the original behavior."
        ),
    )
    parser.add_argument("--cfg_scale", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--quality", type=int, default=5)
    parser.add_argument("--dit_path", type=Path, default=MODEL_ROOT / "diffusion_pytorch_model.safetensors")
    parser.add_argument(
        "--dit_paths",
        type=Path,
        nargs="+",
        default=None,
        help=(
            "Sharded DiT checkpoint files. When supplied, this overrides "
            "--dit_path. Use this for Wan2.1-T2V-14B and Wan2.2-TI2V-5B."
        ),
    )
    parser.add_argument("--text_encoder_path", type=Path, default=MODEL_ROOT / "models_t5_umt5-xxl-enc-bf16.pth")
    parser.add_argument("--vae_path", type=Path, default=MODEL_ROOT / "Wan2.1_VAE.pth")
    parser.add_argument(
        "--tokenizer_path",
        type=Path,
        default=None,
        help="Optional local UMT5 tokenizer directory; pass this for Wan2.2 runs.",
    )
    parser.add_argument("--clip_checkpoint", type=Path, default=DEFAULT_CLIP)
    parser.add_argument("--viclip_checkpoint", type=Path, default=DEFAULT_VICLIP)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_root", type=Path, default=REPO_ROOT / "results/attribute_generation")
    parser.add_argument(
        "--manifest_suffix",
        default="",
        help=(
            "Optional safe suffix for manifest.json. This lets independent "
            "prompt-shard workers share one video output directory without "
            "overwriting manifests from other workers."
        ),
    )
    parser.add_argument("--no_vram_management", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_inference", action="store_true")
    parser.add_argument("--skip_scores", action="store_true")
    return parser.parse_args()


def load_attribute_texts(path: Path = ATTRIBUTE_MANIFEST) -> dict[tuple[str, str], str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing attribute manifest: {path}. "
            "Expected the repository case metadata at configs/attribute_texts.json."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for row in payload.get("configs", []):
        key = (str(row["kind"]), str(row["tag"]))
        if key in result:
            raise ValueError(f"Duplicate attribute mapping: {key}")
        result[key] = str(row["attribute"])
    return result


def load_prompt_yaml(
    path: Path,
    kind: str,
    attribute_texts: Mapping[tuple[str, str], str],
) -> list[PromptTriple]:
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a YAML list: {path}")
    prompts = []
    for index, row in enumerate(rows):
        missing = {"tag", "neutral", "positive", "negative"} - set(row)
        if missing:
            raise ValueError(f"{path}: prompt {index} missing fields {sorted(missing)}")
        tag = str(row["tag"])
        key = (kind, tag)
        attribute = row.get("attribute", row.get("edit_attribute", row.get("edit_attribite")))
        if attribute is None:
            if key not in attribute_texts:
                raise KeyError(f"No attribute text for {kind}/{tag} in {ATTRIBUTE_MANIFEST}")
            attribute = attribute_texts[key]
        else:
            attribute = str(attribute).strip()
            if not attribute:
                raise ValueError(f"Empty inline attribute for {kind}/{tag} in {path}")
        positive = str(row["positive"])
        if attribute not in positive:
            raise ValueError(
                f"Attribute {attribute!r} is not present in positive prompt "
                f"for {kind}/{tag}: {positive!r}"
            )
        prompts.append(PromptTriple(
            tag=tag, neutral=str(row["neutral"]),
            positive=positive, negative=str(row["negative"]), attribute=attribute,
            batch_size=int(row.get("batch_size", 1)),
        ))
    return prompts


def select_prompts(args: argparse.Namespace) -> list[tuple[str, PromptTriple]]:
    selected: list[tuple[str, PromptTriple]] = []
    attribute_texts = load_attribute_texts()
    kinds = ("static", "dynamic") if args.prompt_kind == "all" else (args.prompt_kind,)
    for kind in kinds:
        path = args.static_prompts if kind == "static" else args.dynamic_prompts
        prompts = load_prompt_yaml(path, kind, attribute_texts)
        if args.prompt_index >= 0:
            if args.prompt_index >= len(prompts):
                raise IndexError(f"--prompt_index {args.prompt_index} out of range for {path} ({len(prompts)} prompts)")
            prompts = [prompts[args.prompt_index]]
        selected.extend((kind, prompt) for prompt in prompts)
    return selected


def load_shared_inference_module():
    path = REPO_ROOT / "inference/core/attribute_loader.py"
    spec = importlib.util.spec_from_file_location("anyslider_diffsynth_shared", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scale_filename(scale: float) -> str:
    return f"scale_{float(scale)}.mp4"


def wan_inference_num_frames(output_num_frames: int) -> int:
    """Smallest Wan-compatible (4n+1) length covering the requested output."""
    return ((output_num_frames + 2) // 4) * 4 + 1


def split_output_root(model_output_root: Path, kind: str, num_frames: int) -> Path:
    """Keep model, prompt split, and frame-count results isolated."""
    if kind not in {"static", "dynamic"}:
        raise ValueError(f"Unknown prompt kind: {kind}")
    return model_output_root / kind / f"{num_frames}frames"


def generated_paths(output_root: Path, prompt: PromptTriple, seed: int, scales: list[float]) -> dict[float, Path]:
    directory = output_root / "videos" / prompt.tag / str(seed)
    return {float(scale): directory / scale_filename(scale) for scale in scales}


def generate_all(
    args: argparse.Namespace,
    jobs: list[tuple[str, PromptTriple, int]],
    output_root: Path,
    on_prompt_complete: Callable[[str, PromptTriple], None] | None = None,
) -> None:
    if not jobs:
        raise ValueError("No generation jobs were selected")
    shared = load_shared_inference_module()
    from diffsynth import save_video
    from diffsynth.pipelines.wan_video_new import ModelConfig, WanVideoPipeline, WanVideoUnit_PromptEmbedder

    dit_paths = args.dit_paths or [args.dit_path]
    missing_model_paths = [
        path for path in [*dit_paths, args.text_encoder_path, args.vae_path]
        if not path.is_file()
    ]
    if args.tokenizer_path is not None and not args.tokenizer_path.exists():
        missing_model_paths.append(args.tokenizer_path)
    if missing_model_paths:
        raise FileNotFoundError(
            "Missing base-model file(s): "
            + ", ".join(str(path) for path in missing_model_paths)
        )
    dit_config_path = (
        str(dit_paths[0]) if len(dit_paths) == 1
        else [str(path) for path in dit_paths]
    )
    pipeline_kwargs = {
        "torch_dtype": torch.bfloat16,
        "device": args.device,
        "model_configs": [
            ModelConfig(path=dit_config_path),
            ModelConfig(path=str(args.text_encoder_path)),
            ModelConfig(path=str(args.vae_path)),
        ],
    }
    if args.tokenizer_path is not None:
        pipeline_kwargs["tokenizer_config"] = ModelConfig(path=str(args.tokenizer_path))
    pipe = WanVideoPipeline.from_pretrained(**pipeline_kwargs)
    pipe.text_encoder.is_train = True
    pipe.text_encoder.use_embedding_delta = False
    pipe.text_encoder.embedding_delta = None
    pipe.text_encoder.token_delta_mask = None
    pipe.text_encoder.pattern_target = None

    # Attribute-conditioned variants (3/5/7) must use the attribute belonging
    # to the current attribute concept. Initialize with the first concept and
    # refresh the feature whenever the concept changes below.
    variant_spec = shared.VARIANTS[args.variant]
    contextual_mode = variant_spec.get("contextual", "none")
    uses_context = (
        args.attribute_to_context != "none"
        or contextual_mode not in ("none", "v10", "v10-2")
    )
    args.attribute = jobs[0][1].attribute if variant_spec["attribute"] else "benchmark"
    args.attribute_context_prompt = (
        jobs[0][1].neutral if uses_context else None
    )
    state, rank = shared.load_variant(pipe, args, args.checkpoint, WanVideoUnit_PromptEmbedder)
    if not args.no_vram_management:
        pipe.enable_vram_management()
    cfg_negative = args.negative_prompt or shared.DEFAULT_NEGATIVE_PROMPT
    print(f"Loaded DiffSynth variant={args.variant} checkpoint={args.checkpoint} rank={rank}")
    inference_num_frames = wan_inference_num_frames(args.num_frames)
    if inference_num_frames != args.num_frames:
        print(
            f"Wan requires 4n+1 frames: inferring {inference_num_frames} "
            f"and saving the first {args.num_frames} frames"
        )

    active_condition = (args.attribute, args.attribute_context_prompt)
    for job_index, (kind, prompt, seed) in enumerate(jobs):
        context_prompt = prompt.neutral if uses_context else None
        condition_key = (prompt.attribute, context_prompt)
        if variant_spec["attribute"]:
            state.attribute_text = prompt.attribute
        if variant_spec["attribute"] and condition_key != active_condition:
            if (
                variant_spec.get("contextual", "none") != "none"
                and not args.v9_attribute_pooling
            ):
                feature, feature_mask = shared.encode_attribute_tokens(
                    pipe, prompt.attribute
                )
                state.attribute_feature = feature
                state.attribute_feature_mask = feature_mask
            else:
                state.attribute_feature = shared.encode_attribute_condition(
                    pipe, prompt.attribute, context_prompt,
                    state.attribute_context_fusion
                )
                state.attribute_feature_mask = None
            if contextual_mode not in ("none", "v10", "v10-2"):
                context_tokens, context_mask = shared.encode_context(
                    pipe, context_prompt
                )
                state.attribute_context_tokens = context_tokens
                state.attribute_context_mask = context_mask
            active_condition = condition_key
            print(
                f"Encoded attribute condition for {kind}/{prompt.tag}: "
                f"attribute={prompt.attribute!r}, context={context_prompt!r}"
            )
        job_output_root = split_output_root(output_root, kind, args.num_frames)
        paths = generated_paths(job_output_root, prompt, seed, args.scales)
        generation_prompt = getattr(prompt, args.generation_prompt)
        for scale, path in paths.items():
            if path.exists() and not args.overwrite:
                print(f"Skip existing video: {path}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            state.lambdas = torch.tensor([scale], device=pipe.device, dtype=torch.float32)
            step_callback = shared.build_neutral_step_callback(
                pipe, state, args.neutral_steps, args.num_inference_steps
            )
            pipe._conditional_adapter_calls = 0
            video = pipe(
                prompt=generation_prompt,
                negative_prompt=cfg_negative,
                seed=seed,
                height=args.height,
                width=args.width,
                num_frames=inference_num_frames,
                num_inference_steps=args.num_inference_steps,
                cfg_scale=args.cfg_scale,
                cfg_merge=False,
                tiled=True,
                denoising_step_callback=step_callback,
            )
            if pipe._conditional_adapter_calls == 0:
                raise RuntimeError("Conditional adapter was not called; refusing to save uncontrolled output")
            if len(video) < args.num_frames:
                raise ValueError(
                    f"DiffSynth returned {len(video)} frames, fewer than "
                    f"--num_frames={args.num_frames}"
                )
            video = video[:args.num_frames]
            save_video(video, str(path), fps=args.fps, quality=args.quality)
            print(f"Saved {kind} video: {path} (scale={scale}, prompt={generation_prompt!r})")

        # Jobs are ordered by prompt and then seed. Evaluate only after every
        # seed/scale belonging to the current attribute-control attribute exists.
        prompt_finished = (
            job_index + 1 == len(jobs)
            or jobs[job_index + 1][0] != kind
            or jobs[job_index + 1][1] != prompt
        )
        if prompt_finished and on_prompt_complete is not None:
            # The default VRAM-management path offloads all Wan modules before
            # the metric models are loaded on the same GPU.
            if not args.no_vram_management:
                pipe.load_models_to_device([])
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"\n=== Videos complete; evaluating attribute: {kind}/{prompt.tag} ===")
            on_prompt_complete(kind, prompt)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cache_complete(value: Any) -> bool:
    try:
        positive_rows, negative_rows = value
    except (TypeError, ValueError):
        return False
    positive = {"lpips", "clip_text_alignment", "viclip_text_alignment", "motion_alignment"}
    negative = {"lpips", "clip_text_alignment", "viclip_text_alignment"}
    return bool(positive_rows and negative_rows) and all(positive <= set(row) for row in positive_rows) and all(negative <= set(row) for row in negative_rows)


def compute_scores(video_paths: dict[float, Path], prompt: PromptTriple, score_path: Path, args: argparse.Namespace):
    if score_path.is_file() and not args.overwrite:
        with score_path.open("rb") as handle:
            cached = pickle.load(handle)
        if cache_complete(cached):
            print(f"Using cached scores: {score_path}")
            return cached

    missing = [path for path in video_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing generated videos: {missing}")
    if 0.0 not in video_paths:
        raise ValueError("Generation metrics require scale 0 as reference")

    # Configure the legacy evaluator classes.
    from evaluation.clip_text_alignment import ClipTextAlignment
    from evaluation.eval import EvaluatorWrapper
    from evaluation.viclip_text_alignment import ViclipTextAlignment
    ClipTextAlignment.pretrained_model_name = str(args.clip_checkpoint)
    if args.viclip_checkpoint is None or not args.viclip_checkpoint.is_file():
        raise FileNotFoundError(
            "Generation scoring requires --viclip_checkpoint or VICLIP_CHECKPOINT; "
            "use --skip_scores for inference-only runs."
        )
    ViclipTextAlignment.pretrained_checkpoint = args.viclip_checkpoint.resolve()

    alignment = EvaluatorWrapper(metrics=["lpips", "viclip_text_alignment", "clip_text_alignment"])
    motion = EvaluatorWrapper(metrics=["motion_alignment"])
    reference = video_paths[0.0]
    positive_rows, negative_rows = [], []
    for scale in sorted(video_paths):
        video = video_paths[scale]
        positive = alignment.evaluate(edit_video=video, reference_video=reference, edit_prompt=prompt.positive)
        positive.update(motion.evaluate(edit_video=video, reference_video=reference, edit_prompt=prompt.neutral))
        positive["scale"] = scale
        positive_rows.append(positive)

        negative = alignment.evaluate(edit_video=video, reference_video=reference, edit_prompt=prompt.negative)
        negative["scale"] = scale
        negative_rows.append(negative)

    score_path.parent.mkdir(parents=True, exist_ok=True)
    with score_path.open("wb") as handle:
        pickle.dump((positive_rows, negative_rows), handle)
    print(f"Saved raw generation scores: {score_path}")
    return positive_rows, negative_rows


def scalar(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): scalar(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [scalar(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def score_rows_json(rows):
    result = {}
    for row in rows:
        scale = str(float(row["scale"]))
        result[scale] = {
            name: float(payload["score"][0])
            for name, payload in row.items()
            if name != "scale"
        }
    return result


def print_metric_summary(grouped_metrics: Mapping[str, Mapping[str, Any]]) -> None:
    for family, values in grouped_metrics.items():
        print(f"evaluation/{family}: {dict(values)}")
    import pandas as pd
    print(pd.DataFrame.from_dict(grouped_metrics, orient="index").T)


def write_score_json(
    score_path: Path,
    prompt: PromptTriple,
    kind: str,
    seed: int,
    rows,
    *,
    print_summary: bool = True,
) -> tuple[Path, dict[str, Any]]:
    from evaluation.aggregate_video_scores import metrics_from_cache
    positive_rows, negative_rows = rows
    derived = metrics_from_cache(score_path)

    # Match the console summary emitted by the original generation path.
    # Keep the persisted JSON flat for compatibility with aggregate_video_scores.
    grouped_metrics = {
        family: {
            split: derived[f"{family}.{split}"]
            for split in ("static", "dynamic")
        }
        for family in ("range", "span", "preservation")
    }
    if print_summary:
        print_metric_summary(grouped_metrics)

    report = {
        "prompt_kind": kind,
        "tag": prompt.tag,
        "seed": seed,
        "prompts": asdict(prompt),
        "derived_metrics": scalar(derived),
        "positive_prompt_scores": score_rows_json(positive_rows),
        "negative_prompt_scores": score_rows_json(negative_rows),
    }
    json_path = score_path.with_suffix(".json")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved readable scores: {json_path}")
    return json_path, report


def make_gif(video_paths: dict[float, Path], prompt: PromptTriple, report: dict[str, Any], output: Path, fps: int) -> None:
    from evaluation.utils import load_video
    scales = sorted(video_paths)
    videos = {scale: load_video(video_paths[scale]) for scale in scales}
    frame_count = min(len(frames) for frames in videos.values())
    if frame_count == 0:
        raise ValueError("Cannot visualize empty videos")
    target_width = 320
    first = videos[scales[0]][0]
    target_height = max(2, round(first.height * target_width / first.width))
    header_height = 230
    table_height = 190
    canvas_width = target_width * len(scales)
    font = ImageFont.load_default()
    metrics = report["derived_metrics"]
    text = (
        f"tag: {prompt.tag}\nneutral: {prompt.neutral}\n"
        f"positive: {prompt.positive}\nnegative: {prompt.negative}"
    )
    metric_text = "\n".join(f"{name}: {value:.6f}" if value is not None else f"{name}: null" for name, value in metrics.items())
    frames_out = []
    for frame_index in range(frame_count):
        canvas = Image.new("RGB", (canvas_width, header_height + target_height + table_height), "white")
        draw = ImageDraw.Draw(canvas)
        draw.multiline_text((10, 10), text, fill="black", font=font, spacing=4)
        for column, scale in enumerate(scales):
            frame = videos[scale][frame_index].convert("RGB").resize((target_width, target_height), Image.Resampling.LANCZOS)
            x = column * target_width
            canvas.paste(frame, (x, header_height))
            draw.text((x + 10, header_height - 18), f"scale={scale}", fill="black", font=font)
        draw.multiline_text((10, header_height + target_height + 10), metric_text, fill="black", font=font, spacing=4)
        frames_out.append(canvas)
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, frames_out, duration=1000 / fps, loop=0)
    print(f"Saved visualization GIF: {output}")


def evaluate_attribute(
    args: argparse.Namespace,
    model_output_root: Path,
    kind: str,
    prompt: PromptTriple,
    seeds: list[int],
) -> Path:
    """Score all seeds for one attribute and print one attribute-level table."""
    from evaluation.aggregate_video_scores import aggregate, nested_means

    output_root = split_output_root(model_output_root, kind, args.num_frames)
    seed_records: list[dict[str, Any]] = []
    seed_reports: list[str] = []
    for seed in seeds:
        videos = generated_paths(output_root, prompt, seed, args.scales)
        score_path = output_root / "scores" / prompt.tag / f"{seed}.pkl"
        rows = compute_scores(videos, prompt, score_path, args)
        json_path, report = write_score_json(
            score_path, prompt, kind, seed, rows, print_summary=False
        )
        gif_path = output_root / "gifs" / prompt.tag / f"{seed}.gif"
        make_gif(videos, prompt, report, gif_path, args.fps)
        seed_records.append(report["derived_metrics"])
        seed_reports.append(str(json_path))

    statistics = aggregate(seed_records)
    grouped_metrics = nested_means(statistics)
    print(
        f"\n=== Generation attribute result: {kind}/{prompt.tag} "
        f"({len(seeds)} seed(s)) ==="
    )
    print_metric_summary(grouped_metrics)

    summary_path = output_root / "scores" / prompt.tag / "attribute_metrics.json"
    summary = {
        "prompt_kind": kind,
        "tag": prompt.tag,
        "seed_count": len(seeds),
        "seeds": seeds,
        "prompts": asdict(prompt),
        "means": grouped_metrics,
        "statistics": statistics,
        "seed_reports": seed_reports,
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved attribute summary: {summary_path}\n")
    return summary_path


def write_overall_summary(
    args: argparse.Namespace,
    model_output_root: Path,
    prompts: list[tuple[str, PromptTriple]],
    seeds: list[int],
) -> dict[str, Path]:
    """Average every selected attribute/seed and persist one report per split."""
    from evaluation.aggregate_video_scores import aggregate, metrics_from_cache, nested_means

    output_paths: dict[str, Path] = {}
    selected_kinds = tuple(dict.fromkeys(kind for kind, _ in prompts))
    for kind in selected_kinds:
        output_root = split_output_root(model_output_root, kind, args.num_frames)
        kind_prompts = [prompt for prompt_kind, prompt in prompts if prompt_kind == kind]
        records: list[dict[str, Any]] = []
        attribute_summaries: list[str] = []
        for prompt in kind_prompts:
            attribute_summaries.append(
                str(output_root / "scores" / prompt.tag / "attribute_metrics.json")
            )
            for seed in seeds:
                score_path = output_root / "scores" / prompt.tag / f"{seed}.pkl"
                records.append(metrics_from_cache(score_path))

        statistics = aggregate(records)
        grouped_metrics = nested_means(statistics)
        print(
            f"\n=== Generation overall result: {kind} "
            f"({len(kind_prompts)} attributes, {len(records)} seed records) ==="
        )
        print_metric_summary(grouped_metrics)

        summary_path = output_root / "overall_metrics.json"
        summary = {
            "checkpoint": str(args.checkpoint),
            "model_name": args.checkpoint.parent.name,
            "prompt_kind": kind,
            "num_frames": args.num_frames,
            "attribute_count": len(kind_prompts),
            "seed_record_count": len(records),
            "seeds": seeds,
            "means": grouped_metrics,
            "statistics": statistics,
            "attribute_summaries": attribute_summaries,
        }
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved overall summary: {summary_path}\n")
        output_paths[kind] = summary_path
    return output_paths


def main() -> None:
    args = parse_args()
    shared = load_shared_inference_module()
    args.checkpoint = args.checkpoint.resolve()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if 0.0 not in [float(scale) for scale in args.scales]:
        raise ValueError("--scales must include 0 for scale-0 reference metrics")
    if args.num_videos < 1:
        raise ValueError("--num_videos must be positive")
    if args.num_frames < 1:
        raise ValueError("--num_frames must be positive")
    if args.neutral_steps < 0:
        raise ValueError("--neutral_steps must be non-negative")
    if args.neutral_steps > args.num_inference_steps:
        raise ValueError(
            f"--neutral_steps={args.neutral_steps} exceeds "
            f"--num_inference_steps={args.num_inference_steps}"
        )
    if not re.fullmatch(r"[A-Za-z0-9_.-]*", args.manifest_suffix):
        raise ValueError(
            "--manifest_suffix contains unsupported characters"
        )

    model_output_root = (
        args.output_root
        / args.checkpoint.parent.name
        / args.checkpoint.stem
    ).resolve()
    if (
        shared.VARIANTS[args.variant].get("contextual", "none") != "none"
        and not args.v9_attribute_pooling
    ):
        # Keep the default pooled output layout unchanged and isolate ablations.
        model_output_root = model_output_root / "token_level"
    if args.v9_branch_combination != "additive":
        model_output_root = model_output_root / f"branches-{args.v9_branch_combination}"
    if args.hierarchical_parity_variant != "none":
        model_output_root = model_output_root / f"hierarchical-{args.hierarchical_parity_variant}"
    if args.neutral_steps > 0:
        model_output_root = model_output_root / f"neutral_steps-{args.neutral_steps}"
    prompts = select_prompts(args)
    rng = random.Random(args.seed)
    seeds = [rng.randint(1, 5000) for _ in range(args.num_videos)]
    jobs = [(kind, prompt, seed) for kind, prompt in prompts for seed in seeds]
    selected_kinds = tuple(dict.fromkeys(kind for kind, _ in prompts))
    for kind in selected_kinds:
        output_root = split_output_root(model_output_root, kind, args.num_frames)
        output_root.mkdir(parents=True, exist_ok=True)
        kind_jobs = [job for job in jobs if job[0] == kind]
        manifest = {
            "checkpoint": str(args.checkpoint), "variant": args.variant,
            "dit_paths": [str(path) for path in (args.dit_paths or [args.dit_path])],
            "text_encoder_path": str(args.text_encoder_path),
            "vae_path": str(args.vae_path),
            "tokenizer_path": str(args.tokenizer_path) if args.tokenizer_path else None,
            "prompt_kind": kind,
            "scales": [float(value) for value in args.scales], "seeds": seeds,
            "hierarchical_parity_variant": args.hierarchical_parity_variant,
            "inference_num_frames": wan_inference_num_frames(args.num_frames),
            "v9_branch_combination": args.v9_branch_combination,
            "saved_num_frames": args.num_frames,
            "num_inference_steps": args.num_inference_steps,
            "neutral_steps": args.neutral_steps,
            "generation_prompt": args.generation_prompt,
            "attribute_to_context": args.attribute_to_context,
            "attribute_token_masking": args.attribute_token_masking,
            "v9_attribute_pooling": args.v9_attribute_pooling,
            "attribute_context_dim": args.attribute_context_dim,
            "transferable_control_variant": args.transferable_control_variant,
            "transferable_router_dim": args.transferable_router_dim,
            "transferable_router_temperature": args.transferable_router_temperature,
            "transferable_tau_min": args.transferable_tau_min,
            "transferable_tau_max": args.transferable_tau_max,
            "transferable_even_power_min": args.transferable_even_power_min,
            "transferable_even_power_max": args.transferable_even_power_max,
            "transferable_even_power_init": args.transferable_even_power_init,
            "transferable_scale_anchor": args.transferable_scale_anchor,
            "transferable_semantic_basis_count": args.transferable_semantic_basis_count,
            "transferable_semantic_topk": args.transferable_semantic_topk,
            "transferable_semantic_basis_rank": args.transferable_semantic_basis_rank,
            "attribute_context_heads": args.attribute_context_heads,
            "attribute_context_alpha": args.attribute_context_alpha,
            "manifest_suffix": args.manifest_suffix,
            "jobs": [
                {"kind": job_kind, "seed": seed, **asdict(prompt)}
                for job_kind, prompt, seed in kind_jobs
            ],
        }
        manifest_path = output_root / f"manifest{args.manifest_suffix}.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Evaluation root ({kind}): {output_root}")
    print(f"Concepts={len(prompts)} seeds={seeds} generation_jobs={len(jobs) * len(args.scales)}")

    if not args.skip_inference:
        callback = None
        if not args.skip_scores:
            callback = lambda kind, prompt: evaluate_attribute(
                args, model_output_root, kind, prompt, seeds
            )
        generate_all(args, jobs, model_output_root, on_prompt_complete=callback)
        if not args.skip_scores:
            write_overall_summary(args, model_output_root, prompts, seeds)
        return

    if not args.skip_scores:
        # Score-only mode follows the same prompt-level grouping and output.
        for kind, prompt in prompts:
            evaluate_attribute(args, model_output_root, kind, prompt, seeds)
        write_overall_summary(args, model_output_root, prompts, seeds)


if __name__ == "__main__":
    main()
