#!/usr/bin/env python3
"""Generate balanced neutral Wan videos before V10/V10-2 gen/edit training."""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from attribute_control.multi_dataset import MultiAttributePromptDataset


DEFAULT_NEGATIVE_PROMPT = (
    "overexposed, oversaturated, static, blurred details, subtitles, text, "
    "worst quality, low quality, JPEG artifacts, deformed objects, unstable "
    "framing, distorted motion, disorganized composition"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a balanced cache of neutral Wan source videos. A fraction "
            "of zero disables generation; positive fractions determine the exact "
            "number of cached video samples mixed into training."
        )
    )
    parser.add_argument("--attribute_configs", nargs="+", required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num_frames", type=int, default=41)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--quality", type=int, default=5)
    parser.add_argument("--seed_base", type=int, default=20261204)
    parser.add_argument("--cfg_scale", type=float, default=5.0)
    parser.add_argument("--sigma_shift", type=float, default=5.0)
    parser.add_argument("--negative_prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument(
        "--model_base",
        type=Path,
        default=Path(
            os.environ.get(
                "DIFFSYNTH_MODEL_BASE_PATH",
                "/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-1.3B",
            )
        ),
    )
    parser.add_argument(
        "--tokenizer_path",
        type=Path,
        default=None,
        help="Optional local Hugging Face tokenizer directory.",
    )
    parser.add_argument("--vae_path", type=Path, default=None)
    parser.add_argument("--t5_path", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--plan_only",
        action="store_true",
        help="Write manifest.jsonl without loading Wan or generating videos.",
    )
    return parser.parse_args()


def resolve_configs(patterns: list[str]) -> list[str]:
    paths: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No attribute YAML matched: {pattern}")
        paths.extend(matches)
    return list(
        dict.fromkeys(str(Path(path).resolve()) for path in paths)
    )


def safe_tag_path(tag: str) -> Path:
    path = Path(tag)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"Unsafe attribute_tag for output path: {tag!r}")
    return path


def evenly_spaced_indices(count: int, desired: int) -> list[int]:
    if count < 1 or desired < 1:
        return []
    if desired == 1:
        return [0]
    if desired <= count:
        return [round(i * (count - 1) / (desired - 1)) for i in range(desired)]
    return [i % count for i in range(desired)]


def build_plan(
    config_paths: list[str], fraction: float, seed_base: int
) -> tuple[list[dict], int, dict[str, int]]:
    if not 0.0 < fraction < 1.0:
        raise ValueError("--fraction must be in (0, 1) when generation is enabled")
    dataset = MultiAttributePromptDataset(config_paths, repeat=1)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for sample in dataset.samples:
        grouped[str(sample["attribute_tag"])].append(dict(sample))
    if not grouped:
        raise ValueError("No attribute samples were found")

    prompt_count = len(dataset.samples)
    desired = max(1, round(prompt_count * fraction / (1.0 - fraction)))
    tags = sorted(grouped)
    if desired < len(tags):
        minimum = len(tags) / (prompt_count + len(tags))
        raise ValueError(
            f"fraction={fraction:g} yields only {desired} videos for {len(tags)} "
            f"attributes. Use at least {minimum:.6f} for per-attribute coverage."
        )

    base_quota, remainder = divmod(desired, len(tags))
    shuffled = list(tags)
    random.Random(seed_base).shuffle(shuffled)
    extra_tags = set(shuffled[:remainder])
    quotas = {
        tag: base_quota + int(tag in extra_tags)
        for tag in tags
    }

    plan: list[dict] = []
    task_id = 0
    for tag in tags:
        candidates = grouped[tag]
        indices = evenly_spaced_indices(len(candidates), quotas[tag])
        for occurrence, sample_index in enumerate(indices):
            sample = candidates[sample_index]
            seed = seed_base + task_id
            relative_path = (
                safe_tag_path(tag)
                / f"p{sample_index + 1:02d}_r{occurrence + 1:02d}_seed{seed}.mp4"
            )
            plan.append(
                {
                    "attribute_tag": tag,
                    "sample_index_within_tag": sample_index,
                    "prompt_target": str(sample["prompt_target"]),
                    "video_path": relative_path.as_posix(),
                    "seed": seed,
                }
            )
            task_id += 1
    if len(plan) != desired:
        raise RuntimeError(f"Plan size mismatch: expected {desired}, got {len(plan)}")
    return plan, prompt_count, quotas


def write_manifest(output_root: Path, plan: list[dict]) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = output_root / "manifest.jsonl"
    temporary = output_root / "manifest.jsonl.tmp"
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in plan),
        encoding="utf-8",
    )
    temporary.replace(manifest)
    return manifest


def validate_model_files(
    model_base: Path, vae_path: Path | None = None, t5_path: Path | None = None
) -> list[Path | list[Path]]:
    """Resolve either a single-file or sharded Wan checkpoint directory."""
    diffusion_shards = sorted(
        model_base.glob("diffusion_pytorch_model-*-of-*.safetensors")
    )
    diffusion_single = model_base / "diffusion_pytorch_model.safetensors"
    if diffusion_shards:
        diffusion: Path | list[Path] = diffusion_shards
    else:
        diffusion = diffusion_single

    t5 = t5_path.resolve() if t5_path is not None else model_base / "models_t5_umt5-xxl-enc-bf16.pth"
    is_ti2v = "TI2V" in model_base.name.upper()
    if vae_path is not None:
        vae = vae_path.resolve()
        if is_ti2v and vae.name != "Wan2.2_VAE.pth":
            raise ValueError(
                f"Wan2.2-TI2V-5B requires Wan2.2_VAE.pth (z_dim=48), got {vae}"
            )
    else:
        # TI2V-5B has a 48-channel latent space and must use Wan2.2_VAE.
        # Falling back to Wan2.1_VAE (16 channels) produces the opaque
        # Conv3d error: expected 48 channels, got 16.
        vae_candidates = (
            (model_base / "Wan2.2_VAE.pth",)
            if is_ti2v
            else (model_base / "Wan2.2_VAE.pth", model_base / "Wan2.1_VAE.pth")
        )
        vae = next((path for path in vae_candidates if path.is_file()), vae_candidates[0])
    paths: list[Path | list[Path]] = [diffusion, t5, vae]
    flattened = [
        item
        for path in paths
        for item in (path if isinstance(path, list) else [path])
    ]
    missing = [str(path) for path in flattened if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Wan model files: " + ", ".join(missing))
    return paths


def main() -> None:
    args = parse_args()
    if args.fraction == 0:
        print("EDIT_VIDEO_FRACTION=0: skip source-video generation")
        return
    if not 0.0 < args.fraction < 1.0:
        raise ValueError("--fraction must be in [0, 1)")
    if args.num_frames % 4 != 1:
        raise ValueError(f"--num_frames must be 4n+1, got {args.num_frames}")

    config_paths = resolve_configs(args.attribute_configs)
    output_root = args.output_root.resolve()
    plan, prompt_count, quotas = build_plan(
        config_paths, args.fraction, args.seed_base
    )

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if rank == 0:
        manifest = write_manifest(output_root, plan)
        values = list(quotas.values())
        print(
            "Balanced edit-video plan: "
            f"prompt={prompt_count}, video={len(plan)}, fraction="
            f"{len(plan) / (prompt_count + len(plan)):.6f}, "
            f"attributes={len(quotas)}, per_attribute={min(values)}-{max(values)}"
        )
        print(f"Manifest: {manifest}")
    if args.plan_only:
        return

    local_plan = plan[rank::world_size]
    pending = []
    for row in local_plan:
        path = output_root / row["video_path"]
        if args.overwrite or not path.is_file() or path.stat().st_size == 0:
            pending.append(row)
    print(
        f"[rank {rank}/{world_size}] assigned={len(local_plan)}, "
        f"pending={len(pending)}"
    )
    if not pending:
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to generate Wan source videos")
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"

    from diffsynth import save_video
    from diffsynth.pipelines.wan_video_new import ModelConfig, WanVideoPipeline

    model_paths = validate_model_files(args.model_base.resolve(), args.vae_path, args.t5_path)
    model_configs = []
    for path in model_paths:
        if isinstance(path, list):
            model_configs.append(ModelConfig(path=[str(item) for item in path]))
        else:
            model_configs.append(ModelConfig(path=str(path)))
    pipeline_kwargs = {}
    if args.tokenizer_path is not None:
        tokenizer_path = args.tokenizer_path.resolve()
        if not tokenizer_path.is_dir():
            raise FileNotFoundError(f"Missing tokenizer directory: {tokenizer_path}")
        pipeline_kwargs["tokenizer_config"] = ModelConfig(path=str(tokenizer_path))
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=model_configs,
        **pipeline_kwargs,
    )
    # Fail before the first denoising step if a stale/incorrect VAE was loaded.
    # Wan2.2-TI2V-5B's DiT patch embedding expects 48 latent channels.
    if getattr(pipe.dit, "in_dim", None) == 48:
        latent_dim = getattr(pipe.vae, "z_dim", None)
        if latent_dim is None and getattr(pipe.vae, "model", None) is not None:
            latent_dim = getattr(pipe.vae.model, "z_dim", None)
        if latent_dim != 48:
            raise RuntimeError(
                "Wan2.2-TI2V-5B loaded a non-48-channel VAE: "
                f"path={args.vae_path}, z_dim={latent_dim}. "
                "Use .../Wan2.2-TI2V-5B/Wan2.2_VAE.pth, never Wan2.1_VAE.pth."
            )
    # This repository extends WanPrompter with optional embedding-delta fields.
    # A plain pretrained WanTextEncoder does not create them, so explicitly
    # select the same base-text-encoder mode used by the existing inference
    # entrypoints. No slider/delta is applied while preparing source videos.
    pipe.text_encoder.is_train = True
    pipe.text_encoder.use_embedding_delta = False
    pipe.text_encoder.embedding_delta = None
    pipe.text_encoder.token_delta_mask = None
    pipe.text_encoder.pattern_target = None
    pipe.enable_vram_management()

    for index, row in enumerate(pending, start=1):
        output = output_root / row["video_path"]
        output.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"[rank {rank}] generate {index}/{len(pending)}: "
            f"{row['attribute_tag']} -> {output}"
        )
        video = pipe(
            prompt=row["prompt_target"],
            negative_prompt=args.negative_prompt,
            seed=int(row["seed"]),
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
            sigma_shift=args.sigma_shift,
            cfg_scale=args.cfg_scale,
            cfg_merge=False,
            tiled=True,
        )
        temporary = output.with_name(output.stem + ".tmp" + output.suffix)
        save_video(video, str(temporary), fps=args.fps, quality=args.quality)
        temporary.replace(output)
        print(f"[rank {rank}] saved: {output}")


if __name__ == "__main__":
    main()
