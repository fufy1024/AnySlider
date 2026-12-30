#!/usr/bin/env python3
"""Unified score runner for generated videos."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESOURCE_ROOT = Path(
    os.environ.get("ANYSLIDER_RESOURCE_ROOT", str(REPO_ROOT / "evaluation" / "resources"))
)
DEFAULT_MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", "/mnt/bn/fufengy-lf/huggingface_models"))
DEFAULT_VICLIP = (
    Path(os.environ["VICLIP_CHECKPOINT"])
    if os.environ.get("VICLIP_CHECKPOINT")
    else None
)


def add_quality_args(command: list[str], args: argparse.Namespace) -> None:
    command.extend([
        "--device", args.device, "--quality-device", args.quality_device,
        "--stride", str(args.stride), "--max-frames", str(args.max_frames),
        "--clip-model", str(args.clip_model),
        "--pickscore-model", str(args.pickscore_model),
        "--pickscore-processor", str(args.pickscore_processor),
    ])
    if not args.skip_viclip:
        if args.viclip_checkpoint is None:
            raise ValueError("Set VICLIP_CHECKPOINT or --viclip-checkpoint, or pass --skip-viclip")
        command.extend(["--viclip-checkpoint", str(args.viclip_checkpoint)])
    if args.skip_pickscore:
        command.append("--skip-pickscore")
    if args.skip_viclip:
        command.append("--skip-viclip")


def build_command(args: argparse.Namespace) -> list[str]:
    module = "evaluation.generation" if args.type == "generation" else "evaluation.edit"
    command = [
        sys.executable, "-m", module,
        "--video-root", str(args.video_root),
        "--resource-root", str(args.resource_root),
        "--out-dir", str(args.out_dir),
    ]
    if args.model_scales:
        command.extend(["--model-scales", *[str(x) for x in args.model_scales]])
    add_quality_args(command, args)
    if args.type == "generation":
        if args.cases is None:
            raise ValueError("--cases is required for --type generation")
        command.extend(["--cases", str(args.cases), "--method", args.method])
    else:
        command.extend([
            "--reference-mode", args.reference_mode,
            "--guidance-mode", args.guidance_mode,
            "--quality-prompt", args.quality_prompt,
            "--clip-batch-size", str(args.clip_batch_size),
            "--lpips-batch-size", str(args.lpips_batch_size),
            "--monotonicity-eps", str(args.monotonicity_eps),
        ])
    return command


def print_score(out_dir: Path, evaluation_type: str) -> None:
    summary_name = "summary_extended.json" if evaluation_type == "generation" else "summary.json"
    summary_path = out_dir / summary_name
    if not summary_path.is_file():
        raise FileNotFoundError(f"Evaluator finished without summary: {summary_path}")
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    print(f"\n[{evaluation_type}] score summary: {summary_path}")
    print(f"case_count={payload.get('case_count')} attribute_count={payload.get('attribute_count', 'n/a')}")
    for name, value in payload.get("overall", {}).items():
        print(f"{name}={value}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run generation or edit evaluation and print aggregate scores."
    )
    parser.add_argument("--type", choices=("generation", "edit"), required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=None,
                        help="Required for generation evaluation; ignored for edit evaluation.")
    parser.add_argument("--resource-root", type=Path, default=DEFAULT_RESOURCE_ROOT)
    parser.add_argument("--model-scales", type=float, nargs="+", default=None)
    parser.add_argument("--method", default="anyslider")
    parser.add_argument("--reference-mode", choices=("scale0", "source"), default="scale0")
    parser.add_argument("--guidance-mode", choices=("auto", "external", "manifest"), default="auto")
    parser.add_argument("--quality-prompt", choices=("source", "edit"), default="source")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--quality-device", default="cuda")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--clip-batch-size", type=int, default=8)
    parser.add_argument("--lpips-batch-size", type=int, default=8)
    parser.add_argument("--monotonicity-eps", type=float, default=1e-4)
    parser.add_argument("--clip-model", type=Path, default=DEFAULT_MODEL_ROOT / "clip-vit-base-patch32")
    parser.add_argument("--pickscore-model", type=Path, default=DEFAULT_MODEL_ROOT / "PickScore_v1")
    parser.add_argument("--pickscore-processor", type=Path,
                        default=DEFAULT_MODEL_ROOT / "CLIP-ViT-H-14-laion2B-s32B-b79K")
    parser.add_argument("--viclip-checkpoint", type=Path, default=DEFAULT_VICLIP)
    parser.add_argument("--skip-pickscore", action="store_true")
    parser.add_argument("--skip-viclip", action="store_true")
    args = parser.parse_args()

    args.video_root = args.video_root.resolve()
    args.out_dir = args.out_dir.resolve()
    args.resource_root = args.resource_root.resolve()
    if args.cases is not None:
        args.cases = args.cases.resolve()
    if not args.video_root.is_dir():
        parser.error(f"--video-root does not exist: {args.video_root}")
    if args.type == "generation" and (args.cases is None or not args.cases.is_file()):
        parser.error("--cases must point to an existing YAML file for generation evaluation")
    if not args.resource_root.is_dir():
        parser.error(f"--resource-root does not exist: {args.resource_root}")
    token_eval_root = args.resource_root / "evaluation" if (args.resource_root / "evaluation").is_dir() else args.resource_root
    if not (token_eval_root / "guidance").is_dir() or not (token_eval_root / "vendor" / "protocol_metrics.py").is_file():
        parser.error("--resource-root must contain guidance/ and vendor/protocol_metrics.py")

    command = build_command(args)
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True)
    print_score(args.out_dir, args.type)


if __name__ == "__main__":
    main()
