#!/usr/bin/env python3
"""Evaluate generated AnySlider attribute-control videos with control and quality metrics."""

from __future__ import annotations

import argparse
import importlib.util
import csv
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

import yaml

SCALE_RE = re.compile(r"^scale_(-?(?:\d+(?:\.\d*)?|\.\d+))\.mp4$")
MODEL_ROOT = Path("/mnt/bn/fufengy-lf/huggingface_models")
DEFAULT_CLIP_MODEL = MODEL_ROOT / "clip-vit-base-patch32"
DEFAULT_PICKSCORE_MODEL = MODEL_ROOT / "PickScore_v1"
DEFAULT_PICKSCORE_PROCESSOR = MODEL_ROOT / "CLIP-ViT-H-14-laion2B-s32B-b79K"
DEFAULT_VICLIP_CHECKPOINT = (
    Path(os.environ["VICLIP_CHECKPOINT"])
    if os.environ.get("VICLIP_CHECKPOINT")
    else None
)


def scale_key(value: float) -> float:
    return round(float(value), 8)


def discover(video_root: Path) -> dict[str, list[tuple[str, dict[float, Path]]]]:
    """Return tag -> [(seed/sample folder, scale map), ...]."""
    grouped: dict[Path, dict[float, Path]] = {}
    for path in video_root.rglob("scale_*.mp4"):
        match = SCALE_RE.fullmatch(path.name)
        if match:
            grouped.setdefault(path.parent, {})[scale_key(float(match.group(1)))] = path.resolve()
    result: dict[str, list[tuple[str, dict[float, Path]]]] = {}
    for folder, scales in grouped.items():
        # infer_score layout is .../videos/<tag>/<seed>/scale_X.mp4.
        tag = folder.parent.name
        result.setdefault(tag, []).append((folder.name, scales))
    return result


def write_manifest(args, cases: list[dict], path: Path) -> dict:
    selected = [scale_key(x) for x in args.model_scales]
    if len(selected) < 2 or len(set(selected)) != len(selected):
        raise ValueError("--model-scales must contain at least two unique scales in evaluation order")
    if 0 not in selected:
        raise ValueError("--model-scales must contain scale 0 as the neutral baseline")
    found = discover(args.video_root.resolve())
    samples, missing = [], []
    for case in cases:
        tag = str(case["tag"])
        instances = found.get(tag, [])
        if not instances:
            missing.append(f"{tag}: no video folder")
            continue
        for seed_name, scale_map in instances:
            absent = [x for x in selected if x not in scale_map]
            if absent:
                missing.append(f"{tag}/{seed_name}: missing scales {absent}")
                continue
            safe_seed = re.sub(r"[^A-Za-z0-9_.-]+", "_", seed_name).strip("_") or "sample"
            clips = [
                {"intensity": rank, "model_scale": model_scale, "is_baseline": model_scale == 0,
                 "video": str(scale_map[model_scale])}
                for rank, model_scale in enumerate(selected)
            ]
            samples.append({
                "method": args.method,
                "concept": str(case["concept"]),
                "attribute": str(case["attribute_name"]),
                "sample": f"{tag}__{safe_seed}",
                "prompt": str(case["neutral"]),
                "baseline_kind": "zero_strength_generation",
                "clips": clips,
            })
    if missing:
        preview = "\n".join(missing[:20])
        raise ValueError(f"Incomplete generated benchmark ({len(missing)} failures):\n{preview}")
    expected = len(cases)
    if len(samples) < expected:
        raise ValueError(f"Expected at least {expected} trajectories, got {len(samples)}")
    data = {
        "schema_version": 1,
        "generation": {"source_root": str(args.video_root.resolve()), "selected_model_scales": selected},
        "samples": samples,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def sampled_frames(path: str, stride: int, max_frames: int):
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(path)
    frames, index = [], 0
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot decode video: {path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if max_frames and len(frames) >= max_frames:
                    break
            index += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"Video decoded no sampled frames: {path}")
    return frames


def load_pickscore(model_id: str, processor_id: str, device: str):
    import torch
    from transformers import AutoModel, AutoProcessor
    processor = AutoProcessor.from_pretrained(processor_id)
    model = AutoModel.from_pretrained(model_id).eval().to(device)

    def projected_features(inputs, kind: str):
        """Return PickScore embeddings across Transformers API variants.

        Some Transformers/PickScore combinations return a
        ``BaseModelOutputWithPooling`` from ``get_*_features`` instead of the
        projected Tensor expected by the PickScore reference code. Calling
        the CLIP towers and projection layers explicitly keeps the metric
        aligned with the reference implementation.
        """
        if kind == "image":
            outputs = model.vision_model(
                pixel_values=inputs["pixel_values"],
                return_dict=True,
            )
            return model.visual_projection(outputs.pooler_output)
        outputs = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            return_dict=True,
        )
        return model.text_projection(outputs.pooler_output)

    @torch.inference_mode()
    def score(frames, prompt: str) -> float:
        image_inputs = processor(images=frames, padding=True, truncation=True, max_length=77,
                                 return_tensors="pt").to(device)
        text_inputs = processor(text=[prompt], padding=True, truncation=True, max_length=77,
                                return_tensors="pt").to(device)
        image = projected_features(image_inputs, "image")
        text = projected_features(text_inputs, "text")
        image = image / image.norm(dim=-1, keepdim=True)
        text = text / text.norm(dim=-1, keepdim=True)
        logits = model.logit_scale.exp() * (image @ text.T)
        return float(logits.float().mean().cpu())
    return score


def load_viclip(checkpoint: Path, device: str, repo_root: Path):
    import torch
    importlib_spec = importlib.util.find_spec("clip")
    if importlib_spec is None or importlib_spec.origin is None:
        raise ImportError("The openai-clip package is required for the ViCLIP BPE vocabulary")
    from evaluation.metrics.viclip import SimpleTokenizer, ViCLIP, clip_image_transform
    tokenizer_path = (Path(importlib_spec.origin).parent / "bpe_simple_vocab_16e6.txt.gz").resolve()
    model = ViCLIP(tokenizer=SimpleTokenizer(bpe_path=tokenizer_path), pretrain=checkpoint.resolve()).to(device).eval()
    transform = clip_image_transform(224)
    required = int(model.vision_encoder.temporal_positional_embedding.shape[1])

    @torch.inference_mode()
    def score(frames, prompt: str) -> float:
        indices = torch.linspace(0, len(frames) - 1, steps=required).round().long().tolist()
        video = torch.stack([transform(frames[i]) for i in indices]).to(device)[None]
        text = model.encode_text(prompt).float()
        vision = model.encode_vision(video, test=True).float()
        text = text / text.norm(dim=-1, keepdim=True)
        vision = vision / vision.norm(dim=-1, keepdim=True)
        return float((text @ vision.T).squeeze().cpu())
    return score


def add_quality_metrics(args, manifest: dict, metrics_csv: Path, output: Path) -> None:
    pick = None if args.skip_pickscore else load_pickscore(args.pickscore_model, args.pickscore_processor, args.quality_device)
    viclip = None if args.skip_viclip else load_viclip(args.viclip_checkpoint, args.quality_device, args.repo_root)
    by_key, features = {}, []
    for sample in manifest["samples"]:
        pick_values, viclip_values = [], []
        for clip in sample["clips"]:
            frames = sampled_frames(clip["video"], args.stride, args.max_frames)
            p = pick(frames, sample["prompt"]) if pick else None
            v = viclip(frames, sample["prompt"]) if viclip else None
            if p is not None: pick_values.append(p)
            if v is not None: viclip_values.append(v)
            features.append({"sample": sample["sample"], "model_scale": clip["model_scale"],
                             "video": clip["video"], "pickscore": p, "viclip": v})
        key = (sample["method"], sample["concept"], sample["attribute"], sample["sample"])
        by_key[key] = {
            "pickscore": statistics.fmean(pick_values) if pick_values else None,
            "viclip": statistics.fmean(viclip_values) if viclip_values else None,
        }
    with metrics_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle)); fields = list(rows[0]) if rows else []
    for name in ("pickscore", "viclip"):
        if name not in fields: fields.append(name)
    for row in rows:
        key = tuple(row[k] for k in ("method", "concept", "attribute", "sample"))
        extra = by_key[key]
        row.update({k: "" if v is None else repr(v) for k, v in extra.items()})
    with metrics_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    with output.open("w", encoding="utf-8") as handle:
        for row in features: handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize_extended(metrics_csv: Path, output: Path) -> None:
    with metrics_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    names = ["strength_anchor", "monotonicity_anchor", "one_sided_span_anchor",
             "lpips_preservation", "overall_per_sample", "pickscore", "viclip"]
    def means(group):
        return {name: (statistics.fmean(float(r[name]) for r in group if r.get(name) not in (None, ""))
                       if any(r.get(name) not in (None, "") for r in group) else None) for name in names}
    per_case = {r["sample"]: {name: (float(r[name]) if r.get(name) not in (None, "") else None) for name in names} for r in rows}
    per_attribute = {}
    for key in sorted({(r["concept"], r["attribute"]) for r in rows}):
        group = [r for r in rows if (r["concept"], r["attribute"]) == key]
        per_attribute[f"{key[0]}/{key[1]}"] = {"case_count": len(group), **means(group)}
    payload = {
        "case_count": len(rows), "attribute_count": len(per_attribute),
        "metrics": {"CR": "higher", "Mono": "higher", "CSM": "lower", "LPIPS": "lower",
                    "OS": "higher", "PickScore": "higher", "ViCLIP": "higher"},
        "overall": means(rows), "per_attribute": per_attribute, "per_case": per_case,
        "quality_definition": "PickScore and ViCLIP are averaged over selected scales; PickScore is the mean raw preference logit over sampled frames; ViCLIP is video-text cosine similarity.",
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-scales", type=float, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--method", default="anyslider")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--quality-device", default="cuda")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--clip-model", type=Path, default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--pickscore-model", type=Path, default=DEFAULT_PICKSCORE_MODEL)
    parser.add_argument("--pickscore-processor", type=Path, default=DEFAULT_PICKSCORE_PROCESSOR)
    parser.add_argument("--viclip-checkpoint", type=Path, default=DEFAULT_VICLIP_CHECKPOINT)
    parser.add_argument("--skip-pickscore", action="store_true")
    parser.add_argument("--skip-viclip", action="store_true")
    args = parser.parse_args()
    args.repo_root = Path(__file__).resolve().parents[1]
    if not args.clip_model.is_dir():
        parser.error(f"--clip-model directory does not exist: {args.clip_model}")
    if not args.skip_pickscore:
        if not args.pickscore_model.is_dir():
            parser.error(f"--pickscore-model directory does not exist: {args.pickscore_model}")
        if not args.pickscore_processor.is_dir():
            parser.error(
                "--pickscore-processor directory does not exist: "
                f"{args.pickscore_processor}"
            )
    if not args.skip_viclip and (args.viclip_checkpoint is None or not args.viclip_checkpoint.is_file()):
        parser.error("--viclip-checkpoint is required unless --skip-viclip is used")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError(f"Output directory must be new or empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases = yaml.safe_load(args.cases.read_text(encoding="utf-8"))
    manifest_path = args.out_dir / "manifest.json"
    manifest = write_manifest(args, cases, manifest_path)
    token_root = args.resource_root.resolve()
    token_eval = token_root / "evaluation" if (token_root / "evaluation").is_dir() else token_root
    metric_dir = args.out_dir / "metrics"
    command = [sys.executable, "-m", "evaluation.resources", "evaluate", "--manifest", str(manifest_path),
               "--guidance-dir", str(token_eval / "guidance"), "--out-dir", str(metric_dir),
               "--device", args.device, "--stride", str(args.stride), "--max-frames", str(args.max_frames),
               "--clip-model", str(args.clip_model)]
    subprocess.run(command, cwd=args.repo_root, check=True)
    add_quality_metrics(args, manifest, metric_dir / "metrics.csv", args.out_dir / "quality_features.jsonl")
    summarize_extended(metric_dir / "metrics.csv", args.out_dir / "summary_extended.json")
    print(f"Evaluated {len(manifest['samples'])} trajectories; report: {args.out_dir / 'summary_extended.json'}")


if __name__ == "__main__":
    main()

