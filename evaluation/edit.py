#!/usr/bin/env python3
"""Evaluate AnySlider attribute-edit results against their source videos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
from dataclasses import dataclass

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = Path("/mnt/bn/fufengy-lf/huggingface_models")
DEFAULT_CLIP_MODEL = DEFAULT_MODEL_ROOT / "clip-vit-base-patch32"
DEFAULT_PICKSCORE_MODEL = DEFAULT_MODEL_ROOT / "PickScore_v1"
DEFAULT_PICKSCORE_PROCESSOR = DEFAULT_MODEL_ROOT / "CLIP-ViT-H-14-laion2B-s32B-b79K"
DEFAULT_VICLIP_CHECKPOINT = (
    Path(os.environ["VICLIP_CHECKPOINT"])
    if os.environ.get("VICLIP_CHECKPOINT")
    else None
)


def scale_key(value: float) -> float:
    return round(float(value), 8)


def safe_component(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return text or "sample"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_author_module(resource_root: Path):
    """Load the supplied resource implementation under a private module name.

    Loading the file by path avoids importing evaluation protocol's ``evaluation``
    package into this process.  That keeps the quality-model imports used by
    the existing project evaluator independent from this entry point.
    """

    token_root = resource_root / "evaluation" if (resource_root / "evaluation").is_dir() else resource_root
    path = token_root / "vendor" / "protocol_metrics.py"
    if not path.is_file():
        raise FileNotFoundError(f"evaluation protocol resource evaluator not found: {path}")
    name = "_anyslider_attribute_metrics"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load evaluation protocol resource evaluator: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class EditCase:
    manifest_path: Path
    case_id: str
    method: str
    concept: str
    attribute: str
    sample: str
    source_video: Path | None
    edit_videos: dict[float, Path]
    source_prompt: str
    edit_prompt: str
    manifest_positive_prompt: str
    manifest_negative_prompt: str | None
    seed: object
    prompt_index: object
    prefix_index: object


def infer_concept_attribute(data: dict, manifest_path: Path) -> tuple[str, str]:
    tag = str(data.get("tag", "")).strip("/")
    parts = [part for part in tag.split("/") if part]
    if len(parts) >= 2:
        return parts[-2], parts[-1]

    config_path = str(data.get("config_path", ""))
    match = re.search(r"/([^/]+)__([^/]+)\.ya?ml$", config_path)
    if match:
        return match.group(1), match.group(2)

    # Fallback for manifests without tag/config metadata.  The normal layout
    # is .../<concept>/<attribute>/<prefix>/<seed>/case_manifest.json.
    parents = manifest_path.parents
    if len(parents) >= 4:
        return parents[3].name, parents[2].name
    raise ValueError(f"Cannot infer concept/attribute from {manifest_path}")


def get_prompt(data: dict, kind: str) -> str:
    if kind == "edit":
        candidates = [
            data.get("edit_prompt"),
            data.get("prompt_positive"),
            data.get("prompt_target"),
            data.get("prompt"),
        ]
    else:
        candidates = [
            data.get("source_prompt"),
            data.get("prompt_target"),
            data.get("context"),
            data.get("prompt"),
        ]
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"No usable {kind} prompt in case manifest")


def get_manifest_negative_prompt(data: dict, source_prompt: str) -> str | None:
    """Return a source-video-relative negative prompt when the manifest has one.

    The multi-AnySlider-Bench manifests store the negative direction as
    ``attribute_negative`` rather than as a complete prompt. Keep the source
    prompt as the subject/context so this fallback remains comparable to the
    positive ``prompt_positive`` entry.
    """
    candidates = [data.get("prompt_negative"), data.get("negative_prompt"), data.get("negative")]
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return value.strip()
    negative_attribute = data.get("attribute_negative")
    if isinstance(negative_attribute, str) and negative_attribute.strip():
        base = source_prompt.rstrip(" .")
        return f"{base}, {negative_attribute.strip()}"
    return None


def parse_case(path: Path, quality_prompt: str, reference_mode: str) -> EditCase:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Case manifest is not an object: {path}")
    concept, attribute = infer_concept_attribute(data, path)

    # Support both evaluator-ready gen-edit manifests and raw
    # inference/attribute_edit.py manifests. The selected reference
    # is resolved below; scale 0 remains in edit_videos so that it can be
    # evaluated as an ordinary trajectory point even in source-reference mode.
    explicit_source_value = data.get("source_video")
    raw_edits = data.get("edits")
    raw_manifest = raw_edits is None and isinstance(data.get("outputs"), list)
    if raw_edits is None:
        raw_edits = data.get("outputs")
    if not isinstance(raw_edits, list):
        raise ValueError(f"Missing edits/outputs list: {path}")

    edits: dict[float, Path] = {}
    for edit in raw_edits:
        if not isinstance(edit, dict) or "scale" not in edit:
            raise ValueError(f"Malformed edit entry in {path}: {edit!r}")
        scale = scale_key(float(edit["scale"]))
        video_value = edit.get("video")
        video = Path(video_value) if video_value else path.parent / f"edited_scale_{scale:g}.mp4"
        if not video.is_absolute():
            video = path.parent / video
        if scale in edits:
            raise ValueError(f"Duplicate edit scale {scale} in {path}")
        edits[scale] = video.resolve()

    source: Path | None = None
    if reference_mode == "source":
        if explicit_source_value:
            source = Path(explicit_source_value)
            if not source.is_absolute():
                source = path.parent / source
            source = source.resolve()
        elif raw_manifest:
            source_value = data.get("input_video")
            source = Path(source_value) if source_value else path.parent / "source_wan.mp4"
            if not source.is_absolute():
                source = path.parent / source
            source = source.resolve()
        else:
            source = (path.parent / "source_wan.mp4").resolve()

    tag = str(data.get("tag", f"{concept}/{attribute}"))
    sample = "__".join(
        [
            safe_component(tag.replace("/", "__")),
            f"p{int(data.get('prompt_index', 0)) + 1:02d}",
            f"prefix{int(data.get('prefix_index', 0)) + 1:02d}",
            f"seed_{safe_component(data.get('seed', path.parent.name))}",
        ]
    )
    source_prompt = get_prompt(data, "source")
    edit_prompt = get_prompt(data, "edit")
    return EditCase(
        manifest_path=path.resolve(),
        case_id=str(data.get("case_id", sample)),
        method="gen_edit",
        concept=concept,
        attribute=attribute,
        sample=sample,
        source_video=source,
        edit_videos=edits,
        source_prompt=source_prompt,
        edit_prompt=edit_prompt,
        manifest_positive_prompt=(
            str(data.get("prompt_positive")).strip()
            if isinstance(data.get("prompt_positive"), str) and data.get("prompt_positive").strip()
            else edit_prompt
        ),
        manifest_negative_prompt=get_manifest_negative_prompt(data, source_prompt),
        seed=data.get("seed"),
        prompt_index=data.get("prompt_index"),
        prefix_index=data.get("prefix_index"),
    )


def discover_cases(video_root: Path, quality_prompt: str, reference_mode: str) -> list[EditCase]:
    manifests = sorted(video_root.resolve().rglob("case_manifest.json"))
    if not manifests:
        raise ValueError(f"No case_manifest.json found below {video_root.resolve()}")
    cases = [parse_case(path, quality_prompt, reference_mode) for path in manifests]
    seen: set[str] = set()
    duplicates = []
    for case in cases:
        if case.sample in seen:
            duplicates.append(case.sample)
        seen.add(case.sample)
    if duplicates:
        raise ValueError(f"Duplicate gen-edit samples: {duplicates[:10]}")
    return cases


def choose_scales(cases: list[EditCase], requested: list[float] | None) -> list[float]:
    if requested:
        selected = [scale_key(value) for value in requested]
        if len(selected) < 2 or len(set(selected)) != len(selected):
            raise ValueError("--model-scales must contain at least two unique scales")
        return selected
    common = set(cases[0].edit_videos)
    for case in cases[1:]:
        common &= set(case.edit_videos)
    if len(common) < 2:
        raise ValueError("Fewer than two common edited scales were found across cases")
    return sorted(common)


def validate_cases(cases: list[EditCase], scales: list[float], reference_mode: str) -> None:
    failures: list[str] = []
    for case in cases:
        if reference_mode == "source" and (case.source_video is None or not case.source_video.is_file()):
            failures.append(f"{case.sample}: missing source video {case.source_video}")
        if reference_mode == "scale0" and 0.0 not in case.edit_videos:
            failures.append(f"{case.sample}: scale0 reference requested but scale 0 is missing")
        for scale in scales:
            video = case.edit_videos.get(scale)
            if video is None:
                failures.append(f"{case.sample}: missing scale {scale}")
            elif not video.is_file():
                failures.append(f"{case.sample}: missing scale {scale} video {video}")
    if failures:
        preview = "\n".join(failures[:30])
        raise ValueError(f"Incomplete gen-edit benchmark ({len(failures)} failures):\n{preview}")


def load_guidance(guidance_dir: Path, concept: str, attribute: str) -> tuple[list[str], list[str], Path]:
    path = guidance_dir / concept / f"{attribute}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Guidance file not found for {concept}/{attribute}: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    positive = [str(value).strip() for value in data.get("direction_prompts", []) if str(value).strip()]
    negative = [str(value).strip() for value in data.get("neg_direction_prompts", []) if str(value).strip()]
    if not positive or not negative:
        raise ValueError(f"Guidance must contain nonempty direction prompts: {path}")
    return positive, negative, path


def load_case_guidance(
    case: EditCase, guidance_dir: Path, guidance_mode: str
) -> tuple[list[str], list[str], str]:
    """Load evaluation protocol guidance or use prompts embedded in the case manifest.

    ``auto`` preserves the original evaluation protocol behavior whenever a guidance
    JSON exists. AnySlider-Bench has no external evaluation protocol guidance files, so it
    falls back to the manifest's positive and negative prompts.
    """
    guidance_path = guidance_dir / case.concept / f"{case.attribute}.json"
    if guidance_mode in {"auto", "external"} and guidance_path.is_file():
        positive, negative, path = load_guidance(guidance_dir, case.concept, case.attribute)
        return positive, negative, str(path)
    if guidance_mode == "external":
        # Reuse the existing error message and path formatting.
        load_guidance(guidance_dir, case.concept, case.attribute)
    if case.manifest_negative_prompt is None:
        raise ValueError(
            f"No negative prompt in case manifest for {case.concept}/{case.attribute}: "
            f"{case.manifest_path}"
        )
    return [case.manifest_positive_prompt], [case.manifest_negative_prompt], "case_manifest"


def calculate_lpips_preservation(
    reference_lpips: list[float], scales: list[float], reference_mode: str
) -> float:
    if reference_mode == "source":
        values = reference_lpips
    else:
        if 0.0 not in scales:
            raise ValueError("scale0 reference mode requires model scale 0")
        values = [value for value, scale in zip(reference_lpips, scales) if scale != 0.0]
    if not values:
        raise ValueError("No LPIPS values remain after excluding the reference baseline")
    return float(np.mean(values))


def calculate_gen_edit(
    anchor, positive, negative, reference_lpips, scales, reference_mode, eps: float
) -> dict[str, float]:
    """evaluation protocol formulas with either generated scale 0 or source as baseline."""
    n = len(anchor)
    if n < 2 or any(len(values) != n for values in (positive, negative, reference_lpips)):
        raise ValueError("Expected aligned score sequences of length >= 2")
    values = [anchor, positive, negative, reference_lpips]
    if not all(math.isfinite(float(value)) for sequence in values for value in sequence):
        raise ValueError("Non-finite scores are not silently omitted")
    diffs = [anchor[index] - anchor[index - 1] for index in range(1, n)]
    strength = float(0.5 * ((positive[-1] - positive[0]) + (negative[0] - negative[-1])))
    csm = float(np.std(np.asarray(diffs, dtype=np.float32)))
    preservation = calculate_lpips_preservation(reference_lpips, scales, reference_mode)
    return {
        "strength_anchor": strength,
        "monotonicity_anchor": float(np.mean([1.0 if diff > eps else 0.0 for diff in diffs])),
        "one_sided_span_anchor": csm,
        "lpips_preservation": preservation,
        "overall_per_sample": strength / (1.0 + preservation) + (1.0 - csm),
    }


def align_frame_lists(base_frames: list, edit_frames: list) -> tuple[list, list]:
    """Pair frames at normalized temporal positions for source-reference LPIPS."""
    n = min(len(base_frames), len(edit_frames))
    if n <= 0:
        return [], []
    if len(base_frames) == n and len(edit_frames) == n:
        return base_frames, edit_frames
    base_indices = np.linspace(0, len(base_frames) - 1, n, dtype=np.int64)
    edit_indices = np.linspace(0, len(edit_frames) - 1, n, dtype=np.int64)
    return (
        [base_frames[int(index)] for index in base_indices],
        [edit_frames[int(index)] for index in edit_indices],
    )


def score_cases(args, cases: list[EditCase], scales: list[float], author, output: Path) -> list[dict]:
    import torch
    import lpips
    from transformers import CLIPModel, CLIPProcessor

    device = author.resolve_device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    clip_model = CLIPModel.from_pretrained(args.clip_model, use_safetensors=False).to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained(args.clip_model)
    lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    specs = author.default_concept_specs()
    fields = [
        "method", "concept", "attribute", "sample", "baseline_reference", "last_scale",
        "total_scales", "scales_present", "anchor_prompt", "strength_anchor",
        "monotonicity_anchor", "one_sided_span_anchor", "lpips_preservation",
        "overall_per_sample", "pickscore", "viclip",
    ]
    rows: list[dict] = []
    feature_path = output / "features.jsonl"
    try:
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as csv_file, feature_path.open("w", encoding="utf-8") as feature_file:
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()
            for index, case in enumerate(cases, start=1):
                started = time.monotonic()
                positive, negative, guidance_source = load_case_guidance(
                    case, args.guidance_dir, args.guidance_mode
                )
                spec = specs.get(case.concept)
                concept_word = spec.concept_word if spec is not None else case.concept.replace("_", " ")
                anchor_prompt = author.build_anchor_prompt(
                    concept_word, case.attribute, len(scales) - 1, len(scales)
                )

                if args.reference_mode == "source":
                    reference_video = case.source_video
                    reference_label = "source_video"
                else:
                    reference_video = case.edit_videos[0.0]
                    reference_label = "scale_0"
                if reference_video is None:
                    raise ValueError(f"No reference video for {case.sample}")
                reference_frames = author.read_video_frames(
                    str(reference_video), args.stride, args.max_frames
                )
                if not reference_frames:
                    raise ValueError(f"No frames decoded from reference video: {reference_video}")

                anchors, positives, negatives, reference_lpips = [], [], [], []
                video_hashes = [sha256(reference_video)]
                for scale in scales:
                    video = case.edit_videos[scale]
                    frames = author.read_video_frames(str(video), args.stride, args.max_frames)
                    if not frames:
                        raise ValueError(f"No frames decoded from edited video: {video}")
                    paired_reference, paired_edit = align_frame_lists(reference_frames, frames)
                    anchors.append(author.clip_mean_score_for_frames(
                        frames, anchor_prompt, clip_model, clip_processor, device, args.clip_batch_size
                    ))
                    positives.append(author.clip_mean_score_for_frames_multi_prompt(
                        frames, positive, clip_model, clip_processor, device, args.clip_batch_size
                    ))
                    negatives.append(author.clip_mean_score_for_frames_multi_prompt(
                        frames, negative, clip_model, clip_processor, device, args.clip_batch_size
                    ))
                    reference_lpips.append(author.lpips_mean_for_frame_pairs(
                        paired_reference, paired_edit, lpips_model, device, args.lpips_batch_size
                    ))
                    video_hashes.append(sha256(video))
                metrics = calculate_gen_edit(
                    anchors,
                    positives,
                    negatives,
                    reference_lpips,
                    scales,
                    args.reference_mode,
                    args.monotonicity_eps,
                )
                row = {
                    "method": case.method,
                    "concept": case.concept,
                    "attribute": case.attribute,
                    "sample": case.sample,
                    "baseline_reference": reference_label,
                    "last_scale": repr(scales[-1]),
                    "total_scales": len(scales),
                    "scales_present": ",".join(str(scale) for scale in scales),
                    "anchor_prompt": anchor_prompt,
                    **metrics,
                    "pickscore": "",
                    "viclip": "",
                }
                writer.writerow(row)
                csv_file.flush()
                feature_file.write(json.dumps({
                    "sample": case.sample,
                    "reference_mode": args.reference_mode,
                    "reference_video": str(reference_video),
                    "reference_video_sha256": video_hashes[0],
                    "videos": [str(case.edit_videos[scale]) for scale in scales],
                    "video_sha256": video_hashes[1:],
                    "model_scales": scales,
                    "anchor_prompt": anchor_prompt,
                    "direction_prompts": positive,
                    "negative_direction_prompts": negative,
                    "guidance_source": guidance_source,
                    "anchor": anchors,
                    "positive": positives,
                    "negative": negatives,
                    "lpips_to_reference": reference_lpips,
                    "manifest_path": str(case.manifest_path),
                }, ensure_ascii=False, allow_nan=False) + "\n")
                feature_file.flush()
                rows.append(row)
                print(f"[{index}/{len(cases)}] Evaluated {case.sample}: {time.monotonic() - started:.1f}s", flush=True)
    finally:
        del clip_model, clip_processor, lpips_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows

def add_quality_metrics(args, manifest_cases: list[EditCase], scales: list[float], rows: list[dict], output: Path) -> None:
    """Use the same PickScore/ViCLIP helpers as evaluation/evaluate.py."""
    from .generation import load_pickscore, load_viclip, sampled_frames

    pick = None if args.skip_pickscore else load_pickscore(
        str(args.pickscore_model), str(args.pickscore_processor), args.quality_device
    )
    viclip = None if args.skip_viclip else load_viclip(
        args.viclip_checkpoint, args.quality_device, REPO_ROOT
    )
    pick_by_sample: dict[str, list[float]] = {}
    viclip_by_sample: dict[str, list[float]] = {}
    quality_features = []
    for case in manifest_cases:
        prompt = case.edit_prompt if args.quality_prompt == "edit" else case.source_prompt
        for scale in scales:
            video = case.edit_videos[scale]
            frames = sampled_frames(str(video), args.stride, args.max_frames)
            pick_value = pick(frames, prompt) if pick else None
            viclip_value = viclip(frames, prompt) if viclip else None
            if pick_value is not None:
                pick_by_sample.setdefault(case.sample, []).append(pick_value)
            if viclip_value is not None:
                viclip_by_sample.setdefault(case.sample, []).append(viclip_value)
            quality_features.append({
                "sample": case.sample,
                "model_scale": scale,
                "video": str(video),
                "prompt_type": args.quality_prompt,
                "prompt": prompt,
                "pickscore": pick_value,
                "viclip": viclip_value,
            })
    with (output / "quality_features.jsonl").open("w", encoding="utf-8") as handle:
        for feature in quality_features:
            handle.write(json.dumps(feature, ensure_ascii=False, allow_nan=False) + "\n")
    for row in rows:
        values = pick_by_sample.get(row["sample"], [])
        row["pickscore"] = statistics.fmean(values) if values else ""
        values = viclip_by_sample.get(row["sample"], [])
        row["viclip"] = statistics.fmean(values) if values else ""
    fields = list(rows[0]) if rows else []
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_metric(rows: list[dict], name: str):
    values = [float(row[name]) for row in rows if row.get(name) not in (None, "")]
    return statistics.fmean(values) if values else None


def write_summary(rows: list[dict], output: Path, args, scales: list[float]) -> None:
    names = [
        "strength_anchor", "monotonicity_anchor", "one_sided_span_anchor",
        "lpips_preservation", "overall_per_sample", "pickscore", "viclip",
    ]
    overall = {name: mean_metric(rows, name) for name in names}
    per_attribute = {}
    for concept, attribute in sorted({(row["concept"], row["attribute"]) for row in rows}):
        group = [row for row in rows if row["concept"] == concept and row["attribute"] == attribute]
        per_attribute[f"{concept}/{attribute}"] = {
            "case_count": len(group),
            **{name: mean_metric(group, name) for name in names},
        }
    source_protocol = args.reference_mode == "source"
    payload = {
        "protocol": "gen_edit_source_reference_v1" if source_protocol else "gen_edit_scale0_reference_v1",
        "case_count": len(rows),
        "scales": scales,
        "reference_mode": args.reference_mode,
        "metrics": {
            "strength_anchor": "higher",
            "monotonicity_anchor": "higher",
            "one_sided_span_anchor": "lower",
            "lpips_preservation": (
                "lower; LPIPS against source video over every selected scale"
                if source_protocol else
                "lower; LPIPS against generated scale 0, excluding scale 0 itself"
            ),
            "pickscore": "higher",
            "viclip": "higher",
        },
        "overall": overall,
        "per_attribute": per_attribute,
        "quality_prompt": args.quality_prompt,
        "note": (
            "Control metrics use the evaluation protocol formulas and source is not inserted into the trajectory. "
            "LPIPS uses the original source video as the reference for all selected generated scales."
            if source_protocol else
            "This is the evaluation protocol-compatible protocol: source video is not read; scale 0 is the neutral baseline and is excluded from LPIPS preservation."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate gen-edit results with scale0 or source-reference preservation"
    )
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--resource-root", type=Path, default=Path(__file__).resolve().parent / "resources")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-scales", type=float, nargs="+", default=None,
                        help="Scales and order to evaluate; default: all common scales sorted numerically")
    parser.add_argument(
        "--reference-mode", choices=["scale0", "source"], default="source",
        help=("LPIPS reference: generated scale 0 for evaluation protocol-compatible evaluation, "
              "or original source video for source-reference evaluation"),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--quality-device", default="cuda")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--clip-batch-size", type=int, default=8)
    parser.add_argument("--lpips-batch-size", type=int, default=8)
    parser.add_argument("--monotonicity-eps", type=float, default=1e-4)
    parser.add_argument("--quality-prompt", choices=["source", "edit"], default="source",
                        help="Prompt for PickScore/ViCLIP; source matches the ordinary generation evaluator")
    parser.add_argument("--guidance-mode", choices=["auto", "external", "manifest"], default="auto",
                        help="Direction prompts: evaluation protocol JSON when available, or case-manifest prompts")
    parser.add_argument("--clip-model", type=Path, default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--pickscore-model", type=Path, default=DEFAULT_PICKSCORE_MODEL)
    parser.add_argument("--pickscore-processor", type=Path, default=DEFAULT_PICKSCORE_PROCESSOR)
    parser.add_argument("--viclip-checkpoint", type=Path, default=DEFAULT_VICLIP_CHECKPOINT)
    parser.add_argument("--skip-pickscore", action="store_true")
    parser.add_argument("--skip-viclip", action="store_true")
    args = parser.parse_args()

    if args.stride <= 0 or args.max_frames < 0 or args.clip_batch_size <= 0 or args.lpips_batch_size <= 0:
        parser.error("stride, clip-batch-size and lpips-batch-size must be positive; max-frames must be >= 0")
    args.video_root = args.video_root.resolve()
    args.resource_root = args.resource_root.resolve()
    token_root = args.resource_root / "evaluation" if (args.resource_root / "evaluation").is_dir() else args.resource_root
    args.guidance_dir = token_root / "guidance"
    if not args.video_root.is_dir():
        parser.error(f"--video-root does not exist: {args.video_root}")
    if args.guidance_mode == "external" and not args.guidance_dir.is_dir():
        parser.error(f"evaluation protocol guidance directory does not exist: {args.guidance_dir}")
    if not args.clip_model.is_dir():
        parser.error(f"--clip-model directory does not exist: {args.clip_model}")
    if not args.skip_pickscore:
        if not args.pickscore_model.is_dir() or not args.pickscore_processor.is_dir():
            parser.error("PickScore model and processor directories must exist unless --skip-pickscore is used")
    if not args.skip_viclip and (args.viclip_checkpoint is None or not args.viclip_checkpoint.is_file()):
        parser.error("--viclip-checkpoint must exist unless --skip-viclip is used")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error(f"Output directory must be new or empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cases = discover_cases(args.video_root, args.quality_prompt, args.reference_mode)
    scales = choose_scales(cases, args.model_scales)
    validate_cases(cases, scales, args.reference_mode)
    protocol = (
        "gen_edit_source_reference_v1"
        if args.reference_mode == "source"
        else "gen_edit_scale0_reference_v1"
    )
    manifest = {
        "schema_version": 1,
        "protocol": protocol,
        "reference_mode": args.reference_mode,
        "source_root": str(args.video_root),
        "scales": scales,
        "quality_prompt": args.quality_prompt,
        "guidance_mode": args.guidance_mode,
        "cases": [
            {
                "sample": case.sample,
                "concept": case.concept,
                "attribute": case.attribute,
                "source_video": str(case.source_video) if case.source_video is not None else None,
                "edited_videos": {str(scale): str(case.edit_videos[scale]) for scale in scales},
                "case_manifest": str(case.manifest_path),
            }
            for case in cases
        ],
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metadata = {
        "status": "running",
        "protocol": protocol,
        "reference_mode": args.reference_mode,
        "case_count": len(cases),
        "scales": scales,
        "video_root": str(args.video_root),
        "resource_root": str(args.resource_root),
        "reference": "source_video" if args.reference_mode == "source" else "scale_0",
        "quality_prompt": args.quality_prompt,
        "guidance_mode": args.guidance_mode,
        "arguments": {key: str(value) for key, value in vars(args).items()},
    }
    (args.out_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    try:
        rows = score_cases(args, cases, scales, load_author_module(args.resource_root), args.out_dir)
        add_quality_metrics(args, cases, scales, rows, args.out_dir)
        write_summary(rows, args.out_dir, args, scales)
        metadata.update(status="complete", evaluated_samples=len(rows))
    except Exception as exc:
        metadata.update(status="failed", evaluated_samples=0, error=str(exc))
        raise
    finally:
        (args.out_dir / "run.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"Evaluated {len(rows)} gen-edit trajectories; report: {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
