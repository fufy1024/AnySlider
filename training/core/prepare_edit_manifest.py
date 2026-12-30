#!/usr/bin/env python3
"""Merge benchmark originals and Wan-generated source videos.

The V10 generation/edit trainer consumes one manifest under edit_video_root.
This utility keeps generated videos as symlinks, adds one benchmark-original
entry for every generated entry, and marks each row with source_kind. The
trainer's --edit_video_mix_mode balanced then selects an exact 1:1 split.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attribute_configs", nargs="+", required=True)
    parser.add_argument("--generated-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_configs(patterns):
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No attribute YAML matched: {pattern}")
        paths.extend(matches)
    return [Path(path).resolve() for path in dict.fromkeys(paths)]


def resolve_source(value: str) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def safe_relative_tag(tag: str) -> Path:
    path = Path(tag)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Unsafe attribute tag: {tag!r}")
    return path


def load_originals(config_paths):
    originals = defaultdict(list)
    for config_path in config_paths:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(f"Expected mapping in {config_path}")
        tag = str(payload.get("tag", "")).strip()
        if not tag:
            raise ValueError(f"Missing tag in {config_path}")
        rows = payload.get("prompts", [])
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{config_path}: prompts must be non-empty")
        for index, row in enumerate(rows):
            source = row.get("source_video") or row.get("video_path")
            if not source:
                raise ValueError(f"{config_path}: prompt {index} has no source_video")
            originals[tag].append({
                "source": resolve_source(source),
                "sample_index_within_tag": index,
                "prompt_target": str(
                    row.get("prompt_target")
                    or row.get("prompt_context")
                    or row.get("prompt", "")
                ),
            })
    return originals


def link_file(source: Path, destination: Path, overwrite: bool):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        if not overwrite:
            if destination.is_file():
                return
            raise FileExistsError(destination)
        destination.unlink()
    os.symlink(source, destination)


def main():
    args = parse_args()
    configs = resolve_configs(args.attribute_configs)
    generated_root = args.generated_root.expanduser().resolve()
    generated_manifest = generated_root / "manifest.jsonl"
    if not generated_manifest.is_file():
        raise FileNotFoundError(generated_manifest)
    generated_rows = [
        json.loads(line)
        for line in generated_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    originals = load_originals(configs)
    generated_by_tag = defaultdict(list)
    for row in generated_rows:
        tag = str(row["attribute_tag"])
        video = (generated_root / str(row["video_path"])).resolve()
        if not video.is_file():
            raise FileNotFoundError(video)
        generated_by_tag[tag].append(row)

    if set(generated_by_tag) != set(originals):
        raise ValueError(
            "Generated/original tag mismatch: "
            f"generated_only={sorted(set(generated_by_tag) - set(originals))}, "
            f"original_only={sorted(set(originals) - set(generated_by_tag))}"
        )

    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    mixed_rows = []
    counts = {"original": 0, "generated": 0}
    for tag in sorted(generated_by_tag):
        tag_path = safe_relative_tag(tag)
        generated = generated_by_tag[tag]
        source_rows = originals[tag]
        for index, generated_row in enumerate(generated):
            source_row = source_rows[index % len(source_rows)]
            generated_rel = Path("generated") / Path(str(generated_row["video_path"]))
            generated_dest = output_root / generated_rel
            link_file(
                (generated_root / str(generated_row["video_path"])).resolve(),
                generated_dest,
                args.overwrite,
            )
            generated_copy = dict(generated_row)
            generated_copy["video_path"] = generated_rel.as_posix()
            generated_copy["source_kind"] = "generated"
            mixed_rows.append(generated_copy)
            counts["generated"] += 1

            original_rel = (
                Path("original") / tag_path
                / f"source_{source_row['sample_index_within_tag'] + 1:04d}_r{index + 1:04d}.mp4"
            )
            link_file(source_row["source"], output_root / original_rel, args.overwrite)
            mixed_rows.append({
                "attribute_tag": tag,
                "sample_index_within_tag": source_row["sample_index_within_tag"],
                "prompt_target": source_row["prompt_target"],
                "video_path": original_rel.as_posix(),
                "seed": generated_row.get("seed"),
                "source_kind": "original",
            })
            counts["original"] += 1

    manifest = output_root / "manifest.jsonl"
    temporary = output_root / "manifest.jsonl.tmp"
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in mixed_rows),
        encoding="utf-8",
    )
    temporary.replace(manifest)
    (output_root / "mix_summary.json").write_text(
        json.dumps({
            "generated_root": str(generated_root),
            "source_configs": [str(path) for path in configs],
            "rows": len(mixed_rows),
            "source_counts": counts,
            "ratio_original_to_generated": "1:1",
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Mixed manifest: {manifest}\n"
        f"source_counts={counts}, rows={len(mixed_rows)}"
    )


if __name__ == "__main__":
    main()
