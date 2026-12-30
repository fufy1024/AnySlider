#!/usr/bin/env python3
"""Build the source-video manifest for the merged attribute dataset.

The merged YAML directory is generation-only by itself.  This utility adds:

* Wan-generated clips for the multi-best and attribute-control configurations;
* the existing Wan-generated AnySlider-Bench clips; and
* symlinked AnySlider-Bench original source videos.

All paths written to the final manifest are relative to ``videos/`` so the
existing GenerationEditDataset loader can consume the result directly.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("attribute_control/multi-best-tokendial-edit-1218"),
    )
    parser.add_argument(
        "--wan-generated-root",
        type=Path,
        default=None,
        help="Wan manifest for the source-less multi-best/attribute-control cases.",
    )
    parser.add_argument(
        "--edit-generated-root",
        type=Path,
        default=Path(
            "models/train_attribute_lora_multi-1216/"
            "wan21-t2v-1.3b-multi-edit-benchmark-1208-gen25-original75/"
            "generated_source_videos"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def absolute_path(path: Path) -> Path:
    if path.is_absolute():
        return path.resolve()
    return (repo_root() / path).resolve()


def safe_relative(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Unsafe relative path: {path_text!r}")
    return path


def link_file(source: Path, destination: Path, overwrite: bool) -> None:
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        if not overwrite:
            if destination.is_file():
                return
            raise FileExistsError(destination)
        destination.unlink()
    os.symlink(source, destination)


def load_configs(dataset_root: Path) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    originals: dict[str, list[dict]] = {}
    all_tags: set[str] = set()
    for config_path in sorted(dataset_root.glob("*.yaml")):
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(f"Expected mapping in {config_path}")
        tag = str(payload.get("tag", "")).strip()
        prompts = payload.get("prompts", [])
        if not tag or not isinstance(prompts, list) or not prompts:
            raise ValueError(f"Invalid tag/prompts in {config_path}")
        if tag in all_tags:
            raise ValueError(f"Duplicate attribute tag: {tag}")
        all_tags.add(tag)
        source_rows = []
        for index, row in enumerate(prompts):
            if not isinstance(row, dict):
                raise TypeError(f"{config_path}: prompt {index} is not a mapping")
            source = row.get("source_video") or row.get("video_path")
            if source:
                source_rows.append(
                    {
                        "index": index,
                        "source": str(source),
                        "prompt_target": str(row.get("prompt_target", "")),
                        "source_video_id": row.get("source_video_id"),
                    }
                )
        originals[tag] = source_rows
    if len(all_tags) != 127:
        raise ValueError(f"Expected 127 merged tags, found {len(all_tags)}")
    sourceful = {tag: rows for tag, rows in originals.items() if rows}
    sourceless = {tag: rows for tag, rows in originals.items() if not rows}
    return sourceful, sourceless


def read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    args = parse_args()
    dataset_root = absolute_path(args.dataset_root)
    videos_root = dataset_root / "videos"
    wan_root = absolute_path(args.wan_generated_root) if args.wan_generated_root else videos_root / "generated_wan21"
    edit_generated_root = absolute_path(args.edit_generated_root)

    original_configs, sourceless_configs = load_configs(dataset_root)
    generated_rows = read_manifest(wan_root / "manifest.jsonl")
    edit_generated_rows = read_manifest(edit_generated_root / "manifest.jsonl")

    expected_sourceless = set(sourceless_configs)
    actual_sourceless = {str(row["attribute_tag"]) for row in generated_rows}
    if actual_sourceless != expected_sourceless:
        raise ValueError(
            "Source-less generation tag mismatch: "
            f"missing={sorted(expected_sourceless - actual_sourceless)}, "
            f"unexpected={sorted(actual_sourceless - expected_sourceless)}"
        )

    expected_original = set(original_configs)
    actual_edit = {str(row["attribute_tag"]) for row in edit_generated_rows}
    if actual_edit != expected_original:
        raise ValueError(
            "Edit-benchmark Wan cache tag mismatch: "
            f"missing={sorted(expected_original - actual_edit)}, "
            f"unexpected={sorted(actual_edit - expected_original)}"
        )

    final_rows: list[dict] = []
    generated_rel_root = Path("generated_wan21")
    for row in generated_rows:
        relative = safe_relative(str(row["video_path"]))
        source = wan_root / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        final = dict(row)
        final["video_path"] = (generated_rel_root / relative).as_posix()
        final["source_kind"] = "generated"
        final_rows.append(final)

    # Keep the existing 1.3B AnySlider-Bench Wan cache under the same relative
    # generated_wan21 tree as the newly generated source-less clips.
    for row in edit_generated_rows:
        relative = safe_relative(str(row["video_path"]))
        source = edit_generated_root / relative
        destination = videos_root / generated_rel_root / relative
        link_file(source, destination, args.overwrite)
        final = dict(row)
        final["video_path"] = (generated_rel_root / relative).as_posix()
        final["source_kind"] = "generated"
        final_rows.append(final)

    original_count = 0
    for tag, rows in sorted(original_configs.items()):
        for row in rows:
            source = absolute_path(Path(row["source"]))
            relative = (
                Path("original")
                / safe_relative(tag)
                / f"source_{int(row['index']):04d}.mp4"
            )
            link_file(source, videos_root / relative, args.overwrite)
            final_rows.append(
                {
                    "attribute_tag": tag,
                    "sample_index_within_tag": int(row["index"]),
                    "prompt_target": row["prompt_target"],
                    "video_path": relative.as_posix(),
                    "source_kind": "original",
                    "source_video_id": row["source_video_id"],
                }
            )
            original_count += 1

    videos_root.mkdir(parents=True, exist_ok=True)
    manifest = videos_root / "manifest.jsonl"
    temporary = videos_root / "manifest.jsonl.tmp"
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final_rows),
        encoding="utf-8",
    )
    temporary.replace(manifest)
    summary = {
        "dataset_root": str(dataset_root),
        "prompt_cases": 766,
        "source_kind_counts": {
            "generated": len(generated_rows) + len(edit_generated_rows),
            "original": original_count,
        },
        "generated_source_less_cases": len(generated_rows),
        "reused_edit_benchmark_generated_cases": len(edit_generated_rows),
        "edit_benchmark_original_cases": original_count,
        "manifest": str(manifest),
        "wan_generated_root": str(wan_root),
        "edit_generated_root": str(edit_generated_root),
    }
    (videos_root / "mix_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
