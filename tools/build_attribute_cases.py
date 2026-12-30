#!/usr/bin/env python3
"""Build the 56x8 attribute-control prompt manifest from the 1218 training configs."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO_ROOT / "attribute_control" / "multi-best-tokendial-edit-1218"
DEFAULT_OUTPUT = REPO_ROOT / "configs" / "cases" / "attribute_generation.yaml"


def build_cases(source_dir: Path) -> list[dict]:
    paths = sorted(source_dir.glob("tokendial__*.yaml"))
    if len(paths) != 56:
        raise ValueError(f"Expected 56 attribute-control configs in {source_dir}, found {len(paths)}")

    cases: list[dict] = []
    for config_path in paths:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"{config_path}: expected a mapping")
        category = str(config.get("category", "")).strip()
        attribute_name = str(config.get("attribute_name", "")).strip()
        prompts = config.get("prompts")
        if not category or not attribute_name:
            raise ValueError(f"{config_path}: missing category or attribute_name")
        if not isinstance(prompts, list) or len(prompts) != 8:
            raise ValueError(f"{config_path}: expected 8 prompts, found {len(prompts) if isinstance(prompts, list) else type(prompts)}")

        for prompt_index, prompt in enumerate(prompts, start=1):
            if not isinstance(prompt, dict):
                raise ValueError(f"{config_path}: prompt {prompt_index} is not a mapping")
            attribute = str(prompt.get("edit_attribute") or prompt.get("edit_attribite") or "").strip()
            attribute_negative = str(prompt.get("edit_attribute_negative") or "").strip()
            neutral = str(prompt.get("prompt_target") or "").strip()
            positive = str(prompt.get("prompt_positive") or "").strip()
            negative = str(prompt.get("prompt_negative") or "").strip()
            if not all((attribute, attribute_negative, neutral, positive, negative)):
                raise ValueError(f"{config_path}: prompt {prompt_index} has missing required fields")
            if attribute not in positive:
                raise ValueError(
                    f"{config_path}: prompt {prompt_index}: {attribute!r} is not present in positive prompt"
                )
            cases.append(
                {
                    "tag": f"attribute_eval__{category}__{attribute_name}__p{prompt_index:02d}",
                    "concept": category,
                    "attribute_name": attribute_name,
                    "source_config": str(config_path.relative_to(REPO_ROOT)),
                    "source_prompt_file": config.get("source_prompt_file"),
                    "source_prompt_index": prompt.get("source_prompt_index", prompt_index - 1),
                    "neutral": neutral,
                    "positive": positive,
                    "negative": negative,
                    "attribute": attribute,
                    "attribute_negative": attribute_negative,
                    "batch_size": 1,
                }
            )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    cases = build_cases(args.source.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        yaml.safe_dump(cases, sort_keys=False, allow_unicode=True, width=140),
        encoding="utf-8",
    )
    print(f"Wrote {len(cases)} cases to {args.output}")


if __name__ == "__main__":
    main()
