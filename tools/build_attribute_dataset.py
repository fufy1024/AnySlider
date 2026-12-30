#!/usr/bin/env python3
"""Convert attribute-control evaluation guidance into AnySlider training YAML files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def clean_sentence(text: str) -> str:
    return " ".join(str(text).strip().split())


def append_attribute(prompt: str, attribute: str) -> str:
    prompt = clean_sentence(prompt).rstrip(" .")
    attribute = clean_sentence(attribute).rstrip(" .")
    return f"{prompt}, {attribute}."


def load_nonempty_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [clean_sentence(line) for line in path.read_text().splitlines() if line.strip()]


def convert_case(source: Path, guidance_root: Path, person_prompts: list[str]) -> dict:
    data = json.loads(source.read_text())
    positives = [clean_sentence(x) for x in data.get("direction_prompts", []) if str(x).strip()]
    negatives = [clean_sentence(x) for x in data.get("neg_direction_prompts", []) if str(x).strip()]
    bases = [clean_sentence(x) for x in data.get("base_prompts", []) if str(x).strip()]
    if not positives or not negatives:
        raise ValueError(f"Missing direction prompts in {source}")
    if not bases:
        bases = [f"a video of {source.parent.name.replace('_', ' ')}"]

    concept = source.parent.name
    attribute_name = source.stem
    carriers = person_prompts if concept == "person" and person_prompts else bases
    count = max(len(positives), len(negatives), len(carriers))
    prompts = []
    for index in range(count):
        positive = positives[index % len(positives)]
        negative = negatives[index % len(negatives)]
        target = carriers[index % len(carriers)]
        # Keep the three prompts context-aligned. The attribute phrase remains
        # verbatim so token-level alignment can locate it in both edit prompts.
        prompt_positive = append_attribute(target, positive)
        prompt_negative = append_attribute(target, negative)
        prompts.append({
            "prompt_target": target,
            "prompt_positive": prompt_positive,
            "prompt_negative": prompt_negative,
            "pattern_target": concept.replace("_", " "),
            "edit_attribite": positive,
            "edit_attribute": positive,
            "edit_attribute_negative": negative,
        })

    relative_source = source.relative_to(guidance_root.parent.parent.parent)
    return {
        "tag": f"attribute_control/{concept}/{attribute_name}",
        "source": str(relative_source),
        "category": concept,
        "attributes": positives,
        "prompts": prompts,
        "prefixes": [""],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    guidance_root = args.resource_root / "evaluation" / "guidance"
    person_prompt_path = args.resource_root / "evaluation" / "prompts" / "person_walk.txt"
    person_prompts = load_nonempty_lines(person_prompt_path)
    sources = sorted(guidance_root.glob("*/*.json"))
    if not sources:
        raise SystemExit(f"No guidance JSON files found under {guidance_root}")

    args.output.mkdir(parents=True, exist_ok=True)
    expected_names = set()
    for source in sources:
        name = f"{source.parent.name}__{source.stem}.yaml"
        expected_names.add(name)
        payload = convert_case(source, guidance_root, person_prompts)
        (args.output / name).write_text(
            "# Generated from attribute-control evaluation guidance.\n"
            + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=120)
        )

    unexpected = [path for path in args.output.glob("*.yaml") if path.name not in expected_names]
    if unexpected:
        raise RuntimeError(f"Unexpected pre-existing YAML files: {unexpected}")
    print(f"Generated {len(sources)} YAML files in {args.output}")


if __name__ == "__main__":
    main()
