#!/usr/bin/env python3
"""Build rich, context-aligned attribute-control training triples for current attribute-control configs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


PROMPT_FILE_OVERRIDES = {
    "explosion": "fire_explosion.txt",
}


def clean(text: str) -> str:
    return " ".join(str(text).strip().split())


def attribute_prompt(scene: str, phrase: str) -> str:
    """Keep the complete scene fixed and append one verbatim guidance phrase."""
    scene = clean(scene).rstrip(" .")
    phrase = clean(phrase).rstrip(" .")
    return f"{scene}. The scene clearly exhibits the attribute: {phrase}."


def read_lines(path: Path) -> list[str]:
    lines = [clean(line) for line in path.read_text(encoding="utf-8").splitlines() if clean(line)]
    if len(lines) != 8:
        raise ValueError(f"Expected 8 public evaluation prompts in {path}, got {len(lines)}")
    return lines


def convert(source: Path, resource_root: Path) -> dict:
    guidance_root = resource_root / "evaluation" / "guidance"
    prompt_root = resource_root / "evaluation" / "prompts"
    concept, attribute_name = source.parent.name, source.stem
    data = json.loads(source.read_text(encoding="utf-8"))
    positives = [clean(x) for x in data.get("direction_prompts", []) if clean(x)]
    negatives = [clean(x) for x in data.get("neg_direction_prompts", []) if clean(x)]
    if not positives or not negatives:
        raise ValueError(f"Missing positive or negative guidance: {source}")

    prompt_file = prompt_root / PROMPT_FILE_OVERRIDES.get(concept, f"{concept}.txt")
    scenes = read_lines(prompt_file)
    prompts = []
    for index, scene in enumerate(scenes):
        positive = positives[index % len(positives)]
        negative = negatives[index % len(negatives)]
        prompts.append({
            "prompt_target": scene,
            "prompt_positive": attribute_prompt(scene, positive),
            "prompt_negative": attribute_prompt(scene, negative),
            "pattern_target": concept.replace("_", " "),
            "edit_attribite": positive,
            "edit_attribute": positive,
            "edit_attribute_negative": negative,
            "source_prompt_index": index,
            "source_positive_index": index % len(positives),
            "source_negative_index": index % len(negatives),
        })

    return {
        "tag": f"train-attribute/generation/{concept}/{attribute_name}",
        "source": str(source.relative_to(resource_root)),
        "source_prompt_file": str(prompt_file.relative_to(resource_root)),
        "category": concept,
        "attribute_name": attribute_name,
        "attributes": positives,
        "negative_attributes": negatives,
        "construction": "eight_public_scenes_with_verbatim_guidance_attributes",
        "prompts": prompts,
        "prefixes": [""],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.resource_root.resolve()
    sources = sorted((root / "evaluation" / "guidance").glob("*/*.json"))
    if len(sources) != 56:
        raise ValueError(f"Expected 56 guidance files, got {len(sources)}")
    args.output.mkdir(parents=True, exist_ok=True)
    expected = set()
    for source in sources:
        name = f"{source.parent.name}__{source.stem}.yaml"
        expected.add(name)
        payload = convert(source, root)
        text = (
            "# Generated from attribute-control public evaluation prompts and guidance.\n"
            "# Every prompt triple preserves the full scene context and changes only the guidance phrase.\n"
            + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=140)
        )
        (args.output / name).write_text(text, encoding="utf-8")
    unexpected = sorted(path.name for path in args.output.glob("*.yaml") if path.name not in expected)
    if unexpected:
        raise RuntimeError(f"Unexpected YAML files already present in output: {unexpected}")
    print(f"Generated {len(sources)} attributes and {len(sources) * 8} prompt triples in {args.output.resolve()}")


if __name__ == "__main__":
    main()
