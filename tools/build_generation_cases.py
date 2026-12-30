#!/usr/bin/env python3
"""Build all public TokenDial evaluation cases from guidance and prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

PROMPT_FILE = {"explosion": "fire_explosion.txt"}


def clean(text: str) -> str:
    return " ".join(text.strip().split())


def append_phrase(prompt: str, phrase: str) -> str:
    return f"{clean(prompt).rstrip(' .')}, {clean(phrase).rstrip(' .')}."


def build(root: Path) -> list[dict]:
    guidance = root / "evaluation" / "guidance"
    prompt_root = root / "evaluation" / "prompts"
    rows = []
    for source in sorted(guidance.glob("*/*.json")):
        concept, attribute = source.parent.name, source.stem
        obj = json.loads(source.read_text(encoding="utf-8"))
        positive = [clean(x) for x in obj.get("direction_prompts", []) if clean(x)]
        negative = [clean(x) for x in obj.get("neg_direction_prompts", []) if clean(x)]
        if not positive or not negative:
            raise ValueError(f"Missing direction prompts: {source}")
        prompt_file = prompt_root / PROMPT_FILE.get(concept, f"{concept}.txt")
        prompts = [clean(x) for x in prompt_file.read_text(encoding="utf-8").splitlines() if clean(x)]
        if len(prompts) != 8:
            raise ValueError(f"Expected exactly 8 prompts: {prompt_file}, got {len(prompts)}")
        for index, prompt in enumerate(prompts, 1):
            rows.append({
                "tag": f"attribute_eval__{concept}__{attribute}__p{index:02d}",
                "concept": concept,
                "attribute_name": attribute,
                "source_guidance": str(source),
                "source_prompt_file": str(prompt_file),
                "source_prompt_index": index - 1,
                "neutral": prompt,
                "positive": append_phrase(prompt, positive[0]),
                "negative": append_phrase(prompt, negative[0]),
                "attribute": positive[0],
                "attribute_negative": negative[0],
                "batch_size": 1,
            })
    if len(rows) != 56 * 8:
        raise ValueError(f"Expected 448 cases from 56 guidance files, got {len(rows)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = build(args.resource_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(rows, sort_keys=False, allow_unicode=True, width=140), encoding="utf-8")
    print(f"Wrote {len(rows)} cases covering 56 attributes: {args.output.resolve()}")


if __name__ == "__main__":
    main()

