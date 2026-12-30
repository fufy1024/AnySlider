#!/usr/bin/env python3
"""Torchrun-aware wrapper around the repository's attribute-control inference."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import yaml

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--variant", choices=("v10", "v10-2"), default="v10-2")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scales", type=float, nargs="+", default=[-4, -3, -2, -1, 0, 1, 2, 3, 4])
    args, forwarded = parser.parse_known_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rows = yaml.safe_load(args.cases.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty YAML list: {args.cases}")
    shard = rows[rank::world]
    if not shard:
        print(f"rank {rank}: no assigned cases")
        return
    shard_dir = args.output_root.resolve() / ".inference_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / f"rank_{rank:03d}_of_{world:03d}.yaml"
    shard_path.write_text(yaml.safe_dump(shard, sort_keys=False, allow_unicode=True, width=140), encoding="utf-8")

    command = [
        sys.executable, str(REPO / "inference" / "core" / "generate_core.py"),
        "--checkpoint", str(args.checkpoint.resolve()),
        "--variant", args.variant,
        "--prompt_kind", "static",
        "--static_prompts", str(shard_path),
        "--prompt_index", "-1",
        "--scales", *[str(x) for x in args.scales],
        "--output_root", str(args.output_root.resolve()),
        "--device", f"cuda:{local_rank}",
        "--manifest_suffix", f"_rank_{rank:03d}_of_{world:03d}",
        "--skip_scores",
        *forwarded,
    ]
    print(f"rank {rank}/{world}: {len(shard)} cases; launching generate_core.py", flush=True)
    subprocess.run(command, cwd=REPO, check=True)


if __name__ == "__main__":
    main()

