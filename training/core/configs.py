"""Shared configuration-path helpers for AnySlider training entrypoints."""

from __future__ import annotations

import glob
from pathlib import Path


def resolve_configs(patterns: list[str]) -> list[str]:
    """Expand attribute YAML paths/globs into stable absolute paths."""
    paths: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            candidate = Path(pattern)
            if candidate.is_file():
                matches = [str(candidate)]
        if not matches:
            raise FileNotFoundError(f"No attribute YAML matched: {pattern}")
        paths.extend(matches)
    return list(dict.fromkeys(str(Path(path).resolve()) for path in paths))
