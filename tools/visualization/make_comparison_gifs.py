#!/usr/bin/env python3
"""Build one horizontal comparison GIF for every completed gen-edit case.

The first panel is the source Wan video. Remaining panels are the edited
results sorted by their numeric scale, from the smallest to the largest.
By default, the two epoch-100 TokenDial result trees used in this repository
are processed and each tree receives a ``gifs`` subdirectory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DEFAULT_ROOTS = ()


@dataclass(frozen=True)
class Panel:
    label: str
    gif_path: Path


@dataclass(frozen=True)
class GifJob:
    concept: str
    attribute: str
    panels: tuple[Panel, ...]
    output_path: Path
    tile_width: int
    label_height: int
    gap: int
    overwrite: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roots",
        type=Path,
        nargs="+",
        required=True,
        help="One or more completed edit-result roots.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override the output directory; valid only when one root is given.",
    )
    parser.add_argument(
        "--tile-width",
        type=int,
        default=320,
        help="Width of every panel in pixels (default: 320).",
    )
    parser.add_argument(
        "--label-height",
        type=int,
        default=24,
        help="Height of the source/scale label row (default: 24).",
    )
    parser.add_argument(
        "--gap",
        type=int,
        default=4,
        help="Horizontal gap between panels in pixels (default: 4).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of cases encoded in parallel (default: 1).",
    )
    parser.add_argument(
        "--case-limit",
        type=int,
        default=None,
        help="Optional global case limit, useful for a quick smoke test.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace comparison GIFs that already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and list cases without writing GIFs.",
    )
    args = parser.parse_args()
    if args.output_dir is not None and len(args.roots) != 1:
        parser.error("--output-dir can only be used with exactly one --roots entry")
    if args.tile_width < 1 or args.label_height < 0 or args.gap < 0:
        parser.error("tile width must be positive; label height and gap cannot be negative")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.case_limit is not None and args.case_limit < 1:
        parser.error("--case-limit must be positive")
    return args


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    value = value.strip("._")
    if not value:
        raise ValueError("empty concept or attribute name after sanitization")
    return value


def scale_label(value: float) -> str:
    if value == 0:
        text = "0"
    elif float(value).is_integer():
        text = f"{int(value):+d}"
    else:
        text = f"{value:+g}"
    return f"scale={text}"


def resolve_case_media(manifest_path: Path) -> tuple[str, str, tuple[Panel, ...]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    tag_parts = [part for part in str(payload.get("tag", "")).split("/") if part]
    if len(tag_parts) < 3:
        raise ValueError(f"{manifest_path}: expected tag dataset/concept/attribute")
    concept, attribute = map(safe_name, tag_parts[-2:])
    case_dir = manifest_path.parent

    source_path = case_dir / "source_wan.gif"
    if not source_path.is_file():
        raise FileNotFoundError(f"{manifest_path}: missing {source_path.name}")

    edits = payload.get("edits")
    if not isinstance(edits, list) or not edits:
        raise ValueError(f"{manifest_path}: expected a non-empty edits list")
    scaled_paths: list[tuple[float, Path]] = []
    seen_scales: set[float] = set()
    for edit in edits:
        if not isinstance(edit, dict) or "scale" not in edit or "gif" not in edit:
            raise ValueError(f"{manifest_path}: malformed edit entry {edit!r}")
        scale = float(edit["scale"])
        if scale in seen_scales:
            raise ValueError(f"{manifest_path}: duplicate scale {scale:g}")
        seen_scales.add(scale)
        manifest_gif = Path(str(edit["gif"]))
        gif_path = manifest_gif if manifest_gif.is_file() else case_dir / manifest_gif.name
        if not gif_path.is_file():
            raise FileNotFoundError(f"{manifest_path}: missing scale {scale:g} GIF")
        scaled_paths.append((scale, gif_path))

    panels = [Panel("source", source_path)]
    panels.extend(
        Panel(scale_label(scale), gif_path)
        for scale, gif_path in sorted(scaled_paths, key=lambda item: item[0])
    )
    return concept, attribute, tuple(panels)


def discover_jobs(
    root: Path,
    output_dir: Path,
    *,
    tile_width: int,
    label_height: int,
    gap: int,
    overwrite: bool,
) -> tuple[list[GifJob], int]:
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"result root does not exist: {root}")
    manifests = sorted(root.rglob("case_manifest.json"))
    manifest_dirs = {path.parent for path in manifests}
    source_dirs = {path.parent for path in root.rglob("source_wan.gif")}
    incomplete_count = len(source_dirs - manifest_dirs)

    jobs: list[GifJob] = []
    output_owners: dict[Path, Path] = {}
    for manifest_path in manifests:
        concept, attribute, panels = resolve_case_media(manifest_path)
        output_path = output_dir / f"{concept}_{attribute}.gif"
        previous = output_owners.get(output_path)
        if previous is not None:
            raise ValueError(
                f"multiple cases map to {output_path.name}: {previous} and {manifest_path}"
            )
        output_owners[output_path] = manifest_path
        jobs.append(
            GifJob(
                concept=concept,
                attribute=attribute,
                panels=panels,
                output_path=output_path,
                tile_width=tile_width,
                label_height=label_height,
                gap=gap,
                overwrite=overwrite,
            )
        )
    return jobs, incomplete_count


def centered_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], text: str) -> None:
    font = ImageFont.load_default()
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    text_width = right - left
    text_height = bottom - top
    x0, y0, x1, y1 = xy
    x = x0 + (x1 - x0 - text_width) // 2
    y = y0 + (y1 - y0 - text_height) // 2
    draw.text((x, y), text, fill=(255, 255, 255), font=font)


def build_gif(job: GifJob) -> str:
    if job.output_path.exists() and not job.overwrite:
        return f"SKIP {job.output_path}"
    job.output_path.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        inputs = [stack.enter_context(Image.open(panel.gif_path)) for panel in job.panels]
        frame_counts = [getattr(image, "n_frames", 1) for image in inputs]
        frame_count = min(frame_counts)
        if frame_count < 1:
            raise ValueError(f"{job.output_path}: input GIF has no frames")
        source_width, source_height = inputs[0].size
        tile_height = max(1, round(source_height * job.tile_width / source_width))
        canvas_width = len(inputs) * job.tile_width + (len(inputs) - 1) * job.gap
        canvas_height = job.label_height + tile_height
        duration = int(inputs[0].info.get("duration", 60))
        duration = max(duration, 10)

        output_frames: list[Image.Image] = []
        for frame_index in range(frame_count):
            canvas = Image.new("RGB", (canvas_width, canvas_height), (18, 18, 18))
            draw = ImageDraw.Draw(canvas)
            for panel_index, (panel, image) in enumerate(zip(job.panels, inputs)):
                image.seek(frame_index)
                frame = image.convert("RGB").resize(
                    (job.tile_width, tile_height), Image.Resampling.LANCZOS
                )
                x = panel_index * (job.tile_width + job.gap)
                if job.label_height:
                    centered_text(
                        draw,
                        (x, 0, x + job.tile_width, job.label_height),
                        panel.label,
                    )
                canvas.paste(frame, (x, job.label_height))
            output_frames.append(
                canvas.quantize(colors=256, method=Image.Quantize.FASTOCTREE)
            )

    output_frames[0].save(
        job.output_path,
        save_all=True,
        append_images=output_frames[1:],
        duration=duration,
        loop=0,
        disposal=2,
        optimize=False,
    )
    return (
        f"WROTE {job.output_path} "
        f"panels={len(job.panels)} frames={len(output_frames)}"
    )


def main() -> None:
    args = parse_args()
    all_jobs: list[GifJob] = []
    for root_index, raw_root in enumerate(args.roots):
        root = raw_root.resolve()
        output_dir = (
            args.output_dir.resolve()
            if args.output_dir is not None
            else root / "gifs"
        )
        jobs, incomplete_count = discover_jobs(
            root,
            output_dir,
            tile_width=args.tile_width,
            label_height=args.label_height,
            gap=args.gap,
            overwrite=args.overwrite,
        )
        print(
            f"ROOT {root} complete_cases={len(jobs)} "
            f"incomplete_without_manifest={incomplete_count} output={output_dir}"
        )
        all_jobs.extend(jobs)

    if args.case_limit is not None:
        all_jobs = all_jobs[: args.case_limit]
    if not all_jobs:
        raise RuntimeError("no completed cases were found")

    print(f"TOTAL selected_cases={len(all_jobs)} workers={args.workers}")
    if args.dry_run:
        for job in all_jobs:
            print(
                f"PLAN {job.concept}/{job.attribute} -> {job.output_path} "
                f"order={[panel.label for panel in job.panels]}"
            )
        return

    if args.workers == 1:
        for job in all_jobs:
            print(build_gif(job), flush=True)
        return

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(build_gif, job): job for job in all_jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                print(future.result(), flush=True)
            except Exception as error:
                raise RuntimeError(
                    f"failed to build {job.concept}/{job.attribute}: {error}"
                ) from error


if __name__ == "__main__":
    main()
