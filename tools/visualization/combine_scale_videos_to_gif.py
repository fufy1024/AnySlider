#!/usr/bin/env python3
"""Recursively combine scale videos into side-by-side GIFs.

For every directory named ``videos`` below INPUT_ROOT, this script treats each
immediate child as one prompt.  For example::

    .../videos/<prompt>/<seed>/scale_-3.0.mp4

is combined with the other scales and written to::

    .../videos/gifs/<prompt>.gif
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
from PIL import Image


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
SCALE_PATTERN = re.compile(
    r"(?:^|[_-])scale[_=]?(-?(?:\d+(?:\.\d*)?|\.\d+))(?:$|[_-])",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="递归查找 scale 视频，并按 scale 从小到大横向合成为 GIF。"
    )
    parser.add_argument(
        "input_root",
        nargs="?",
        type=Path,
        default=Path("results_visual_1023"),
        help="输入根目录（默认: results_visual_1023）",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=[-3, -1, 0, 1, 3],
        help="需要合并的 scale；输出按数值升序排列",
    )
    parser.add_argument(
        "--cell-width",
        type=int,
        default=320,
        help="每个视频在 GIF 中的宽度；设为 0 则保留第一个视频的原始尺寸",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="输出 GIF 帧率；默认使用输入视频帧率",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="覆盖已经存在的 GIF"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="仅打印输入和输出，不生成 GIF"
    )
    return parser.parse_args()


def scale_from_path(path: Path) -> float | None:
    """Extract a numeric scale from a video filename such as scale_-3.0.mp4."""
    match = SCALE_PATTERN.search(path.stem)
    return float(match.group(1)) if match else None


def find_scale_videos(
    prompt_dir: Path, expected_scales: list[float]
) -> tuple[list[tuple[float, Path]], str | None]:
    expected = set(expected_scales)
    found: dict[float, Path] = {}
    duplicates: dict[float, list[Path]] = {}

    for path in sorted(prompt_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        scale = scale_from_path(path)
        if scale is None or scale not in expected:
            continue
        if scale in found:
            duplicates.setdefault(scale, [found[scale]]).append(path)
        else:
            found[scale] = path

    if duplicates:
        details = "; ".join(
            f"scale={scale:g}: {len(paths)} files"
            for scale, paths in sorted(duplicates.items())
        )
        return [], f"存在重复 scale（{details}）"

    missing = sorted(expected - found.keys())
    if missing:
        return [], "缺少 scale: " + ", ".join(f"{value:g}" for value in missing)

    return sorted(found.items()), None


def open_videos(
    scale_videos: list[tuple[float, Path]], requested_fps: float | None
) -> tuple[list[cv2.VideoCapture], float, int, int]:
    captures: list[cv2.VideoCapture] = []
    try:
        for _, path in scale_videos:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError(f"无法打开视频: {path}")
            captures.append(capture)

        width = int(captures[0].get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(captures[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
        input_fps = captures[0].get(cv2.CAP_PROP_FPS)
        fps = requested_fps if requested_fps is not None else input_fps
        if width <= 0 or height <= 0:
            raise RuntimeError("无法读取输入视频尺寸")
        if fps <= 0:
            fps = 10.0
        return captures, fps, width, height
    except Exception:
        for capture in captures:
            capture.release()
        raise


def make_gif(
    scale_videos: list[tuple[float, Path]],
    output: Path,
    cell_width: int,
    requested_fps: float | None,
) -> int:
    captures, fps, source_width, source_height = open_videos(
        scale_videos, requested_fps
    )
    target_width = cell_width if cell_width > 0 else source_width
    target_height = max(1, round(source_height * target_width / source_width))
    frames: list[Image.Image] = []

    try:
        while True:
            row = []
            for capture in captures:
                ok, frame = capture.read()
                if not ok:
                    row = []
                    break
                if frame.shape[1] != target_width or frame.shape[0] != target_height:
                    frame = cv2.resize(
                        frame, (target_width, target_height), interpolation=cv2.INTER_AREA
                    )
                row.append(frame)
            if not row:
                break
            combined = cv2.hconcat(row)
            combined = cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(combined))
    finally:
        for capture in captures:
            capture.release()

    if not frames:
        raise RuntimeError("输入视频中没有可读取的帧")

    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=max(1, round(1000 / fps)),
        loop=0,
        optimize=False,
    )
    return len(frames)


def iter_jobs(input_root: Path, expected_scales: list[float]):
    for videos_dir in sorted(path for path in input_root.rglob("videos") if path.is_dir()):
        for prompt_dir in sorted(path for path in videos_dir.iterdir() if path.is_dir()):
            if prompt_dir.name == "gifs":
                continue
            scale_videos, reason = find_scale_videos(prompt_dir, expected_scales)
            output = videos_dir / "gifs" / f"{prompt_dir.name}.gif"
            yield prompt_dir, scale_videos, output, reason


def main() -> int:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    if not input_root.is_dir():
        print(f"错误：输入目录不存在: {input_root}", file=sys.stderr)
        return 2
    if args.cell_width < 0:
        print("错误：--cell-width 不能为负数", file=sys.stderr)
        return 2
    if args.fps is not None and args.fps <= 0:
        print("错误：--fps 必须大于 0", file=sys.stderr)
        return 2

    expected_scales = sorted(set(args.scales))
    succeeded = skipped = failed = 0
    for prompt_dir, scale_videos, output, reason in iter_jobs(
        input_root, expected_scales
    ):
        if reason:
            print(f"[跳过] {prompt_dir}: {reason}")
            skipped += 1
            continue
        if output.exists() and not args.overwrite:
            print(f"[跳过] 已存在: {output}")
            skipped += 1
            continue

        order = ", ".join(f"{scale:g}" for scale, _ in scale_videos)
        print(f"[处理] {prompt_dir}  scale 顺序: [{order}]")
        print(f"       -> {output}")
        if args.dry_run:
            succeeded += 1
            continue
        try:
            frame_count = make_gif(
                scale_videos, output, args.cell_width, args.fps
            )
            print(f"[完成] {frame_count} 帧: {output}")
            succeeded += 1
        except Exception as exc:
            print(f"[失败] {prompt_dir}: {exc}", file=sys.stderr)
            failed += 1

    print(f"\n汇总：成功 {succeeded}，跳过 {skipped}，失败 {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
