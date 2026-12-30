#!/usr/bin/env python3
"""Combine each AnySlider-Bench case as: source + scales in ascending order.

The input directory should be the ``multi_edit_benchmark_*_v2v_cases``
directory.  Each case is read from its ``seed_* / case_manifest.json`` so the
original video and generated scale videos are matched without relying on file
name conventions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
from PIL import Image


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将每个 AnySlider-Bench case 合成为：原始视频 + 按 scale 升序排列的视频。"
    )
    parser.add_argument("input_root", type=Path, help="multi_edit_benchmark_*_v2v_cases 目录")
    parser.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=[-4, -2, 0, 1, 2, 3, 4],
        help="要拼接的 scale，输出按数值升序排列",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="GIF 输出目录；默认写到 input_root/gifs",
    )
    parser.add_argument(
        "--cell-width",
        type=int,
        default=320,
        help="每个视频单元的宽度；设为 0 使用 scale=0 视频原始宽度",
    )
    parser.add_argument("--fps", type=float, default=None, help="GIF 帧率；默认使用 scale=0 视频帧率")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有 GIF")
    parser.add_argument("--dry-run", action="store_true", help="只检查并打印任务，不生成 GIF")
    return parser.parse_args()


def read_manifest(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def case_name(manifest: dict, case_dir: Path, seed_dir: Path) -> str:
    tag = str(manifest.get("tag", "")).strip("/")
    parts = [part for part in tag.split("/") if part]
    # train-attribute/edit/category/attribute/variant -> category_attribute_variant
    if len(parts) >= 4 and parts[0].startswith("AnySlider-Bench"):
        name = "_".join(parts[1:])
    elif parts:
        name = "_".join(parts)
    else:
        name = case_dir.name
    if len(list(case_dir.glob("seed_*/case_manifest.json"))) > 1:
        name = f"{name}_{seed_dir.name}"
    return name


def resolve_videos(manifest: dict, scales: list[float]) -> list[tuple[str, Path]]:
    source = Path(manifest["input_video"])
    videos: list[tuple[str, Path]] = [("source", source)]

    output_by_scale = {
        float(item["scale"]): Path(item["video"])
        for item in manifest.get("outputs", [])
        if "scale" in item and "video" in item
    }
    for scale in sorted(set(scales)):
        if scale not in output_by_scale:
            raise FileNotFoundError(f"manifest 中没有 scale={scale:g}")
        videos.append((f"scale={scale:g}", output_by_scale[scale]))
    return videos


def open_videos(videos: list[tuple[str, Path]], requested_fps: float | None):
    captures: list[cv2.VideoCapture] = []
    try:
        for label, path in videos:
            if path.suffix.lower() not in VIDEO_EXTENSIONS:
                raise RuntimeError(f"{label} 不是视频文件: {path}")
            if not path.is_file():
                raise FileNotFoundError(f"{label} 不存在: {path}")
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError(f"无法打开 {label}: {path}")
            captures.append(capture)

        # Use the scale=0 output geometry for every cell, including source.
        zero_index = next(
            (index for index, (label, _) in enumerate(videos) if label == "scale=0"),
            1,
        )
        reference = captures[zero_index]
        width = int(reference.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(reference.get(cv2.CAP_PROP_FRAME_HEIGHT))
        input_fps = reference.get(cv2.CAP_PROP_FPS)
        fps = requested_fps if requested_fps is not None else input_fps
        if width <= 0 or height <= 0:
            raise RuntimeError("无法读取 scale=0 视频尺寸")
        if fps <= 0:
            fps = 10.0
        return captures, fps, width, height
    except Exception:
        for capture in captures:
            capture.release()
        raise


def make_gif(
    videos: list[tuple[str, Path]],
    output: Path,
    cell_width: int,
    requested_fps: float | None,
) -> int:
    captures, fps, source_width, source_height = open_videos(videos, requested_fps)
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
                        frame,
                        (target_width, target_height),
                        interpolation=cv2.INTER_AREA,
                    )
                row.append(frame)
            if not row:
                break
            combined = cv2.cvtColor(cv2.hconcat(row), cv2.COLOR_BGR2RGB)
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


def iter_jobs(input_root: Path):
    for manifest_path in sorted(input_root.rglob("case_manifest.json")):
        seed_dir = manifest_path.parent
        case_dir = seed_dir.parent
        yield case_dir, seed_dir, manifest_path


def main() -> int:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_root / "gifs"
    )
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
    for case_dir, seed_dir, manifest_path in iter_jobs(input_root):
        manifest = read_manifest(manifest_path)
        output = output_dir / f"{case_name(manifest, case_dir, seed_dir)}.gif"
        try:
            videos = resolve_videos(manifest, expected_scales)
            missing = [path for _, path in videos if not path.is_file()]
            if missing:
                raise FileNotFoundError("缺少视频: " + ", ".join(map(str, missing)))
        except Exception as exc:
            print(f"[跳过] {manifest_path}: {exc}")
            skipped += 1
            continue

        order = " + ".join(label for label, _ in videos)
        if output.exists() and not args.overwrite:
            print(f"[跳过] 已存在: {output}")
            skipped += 1
            continue
        print(f"[处理] {case_dir.name}/{seed_dir.name}: {order}")
        print(f"       -> {output}")
        if args.dry_run:
            succeeded += 1
            continue
        try:
            frame_count = make_gif(videos, output, args.cell_width, args.fps)
            print(f"[完成] {frame_count} 帧: {output}")
            succeeded += 1
        except Exception as exc:
            print(f"[失败] {manifest_path}: {exc}", file=sys.stderr)
            failed += 1

    print(f"\n汇总：成功 {succeeded}，跳过 {skipped}，失败 {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
