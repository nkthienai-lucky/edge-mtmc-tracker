"""Generate synthetic moving colored-box MP4 clips for Walking Skeleton RTSP testing."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np


def generate_colored_box_clip(
    out_path: str | Path,
    width: int = 320,
    height: int = 240,
    fps: int = 15,
    duration_sec: float = 4.0,
    color_bgr: tuple[int, int, int] = (0, 255, 0),
) -> Path:
    """Write a looping-friendly MP4 containing a bright moving box on a dark background."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    total_frames = max(1, round(float(fps) * float(duration_sec)))
    box_w = max(24, width // 6)
    box_h = max(24, height // 5)
    margin_x = max(16, width // 16)
    max_x = max(margin_x + 1, width - box_w - margin_x)
    base_y = max(0, (height - box_h) // 2)
    y_amp = max(0, min(20, (height - box_h) // 4))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target), fourcc, float(fps), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {target}")

    try:
        for idx in range(total_frames):
            t = idx / max(1, total_frames)
            # Smooth ping-pong phase ensures seamless motion when looped via ffmpeg -stream_loop -1.
            phase = 1.0 - abs(2.0 * t - 1.0)
            x = round(margin_x + phase * (max_x - margin_x))
            y = round(base_y + (phase - 0.5) * y_amp)

            frame = np.zeros((int(height), int(width), 3), dtype=np.uint8)
            cv2.rectangle(
                frame,
                (x, y),
                (x + box_w, y + box_h),
                color_bgr,
                thickness=-1,
            )
            writer.write(frame)
    finally:
        writer.release()

    return target


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate 2 synthetic colored-box MP4 test clips")
    parser.add_argument("--out-dir", type=Path, default=Path("samples"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Generate cam_01.mp4 and cam_02.mp4 sample clips."""
    args = _parse_args(argv)
    generate_colored_box_clip(args.out_dir / "cam_01.mp4", color_bgr=(0, 255, 0))
    generate_colored_box_clip(args.out_dir / "cam_02.mp4", color_bgr=(0, 180, 255))


if __name__ == "__main__":
    main()
