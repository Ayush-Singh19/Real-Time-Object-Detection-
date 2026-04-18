from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.utils import configure_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create synthetic sample assets for local smoke and demos")
    parser.add_argument("--output-dir", default="assets", help="Directory to store generated sample assets")
    parser.add_argument("--frames", type=int, default=180, help="Number of frames to generate")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    logger = get_logger()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "sample.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, args.fps, (args.width, args.height))
    if not writer.isOpened():
        raise SystemExit(f"Unable to create sample video at {video_path}")
    for index in range(args.frames):
        frame = np.zeros((args.height, args.width, 3), dtype=np.uint8)
        frame[:] = (12, 18, 24)
        x = 40 + (index * 6) % max(args.width - 200, 1)
        y = 120 + (index * 3) % max(args.height - 200, 1)
        cv2.rectangle(frame, (x, y), (x + 180, y + 120), (0, 200, 255), -1)
        cv2.circle(frame, (args.width - x // 2, args.height // 2), 60, (80, 120, 255), -1)
        cv2.putText(frame, f"sample frame {index:03d}", (32, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    logger.info("Created synthetic sample video at %s", video_path)


if __name__ == "__main__":
    main()
