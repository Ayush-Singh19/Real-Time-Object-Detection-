from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import default_config, load_config
from app.detector import build_detector
from app.tracker import build_tracker
from app.utils import configure_logging, get_logger, open_video_capture


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark TensorRT YOLO runtime performance")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--source", help="Override source")
    parser.add_argument("--engine", help="Override TensorRT engine path")
    parser.add_argument("--frames", type=int, default=120, help="Number of frames to benchmark")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup frames")
    parser.add_argument("--tracker", action="store_true", help="Include tracker timing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config) if Path(args.config).exists() else default_config()
    if args.source:
        config.source.uri = args.source
    if args.engine:
        config.model.engine = args.engine
    configure_logging()
    logger = get_logger()

    capture = open_video_capture(config.source.uri)
    detector = build_detector(config.model)
    tracker = build_tracker(config.tracker)

    detector.warmup(args.warmup)
    infer_samples: list[float] = []
    decode_samples: list[float] = []
    capture_samples: list[float] = []
    tracker_samples: list[float] = []
    total_samples: list[float] = []

    frame_count = 0
    while frame_count < args.frames:
        start = perf_counter()
        capture_start = perf_counter()
        ok, frame = capture.read()
        capture_ms = (perf_counter() - capture_start) * 1000
        if not ok or frame is None:
            break
        detection_result = detector.detect(frame)
        tracker_ms = 0.0
        if args.tracker:
            tracker_start = perf_counter()
            tracker.update(frame, detection_result.detections)
            tracker_ms = (perf_counter() - tracker_start) * 1000
        total_ms = (perf_counter() - start) * 1000

        capture_samples.append(capture_ms)
        infer_samples.append(detection_result.metrics.inference_ms)
        decode_samples.append(detection_result.metrics.decode_ms)
        tracker_samples.append(tracker_ms)
        total_samples.append(total_ms)
        frame_count += 1

    capture.release()
    if frame_count == 0:
        raise SystemExit("Unable to benchmark because no frames were processed.")

    avg_total_ms = statistics.mean(total_samples)
    avg_fps = 1000.0 / avg_total_ms if avg_total_ms > 0 else 0.0
    logger.info("Benchmark frames=%s", frame_count)
    logger.info("Average FPS: %.2f", avg_fps)
    logger.info("Average capture latency: %.2f ms", statistics.mean(capture_samples))
    logger.info("Average inference latency: %.2f ms", statistics.mean(infer_samples))
    logger.info("Average decode latency: %.2f ms", statistics.mean(decode_samples))
    if args.tracker:
        logger.info("Average tracking latency: %.2f ms", statistics.mean(tracker_samples))
    logger.info("Average end-to-end frame latency: %.2f ms", avg_total_ms)


if __name__ == "__main__":
    main()
