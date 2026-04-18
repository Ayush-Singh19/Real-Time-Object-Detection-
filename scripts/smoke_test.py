from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import AppConfig, default_config, load_config
from app.detector import build_detector, create_mock_artifact
from app.tracker import build_tracker
from app.utils import configure_logging, ensure_dir, get_logger
from app.visualize import annotate_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test the runtime pipeline")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--engine", help="Use a real TensorRT engine path for smoke validation")
    parser.add_argument("--mock", action="store_true", help="Force mock detector mode")
    return parser.parse_args()


def load_app_config(path: str) -> AppConfig:
    return load_config(path) if Path(path).exists() else default_config()


def synthetic_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(frame, (width // 4, height // 4), (width // 2, height // 2), (0, 255, 0), -1)
    cv2.circle(frame, (int(width * 0.7), int(height * 0.6)), 60, (255, 0, 0), -1)
    cv2.putText(frame, "Smoke Test", (32, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    return frame


def main() -> None:
    args = parse_args()
    configure_logging()
    logger = get_logger()
    config = load_app_config(args.config)
    if args.engine:
        config.model.engine = args.engine

    frame = synthetic_frame()
    artifact_dir = ensure_dir(ROOT / "outputs" / ".smoke")
    mock_artifact = create_mock_artifact(artifact_dir / "mock_detector.json")
    detector = build_detector(
        config.model,
        allow_mock=args.mock or not Path(config.model.engine).exists(),
        mock_artifact=mock_artifact,
    )
    detector.warmup(1)
    detection_result = detector.detect(frame)
    tracker = build_tracker(config.tracker)
    tracks = tracker.update(frame, detection_result.detections)
    annotated = annotate_frame(
        frame,
        source=config.source.uri,
        fps=30.0,
        inference_ms=detection_result.metrics.inference_ms,
        decode_ms=detection_result.metrics.decode_ms,
        tracking_ms=0.1,
        detections=detection_result.detections,
        tracks=tracks,
    )
    if annotated.shape != frame.shape:
        raise SystemExit("Annotated frame shape does not match input frame shape.")
    logger.info(
        "Smoke test passed backend=%s detections=%s tracks=%s",
        detection_result.metrics.backend,
        len(detection_result.detections),
        len(tracks),
    )


if __name__ == "__main__":
    main()
