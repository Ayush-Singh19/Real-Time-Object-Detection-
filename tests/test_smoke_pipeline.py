from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from app.config import default_config
from app.detector import build_detector, create_mock_artifact
from app.tracker import build_tracker
from app.utils import ensure_dir
from app.visualize import annotate_frame


class SmokePipelineTests(unittest.TestCase):
    def test_mock_pipeline_processes_single_frame(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        config = default_config()
        artifact_dir = ensure_dir(Path("outputs") / ".test-artifacts")
        artifact_path = create_mock_artifact(artifact_dir / "mock_detector.json")
        detector = build_detector(config.model, allow_mock=True, mock_artifact=artifact_path)
        result = detector.detect(frame)
        tracker = build_tracker(config.tracker)
        tracks = tracker.update(frame, result.detections)
        annotated = annotate_frame(
            frame,
            source="test",
            fps=60.0,
            inference_ms=result.metrics.inference_ms,
            decode_ms=result.metrics.decode_ms,
            tracking_ms=0.1,
            detections=result.detections,
            tracks=tracks,
        )
        self.assertEqual(annotated.shape, frame.shape)
        self.assertGreaterEqual(len(result.detections), 1)


if __name__ == "__main__":
    unittest.main()
