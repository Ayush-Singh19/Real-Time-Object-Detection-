from __future__ import annotations

import cv2
import numpy as np

from app.utils import Detection, TrackResult, class_color


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection] | None = None,
    tracks: list[TrackResult] | None = None,
) -> np.ndarray:
    canvas = frame.copy()
    if tracks:
        for track in tracks:
            _draw_box(
                canvas,
                track.xyxy,
                f"ID {track.track_id} | {track.class_name} {track.confidence:.2f}",
                class_color(track.class_id if track.class_id >= 0 else track.track_id),
            )
    elif detections:
        for detection in detections:
            _draw_box(
                canvas,
                detection.xyxy,
                f"{detection.class_name} {detection.confidence:.2f}",
                class_color(detection.class_id),
            )
    return canvas


def draw_metrics(
    frame: np.ndarray,
    fps: float,
    inference_ms: float,
    decode_ms: float,
    tracking_ms: float,
    source: str,
) -> np.ndarray:
    canvas = frame.copy()
    lines = [
        f"FPS: {fps:.2f}",
        f"Infer: {inference_ms:.2f} ms",
        f"Decode: {decode_ms:.2f} ms",
        f"Track: {tracking_ms:.2f} ms",
        f"Source: {source}",
    ]
    for index, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (16, 28 + (index * 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def annotate_frame(
    frame: np.ndarray,
    source: str,
    fps: float,
    inference_ms: float,
    decode_ms: float,
    tracking_ms: float,
    detections: list[Detection] | None = None,
    tracks: list[TrackResult] | None = None,
) -> np.ndarray:
    canvas = draw_detections(frame, detections=detections, tracks=tracks)
    return draw_metrics(canvas, fps, inference_ms, decode_ms, tracking_ms, source)


def _draw_box(
    frame: np.ndarray,
    xyxy: tuple[float, float, float, float],
    label: str,
    color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = (int(value) for value in xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    top = max(y1 - text_h - baseline - 6, 0)
    cv2.rectangle(frame, (x1, top), (x1 + text_w + 10, top + text_h + baseline + 6), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 5, top + text_h + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (16, 16, 16),
        2,
        cv2.LINE_AA,
    )
