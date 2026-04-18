from __future__ import annotations

import csv
import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


LOGGER_NAME = "trt_yolo_app"


class AppError(RuntimeError):
    """Base application error."""


class GPUUnavailableError(AppError):
    """Raised when a GPU-backed path is requested without CUDA support."""


class SourceOpenError(AppError):
    """Raised when a video source cannot be opened."""


class ModelArtifactError(AppError):
    """Raised when a model artifact is missing or invalid."""


class TensorRTLoadError(AppError):
    """Raised when TensorRT engine loading fails."""


@dataclass(slots=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str


@dataclass(slots=True)
class TrackResult:
    track_id: int
    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    hits: int = 0
    age: int = 0


@dataclass(slots=True)
class DetectorMetrics:
    backend: str
    model_artifact: str
    inference_ms: float
    decode_ms: float


@dataclass(slots=True)
class FrameLogRecord:
    frame_index: int
    timestamp_utc: str
    fps: float
    source: str
    inference_ms: float
    decode_ms: float
    tracking_ms: float
    render_ms: float
    tracks: list[dict[str, Any]]


class FPSMeter:
    def __init__(self, smoothing: float = 0.9) -> None:
        self.smoothing = smoothing
        self._fps = 0.0
        self._last_ts: float | None = None

    def update(self, now: float) -> float:
        if self._last_ts is None:
            self._last_ts = now
            return 0.0
        delta = max(now - self._last_ts, 1e-9)
        instant_fps = 1.0 / delta
        if self._fps == 0.0:
            self._fps = instant_fps
        else:
            self._fps = (self.smoothing * self._fps) + ((1 - self.smoothing) * instant_fps)
        self._last_ts = now
        return self._fps


def configure_logging(level: str = "INFO", json_logs: bool = False) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    handler = logging.StreamHandler()
    if json_logs:
        formatter = logging.Formatter(
            '{"timestamp":"%(asctime)s","level":"%(levelname)s","name":"%(name)s","message":"%(message)s"}'
        )
    else:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_source(source: str) -> int | str:
    return int(source) if source.isdigit() else source


def source_exists(source: str) -> bool:
    if source.isdigit() or source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://")):
        return True
    return Path(source).exists()


def open_video_capture(source: str) -> cv2.VideoCapture:
    capture_source = parse_source(source)
    capture = cv2.VideoCapture(capture_source)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        raise SourceOpenError(f"Unable to open source: {source}")
    return capture


def create_video_writer(
    output_dir: str | Path,
    width: int,
    height: int,
    fps: float,
    codec: str = "mp4v",
) -> tuple[cv2.VideoWriter, Path]:
    directory = ensure_dir(output_dir)
    output_path = directory / f"annotated_{timestamp_slug()}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps if fps > 0 else 30.0, (width, height))
    if not writer.isOpened():
        raise AppError(f"Unable to open video writer for {output_path}")
    return writer, output_path


def serialize_tracks(tracks: list[TrackResult]) -> list[dict[str, Any]]:
    return [asdict(track) for track in tracks]


def save_frame_logs(output_dir: str | Path, base_name: str, records: list[FrameLogRecord]) -> tuple[Path, Path]:
    directory = ensure_dir(output_dir)
    json_path = directory / f"{base_name}.json"
    csv_path = directory / f"{base_name}.csv"
    with json_path.open("w", encoding="utf-8") as json_handle:
        json.dump([asdict(record) for record in records], json_handle, indent=2)
    with csv_path.open("w", encoding="utf-8", newline="") as csv_handle:
        writer = csv.DictWriter(
            csv_handle,
            fieldnames=[
                "frame_index",
                "timestamp_utc",
                "fps",
                "source",
                "inference_ms",
                "decode_ms",
                "tracking_ms",
                "render_ms",
                "tracks",
            ],
        )
        writer.writeheader()
        for record in records:
            payload = asdict(record)
            payload["tracks"] = json.dumps(payload["tracks"])
            writer.writerow(payload)
    return csv_path, json_path


def utc_now_iso() -> str:
    return datetime.utcnow().isoformat(timespec="milliseconds") + "Z"


def class_color(class_id: int) -> tuple[int, int, int]:
    np.random.seed(class_id + 1)
    color = np.random.randint(32, 255, size=3)
    return int(color[0]), int(color[1]), int(color[2])


def env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
