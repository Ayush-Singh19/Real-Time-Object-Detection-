from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.config import TrackerConfig
from app.postprocess import bbox_iou
from app.utils import Detection, TrackResult, get_logger


class AppearanceEncoder(Protocol):
    def encode(self, frame: np.ndarray, detections: list[Detection]) -> list[np.ndarray] | None:
        ...


class NullAppearanceEncoder:
    def encode(self, frame: np.ndarray, detections: list[Detection]) -> list[np.ndarray] | None:
        return None


@dataclass(slots=True)
class _TrackState:
    track_id: int
    xyxy: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    hits: int
    missed: int
    age: int


class BaseTracker(Protocol):
    def update(self, frame: np.ndarray, detections: list[Detection]) -> list[TrackResult]:
        ...


class SimpleIOUTracker:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self.tracks: dict[int, _TrackState] = {}
        self.next_track_id = 1

    def update(self, frame: np.ndarray, detections: list[Detection]) -> list[TrackResult]:
        del frame
        unmatched_track_ids = set(self.tracks.keys())
        results: list[TrackResult] = []

        for detection in detections:
            best_track_id = None
            best_iou = 0.0
            for track_id in list(unmatched_track_ids):
                track = self.tracks[track_id]
                if track.class_id != detection.class_id:
                    continue
                score = bbox_iou(track.xyxy, detection.xyxy)
                if score > best_iou:
                    best_iou = score
                    best_track_id = track_id

            if best_track_id is not None and best_iou >= self.config.iou_match_threshold:
                track = self.tracks[best_track_id]
                track.xyxy = detection.xyxy
                track.class_id = detection.class_id
                track.class_name = detection.class_name
                track.confidence = detection.confidence
                track.hits += 1
                track.missed = 0
                track.age += 1
                unmatched_track_ids.discard(best_track_id)
            else:
                track = _TrackState(
                    track_id=self.next_track_id,
                    xyxy=detection.xyxy,
                    class_id=detection.class_id,
                    class_name=detection.class_name,
                    confidence=detection.confidence,
                    hits=1,
                    missed=0,
                    age=1,
                )
                self.tracks[self.next_track_id] = track
                self.next_track_id += 1

            if track.hits >= self.config.n_init:
                results.append(
                    TrackResult(
                        track_id=track.track_id,
                        xyxy=track.xyxy,
                        confidence=track.confidence,
                        class_id=track.class_id,
                        class_name=track.class_name,
                        hits=track.hits,
                        age=track.age,
                    )
                )

        expired: list[int] = []
        for track_id, track in self.tracks.items():
            if track_id in unmatched_track_ids:
                track.missed += 1
                track.age += 1
            if track.missed > self.config.max_age:
                expired.append(track_id)
        for track_id in expired:
            self.tracks.pop(track_id, None)
        return results


class DeepSortTracker:
    def __init__(self, config: TrackerConfig, appearance_encoder: AppearanceEncoder | None = None) -> None:
        self.config = config
        self.appearance_encoder = appearance_encoder or NullAppearanceEncoder()
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
        except ImportError as exc:  # pragma: no cover - depends on runtime
            raise RuntimeError("deep-sort-realtime is not installed.") from exc

        self._tracker = DeepSort(
            max_age=config.max_age,
            n_init=config.n_init,
            max_iou_distance=config.max_iou_distance,
            embedder=None if appearance_encoder else config.embedder,
            embedder_gpu=config.embedder_gpu,
            half=config.embedder_half,
            bgr=True,
        )

    def update(self, frame: np.ndarray, detections: list[Detection]) -> list[TrackResult]:
        embeddings = self.appearance_encoder.encode(frame, detections)
        raw_detections = [
            (
                [det.xyxy[0], det.xyxy[1], det.xyxy[2] - det.xyxy[0], det.xyxy[3] - det.xyxy[1]],
                det.confidence,
                det.class_name,
            )
            for det in detections
        ]
        tracks = self._tracker.update_tracks(
            raw_detections,
            frame=None if embeddings is not None else frame,
            embeds=embeddings,
        )
        resolved: list[TrackResult] = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            ltrb = track.to_ltrb()
            xyxy = (float(ltrb[0]), float(ltrb[1]), float(ltrb[2]), float(ltrb[3]))
            matched = _nearest_detection(xyxy, detections)
            resolved.append(
                TrackResult(
                    track_id=int(track.track_id),
                    xyxy=xyxy,
                    confidence=matched.confidence if matched else 0.0,
                    class_id=matched.class_id if matched else -1,
                    class_name=matched.class_name if matched else "object",
                    hits=int(getattr(track, "hits", 0)),
                    age=int(getattr(track, "age", 0)),
                )
            )
        return resolved


def _nearest_detection(xyxy: tuple[float, float, float, float], detections: list[Detection]) -> Detection | None:
    if not detections:
        return None
    best = max(detections, key=lambda item: bbox_iou(xyxy, item.xyxy))
    if bbox_iou(xyxy, best.xyxy) <= 0:
        return None
    return best


def build_tracker(
    config: TrackerConfig,
    appearance_encoder: AppearanceEncoder | None = None,
) -> BaseTracker:
    logger = get_logger()
    if config.name.lower() == "deepsort":
        try:
            return DeepSortTracker(config, appearance_encoder=appearance_encoder)
        except RuntimeError:
            logger.warning("DeepSORT dependency unavailable; falling back to SimpleIOUTracker.")
    return SimpleIOUTracker(config)
