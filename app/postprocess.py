from __future__ import annotations

from typing import Iterable

import numpy as np

from app.utils import Detection


def bbox_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter_area
    return inter_area / denom if denom > 0 else 0.0


def apply_nms(detections: Iterable[Detection], iou_threshold: float) -> list[Detection]:
    by_class: dict[int, list[Detection]] = {}
    for detection in detections:
        by_class.setdefault(detection.class_id, []).append(detection)

    kept: list[Detection] = []
    for class_detections in by_class.values():
        ordered = sorted(class_detections, key=lambda item: item.confidence, reverse=True)
        while ordered:
            current = ordered.pop(0)
            kept.append(current)
            ordered = [
                candidate
                for candidate in ordered
                if bbox_iou(current.xyxy, candidate.xyxy) < iou_threshold
            ]
    return kept


def ultralytics_results_to_detections(result: object) -> list[Detection]:
    names = getattr(result, "names", {})
    boxes = getattr(result, "boxes", [])
    detections: list[Detection] = []
    for box in boxes:
        xyxy_tensor = getattr(box, "xyxy", None)
        conf_tensor = getattr(box, "conf", None)
        cls_tensor = getattr(box, "cls", None)
        if xyxy_tensor is None or conf_tensor is None or cls_tensor is None:
            continue
        coords = xyxy_tensor[0].tolist()
        class_id = int(cls_tensor[0].item())
        class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
        detections.append(
            Detection(
                xyxy=(float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])),
                confidence=float(conf_tensor[0].item()),
                class_id=class_id,
                class_name=class_name,
            )
        )
    return detections


def raw_predictions_to_detections(
    predictions: np.ndarray,
    class_names: dict[int, str],
    conf_threshold: float,
    iou_threshold: float,
    apply_nms_first: bool = True,
) -> list[Detection]:
    detections: list[Detection] = []
    if predictions.ndim != 2 or predictions.shape[1] < 6:
        return detections
    for row in predictions:
        conf = float(row[4])
        if conf < conf_threshold:
            continue
        class_id = int(row[5])
        detections.append(
            Detection(
                xyxy=(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                confidence=conf,
                class_id=class_id,
                class_name=class_names.get(class_id, str(class_id)),
            )
        )
    if apply_nms_first:
        return apply_nms(detections, iou_threshold)
    return detections
