from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass(slots=True)
class PreprocessResult:
    tensor: np.ndarray
    ratio: tuple[float, float]
    pad: tuple[float, float]
    original_shape: tuple[int, int]
    resized_shape: tuple[int, int]


def letterbox(
    image: np.ndarray,
    new_shape: int | Sequence[int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
    scaleup: bool = True,
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    shape = image.shape[:2]
    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        ratio = min(ratio, 1.0)

    new_unpad = (int(round(shape[1] * ratio)), int(round(shape[0] * ratio)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    bordered = cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    return bordered, (ratio, ratio), (dw, dh)


def prepare_frame(frame: np.ndarray, imgsz: int) -> PreprocessResult:
    resized, ratio, pad = letterbox(frame, (imgsz, imgsz))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1))
    contiguous = np.ascontiguousarray(chw, dtype=np.float32) / 255.0
    batched = np.expand_dims(contiguous, axis=0)
    return PreprocessResult(
        tensor=batched,
        ratio=ratio,
        pad=pad,
        original_shape=(frame.shape[0], frame.shape[1]),
        resized_shape=(resized.shape[0], resized.shape[1]),
    )
