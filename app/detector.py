from __future__ import annotations

import json
import inspect
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import numpy as np
from PIL import Image

from app.config import ModelConfig
from app.postprocess import ultralytics_results_to_detections
from app.utils import (
    DetectorMetrics,
    Detection,
    GPUUnavailableError,
    ModelArtifactError,
    TensorRTLoadError,
    get_logger,
)

DEFAULT_GROUNDING_PROMPTS = [
    "person",
    "chair",
    "table",
    "desk",
    "laptop",
    "monitor",
    "keyboard",
    "mouse",
    "cell phone",
    "book",
    "notebook",
    "pen",
    "pencil",
    "bottle",
    "cup",
    "charger",
    "backpack",
    "bag",
    "headphones",
    "remote control",
]


@dataclass(slots=True)
class DetectorResult:
    detections: list[Detection]
    metrics: DetectorMetrics


class BaseDetector(Protocol):
    class_names: dict[int, str]

    def warmup(self, frames: int = 3) -> None:
        ...

    def detect(self, frame: np.ndarray) -> DetectorResult:
        ...


def _normalize_runtime_device(device: str) -> str:
    normalized = device.strip().lower()
    if normalized in {"cpu", "mps"}:
        return normalized
    if normalized.isdigit():
        return f"cuda:{normalized}"
    if normalized.startswith("cuda"):
        return normalized
    return device


def _clean_label(label: str) -> str:
    value = label.strip().lower()
    for prefix in ("a ", "an ", "the "):
        if value.startswith(prefix):
            return value[len(prefix) :]
    return value


def _prompt_labels(config: ModelConfig) -> list[str]:
    labels = config.prompt_labels or DEFAULT_GROUNDING_PROMPTS
    return [_clean_label(label) for label in labels]


class MockDetector:
    def __init__(self, artifact_path: str | Path, imgsz: int = 640) -> None:
        self.artifact_path = Path(artifact_path)
        if not self.artifact_path.exists():
            raise ModelArtifactError(f"Mock artifact does not exist: {self.artifact_path}")
        self.imgsz = imgsz
        with self.artifact_path.open("r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.class_names = {int(key): value for key, value in artifact.get("class_names", {"0": "object"}).items()}

    def warmup(self, frames: int = 3) -> None:
        sample = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        for _ in range(frames):
            self.detect(sample)

    def detect(self, frame: np.ndarray) -> DetectorResult:
        height, width = frame.shape[:2]
        start = perf_counter()
        box_w = max(width // 4, 1)
        box_h = max(height // 4, 1)
        x1 = max(width // 3 - box_w // 2, 0)
        y1 = max(height // 3 - box_h // 2, 0)
        x2 = min(x1 + box_w, width - 1)
        y2 = min(y1 + box_h, height - 1)
        detections = [
            Detection(
                xyxy=(float(x1), float(y1), float(x2), float(y2)),
                confidence=0.93,
                class_id=0,
                class_name=self.class_names.get(0, "object"),
            )
        ]
        infer_ms = (perf_counter() - start) * 1000
        return DetectorResult(
            detections=detections,
            metrics=DetectorMetrics(
                backend="mock",
                model_artifact=str(self.artifact_path),
                inference_ms=infer_ms,
                decode_ms=0.05,
            ),
        )


class UltralyticsTensorRTDetector:
    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.logger = get_logger()
        self.model = None
        self.model_artifact = self._select_artifact()
        self.class_names: dict[int, str] = {}
        self._load_model()

    def _select_artifact(self) -> Path:
        engine_path = Path(self.config.engine)
        weights_path = Path(self.config.weights)
        if engine_path.exists():
            return engine_path
        if self.config.debug_fallback_pt and weights_path.exists():
            return weights_path
        if self.config.debug_fallback_pt and not weights_path.exists():
            raise ModelArtifactError(f"Debug weights not found: {weights_path}")
        raise ModelArtifactError(
            f"TensorRT engine not found at {engine_path}. Export one first or use --debug-fallback-pt with weights."
        )

    def _load_model(self) -> None:
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelArtifactError(
                "Ultralytics and torch are required for TensorRT/YOLO runtime. Install requirements or use the Docker image."
            ) from exc

        if self.model_artifact.suffix == ".engine":
            if "cuda" not in self.config.device.lower() and self.config.device not in {"0", "0:0"}:
                raise GPUUnavailableError("TensorRT engines require a CUDA device. Use --device cuda:0 inside the GPU container.")
            if not torch.cuda.is_available():
                raise GPUUnavailableError("CUDA GPU is not available. Verify docker GPU runtime or host NVIDIA setup.")

        try:
            self.model = YOLO(str(self.model_artifact), task="detect")
        except Exception as exc:  # pragma: no cover - depends on runtime
            raise TensorRTLoadError(f"Failed to load model artifact {self.model_artifact}: {exc}") from exc

        names = getattr(self.model, "names", {}) or {}
        if isinstance(names, dict):
            self.class_names = {int(key): str(value) for key, value in names.items()}
        else:
            self.class_names = {index: str(name) for index, name in enumerate(names)}
        self.logger.info("Loaded detector backend=%s artifact=%s", self.backend_name, self.model_artifact)

    @property
    def backend_name(self) -> str:
        return "ultralytics-engine" if self.model_artifact.suffix == ".engine" else "ultralytics-pt"

    def warmup(self, frames: int = 3) -> None:
        sample = np.zeros((self.config.imgsz, self.config.imgsz, 3), dtype=np.uint8)
        for _ in range(frames):
            self.detect(sample)

    def detect(self, frame: np.ndarray) -> DetectorResult:
        if self.model is None:
            raise TensorRTLoadError("Detector model was not initialized.")
        infer_start = perf_counter()
        results = self.model.predict(
            source=frame,
            imgsz=self.config.imgsz,
            conf=self.config.conf,
            iou=self.config.iou,
            classes=self.config.classes,
            device=self.config.device,
            verbose=False,
            stream=False,
        )
        infer_end = perf_counter()
        detections = ultralytics_results_to_detections(results[0])
        decode_end = perf_counter()
        return DetectorResult(
            detections=detections,
            metrics=DetectorMetrics(
                backend=self.backend_name,
                model_artifact=str(self.model_artifact),
                inference_ms=(infer_end - infer_start) * 1000,
                decode_ms=(decode_end - infer_end) * 1000,
            ),
        )


class GroundingDinoDetector:
    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.logger = get_logger()
        self.model_artifact = config.grounding_model_id
        self.prompt_labels = _prompt_labels(config)
        self.class_names = {index: label for index, label in enumerate(self.prompt_labels)}
        self._label_to_id = {label: index for index, label in self.class_names.items()}
        self.processor: Any = None
        self.model: Any = None
        self.torch = None
        self.runtime_device = _normalize_runtime_device(config.device)
        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise ModelArtifactError(
                "Grounding DINO requires transformers and torch. Install the updated requirements first."
            ) from exc

        self.torch = torch
        if self.runtime_device.startswith("cuda") and not torch.cuda.is_available():
            raise GPUUnavailableError("CUDA GPU is not available. Install the CUDA-enabled torch build or use --device cpu.")

        try:
            self.processor = AutoProcessor.from_pretrained(self.config.grounding_model_id)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.config.grounding_model_id)
            self.model.to(self.runtime_device)
            self.model.eval()
        except Exception as exc:  # pragma: no cover - depends on runtime
            raise TensorRTLoadError(
                f"Failed to load Grounding DINO model {self.config.grounding_model_id}: {exc}"
            ) from exc

        self.logger.info(
            "Loaded detector backend=grounding-dino artifact=%s prompts=%s",
            self.config.grounding_model_id,
            ",".join(self.prompt_labels),
        )

    @property
    def prompt_text(self) -> str:
        return ". ".join(self.prompt_labels) + "."

    def warmup(self, frames: int = 3) -> None:
        sample = np.zeros((self.config.imgsz, self.config.imgsz, 3), dtype=np.uint8)
        for _ in range(frames):
            self.detect(sample)

    def detect(self, frame: np.ndarray) -> DetectorResult:
        if self.processor is None or self.model is None or self.torch is None:
            raise TensorRTLoadError("Grounding DINO detector was not initialized.")

        image = Image.fromarray(frame[:, :, ::-1])
        infer_start = perf_counter()
        inputs = self.processor(images=image, text=self.prompt_text, return_tensors="pt")
        inputs = {
            key: value.to(self.runtime_device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        infer_end = perf_counter()

        target_sizes = self.torch.tensor([image.size[::-1]])
        post_process = self.processor.post_process_grounded_object_detection
        post_kwargs: dict[str, Any] = {
            "input_ids": inputs["input_ids"],
            "text_threshold": self.config.text_threshold,
            "target_sizes": target_sizes,
        }
        signature = inspect.signature(post_process)
        if "box_threshold" in signature.parameters:
            post_kwargs["box_threshold"] = self.config.conf
        else:
            post_kwargs["threshold"] = self.config.conf
        processed = post_process(outputs, **post_kwargs)[0]
        detections = self._to_detections(processed)
        decode_end = perf_counter()
        return DetectorResult(
            detections=detections,
            metrics=DetectorMetrics(
                backend="grounding-dino",
                model_artifact=self.config.grounding_model_id,
                inference_ms=(infer_end - infer_start) * 1000,
                decode_ms=(decode_end - infer_end) * 1000,
            ),
        )

    def _to_detections(self, processed: dict[str, Any]) -> list[Detection]:
        detections: list[Detection] = []
        raw_labels = processed.get("text_labels") or processed.get("labels") or []
        for score, box, label in zip(processed["scores"], processed["boxes"], raw_labels):
            class_name = _clean_label(str(label))
            class_id = self._label_to_id.setdefault(class_name, len(self._label_to_id))
            self.class_names[class_id] = class_name
            xyxy = tuple(float(value) for value in box.tolist())
            detections.append(
                Detection(
                    xyxy=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                    confidence=float(score.item()),
                    class_id=class_id,
                    class_name=class_name,
                )
            )
        return detections


def build_detector(config: ModelConfig, allow_mock: bool = False, mock_artifact: str | Path | None = None) -> BaseDetector:
    logger = get_logger()
    if allow_mock and mock_artifact is not None:
        logger.warning("Using mock detector artifact=%s", mock_artifact)
        return MockDetector(mock_artifact, imgsz=config.imgsz)
    if config.backend.lower() in {"grounding-dino", "grounding_dino", "grounding"}:
        return GroundingDinoDetector(config)
    return UltralyticsTensorRTDetector(config)


def create_mock_artifact(path: str | Path) -> Path:
    artifact_path = Path(path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backend": "mock",
        "class_names": {"0": "synthetic-object"},
    }
    with artifact_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return artifact_path
