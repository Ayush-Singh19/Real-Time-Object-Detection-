from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class SourceConfig:
    uri: str = "0"
    reconnect_attempts: int = 3
    reconnect_delay_sec: float = 2.0


@dataclass(slots=True)
class ModelConfig:
    backend: str = "ultralytics"
    engine: str = "models/yolo11n.engine"
    weights: str = "models/yolo11n.pt"
    grounding_model_id: str = "IDEA-Research/grounding-dino-tiny"
    prompt_labels: list[str] | None = None
    conf: float = 0.25
    iou: float = 0.45
    text_threshold: float = 0.25
    imgsz: int = 640
    classes: list[int] | None = None
    device: str = "cuda:0"
    debug_fallback_pt: bool = False


@dataclass(slots=True)
class TrackerConfig:
    name: str = "deepsort"
    max_age: int = 30
    n_init: int = 2
    max_iou_distance: float = 0.7
    iou_match_threshold: float = 0.3
    embedder: str = "mobilenet"
    embedder_gpu: bool = True
    embedder_half: bool = True


@dataclass(slots=True)
class OutputConfig:
    show: bool = False
    serve: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    save: bool = False
    output_dir: str = "outputs"
    save_csv: bool = True
    save_json: bool = True
    window_name: str = "TensorRT YOLO Detection"
    video_codec: str = "mp4v"


@dataclass(slots=True)
class RuntimeConfig:
    warmup_frames: int = 5
    max_frames: int = 0
    preview_jpeg_quality: int = 85


@dataclass(slots=True)
class LoggingConfig:
    level: str = "INFO"
    json_logs: bool = False


@dataclass(slots=True)
class AppConfig:
    source: SourceConfig = field(default_factory=SourceConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_config() -> AppConfig:
    return AppConfig()


def _merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _normalize_classes(value: Any) -> list[int] | None:
    if value in (None, "", []):
        return None
    if isinstance(value, str):
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    return [int(item) for item in value]


def _normalize_prompt_labels(value: Any) -> list[str] | None:
    if value in (None, "", []):
        return None
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",")]
    else:
        items = [str(item).strip() for item in value]
    normalized = [item for item in items if item]
    return normalized or None


def app_config_from_dict(data: dict[str, Any] | None) -> AppConfig:
    merged = _merge_dicts(default_config().to_dict(), data or {})
    merged["model"]["classes"] = _normalize_classes(merged["model"].get("classes"))
    merged["model"]["prompt_labels"] = _normalize_prompt_labels(merged["model"].get("prompt_labels"))
    return AppConfig(
        source=SourceConfig(**merged["source"]),
        model=ModelConfig(**merged["model"]),
        tracker=TrackerConfig(**merged["tracker"]),
        output=OutputConfig(**merged["output"]),
        runtime=RuntimeConfig(**merged["runtime"]),
        logging=LoggingConfig(**merged["logging"]),
    )


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return app_config_from_dict(data)


def save_config(path: str | Path, config: AppConfig) -> None:
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)
