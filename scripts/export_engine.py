from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.utils import configure_logging, ensure_dir, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export an Ultralytics YOLO model to TensorRT engine format")
    parser.add_argument("--weights", default="models/yolo11n.pt", help="Input .pt weights file")
    parser.add_argument("--output", default="models", help="Directory to place exported .engine file")
    parser.add_argument("--imgsz", type=int, default=640, help="Export image size")
    parser.add_argument("--batch", type=int, default=1, help="Export batch size")
    parser.add_argument("--workspace", type=float, default=4.0, help="TensorRT workspace size in GB")
    parser.add_argument("--device", default="0", help="CUDA device index for export")
    parser.add_argument("--half", action="store_true", help="Enable FP16 export")
    parser.add_argument("--int8", action="store_true", help="Enable INT8 export")
    parser.add_argument("--calibration-data", help="Dataset YAML path for INT8 calibration")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic shapes")
    parser.add_argument("--nms", action="store_true", help="Bake NMS into the exported engine")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    logger = get_logger()

    if args.int8 and not args.calibration_data:
        raise SystemExit("--int8 requires --calibration-data pointing to a dataset YAML for calibration.")

    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on runtime
        raise SystemExit("Ultralytics must be installed to export TensorRT engines.") from exc

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise SystemExit(f"Weights file not found: {weights_path}")

    logger.info(
        "Exporting TensorRT engine weights=%s imgsz=%s half=%s int8=%s",
        weights_path,
        args.imgsz,
        args.half,
        args.int8,
    )
    model = YOLO(str(weights_path))
    export_path = model.export(
        format="engine",
        imgsz=args.imgsz,
        half=args.half,
        int8=args.int8,
        data=args.calibration_data,
        workspace=args.workspace,
        batch=args.batch,
        device=args.device,
        dynamic=args.dynamic,
        nms=args.nms,
    )

    export_path = Path(export_path)
    output_dir = ensure_dir(args.output)
    final_path = output_dir / export_path.name
    if export_path.resolve() != final_path.resolve():
        shutil.move(str(export_path), str(final_path))
    logger.info("TensorRT engine available at %s", final_path)


if __name__ == "__main__":
    main()
