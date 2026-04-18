from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import cv2

from app.config import AppConfig, default_config, load_config
from app.detector import build_detector
from app.preview_server import PreviewServer
from app.tracker import build_tracker
from app.utils import (
    AppError,
    FPSMeter,
    FrameLogRecord,
    configure_logging,
    create_video_writer,
    ensure_dir,
    get_logger,
    open_video_capture,
    save_frame_logs,
    serialize_tracks,
    source_exists,
    timestamp_slug,
    utc_now_iso,
)
from app.visualize import annotate_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time TensorRT YOLO object detection and tracking")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    parser.add_argument("--source", help="Webcam index, RTSP/RTMP/HTTP URL, or local video path")
    parser.add_argument("--backend", help="Detector backend: ultralytics or grounding-dino")
    parser.add_argument("--engine", help="TensorRT engine path")
    parser.add_argument("--weights", help="PyTorch weights path for explicit debug fallback mode")
    parser.add_argument("--grounding-model", help="Hugging Face model id for Grounding DINO")
    parser.add_argument("--prompts", help="Comma-separated open-vocabulary labels for Grounding DINO")
    parser.add_argument("--tracker", help="Tracker backend: deepsort or iou")
    parser.add_argument("--conf", type=float, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, help="NMS IoU threshold")
    parser.add_argument("--text-threshold", type=float, help="Grounding DINO text matching threshold")
    parser.add_argument("--imgsz", type=int, help="Inference image size")
    parser.add_argument("--classes", help="Comma-separated class IDs to keep")
    parser.add_argument("--show", action="store_true", help="Enable OpenCV display window")
    parser.add_argument("--serve", action="store_true", help="Enable browser MJPEG preview server")
    parser.add_argument("--host", help="Preview server host")
    parser.add_argument("--port", type=int, help="Preview server port")
    parser.add_argument("--save", action="store_true", help="Save annotated video and logs")
    parser.add_argument("--output-dir", help="Directory for saved outputs")
    parser.add_argument("--device", help="Inference device, typically cuda:0")
    parser.add_argument("--debug-fallback-pt", action="store_true", help="Allow .pt fallback when engine is missing")
    parser.add_argument("--log-csv", action="store_true", help="Force CSV logging")
    parser.add_argument("--log-json", action="store_true", help="Force JSON logging")
    parser.add_argument("--max-frames", type=int, help="Stop after N frames for debugging")
    return parser.parse_args()


def apply_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    if args.source:
        config.source.uri = args.source
    if args.backend:
        config.model.backend = args.backend
    if args.engine:
        config.model.engine = args.engine
    if args.weights:
        config.model.weights = args.weights
    if args.grounding_model:
        config.model.grounding_model_id = args.grounding_model
    if args.prompts:
        config.model.prompt_labels = [item.strip() for item in args.prompts.split(",") if item.strip()]
    if args.tracker:
        config.tracker.name = args.tracker
    if args.conf is not None:
        config.model.conf = args.conf
    if args.iou is not None:
        config.model.iou = args.iou
    if args.text_threshold is not None:
        config.model.text_threshold = args.text_threshold
    if args.imgsz is not None:
        config.model.imgsz = args.imgsz
    if args.classes:
        config.model.classes = [int(item.strip()) for item in args.classes.split(",") if item.strip()]
    if args.show:
        config.output.show = True
    if args.serve:
        config.output.serve = True
    if args.host:
        config.output.host = args.host
    if args.port is not None:
        config.output.port = args.port
    if args.save:
        config.output.save = True
    if args.output_dir:
        config.output.output_dir = args.output_dir
    if args.device:
        config.model.device = args.device
    if args.debug_fallback_pt:
        config.model.debug_fallback_pt = True
    if args.log_csv:
        config.output.save_csv = True
    if args.log_json:
        config.output.save_json = True
    if args.max_frames is not None:
        config.runtime.max_frames = args.max_frames
    return config


def run() -> int:
    args = parse_args()
    config = apply_overrides(load_config(args.config) if Path(args.config).exists() else default_config(), args)
    logger = configure_logging(config.logging.level, config.logging.json_logs)
    logger.info(
        "Starting pipeline source=%s backend=%s engine=%s tracker=%s serve=%s show=%s",
        config.source.uri,
        config.model.backend,
        config.model.engine,
        config.tracker.name,
        config.output.serve,
        config.output.show,
    )

    if not source_exists(config.source.uri):
        raise AppError(f"Source does not exist or is invalid: {config.source.uri}")

    ensure_dir(config.output.output_dir)
    detector = build_detector(config.model)
    tracker = build_tracker(config.tracker)
    capture = open_video_capture(config.source.uri)
    fps_meter = FPSMeter()
    preview = PreviewServer(config.output.host, config.output.port, config.runtime.preview_jpeg_quality) if config.output.serve else None
    if preview is not None:
        preview.start()
        logger.info("Preview server listening on http://%s:%s", config.output.host, config.output.port)

    writer = None
    video_path = None
    base_name = f"run_{timestamp_slug()}"
    records: list[FrameLogRecord] = []

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or config.model.imgsz)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or config.model.imgsz)
    input_fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    if config.output.save:
        writer, video_path = create_video_writer(config.output.output_dir, width, height, input_fps, config.output.video_codec)
        logger.info("Saving annotated video to %s", video_path)

    detector.warmup(config.runtime.warmup_frames)
    frame_index = 0

    while True:
        capture_start = perf_counter()
        ok, frame = capture.read()
        if not ok or frame is None:
            logger.warning("Frame capture failed at frame=%s; stopping.", frame_index)
            break

        frame_index += 1
        detection_result = detector.detect(frame)
        tracking_start = perf_counter()
        tracks = tracker.update(frame, detection_result.detections)
        tracking_ms = (perf_counter() - tracking_start) * 1000

        fps = fps_meter.update(perf_counter())
        render_start = perf_counter()
        annotated = annotate_frame(
            frame,
            source=config.source.uri,
            fps=fps,
            inference_ms=detection_result.metrics.inference_ms,
            decode_ms=detection_result.metrics.decode_ms,
            tracking_ms=tracking_ms,
            detections=detection_result.detections,
            tracks=tracks,
        )
        render_ms = (perf_counter() - render_start) * 1000

        if preview is not None:
            preview.update_frame(annotated)
        if writer is not None:
            writer.write(annotated)
        if config.output.show:
            cv2.imshow(config.output.window_name, annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                logger.info("Stopping on user request.")
                break

        if config.output.save and (config.output.save_csv or config.output.save_json):
            records.append(
                FrameLogRecord(
                    frame_index=frame_index,
                    timestamp_utc=utc_now_iso(),
                    fps=fps,
                    source=config.source.uri,
                    inference_ms=detection_result.metrics.inference_ms,
                    decode_ms=detection_result.metrics.decode_ms,
                    tracking_ms=tracking_ms,
                    render_ms=render_ms,
                    tracks=serialize_tracks(tracks),
                )
            )

        total_loop_ms = (perf_counter() - capture_start) * 1000
        logger.info(
            "frame=%s fps=%.2f infer_ms=%.2f decode_ms=%.2f track_ms=%.2f total_ms=%.2f detections=%s tracks=%s",
            frame_index,
            fps,
            detection_result.metrics.inference_ms,
            detection_result.metrics.decode_ms,
            tracking_ms,
            total_loop_ms,
            len(detection_result.detections),
            len(tracks),
        )

        if config.runtime.max_frames and frame_index >= config.runtime.max_frames:
            logger.info("Reached max_frames=%s", config.runtime.max_frames)
            break

    capture.release()
    if writer is not None:
        writer.release()
    if config.output.show:
        cv2.destroyAllWindows()

    if records:
        csv_path, json_path = save_frame_logs(config.output.output_dir, base_name, records)
        logger.info("Saved CSV log to %s", csv_path)
        logger.info("Saved JSON log to %s", json_path)
    return 0


def main() -> None:
    try:
        raise SystemExit(run())
    except AppError as exc:
        logger = get_logger()
        if not logger.handlers:
            logger = configure_logging()
        logger.error(str(exc))
        raise SystemExit(2) from exc
    except KeyboardInterrupt:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
