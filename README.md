# Real-Time GPU-Based Object Detection using NVIDIA TensorRT and YOLO

Docker-first real-time multi-object detection and tracking pipeline built around OpenCV capture, Ultralytics YOLO export to TensorRT, TensorRT-backed inference, optional Grounding DINO open-vocabulary detection, DeepSORT tracking, browser preview, annotated video export, and CSV/JSON run logs.

## Project Overview

This repository is designed for low-latency NVIDIA GPU inference in production-friendly environments. The default runtime path is:

`camera / RTSP / video file -> OpenCV capture -> TensorRT engine inference -> decode -> tracking -> visualization -> display/browser/save/logging`

The detector backend is intentionally modular. The default path uses Ultralytics-generated TensorRT engines for practical end-to-end usability, and an optional Grounding DINO backend can be enabled for prompt-based everyday-object detection such as `pen`, `pencil`, `charger`, `bottle`, `keyboard`, and many more.

## System Architecture

```mermaid
flowchart LR
    A["Input Source<br/>Webcam / RTSP / Video File"] --> B["OpenCV Capture"]
    B --> C["Detector Backend<br/>Ultralytics YOLO .engine"]
    C --> D["Decode / Optional NMS"]
    D --> E["Tracker Backend<br/>DeepSORT (default)"]
    E --> F["Visualization<br/>Boxes, Classes, Confidence, Track IDs, FPS"]
    F --> G["OpenCV Local Window"]
    F --> H["MJPEG Preview Server"]
    F --> I["Annotated Video Writer"]
    E --> J["CSV / JSON Logs"]
```

## Repository Layout

```text
.
├── app/
├── scripts/
├── configs/
├── models/
├── assets/
├── outputs/
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── Makefile
├── README.md
└── .env.example
```

## Prerequisites

- NVIDIA GPU with current driver
- Docker Engine with Docker Compose v2
- NVIDIA Container Toolkit
- Linux host for direct webcam pass-through in Docker
- Python 3.10+ for local non-Docker smoke checks

## GPU Verification

Verify the host GPU first:

```bash
nvidia-smi
```

Verify Docker GPU passthrough:

```bash
docker run --rm --gpus all nvidia/cuda:12.3.2-runtime-ubuntu22.04 nvidia-smi
```

## Docker Setup

1. Copy the environment template:

```bash
cp .env.example .env
```

2. Optionally generate a synthetic demo video:

```bash
python scripts/download_sample_assets.py --output-dir assets
```

3. Build the image:

```bash
docker compose build
```

Or with Make:

```bash
make build
```

## Build Instructions

Primary image build:

```bash
docker compose build
```

The `Dockerfile` is parameterized with `TRT_BASE_IMAGE`, defaulting to `nvcr.io/nvidia/tensorrt:24.02-py3`.

## Engine Export Instructions

Export FP16 engine from Ultralytics YOLO weights:

```bash
docker compose run --rm app python3 scripts/export_engine.py \
  --weights models/yolo11n.pt \
  --output models \
  --imgsz 640 \
  --half
```

Make target:

```bash
make export-fp16 WEIGHTS=models/yolo11n.pt IMGSZ=640
```

Export INT8 engine with calibration dataset YAML:

```bash
docker compose run --rm app python3 scripts/export_engine.py \
  --weights models/yolo11n.pt \
  --output models \
  --imgsz 640 \
  --int8 \
  --calibration-data configs/calibration_dataset.yaml
```

Make target:

```bash
make export-int8 WEIGHTS=models/yolo11n.pt IMGSZ=640 CALIBRATION_DATA=configs/calibration_dataset.yaml
```

## Webcam Run Instructions

Local webcam index:

```bash
docker compose run --rm --service-ports \
  --device /dev/video0:/dev/video0 \
  app python3 -m app.main \
  --config configs/webcam.yaml \
  --source 0 \
  --engine models/yolo11n.engine \
  --show
```

Make target:

```bash
SOURCE=0 make run-webcam
```

## RTSP Run Instructions

```bash
docker compose run --rm --service-ports app python3 -m app.main \
  --config configs/rtsp.yaml \
  --source "rtsp://user:password@camera-ip:554/stream" \
  --engine models/yolo11n.engine \
  --serve \
  --host 0.0.0.0 \
  --port 8000 \
  --save
```

Make target:

```bash
SOURCE="rtsp://user:password@camera-ip:554/stream" make run-rtsp
```

## Video File Run Instructions

```bash
docker compose run --rm --service-ports app python3 -m app.main \
  --config configs/default.yaml \
  --source assets/sample.mp4 \
  --engine models/yolo11n.engine \
  --serve \
  --host 0.0.0.0 \
  --port 8000 \
  --save
```

Make target:

```bash
SOURCE=assets/sample.mp4 make run-video
```

## Browser Preview Instructions

When `--serve` is enabled, open:

- [http://localhost:8000](http://localhost:8000)

The preview server exposes:

- `/` for the HTML preview page
- `/stream.mjpg` for MJPEG streaming
- `/healthz` for health checks

## Open-Vocabulary Detection

To detect a wider set of everyday objects than YOLO's fixed classes, switch to the Grounding DINO backend and provide prompts:

```bash
python -m app.main --config configs/open_vocab.yaml --source 0 --device 0 --show
```

Recommended prompt sets:

- Desktop scene: `monitor, laptop, keyboard, mouse, charger, pen, pencil, notebook, bottle, cup, chair, table`
- Daily objects: `person, backpack, bag, wallet, keys, phone, book, bottle, cup, pen, pencil, remote control, headphones`
- Low-latency open-vocabulary demo: use `IDEA-Research/grounding-dino-tiny`

## CLI Reference

Main runtime flags:

- `--backend`
- `--source`
- `--engine`
- `--weights`
- `--grounding-model`
- `--prompts`
- `--tracker`
- `--conf`
- `--iou`
- `--text-threshold`
- `--imgsz`
- `--classes`
- `--show`
- `--serve`
- `--host`
- `--port`
- `--save`
- `--output-dir`
- `--device`
- `--debug-fallback-pt`

Debug-only `.pt` fallback is disabled by default and must be explicitly enabled with `--debug-fallback-pt`.

Grounding DINO ignores `--engine` and uses the Hugging Face model id passed with `--grounding-model` instead.

## Benchmark Instructions

```bash
docker compose run --rm app python3 scripts/benchmark.py \
  --config configs/default.yaml \
  --source assets/sample.mp4 \
  --engine models/yolo11n.engine \
  --frames 120 \
  --warmup 10 \
  --tracker
```

Make target:

```bash
FRAMES=120 SOURCE=assets/sample.mp4 make benchmark
```

## Smoke Test Instructions

Docker smoke test:

```bash
docker compose run --rm app python3 scripts/smoke_test.py --config configs/default.yaml
```

Local mock smoke test:

```bash
python scripts/smoke_test.py --config configs/default.yaml --mock
```

## Runtime Outputs

- Annotated MP4 video with timestamped filenames
- Optional OpenCV local window via `--show`
- MJPEG browser preview via `--serve`
- CSV log with per-frame timing and track payloads
- JSON log with per-frame timing and track payloads

## DeepSORT and Pluggability

DeepSORT is the default tracker, but the tracker layer is pluggable. The code intentionally separates:

- detector backend selection
- tracker backend selection
- appearance embedding injection

This matters for generic multi-class tracking because appearance embeddings are not person-only by design here. You can replace the embedder or bypass it entirely and still keep the rest of the pipeline intact. The detector layer can now swap between closed-set TensorRT YOLO inference and open-vocabulary Grounding DINO prompts without changing the rest of the pipeline.

## Troubleshooting

### No GPU available

- Confirm `nvidia-smi` works on the host.
- Confirm Docker GPU passthrough with the CUDA runtime test above.
- Make sure you are using `--device cuda:0` or a valid CUDA device.

### Engine file missing

- Export the engine first with `scripts/export_engine.py`.
- Verify the engine path matches `--engine`.

### TensorRT load failure

- Rebuild the engine inside the same TensorRT container family you use for runtime.
- Check that the host GPU architecture is supported by the exported engine.

### Invalid stream URL

- Test the RTSP/RTMP stream independently with VLC or FFmpeg.
- Verify credentials, protocol, and firewall rules.

### No camera available

- On Linux, pass the device explicitly with `--device /dev/video0:/dev/video0`.
- Confirm the host can read the camera before starting Docker.

### OpenCV window fails in Docker

- Prefer `--serve` for container-friendly preview.
- Only use `--show` when X11 or another display-forwarding path is configured.

## Future Scope

- Native TensorRT runtime backend without Ultralytics runtime wrappers
- ByteTrack and OC-SORT adapters
- ONNX export and Triton-serving deployment profile
- Batched multi-stream inference
- Prometheus metrics and health reporting
- ReID encoder upgrades for domain-specific appearance features

## Local Validation

Basic local validation commands:

```bash
python scripts/download_sample_assets.py --output-dir assets
python scripts/smoke_test.py --config configs/default.yaml --mock
python -m unittest discover -s tests
```
