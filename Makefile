SHELL := /bin/bash

.PHONY: build export-fp16 export-int8 run-webcam run-rtsp run-video benchmark smoke-test sample-assets

build:
	docker compose build

export-fp16:
	docker compose run --rm app python3 scripts/export_engine.py --weights $${WEIGHTS:-models/yolo11n.pt} --output models --imgsz $${IMGSZ:-640} --half

export-int8:
	docker compose run --rm app python3 scripts/export_engine.py --weights $${WEIGHTS:-models/yolo11n.pt} --output models --imgsz $${IMGSZ:-640} --int8 --calibration-data $${CALIBRATION_DATA:?set CALIBRATION_DATA to a dataset yaml}

run-webcam:
	docker compose run --rm --service-ports app python3 -m app.main --config configs/webcam.yaml --source $${SOURCE:-0} --engine $${ENGINE_PATH:-models/yolo11n.engine} --show

run-rtsp:
	docker compose run --rm --service-ports app python3 -m app.main --config configs/rtsp.yaml --source "$${SOURCE}" --engine $${ENGINE_PATH:-models/yolo11n.engine} --serve --host 0.0.0.0 --port 8000 --save

run-video:
	docker compose run --rm --service-ports app python3 -m app.main --config configs/default.yaml --source "$${SOURCE:-assets/sample.mp4}" --engine $${ENGINE_PATH:-models/yolo11n.engine} --serve --host 0.0.0.0 --port 8000 --save

benchmark:
	docker compose run --rm app python3 scripts/benchmark.py --config configs/default.yaml --source "$${SOURCE:-assets/sample.mp4}" --engine $${ENGINE_PATH:-models/yolo11n.engine} --frames $${FRAMES:-120}

smoke-test:
	docker compose run --rm app python3 scripts/smoke_test.py --config configs/default.yaml

sample-assets:
	python3 scripts/download_sample_assets.py --output-dir assets
