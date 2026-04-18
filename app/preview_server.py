from __future__ import annotations

import threading
from typing import Iterator

import cv2


class PreviewServer:
    def __init__(self, host: str = "0.0.0.0", port: int = 8000, jpeg_quality: int = 85) -> None:
        try:
            from flask import Flask, Response
        except ImportError as exc:  # pragma: no cover - depends on runtime
            raise RuntimeError("Flask is required for preview mode.") from exc

        self.host = host
        self.port = port
        self.jpeg_quality = jpeg_quality
        self._latest_jpeg: bytes | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._started = False
        self._app = Flask(__name__)

        @self._app.get("/")
        def index() -> str:
            return """
            <html>
                <head><title>TensorRT YOLO Preview</title></head>
                <body style="margin:0;background:#101418;color:#f8fafc;font-family:Arial,sans-serif;">
                    <div style="padding:16px;">
                        <h2 style="margin:0 0 12px 0;">TensorRT YOLO Preview</h2>
                        <img src="/stream.mjpg" style="max-width:100%;border:1px solid #334155;" />
                    </div>
                </body>
            </html>
            """

        @self._app.get("/healthz")
        def health() -> tuple[str, int]:
            return "ok", 200

        @self._app.get("/stream.mjpg")
        def stream() -> "Response":
            return Response(self._frame_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")

    def start(self) -> None:
        if self._started:
            return
        self._thread = threading.Thread(
            target=self._app.run,
            kwargs={
                "host": self.host,
                "port": self.port,
                "debug": False,
                "threaded": True,
                "use_reloader": False,
            },
            daemon=True,
        )
        self._thread.start()
        self._started = True

    def update_frame(self, frame) -> None:
        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)],
        )
        if not success:
            return
        with self._lock:
            self._latest_jpeg = encoded.tobytes()

    def _frame_generator(self) -> Iterator[bytes]:
        while True:
            with self._lock:
                payload = self._latest_jpeg
            if payload is None:
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + payload + b"\r\n"
