"""
Camera + YOLO26n object detection — single camera process.

The camera is opened ONCE and runs in a background thread.
All consumers (main loop, dashboard MJPEG stream) call read() to get
the latest frame + detections without blocking and without fighting
over /dev/video*.

Architecture:
  CameraThread  opens /dev/video0, captures + runs YOLO continuously.
  Camera        thin wrapper — exposes read() returning cached state.
"""

import threading
import time

import cv2
from ultralytics import YOLO

from config import (
    CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS,
    YOLO_MODEL, YOLO_CONFIDENCE, YOLO_DEVICE,
)


class Detection:
    __slots__ = ("label", "confidence", "position", "bbox")

    def __init__(self, label: str, confidence: float, position: str, bbox: tuple):
        self.label      = label
        self.confidence = confidence
        self.position   = position   # "left" | "center" | "right"
        self.bbox       = bbox       # (x1, y1, x2, y2)

    def __repr__(self):
        return f"{self.label}({self.confidence:.2f})@{self.position}"


class Camera:
    """
    Single camera owner — opens /dev/video0 once, captures in a background
    thread, and serves the latest frame + YOLO detections to any caller.

    Usage:
        cam = Camera()
        cam.start()
        frame, detections = cam.read()   # non-blocking, always returns latest
        cam.release()
    """

    def __init__(self):
        self._cap = cv2.VideoCapture(CAMERA_INDEX)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self._cap.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)
        # Use V4L2 backend and request MJPEG from the sensor to save USB bandwidth
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        if not self._cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera {CAMERA_INDEX}. "
                "Check: ls /dev/video* — update CAMERA_INDEX in config.py"
            )

        print(f"[Camera] Opened /dev/video{CAMERA_INDEX} "
              f"({int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})")

        self._model = YOLO(YOLO_MODEL)

        # Shared state — written by capture thread, read by everyone else
        self._lock       = threading.Lock()
        self._frame      = None
        self._detections: list[Detection] = []

        self._running = False
        self._thread: threading.Thread | None = None

    # ── Public ────────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the background capture + inference thread."""
        self._running = True
        self._thread  = threading.Thread(
            target=self._loop, daemon=True, name="camera"
        )
        self._thread.start()
        # Wait until the first frame is available before returning
        deadline = time.monotonic() + 5.0
        while self._running and time.monotonic() < deadline:
            with self._lock:
                if self._frame is not None:
                    break
            time.sleep(0.05)
        print("[Camera] Ready")

    def read(self) -> tuple:
        """
        Non-blocking. Returns (frame_bgr, detections) from the latest capture.
        Safe to call from any thread simultaneously.
        """
        with self._lock:
            return self._frame, list(self._detections)

    def release(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        self._cap.release()
        print("[Camera] Released")

    # ── Background thread — the only place the camera is ever touched ─────────

    def _loop(self) -> None:
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            results = self._model(
                frame,
                conf=YOLO_CONFIDENCE,
                device=YOLO_DEVICE,
                verbose=False,
            )[0]

            detections: list[Detection] = []
            for box in results.boxes:
                cls_id      = int(box.cls[0])
                label       = results.names[cls_id]
                conf        = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx          = (x1 + x2) // 2
                if cx < CAMERA_WIDTH // 3:
                    pos = "left"
                elif cx > 2 * CAMERA_WIDTH // 3:
                    pos = "right"
                else:
                    pos = "center"
                detections.append(Detection(label, conf, pos, (x1, y1, x2, y2)))

            with self._lock:
                self._frame      = frame
                self._detections = detections
