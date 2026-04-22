#!/usr/bin/env python3
"""
camera_service.py — Dedicated camera capture + analysis service.

Opens the camera ONCE and serves frames to all consumers:

  In-process API (from camera_service import CameraService)
    cam.latest_frame()        → raw BGR ndarray (no annotation)
    cam.latest_depth_frame()  → TURBO depth-colourised BGR ndarray
    cam.latest_boxes()        → list of detection dicts
    cam.orientation_deg       → float (accumulated yaw offset) | None
    cam.motion_direction      → 'forward' | 'backward' | 'turning_left' |
                                'turning_right' | 'stationary' | 'unknown'
    cam.snapshot_jpeg()       → bytes (JPEG)
    cam.depth_jpeg()          → bytes (JPEG)

  HTTP (default port 8081 — expose via ngrok for external viewers)
    GET /stream          MJPEG live feed with detection overlays
    GET /snapshot        Single JPEG frame (raw)
    GET /depth_snapshot  Depth-colourised JPEG
    GET /state           JSON: orientation_deg, motion_dir, boxes

Depth estimation
  Monocular pseudo-depth from two complementary signals:
    1. Edge density — high-frequency content is typically nearer.
    2. Vertical ramp — bottom of frame is nearer for a ground-level camera.
  Blended and colourised with TURBO: blue = far, red/yellow = near.

Orientation estimation
  Sparse Lucas-Kanade optical flow (Shi-Tomasi corners) gives a per-frame
  yaw delta.  Bounding-box scale shifts act as a secondary correction nudge.
  Accumulated value resets to 0 on every start() call.

Usage
-----
    cam = CameraService(index=0, port=8081)
    cam.start()
    ...
    frame = cam.latest_frame()
    cam.stop()
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np

try:
    from ultralytics import YOLO as _YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False

# ── Optical-flow tunables ─────────────────────────────────────────────────────
_OF_MAX_CORNERS = 80
_OF_QUALITY     = 0.01
_OF_MIN_DIST    = 7
_OF_WIN         = (15, 15)
_OF_LEVELS      = 2
_REDETECT_EVERY = 10        # refresh corners every N frames

# ── Depth tunables ────────────────────────────────────────────────────────────
_DEPTH_BLUR_K   = 5         # GaussianBlur kernel for preprocessing

_JPEG_Q         = 75        # JPEG quality for all served images


class CameraService:
    """
    Single camera owner: captures frames, runs analysis in a background
    thread, and exposes results via an in-process API and an HTTP server.

    All public methods are thread-safe.
    """

    def __init__(
        self,
        index:      int = 0,
        port:       int = 8081,
        width:      int = 640,
        height:     int = 480,
        fps:        int = 30,
        yolo_model: str = "yolo11n.pt",
    ) -> None:
        self._index  = index
        self._port   = port
        self._width  = width
        self._height = height
        self._fps    = fps

        self._cap: cv2.VideoCapture | None = None

        # Optional YOLO detection (graceful fallback if not installed)
        self._model = None
        if _YOLO_AVAILABLE:
            try:
                self._model = _YOLO(yolo_model)
                print(f"[CameraService] YOLO loaded: {yolo_model}")
            except Exception as exc:
                print(f"[CameraService] YOLO load failed: {exc} — detection disabled")
        else:
            print("[CameraService] ultralytics not installed — YOLO detection disabled")

        # ── Shared state (all guarded by self._lock) ──────────────────────────
        self._lock       = threading.Lock()
        self._frame_bgr  = None
        self._depth_bgr  = None
        self._boxes: list[dict] = []
        self._ori_deg: float | None = None
        self._motion_dir = "unknown"

        # ── Optical-flow state (capture thread only; no lock needed) ──────────
        self._prev_gray     = None
        self._prev_pts      = None
        self._frame_cnt     = 0
        self._heading_accum = 0.0

        self._running = False
        self._capture_thread: threading.Thread    | None = None
        self._server:         ThreadingHTTPServer | None = None
        self._server_thread:  threading.Thread    | None = None

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Open the camera and start capture + HTTP threads."""
        self._cap = cv2.VideoCapture(self._index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS,          self._fps)
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        if not self._cap.isOpened():
            raise RuntimeError(
                f"[CameraService] Cannot open camera index {self._index}"
            )

        # Reset flow state for fresh run
        self._heading_accum = 0.0
        self._prev_gray     = None
        self._prev_pts      = None
        self._frame_cnt     = 0
        self._running       = True

        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="cam-capture"
        )
        self._capture_thread.start()

        # Wait for first frame (max 5 s)
        for _ in range(100):
            with self._lock:
                if self._frame_bgr is not None:
                    break
            time.sleep(0.05)

        # Start HTTP server
        _svc = self

        class _H(BaseHTTPRequestHandler):
            def do_GET(self):
                _svc._handle_get(self)

            def log_message(self, *_):
                pass

        self._server = ThreadingHTTPServer(("0.0.0.0", self._port), _H)
        self._server_thread = threading.Thread(
            target=self._server.serve_forever, daemon=True, name="cam-http"
        )
        self._server_thread.start()
        print(
            f"[CameraService] Ready — "
            f"stream: http://0.0.0.0:{self._port}/stream  "
            f"depth: http://0.0.0.0:{self._port}/depth_snapshot"
        )

    def stop(self) -> None:
        """Stop capture and HTTP server, release camera."""
        self._running = False
        if self._server:
            self._server.shutdown()
        if self._cap:
            self._cap.release()

    def latest_frame(self) -> np.ndarray | None:
        """Return a copy of the latest raw BGR frame (None if not ready)."""
        with self._lock:
            return self._frame_bgr.copy() if self._frame_bgr is not None else None

    def latest_depth_frame(self) -> np.ndarray | None:
        """Return a copy of the latest TURBO depth-colourised frame."""
        with self._lock:
            return self._depth_bgr.copy() if self._depth_bgr is not None else None

    def latest_boxes(self) -> list[dict]:
        """Return the latest detection bounding boxes."""
        with self._lock:
            return list(self._boxes)

    @property
    def orientation_deg(self) -> float | None:
        """Accumulated heading-offset estimate in degrees since start(), or None."""
        with self._lock:
            return self._ori_deg

    @property
    def motion_direction(self) -> str:
        """
        Instantaneous motion direction inferred from optical flow:
        'forward' | 'backward' | 'turning_left' | 'turning_right' |
        'stationary' | 'unknown'
        """
        with self._lock:
            return self._motion_dir

    def snapshot_jpeg(self) -> bytes | None:
        """Encode the latest raw frame as JPEG bytes."""
        frame = self.latest_frame()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_Q])
        return buf.tobytes() if ok else None

    def depth_jpeg(self) -> bytes | None:
        """Encode the latest depth-colourised frame as JPEG bytes."""
        depth = self.latest_depth_frame()
        if depth is None:
            return None
        ok, buf = cv2.imencode(".jpg", depth, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_Q])
        return buf.tobytes() if ok else None

    # ── Capture + analysis loop ───────────────────────────────────────────────

    def _capture_loop(self) -> None:
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            self._frame_cnt += 1
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = self._run_detection(frame)
            depth = self._compute_depth(frame, boxes)
            ori, motion = self._compute_flow(gray, boxes)

            with self._lock:
                self._frame_bgr  = frame
                self._depth_bgr  = depth
                self._boxes      = boxes
                self._ori_deg    = ori
                self._motion_dir = motion

            self._prev_gray = gray

    def _run_detection(self, frame: np.ndarray) -> list[dict]:
        if self._model is None:
            return []
        try:
            results = self._model(frame, conf=0.4, verbose=False)[0]
            out = []
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                label = results.names[int(box.cls[0])]
                conf  = float(box.conf[0])
                area  = (x2 - x1) * (y2 - y1)
                out.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "label": label, "conf": conf, "area": area,
                })
            return out
        except Exception:
            return []

    def _compute_depth(self, frame: np.ndarray, boxes: list[dict]) -> np.ndarray:
        """
        Monocular pseudo-depth:
          1. Edge-density  — more edges = typically nearer.
          2. Vertical ramp — bottom of frame = nearer (ground-plane assumption).
        Blend 60 % ramp + 40 % edge, then apply TURBO colourmap.
        """
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (_DEPTH_BLUR_K, _DEPTH_BLUR_K), 0)

        # Edge-density channel
        lap  = cv2.Laplacian(blur, cv2.CV_64F)
        edge = np.abs(lap)
        edge = cv2.GaussianBlur(edge, (21, 21), 0)

        # Vertical-ramp channel: 0 at top, 255 at bottom
        h, w = frame.shape[:2]
        ramp = np.tile(
            np.linspace(0, 255, h, dtype=np.float32).reshape(h, 1), (1, w)
        )

        combined = 0.6 * ramp + 0.4 * edge
        combined = cv2.normalize(combined, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        # Invert so nearer = higher value = warm in TURBO
        combined = 255 - combined
        colored  = cv2.applyColorMap(combined, cv2.COLORMAP_TURBO)

        # Overlay detection boxes on the depth view
        for b in boxes:
            cv2.rectangle(
                colored, (b["x1"], b["y1"]), (b["x2"], b["y2"]),
                (255, 255, 255), 1,
            )
            cv2.putText(
                colored, b["label"],
                (b["x1"], max(b["y1"] - 3, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
            )
        return colored

    def _compute_flow(
        self, gray: np.ndarray, boxes: list[dict]
    ) -> tuple[float | None, str]:
        """
        Sparse Lucas-Kanade optical flow → camera yaw offset + motion class.

        Heading offset
          Rightward image-motion (+avg_x) means the rover is turning right
          → accumulate positive degrees.
          Scale factor: ~0.05 deg per pixel/frame (empirical, calibrate on rover).

        Bounding-box refinement
          Large off-centre objects nudge the accumulated heading toward them
          (secondary signal, weight ≤ 0.3 deg per frame).

        Returns (accumulated_heading_offset_deg | None, motion_str).
        """
        if self._prev_gray is None:
            self._prev_pts = self._detect_corners(gray)
            return None, "unknown"

        # Periodically refresh corner set
        if (
            self._prev_pts is None
            or len(self._prev_pts) < 10
            or self._frame_cnt % _REDETECT_EVERY == 0
        ):
            self._prev_pts = self._detect_corners(self._prev_gray)

        if self._prev_pts is None or len(self._prev_pts) < 5:
            return self._heading_accum, self._motion_dir

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._prev_pts, None,
            winSize=_OF_WIN, maxLevel=_OF_LEVELS,
        )
        if next_pts is None:
            return self._heading_accum, self._motion_dir

        ok        = status.ravel() == 1
        good_prev = self._prev_pts[ok]
        good_next = next_pts[ok]

        if len(good_prev) < 5:
            self._prev_pts = None
            return self._heading_accum, self._motion_dir

        self._prev_pts = good_next.reshape(-1, 1, 2)

        good_prev = good_prev.reshape(-1, 2)
        good_next = good_next.reshape(-1, 2)
        flow  = good_next - good_prev            # shape (N, 2)
        avg_x = float(flow[:, 0].mean())         # +ve → rightward in image
        avg_y = float(flow[:, 1].mean())         # +ve → downward in image
        mag   = float(np.linalg.norm(flow, axis=1).mean())

        # ── Motion classification ─────────────────────────────────────────────
        if mag < 0.4:
            motion = "stationary"
        elif abs(avg_x) > abs(avg_y) * 1.5:
            motion = "turning_right" if avg_x > 0 else "turning_left"
        elif avg_y < -0.3:
            motion = "forward"    # image content moves up → rover moves forward
        elif avg_y > 0.3:
            motion = "backward"
        else:
            motion = "forward" if mag > 0.8 else "stationary"

        # ── Heading accumulation ──────────────────────────────────────────────
        yaw_delta = avg_x * 0.05
        self._heading_accum = (self._heading_accum + yaw_delta) % 360

        # ── Bounding-box scale refinement ─────────────────────────────────────
        total_px = gray.shape[0] * gray.shape[1]
        w2 = gray.shape[1] / 2.0
        for b in boxes:
            if b["area"] / total_px < 0.04:
                continue
            cx    = (b["x1"] + b["x2"]) / 2.0
            nudge = (cx - w2) / w2 * 0.3   # ≤ 0.3 deg per frame
            self._heading_accum = (self._heading_accum + nudge) % 360

        return self._heading_accum, motion

    def _detect_corners(self, gray: np.ndarray):
        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=_OF_MAX_CORNERS,
            qualityLevel=_OF_QUALITY,
            minDistance=_OF_MIN_DIST,
        )

    # ── HTTP handler ──────────────────────────────────────────────────────────

    def _handle_get(self, req: BaseHTTPRequestHandler) -> None:
        path = urlparse(req.path).path

        if path == "/stream":
            req.send_response(200)
            req.send_header(
                "Content-Type", "multipart/x-mixed-replace; boundary=frame"
            )
            req.end_headers()
            while self._running:
                frame = self.latest_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue
                # Annotate with detection boxes for external stream viewers
                for b in self.latest_boxes():
                    cv2.rectangle(
                        frame, (b["x1"], b["y1"]), (b["x2"], b["y2"]),
                        (0, 200, 80), 2,
                    )
                    cv2.putText(
                        frame,
                        f"{b['label']} {b['conf']:.2f}",
                        (b["x1"], max(b["y1"] - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 80), 1,
                    )
                ok, buf = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_Q]
                )
                if not ok:
                    continue
                try:
                    req.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                        + buf.tobytes()
                        + b"\r\n"
                    )
                except (BrokenPipeError, ConnectionResetError):
                    break
                time.sleep(1 / 20)

        elif path == "/snapshot":
            jpg = self.snapshot_jpeg()
            if jpg is None:
                req.send_error(503, "No frame yet")
                return
            req.send_response(200)
            req.send_header("Content-Type", "image/jpeg")
            req.send_header("Content-Length", str(len(jpg)))
            req.end_headers()
            req.wfile.write(jpg)

        elif path == "/depth_snapshot":
            jpg = self.depth_jpeg()
            if jpg is None:
                req.send_error(503, "No frame yet")
                return
            req.send_response(200)
            req.send_header("Content-Type", "image/jpeg")
            req.send_header("Content-Length", str(len(jpg)))
            req.end_headers()
            req.wfile.write(jpg)

        elif path == "/state":
            with self._lock:
                data = {
                    "orientation_deg": self._ori_deg,
                    "motion_dir":      self._motion_dir,
                    "boxes":           self._boxes,
                }
            body = json.dumps(data).encode()
            req.send_response(200)
            req.send_header("Content-Type", "application/json")
            req.send_header("Content-Length", str(len(body)))
            req.end_headers()
            req.wfile.write(body)

        else:
            req.send_error(404)

if __name__ == "__main__":
    import signal
    cam = CameraService(index=0, port=8081)
    cam.start()
    print("Camera service running. Ctrl+C to stop.")
    signal.signal(signal.SIGINT, lambda *_: cam.stop())
    signal.pause()