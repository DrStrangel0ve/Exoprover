#!/usr/bin/env python3
# ── rover/map_drive.py ───────────────────────────────────────────────────────
# Interactive map navigation + live camera stream.
#
# Architecture
# ─────────────
#   CameraService (camera_service.py, port 8081)
#     • Owns /dev/video* — single capture thread.
#     • Serves MJPEG stream, snapshots, depth view via HTTP.
#     • Computes optical-flow orientation + motion direction.
#     • Expose to external viewers via:  ngrok http 8081
#
#   map_drive.py (this file, port 8080)
#     • Map dashboard — click to set GPS waypoint.
#     • Drive loop — reactive obstacle avoidance + GPS navigation.
#     • BlockedPathMemory — remembers tried-and-failed directions so the
#       rover automatically picks the next best path.
#     • Gemma obstacle assessment — when the ultrasonic triggers, a depth
#       image + camera frame are sent to Gemma (llama-server).  If Gemma
#       replies CONTINUE the rover drives through for GEMMA_CONTINUE_S s.
#
# Streams
#   Dashboard:  http://10.10.10.90:8080
#   Camera svc: http://10.10.10.90:8081/stream   (share this URL via ngrok)
#   Depth view: http://10.10.10.90:8081/depth_snapshot
#
# Usage:
#   # Terminal 1: start llama-server on port 9090
#   ./llama.cpp/bin/llama-server -m models/gemma-4-E2B-it-Q4_K_M.gguf \
#       --device GPU -ngl 99 --host 0.0.0.0 --port 9090
#
#   # Terminal 2: run the rover
#   sudo /home/ubuntu/AutonomousTrackingFunctionality/venv/bin/python3 map_drive.py

import base64
import cv2
import sys
import os
import time
import signal
import math
import json
import requests
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from threading import Thread, Lock
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(__file__))

from camera_service import CameraService
from gps.reader import GPSReader
from gps.navigator import get_bearing, get_distance_meters
from motors.controller import MotorController
from vision.ultrasonic  import UltrasonicSensor
from config import (
    LOOP_HZ, CAMERA_INDEX,
    ULTRASONIC_HARD_STOP_CM, ULTRASONIC_WARN_CM,
    DRIVE_SPEED_FULL, DRIVE_SPEED_SLOW,
)

PORT = 8080

# ── Tunable constants ─────────────────────────────────────────────────────────
FORWARD_MPS            = 0.25
SLOW_MPS               = 0.12
TURN_DPS               = 110.0
ARRIVE_M               = 0.35
HEADING_TOL            = 12
TRAIL_STEP             = 0.15
CRUISE_SERVO_ANGLE     = 90
ADAPTIVE_SWEEP_ANGLES  = [45, 90, 135]
FRONT_SAMPLE_S         = 0.12
SCAN_SETTLE_S          = 0.18
AVOID_BACKUP_S         = 0.35
AVOID_TURN_S           = 0.45
TURN_PREFERENCE_CM     = 12.0
THRESHOLD_MIN_CM       = 5
THRESHOLD_MAX_CM       = 120
THRESHOLD_GAP_CM       = 5

# ── Gemma / LLM ───────────────────────────────────────────────────────────────
# llama-server must be running on port 9090 (separate from this dashboard's 8080)
# Start: ./llama.cpp/bin/llama-server -m models/gemma-4-E2B-it-Q4_K_M.gguf \
#            --device GPU -ngl 99 --host 0.0.0.0 --port 9090
GEMMA_SERVER_HOST  = "http://localhost:9090"
GEMMA_TIMEOUT_S    = 15       # max wait for one Gemma response
GEMMA_CONTINUE_S   = 2.5     # how long to honour a "CONTINUE" decision
GEMMA_COOLDOWN_S   = 6.0     # minimum seconds between Gemma queries

# ── Camera service ────────────────────────────────────────────────────────────
CAM_SERVICE_PORT   = 8081    # expose this port via ngrok for external stream

# ── Shared nav state ──────────────────────────────────────────────────────────
nav = {
    'x': 0.0, 'y': 0.0,
    'heading': 0.0,
    'heading_valid': False,
    'lat': None,
    'lon': None,
    'target_lat': None,
    'target_lon': None,
    'target_x': None,
    'target_y': None,
    'dist_to_target': None,
    'us_dist': None,
    'us_hard_stop_cm': ULTRASONIC_HARD_STOP_CM,
    'us_warn_cm': ULTRASONIC_WARN_CM,
    'servo_angle': 90,
    'sweep': {45: None, 90: None, 135: None},
    'decision': 'IDLE',
    'trail': [],
    # ── camera-derived ────────────────────────────────────────────────────────
    'orientation_deg': None,
    'motion_dir': 'unknown',
    # ── Gemma ─────────────────────────────────────────────────────────────────
    'gemma_reason': '',
    # ── path intelligence ─────────────────────────────────────────────────────
    'blocked_paths': 0,
}
nav_lock = Lock()
_running = True
_sweep_pause = False

# ── Module-level singletons (set in main()) ───────────────────────────────────
_cam: CameraService | None = None
_blocked_memory = None       # BlockedPathMemory instance

# ── Gemma state (shared between drive loop and callback thread) ───────────────
_gemma_state = {
    'override_until': 0.0,   # monotonic timestamp
    'last_query_t':   0.0,
    'active':         False,
}
_gemma_lock = Lock()


# ── Blocked-path memory ───────────────────────────────────────────────────────

class BlockedPathMemory:
    """
    Remembers (grid_cell, heading_bucket) combinations where the rover
    encountered a persistent obstacle and could not proceed.

    Grid cells: CELL_SIZE_M × CELL_SIZE_M.
    Heading buckets: 8 directions at 45° intervals (0 = N, 1 = NE, …).
    A direction is BLOCKED after MAX_ATTEMPTS failures and automatically
    expires after EXPIRY_S seconds (map is dynamic, not permanent).

    Usage
    -----
        mem.record_blocked(x, y, heading)         # called on avoidance
        mem.is_blocked(x, y, heading)             # True → skip this direction
        turn = mem.best_turn(x, y, heading, pref) # 'left' | 'right' | 'backward'
    """

    CELL_SIZE_M = 0.50
    MAX_ATTEMPTS = 4
    EXPIRY_S = 45.0

    def __init__(self) -> None:
        # key: (cell_x, cell_y, bucket) → (attempts, last_monotonic_ts)
        self._data: dict[tuple, tuple[int, float]] = {}
        self._lock = Lock()

    def record_blocked(self, x: float, y: float, heading_deg: float) -> None:
        """Call when an obstacle prevents forward movement from (x, y)."""
        key = (*self._cell(x, y), self._bucket(heading_deg))
        with self._lock:
            attempts, _ = self._data.get(key, (0, 0.0))
            self._data[key] = (attempts + 1, time.monotonic())

    def is_blocked(self, x: float, y: float, heading_deg: float) -> bool:
        """True if this direction from this grid cell is known-blocked."""
        key = (*self._cell(x, y), self._bucket(heading_deg))
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return False
            attempts, ts = entry
            if time.monotonic() - ts > self.EXPIRY_S:
                del self._data[key]
                return False
            return attempts >= self.MAX_ATTEMPTS

    def best_turn(
        self, x: float, y: float, heading_deg: float, preferred: str | None = None
    ) -> str:
        """
        Return 'left', 'right', or 'backward' — the direction least likely
        to be blocked.  Falls back to preferred or 'left' if all blocked.
        """
        left_h  = (heading_deg - 45) % 360
        right_h = (heading_deg + 45) % 360
        back_h  = (heading_deg + 180) % 360

        left_blocked  = self.is_blocked(x, y, left_h)
        right_blocked = self.is_blocked(x, y, right_h)
        back_blocked  = self.is_blocked(x, y, back_h)

        if preferred == "left"  and not left_blocked:
            return "left"
        if preferred == "right" and not right_blocked:
            return "right"
        if not left_blocked:
            return "left"
        if not right_blocked:
            return "right"
        if not back_blocked:
            return "backward"
        # All directions tried — prefer the requested one (memory may be stale)
        return preferred or "left"

    def count_blocked(self) -> int:
        with self._lock:
            self._purge_expired()
            return len(self._data)

    # ── Private ───────────────────────────────────────────────────────────────

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        return (
            int(math.floor(x / self.CELL_SIZE_M)),
            int(math.floor(y / self.CELL_SIZE_M)),
        )

    def _bucket(self, heading_deg: float) -> int:
        return int((heading_deg + 22.5) / 45) % 8

    def _purge_expired(self) -> None:
        now = time.monotonic()
        expired = [k for k, (_, ts) in self._data.items()
                   if now - ts > self.EXPIRY_S]
        for k in expired:
            del self._data[k]


# ── Gemma obstacle query ──────────────────────────────────────────────────────

_OBSTACLE_SYSTEM = (
    "You are the obstacle-assessment brain of a small autonomous rover.\n"
    "You receive a raw camera image and a depth-colourised image of the scene ahead.\n"
    "The depth image uses TURBO colourmap: blue = far away, red/yellow = very near.\n"
    "An ultrasonic sensor gives the measured forward distance.\n\n"
    "Decide whether the rover can safely drive forward without stopping to turn.\n"
    "  CONTINUE — obstacle is passable: a low bump, shadow, floor texture, very small object.\n"
    "  AVOID    — genuine blocker: wall, kerb, step, large object.\n\n"
    "Reply with EXACTLY one line:\n"
    "DECISION: <CONTINUE|AVOID> | REASON: <one short sentence>"
)


def _query_gemma_obstacle(
    frame_bgr,
    depth_bgr,
    dist_cm: float,
    callback,
) -> None:
    """
    Thread target.  Queries Gemma via llama-server (OpenAI vision API).
    Calls callback(decision: str, reason: str) when done.
    decision ∈ {'CONTINUE', 'AVOID'}.
    Never raises — all errors are caught and reported as AVOID.
    """
    try:
        payload = {
            "model": "gemma-4-e2b",
            "messages": [
                {"role": "system", "content": _OBSTACLE_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Ultrasonic distance ahead: {dist_cm:.1f} cm.\n"
                        "Should I continue forward or stop and avoid?"
                    ),
                },
            ],
            "max_tokens":  60,
            "temperature": 0.1,
        }
        resp = requests.post(
            f"{GEMMA_SERVER_HOST}/v1/chat/completions",
            json=payload,
            timeout=GEMMA_TIMEOUT_S,
        )
        resp.raise_for_status()
        text  = resp.json()["choices"][0]["message"]["content"].strip()
        upper = text.upper()
        print(f"[Gemma] {text}")

        decision = "CONTINUE" if "CONTINUE" in upper else "AVOID"
        reason   = text
        if "| REASON:" in upper:
            reason = text[upper.index("| REASON:") + 9:].strip()

        callback(decision, reason)

    except Exception as exc:
        is_conn_err = "Connection refused" in str(exc) or "Max retries" in str(exc)
        if is_conn_err:
            print("[Gemma] Server not available — skipping (start llama-server on port 9090)")
        else:
            print(f"[Gemma] Query error: {exc}")
        with _gemma_lock:
            _gemma_state["last_query_t"] = time.monotonic() + (55.0 if is_conn_err else 0.0)
            _gemma_state["active"] = False
        # Don't call callback on connection error — just silently skip
        if not is_conn_err:
            callback("AVOID", f"query error: {exc}")


def _fire_gemma_query(dist_cm: float) -> None:
    """
    Non-blocking.  Fires a Gemma obstacle query in a daemon thread if:
      • no query is already in flight, AND
      • cooldown has elapsed since the last query.
    """
    now = time.monotonic()
    with _gemma_lock:
        if (
            _gemma_state["active"]
            or now - _gemma_state["last_query_t"] < GEMMA_COOLDOWN_S
        ):
            return

    # Grab frames outside the lock to avoid holding it during I/O
    frame = _cam.latest_frame()       if _cam else None
    depth = _cam.latest_depth_frame() if _cam else None
    if frame is None or depth is None:
        return

    with _gemma_lock:
        # Double-check after acquiring lock
        if _gemma_state["active"]:
            return
        _gemma_state["active"]       = True
        _gemma_state["last_query_t"] = time.monotonic()

    def _cb(decision, reason):
        with _gemma_lock:
            if decision == "CONTINUE":
                _gemma_state["override_until"] = (
                    time.monotonic() + GEMMA_CONTINUE_S
                )
            _gemma_state["active"] = False
        with nav_lock:
            nav["gemma_reason"] = f"[{decision}] {reason}"

    Thread(
        target=_query_gemma_obstacle,
        args=(frame, depth, dist_cm, _cb),
        daemon=True,
        name="gemma-query",
    ).start()


# ── Helpers ───────────────────────────────────────────────────────────────────

class _NullMotorController:
    def send_command(self, *_a, **_k): pass
    def stop(self): pass
    def close(self): pass
    def drive_backward(self): pass
    def turn_left(self): pass
    def turn_right(self): pass
    def drive_forward(self, _speed=0): pass


class _NullUltrasonicSensor:
    def read_cm(self): return None
    def close(self): pass


def _bearing(x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    return math.degrees(math.atan2(dx, dy)) % 360


def _heading_error(current, target):
    return (target - current + 180) % 360 - 180


def _add_trail(x, y):
    trail = nav['trail']
    if trail:
        lx, ly = trail[-1]
        if math.hypot(x - lx, y - ly) < TRAIL_STEP:
            return
    trail.append((x, y))
    if len(trail) > 500:
        trail.pop(0)


def _latlon_offset_m(lat1, lon1, lat2, lon2):
    mean_lat = math.radians((lat1 + lat2) / 2.0)
    north_m  = (lat2 - lat1) * 111320.0
    east_m   = (lon2 - lon1) * 111320.0 * math.cos(mean_lat)
    return east_m, north_m


def _sync_target_from_gps_locked():
    if None in (nav['lat'], nav['lon'], nav['target_lat'], nav['target_lon']):
        return
    east_m, north_m = _latlon_offset_m(
        nav['lat'], nav['lon'],
        nav['target_lat'], nav['target_lon'],
    )
    nav['target_x'] = nav['x'] + east_m
    nav['target_y'] = nav['y'] + north_m


def _bearing_from_latlon(lat1, lon1, lat2, lon2):
    east_m, north_m = _latlon_offset_m(lat1, lon1, lat2, lon2)
    return math.degrees(math.atan2(east_m, north_m)) % 360


# ── Ultrasonic helpers ────────────────────────────────────────────────────────

def _normalize_thresholds(hard_stop_cm, warn_cm):
    hard_stop = int(round(float(hard_stop_cm)))
    warn      = int(round(float(warn_cm)))
    hard_stop = max(THRESHOLD_MIN_CM, min(THRESHOLD_MAX_CM - THRESHOLD_GAP_CM, hard_stop))
    warn      = max(hard_stop + THRESHOLD_GAP_CM, min(THRESHOLD_MAX_CM, warn))
    hard_stop = min(hard_stop, warn - THRESHOLD_GAP_CM)
    return hard_stop, warn


def _clearance_value(dist):
    return -1.0 if dist is None else float(dist)


def _set_servo_angle(motors, angle, settle_s=0.0):
    angle = int(max(0, min(180, angle)))
    with nav_lock:
        current = nav['servo_angle']
    if current != angle:
        motors.send_command(f"V{angle}")
        with nav_lock:
            nav['servo_angle'] = angle
    if settle_s > 0:
        time.sleep(settle_s)


def _choose_turn_direction(readings, preferred_turn=None):
    left_clear  = _clearance_value(readings.get(45))
    right_clear = _clearance_value(readings.get(135))
    if preferred_turn == 'left'  and left_clear  >= right_clear - TURN_PREFERENCE_CM:
        return 'left'
    if preferred_turn == 'right' and right_clear >= left_clear  - TURN_PREFERENCE_CM:
        return 'right'
    return 'left' if left_clear >= right_clear else 'right'


def _adaptive_scan(motors, sonar):
    global _sweep_pause
    _sweep_pause = True
    readings = {}
    try:
        for angle in ADAPTIVE_SWEEP_ANGLES:
            _set_servo_angle(motors, angle, SCAN_SETTLE_S)
            dist = sonar.read_cm()
            readings[angle] = dist
            with nav_lock:
                nav['sweep'][angle] = dist
                if angle == CRUISE_SERVO_ANGLE:
                    nav['us_dist'] = dist
        _set_servo_angle(motors, CRUISE_SERVO_ANGLE, SCAN_SETTLE_S)
        with nav_lock:
            nav['servo_angle'] = CRUISE_SERVO_ANGLE
        return readings
    finally:
        _sweep_pause = False


# ── Ultrasonic cruise thread ──────────────────────────────────────────────────

def _sweep_loop(motors, sonar):
    global _running, _sweep_pause
    _set_servo_angle(motors, CRUISE_SERVO_ANGLE, SCAN_SETTLE_S)
    while _running:
        if _sweep_pause:
            time.sleep(0.05)
            continue
        _set_servo_angle(motors, CRUISE_SERVO_ANGLE)
        dist = sonar.read_cm()
        with nav_lock:
            nav['sweep'][CRUISE_SERVO_ANGLE] = dist
            nav['servo_angle'] = CRUISE_SERVO_ANGLE
            nav['us_dist'] = dist
        time.sleep(FRONT_SAMPLE_S)


# ── GPS thread ────────────────────────────────────────────────────────────────

def _gps_loop(gps):
    global _running
    prev_fix = None
    while _running:
        if gps.update():
            lat, lon = gps.get_position()
            with nav_lock:
                if prev_fix is not None:
                    prev_lat, prev_lon = prev_fix
                    east_m, north_m = _latlon_offset_m(prev_lat, prev_lon, lat, lon)
                    if math.hypot(east_m, north_m) >= 0.75:
                        nav['heading'] = _bearing_from_latlon(
                            prev_lat, prev_lon, lat, lon
                        )
                        nav['heading_valid'] = True
                nav['lat'] = lat
                nav['lon'] = lon
                _sync_target_from_gps_locked()
            prev_fix = (lat, lon)
        time.sleep(0.15)


# ── HTTP handler ──────────────────────────────────────────────────────────────

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Rover Map</title>
<style>
:root{
  --bg:#f4f1e8;
  --panel:#fffdf8;
  --line:#d8d1c0;
  --text:#1f2a2e;
  --muted:#66747a;
  --accent:#0f766e;
  --warn:#b45309;
  --alert:#b91c1c;
}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{
  font-family:"Avenir Next","Segoe UI",sans-serif;
  background:
    radial-gradient(circle at top left, rgba(15,118,110,0.10), transparent 34%),
    linear-gradient(180deg, #f7f3ea, #efe7d9);
  color:var(--text);
}
.page{
  min-height:100%;
  display:grid;
  grid-template-rows:auto auto 1fr auto;
  gap:12px;
  padding:12px;
}
.topbar,.stats,.panel,.footer{
  background:var(--panel);
  border:1px solid var(--line);
  border-radius:18px;
}
.topbar{
  display:flex;
  justify-content:space-between;
  align-items:center;
  padding:14px 18px;
}
.title{font-size:24px;font-weight:700}
.subtitle{color:var(--muted);font-size:14px}
.pill{
  border:1px solid #b8d0ca;
  border-radius:999px;
  padding:8px 12px;
  font:600 12px "Menlo","SFMono-Regular",monospace;
  color:var(--accent);
  background:#eef8f6;
}
.stats{
  display:grid;
  grid-template-columns:repeat(6,minmax(120px,1fr));
  gap:0;
  overflow:hidden;
}
.stat{padding:14px 16px;border-right:1px solid var(--line)}
.stat:last-child{border-right:none}
.label{
  color:var(--muted);
  font:600 11px "Menlo","SFMono-Regular",monospace;
  text-transform:uppercase;
  letter-spacing:0.05em;
}
.value{margin-top:6px;font-size:22px;font-weight:700}
.board{
  display:grid;
  grid-template-columns:minmax(480px,1.2fr) minmax(360px,1fr);
  gap:12px;
  min-height:0;
}
.panel{min-height:0;display:flex;flex-direction:column;overflow:hidden}
.panel-head{
  display:flex;
  justify-content:space-between;
  align-items:center;
  padding:14px 16px;
  border-bottom:1px solid var(--line);
}
.panel-title{font-size:15px;font-weight:700;text-transform:uppercase;letter-spacing:0.04em}
.panel-note{color:var(--muted);font:500 12px "Menlo","SFMono-Regular",monospace}
.map-wrap,.camera-wrap{padding:14px;min-height:0;flex:1}
#map{
  position:relative;
  width:100%;height:100%;min-height:420px;
  border:1px solid var(--line);border-radius:14px;overflow:hidden;
  background:
    linear-gradient(0deg,rgba(255,255,255,0.15) 1px,transparent 1px),
    linear-gradient(90deg,rgba(255,255,255,0.15) 1px,transparent 1px),
    #dce8d6;
  background-size:64px 64px,64px 64px,auto;
  cursor:crosshair;user-select:none;touch-action:manipulation;
}
#map-tiles{position:absolute;inset:0}
.tile{position:absolute;width:256px;height:256px;pointer-events:none}
.map-status{
  position:absolute;left:12px;top:12px;z-index:5;
  padding:6px 10px;border-radius:999px;
  background:rgba(255,253,248,0.92);border:1px solid rgba(31,42,46,0.12);
  color:var(--muted);font:600 11px "Menlo","SFMono-Regular",monospace;
}
.map-crosshair{position:absolute;left:50%;top:50%;width:18px;height:18px;transform:translate(-50%,-50%);z-index:4;pointer-events:none}
.map-crosshair::before,.map-crosshair::after{content:"";position:absolute;background:rgba(15,118,110,0.35)}
.map-crosshair::before{left:8px;top:0;width:2px;height:18px}
.map-crosshair::after{left:0;top:8px;width:18px;height:2px}
.pin{position:absolute;z-index:6;pointer-events:none}
#rover-pin{
  width:18px;height:18px;margin-left:-9px;margin-top:-9px;
  border-radius:50%;background:#14b8a6;border:3px solid #0f766e;
  box-shadow:0 0 0 3px rgba(255,255,255,0.7);
}
#target-pin{
  width:20px;height:20px;margin-left:-10px;margin-top:-20px;
  background:#c2410c;border-radius:50% 50% 50% 0;transform:rotate(-45deg);
  box-shadow:0 2px 8px rgba(0,0,0,0.22);
}
#target-pin::after{
  content:"";position:absolute;left:5px;top:5px;
  width:10px;height:10px;border-radius:50%;background:#fff7ed;
}
.camera-stack{display:flex;flex-direction:column;gap:10px;height:100%}
#camimg{
  width:100%;height:100%;min-height:380px;object-fit:cover;
  border:1px solid var(--line);border-radius:14px;background:#111;
}
.camera-msg{color:var(--muted);font:500 11px "Menlo","SFMono-Regular",monospace}
.actions{
  display:flex;flex-wrap:wrap;gap:10px;align-items:center;
  padding:0 14px 14px;
}
.tuner{
  display:grid;gap:8px;min-width:min(100%,320px);
  padding:12px 14px;border:1px solid var(--line);border-radius:14px;background:#f7f4ec;
}
.tuner-head{display:flex;justify-content:space-between;gap:10px;align-items:center}
.tuner-title{font:700 12px "Menlo","SFMono-Regular",monospace;text-transform:uppercase;letter-spacing:0.04em}
.tuner-status{color:var(--muted);font:500 11px "Menlo","SFMono-Regular",monospace}
.slider-block{display:grid;gap:5px}
.slider-label{display:flex;justify-content:space-between;gap:10px;align-items:center;color:var(--muted);font:600 11px "Menlo","SFMono-Regular",monospace}
.slider-label strong{color:var(--text)}
.slider{width:100%;accent-color:var(--accent)}
.btn{border:none;border-radius:12px;padding:10px 14px;background:var(--accent);color:#fff;font:600 13px "Menlo","SFMono-Regular",monospace;cursor:pointer}
.btn.alt{background:#e9ece8;color:#334045}
.hint{color:var(--muted);font:500 12px "Menlo","SFMono-Regular",monospace}
.footer{padding:12px 16px;color:var(--muted);font:500 12px "Menlo","SFMono-Regular",monospace;overflow:auto}
.compass-wrap{display:flex;align-items:center;gap:8px;margin-top:4px}
.gemma-text{margin-top:6px;font-size:11px;color:var(--muted);min-height:36px;line-height:1.4;word-break:break-word}
@media(max-width:1100px){
  .stats{grid-template-columns:repeat(3,minmax(120px,1fr))}
  .board{grid-template-columns:1fr}
  #map,#camimg{min-height:320px}
}
</style>
</head>
<body>
<div class="page">
  <div class="topbar">
    <div>
      <div class="title">Rover Dashboard</div>
      <div class="subtitle">Tap map to set target &nbsp;&bull;&nbsp; Camera service: :8081/stream (ngrok)</div>
    </div>
    <div class="pill" id="conn">LINK: CONNECTING</div>
  </div>

  <div class="stats">
    <div class="stat">
      <div class="label">Rover GPS</div>
      <div class="value" id="gps-val">Waiting...</div>
    </div>
    <div class="stat">
      <div class="label">Target</div>
      <div class="value" id="target-val">Not set</div>
    </div>
    <div class="stat">
      <div class="label">Decision</div>
      <div class="value" id="decision-val">IDLE</div>
    </div>
    <div class="stat">
      <div class="label">Obstacle</div>
      <div class="value" id="us-val">N/A</div>
    </div>
    <div class="stat">
      <div class="label">Orientation</div>
      <div class="compass-wrap">
        <svg id="compass-svg" viewBox="0 0 44 44" width="44" height="44" style="flex-shrink:0">
          <circle cx="22" cy="22" r="20" fill="none" stroke="#b8c0b8" stroke-width="1.5"/>
          <text x="22" y="9"  text-anchor="middle" fill="#66747a" font-size="6.5" font-family="monospace">N</text>
          <text x="22" y="39" text-anchor="middle" fill="#66747a" font-size="6.5" font-family="monospace">S</text>
          <text x="7"  y="26" text-anchor="middle" fill="#66747a" font-size="6.5" font-family="monospace">W</text>
          <text x="37" y="26" text-anchor="middle" fill="#66747a" font-size="6.5" font-family="monospace">E</text>
          <polygon id="compass-needle" points="22,6 24.5,22 22,24 19.5,22"
                   fill="#0f766e" transform="rotate(0,22,22)"/>
        </svg>
        <div class="value" id="ori-deg" style="font-size:20px">--\xc2\xb0</div>
      </div>
      <div class="label" id="motion-label" style="margin-top:3px">motion: --</div>
    </div>
    <div class="stat">
      <div class="label">Gemma</div>
      <div class="gemma-text" id="gemma-reason">--</div>
      <div class="label" id="blocked-label" style="margin-top:4px">0 blocked paths</div>
    </div>
  </div>

  <div class="board">
    <section class="panel">
      <div class="panel-head">
        <div class="panel-title">Map</div>
        <div class="panel-note">Self-contained click map</div>
      </div>
      <div class="map-wrap">
        <div id="map">
          <div id="map-tiles"></div>
          <div id="rover-pin" class="pin" hidden></div>
          <div id="target-pin" class="pin" hidden></div>
          <div class="map-crosshair"></div>
          <div class="map-status" id="map-status">Waiting for GPS fix...</div>
        </div>
      </div>
      <div class="actions">
        <button class="btn" onclick="centerOnRover()">Center Rover</button>
        <button class="btn" onclick="zoomIn()">Zoom In</button>
        <button class="btn alt" onclick="zoomOut()">Zoom Out</button>
        <button class="btn alt" onclick="clearTarget()">Clear Target</button>
        <div class="tuner">
          <div class="tuner-head">
            <div class="tuner-title">Ultrasonic Thresholds</div>
            <div class="tuner-status" id="threshold-status">Live</div>
          </div>
          <div class="slider-block">
            <div class="slider-label">
              <span>Hard Stop</span>
              <strong id="hard-stop-value">15 cm</strong>
            </div>
            <input id="hard-stop-slider" class="slider" type="range" min="5" max="115" step="1" value="15" />
          </div>
          <div class="slider-block">
            <div class="slider-label">
              <span>Warn / Slow</span>
              <strong id="warn-value">35 cm</strong>
            </div>
            <input id="warn-slider" class="slider" type="range" min="10" max="120" step="1" value="35" />
          </div>
          <span class="hint">Slides update the rover live. Warn stays at least 5 cm above hard stop.</span>
        </div>
        <span class="hint" id="clickinfo">Tap map to set a target</span>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <div class="panel-title">Camera</div>
        <div class="panel-note" id="cam-port-note">Live &bull; depth at :8081/depth_snapshot</div>
      </div>
      <div class="camera-wrap">
        <div class="camera-stack">
          <img id="camimg" src="/stream" alt="Rover camera stream" />
          <div class="camera-msg" id="cam-msg">
            Dashboard stream: /stream &nbsp;&bull;&nbsp;
            External (ngrok target): :8081/stream
          </div>
        </div>
      </div>
    </section>
  </div>

  <div class="footer" id="status">Waiting for rover state...</div>
</div>

<script>
const TILE_SIZE = 256;
const defaultCenter = {lat: 40.4281, lon: -86.9162};
const mapEl = document.getElementById('map');
const tilesEl = document.getElementById('map-tiles');
const roverPin = document.getElementById('rover-pin');
const targetPin = document.getElementById('target-pin');
const mapStatus = document.getElementById('map-status');
const hardStopSlider = document.getElementById('hard-stop-slider');
const warnSlider = document.getElementById('warn-slider');
const hardStopValue = document.getElementById('hard-stop-value');
const warnValue = document.getElementById('warn-value');
const thresholdStatus = document.getElementById('threshold-status');
const THRESHOLD_MIN = 5, THRESHOLD_MAX = 120, THRESHOLD_GAP = 5;

let hasCentered = false, tileWarned = false;
let mapView = {centerLat: defaultCenter.lat, centerLon: defaultCenter.lon, zoom: 19};
let thresholdCooldownUntil = 0, thresholdSendTimer = null;
let rover = {
  lat:null, lon:null, target_lat:null, target_lon:null,
  heading:0, heading_valid:false, decision:'IDLE',
  us_dist:null, us_hard_stop_cm:15, us_warn_cm:35,
  x:0, y:0, dist_to_target:null,
  orientation_deg:null, motion_dir:'unknown',
  gemma_reason:'', blocked_paths:0
};

const decisionColors = {
  IDLE:'#64748b', NAVIGATE:'#0f766e', SLOW:'#b45309',
  TURN:'#2563eb', STOP:'#b91c1c', ARRIVED:'#0f766e',
  UI_ONLY:'#a16207', WAIT_GPS:'#a16207',
  GEMMA_CONT:'#7c3aed'
};

function clamp(v,min,max){return Math.max(min,Math.min(max,v))}
function tileCount(z){return 2**z}
function worldSize(z){return TILE_SIZE*tileCount(z)}

function normalizeThresholds(hardStop,warn){
  hardStop=clamp(Math.round(hardStop),THRESHOLD_MIN,THRESHOLD_MAX-THRESHOLD_GAP);
  warn=clamp(Math.round(warn),hardStop+THRESHOLD_GAP,THRESHOLD_MAX);
  hardStop=Math.min(hardStop,warn-THRESHOLD_GAP);
  return{hardStop,warn};
}
function paintThresholdValues(hardStop,warn){
  hardStopValue.textContent=`${hardStop} cm`;
  warnValue.textContent=`${warn} cm`;
}
function syncThresholdControlsFromState(){
  const{hardStop,warn}=normalizeThresholds(rover.us_hard_stop_cm,rover.us_warn_cm);
  hardStopSlider.value=hardStop; warnSlider.value=warn;
  paintThresholdValues(hardStop,warn);
}
async function sendThresholds(hardStop,warn){
  await fetch('/thresholds',{
    method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({hard_stop_cm:hardStop,warn_cm:warn})
  });
}
function queueThresholdUpdate(){
  const values=normalizeThresholds(Number(hardStopSlider.value),Number(warnSlider.value));
  hardStopSlider.value=values.hardStop; warnSlider.value=values.warn;
  paintThresholdValues(values.hardStop,values.warn);
  thresholdStatus.textContent='Updating...';
  thresholdCooldownUntil=Date.now()+600;
  if(thresholdSendTimer) clearTimeout(thresholdSendTimer);
  thresholdSendTimer=setTimeout(async()=>{
    try{
      await sendThresholds(values.hardStop,values.warn);
      rover.us_hard_stop_cm=values.hardStop; rover.us_warn_cm=values.warn;
      thresholdStatus.textContent='Live';
    }catch{thresholdStatus.textContent='Retrying'}
  },80);
}

function latLonToWorld(lat,lon,zoom){
  const scale=worldSize(zoom);
  const sinLat=Math.sin(lat*Math.PI/180);
  return{
    x:((lon+180)/360)*scale,
    y:(0.5-Math.log((1+sinLat)/(1-sinLat))/(4*Math.PI))*scale
  };
}
function worldToLatLon(x,y,zoom){
  const scale=worldSize(zoom);
  const lon=(x/scale)*360-180;
  const n=Math.PI-2*Math.PI*y/scale;
  return{lat:180/Math.PI*Math.atan(Math.sinh(n)),lon};
}
function wrappedTileX(x,zoom){const c=tileCount(zoom);return((x%c)+c)%c}
function getViewport(){
  const rect=mapEl.getBoundingClientRect();
  const center=latLonToWorld(mapView.centerLat,mapView.centerLon,mapView.zoom);
  return{rect,left:center.x-rect.width/2,top:center.y-rect.height/2};
}
function renderTiles(){
  const{rect,left,top}=getViewport();
  if(!rect.width||!rect.height) return;
  const zoom=mapView.zoom,maxTileY=tileCount(zoom)-1;
  const x0=Math.floor(left/TILE_SIZE),x1=Math.floor((left+rect.width)/TILE_SIZE);
  const y0=Math.floor(top/TILE_SIZE), y1=Math.floor((top+rect.height)/TILE_SIZE);
  const frag=document.createDocumentFragment();
  for(let tx=x0;tx<=x1;tx++){
    for(let ty=y0;ty<=y1;ty++){
      if(ty<0||ty>maxTileY) continue;
      const img=document.createElement('img');
      img.className='tile'; img.alt=''; img.draggable=false;
      img.src=`https://tile.openstreetmap.org/${zoom}/${wrappedTileX(tx,zoom)}/${ty}.png`;
      img.style.left=`${Math.round(tx*TILE_SIZE-left)}px`;
      img.style.top=`${Math.round(ty*TILE_SIZE-top)}px`;
      img.addEventListener('error',()=>{
        if(!tileWarned){tileWarned=true;mapStatus.textContent='Map tiles unavailable — tap-to-target still works.'}
      });
      frag.appendChild(img);
    }
  }
  tilesEl.replaceChildren(frag);
}
function placePin(el,lat,lon,anchorBottom){
  if(lat===null||lon===null){el.hidden=true;return}
  const{left,top}=getViewport();
  const point=latLonToWorld(lat,lon,mapView.zoom);
  el.hidden=false;
  el.style.left=`${point.x-left}px`;
  el.style.top=`${point.y-top}px`;
  el.style.marginTop=anchorBottom?'-20px':'-9px';
}
function renderPins(){
  placePin(roverPin,rover.lat,rover.lon,false);
  placePin(targetPin,rover.target_lat,rover.target_lon,true);
}
function renderMap(){renderTiles();renderPins()}

function fmtCoord(lat,lon){
  if(lat===null||lon===null) return 'Waiting...';
  return `${lat.toFixed(6)}, ${lon.toFixed(6)}`;
}
function fmtTarget(){
  if(rover.target_lat===null||rover.target_lon===null) return 'Not set';
  return `${rover.target_lat.toFixed(6)}, ${rover.target_lon.toFixed(6)}`;
}
function fmtDistance(){
  return rover.dist_to_target===null?'--':`${rover.dist_to_target.toFixed(1)} m`;
}
function fmtObstacle(){
  return rover.us_dist===null?'N/A':`${rover.us_dist.toFixed(0)} cm`;
}

function centerOnRover(){
  if(rover.lat!==null){mapView.centerLat=rover.lat;mapView.centerLon=rover.lon;renderMap();mapStatus.textContent='Centered on rover.'}
}
function zoomIn(){mapView.zoom=clamp(mapView.zoom+1,16,20);renderMap()}
function zoomOut(){mapView.zoom=clamp(mapView.zoom-1,16,20);renderMap()}

async function sendTarget(lat,lon){
  await fetch('/target',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({lat,lon})});
}

mapEl.addEventListener('click',async(e)=>{
  const rect=mapEl.getBoundingClientRect();
  const{left,top}=getViewport();
  const target=worldToLatLon(left+e.clientX-rect.left,top+e.clientY-rect.top,mapView.zoom);
  rover.target_lat=target.lat; rover.target_lon=target.lon;
  renderPins();
  document.getElementById('clickinfo').textContent=`Target set at ${target.lat.toFixed(6)}, ${target.lon.toFixed(6)}`;
  mapStatus.textContent='Sending target to rover...';
  try{await sendTarget(target.lat,target.lon);mapStatus.textContent='Target sent.'}
  catch{mapStatus.textContent='Failed to send target.'}
});

hardStopSlider.addEventListener('input',()=>{
  let h=Number(hardStopSlider.value),w=Number(warnSlider.value);
  if(h>w-THRESHOLD_GAP) w=h+THRESHOLD_GAP;
  const v=normalizeThresholds(h,w);
  hardStopSlider.value=v.hardStop; warnSlider.value=v.warn;
  paintThresholdValues(v.hardStop,v.warn); queueThresholdUpdate();
});
warnSlider.addEventListener('input',()=>{
  let h=Number(hardStopSlider.value),w=Number(warnSlider.value);
  if(w<h+THRESHOLD_GAP) h=w-THRESHOLD_GAP;
  const v=normalizeThresholds(h,w);
  hardStopSlider.value=v.hardStop; warnSlider.value=v.warn;
  paintThresholdValues(v.hardStop,v.warn); queueThresholdUpdate();
});

async function clearTarget(){
  await fetch('/target',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({lat:null,lon:null,x:null,y:null})});
  rover.target_lat=null; rover.target_lon=null;
  renderPins();
  document.getElementById('clickinfo').textContent='Target cleared';
  mapStatus.textContent='Target cleared.';
}

function paintState(){
  document.getElementById('gps-val').textContent=fmtCoord(rover.lat,rover.lon);
  document.getElementById('target-val').textContent=fmtTarget();
  const de=document.getElementById('decision-val');
  de.textContent=rover.decision; de.style.color=decisionColors[rover.decision]||'#1f2a2e';
  document.getElementById('us-val').textContent=fmtObstacle();

  // Orientation compass
  if(rover.orientation_deg!==null&&rover.orientation_deg!==undefined){
    document.getElementById('ori-deg').textContent=rover.orientation_deg.toFixed(0)+'\u00b0';
    document.getElementById('compass-needle').setAttribute('transform',
      'rotate('+rover.orientation_deg+',22,22)');
  }
  document.getElementById('motion-label').textContent='motion: '+(rover.motion_dir||'--');

  // Gemma + blocked paths
  document.getElementById('gemma-reason').textContent=rover.gemma_reason||'--';
  document.getElementById('blocked-label').textContent=(rover.blocked_paths||0)+' blocked paths';

  if(rover.lat!==null&&!hasCentered){
    mapView.centerLat=rover.lat; mapView.centerLon=rover.lon;
    hasCentered=true; renderMap(); mapStatus.textContent='Tap map to set target.';
  }else{renderPins()}

  if(Date.now()>thresholdCooldownUntil){syncThresholdControlsFromState();thresholdStatus.textContent='Live'}

  document.getElementById('status').textContent=
    `GPS=${fmtCoord(rover.lat,rover.lon)} | `+
    `Heading=${rover.heading.toFixed(0)}\u00b0 | `+
    `Orientation=${rover.orientation_deg!==null?rover.orientation_deg.toFixed(0)+'\u00b0':'--'} | `+
    `Motion=${rover.motion_dir} | `+
    `XY=(${rover.x.toFixed(2)}m,${rover.y.toFixed(2)}m) | `+
    `Dist=${fmtDistance()} | Obstacle=${fmtObstacle()} | `+
    `Blocked=${rover.blocked_paths} | Decision=${rover.decision}`;
}

async function poll(){
  try{
    const res=await fetch('/state');
    rover=await res.json();
    document.getElementById('conn').textContent='LINK: ONLINE';
    paintState();
  }catch{
    document.getElementById('conn').textContent='LINK: RETRYING';
    document.getElementById('status').textContent='Waiting for rover state...';
  }
  setTimeout(poll,250);
}

window.addEventListener('resize',renderMap);
document.getElementById('camimg').addEventListener('error',()=>{
  document.getElementById('cam-msg').textContent='Camera stream unavailable. Check :8080/stream or :8081/stream.';
});

renderMap(); syncThresholdControlsFromState(); poll();
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path).path

        if path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML.encode("utf-8"))

        elif path == '/state':
            with nav_lock:
                data = {
                    'lat':             nav['lat'],
                    'lon':             nav['lon'],
                    'x':               nav['x'],
                    'y':               nav['y'],
                    'heading':         nav['heading'],
                    'heading_valid':   nav['heading_valid'],
                    'target_lat':      nav['target_lat'],
                    'target_lon':      nav['target_lon'],
                    'target_x':        nav['target_x'],
                    'target_y':        nav['target_y'],
                    'dist_to_target':  nav['dist_to_target'],
                    'us_dist':         nav['us_dist'],
                    'us_hard_stop_cm': nav['us_hard_stop_cm'],
                    'us_warn_cm':      nav['us_warn_cm'],
                    'decision':        nav['decision'],
                    'trail':           nav['trail'][-200:],
                    # Camera-derived
                    'orientation_deg': nav['orientation_deg'],
                    'motion_dir':      nav['motion_dir'],
                    # Gemma
                    'gemma_reason':    nav['gemma_reason'],
                    # Path intelligence
                    'blocked_paths':   nav['blocked_paths'],
                }
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        elif path == '/stream':
            # Dashboard camera stream — frames from CameraService with drive overlays
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            while _running:
                if _cam is None:
                    time.sleep(0.05)
                    continue
                frame = _cam.latest_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue

                with nav_lock:
                    dist         = nav['us_dist']
                    decision     = nav['decision']
                    sweep        = dict(nav['sweep'])
                    angle        = nav['servo_angle']
                    tx_flag      = nav['target_x']
                    dtgt         = nav['dist_to_target']
                    hard_stop_cm = nav['us_hard_stop_cm']
                    warn_cm      = nav['us_warn_cm']
                    ori_deg      = nav['orientation_deg']
                    motion       = nav['motion_dir']

                frame = frame.copy()
                h, w  = frame.shape[:2]

                col = {
                    'STOP': (0, 0, 255), 'SLOW': (0, 165, 255),
                    'ARRIVED': (0, 255, 136), 'TURN': (0, 170, 255),
                    'IDLE': (128, 128, 128), 'WAIT_GPS': (180, 180, 0),
                    'GEMMA_CONT': (180, 0, 255),
                }.get(decision, (0, 255, 0))

                label = (
                    decision if tx_flag is None
                    else f"{decision}  {f'{dtgt:.1f}m' if dtgt else ''}"
                )
                cv2.putText(frame, label, (10, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)

                # Sweep readings top-right
                y_off = 30
                for a, lbl in [(45, 'L'), (90, 'C'), (135, 'R')]:
                    d   = sweep.get(a)
                    txt = f"{lbl}({a}): {d:.0f}cm" if d else f"{lbl}({a}): N/A"
                    ac  = (220, 220, 0) if a == angle else (140, 140, 140)
                    cv2.putText(frame, txt, (w - 195, y_off),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, ac, 1)
                    y_off += 20

                # Orientation overlay
                if ori_deg is not None:
                    cv2.putText(
                        frame,
                        f"HDG:{ori_deg:.0f}deg  {motion}",
                        (10, h - 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 0), 1,
                    )

                # Distance bar
                bx, by, bw = 10, h - 25, w - 20
                cv2.rectangle(frame, (bx, by), (bx + bw, by + 15), (50, 50, 50), -1)
                if dist is not None:
                    dc   = (0, 0, 255) if dist < hard_stop_cm else (0, 165, 255) if dist < warn_cm else (0, 255, 0)
                    frac = min(dist / 200.0, 1.0)
                    cv2.rectangle(frame, (bx, by), (bx + int(frac * bw), by + 15), dc, -1)
                    cv2.putText(frame, f"front:{dist:.0f}cm", (bx + 4, by - 3),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, dc, 1)
                    for thr, tl in [(hard_stop_cm, "STOP"), (warn_cm, "SLOW")]:
                        tx2 = bx + int((thr / 200.0) * bw)
                        cv2.line(frame, (tx2, by), (tx2, by + 15), (255, 255, 255), 1)
                        cv2.putText(frame, tl, (tx2 - 15, by - 3),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

                _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                try:
                    self.wfile.write(
                        b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                        + jpeg.tobytes() + b'\r\n'
                    )
                except BrokenPipeError:
                    break
                time.sleep(0.05)

        else:
            self.send_error(404)

    def do_POST(self):
        path   = urlparse(self.path).path
        length = int(self.headers.get('Content-Length', 0))
        body   = self.rfile.read(length)

        if path == '/target':
            try:
                data = json.loads(body)
                with nav_lock:
                    nav['target_lat'] = data.get('lat')
                    nav['target_lon'] = data.get('lon')
                    if nav['target_lat'] is None or nav['target_lon'] is None:
                        nav['target_x'] = data.get('x')
                        nav['target_y'] = data.get('y')
                        nav['target_lat'] = None
                        nav['target_lon'] = None
                    else:
                        nav['target_x'] = None
                        nav['target_y'] = None
                        _sync_target_from_gps_locked()
                        if (nav['target_x'] is not None
                                and nav['target_y'] is not None
                                and not nav['heading_valid']):
                            nav['heading'] = _bearing(
                                nav['x'], nav['y'],
                                nav['target_x'], nav['target_y'],
                            )
                            nav['heading_valid'] = True
                    if nav['target_x'] is None and nav['target_y'] is None:
                        nav['decision']       = 'IDLE'
                        nav['dist_to_target'] = None
            except Exception:
                pass
            self.send_response(200)
            self.end_headers()

        elif path == '/reset':
            with nav_lock:
                nav['x'] = 0.0; nav['y'] = 0.0
                nav['heading'] = 0.0; nav['heading_valid'] = False
                nav['trail'] = []
                _sync_target_from_gps_locked()
            self.send_response(200)
            self.end_headers()

        elif path == '/thresholds':
            try:
                data = json.loads(body)
                with nav_lock:
                    hard_stop, warn = _normalize_thresholds(
                        data.get('hard_stop_cm', nav['us_hard_stop_cm']),
                        data.get('warn_cm',      nav['us_warn_cm']),
                    )
                    nav['us_hard_stop_cm'] = hard_stop
                    nav['us_warn_cm']      = warn
            except Exception:
                pass
            self.send_response(200)
            self.end_headers()

        else:
            self.send_error(404)

    def log_message(self, fmt, *args):
        pass


# ── Drive loop ────────────────────────────────────────────────────────────────

def _drive_loop(motors, sonar):
    global _running, _sweep_pause

    interval  = 1.0 / LOOP_HZ
    last_time = time.monotonic()

    while _running:
        now = time.monotonic()
        dt  = now - last_time
        last_time = now

        # ── Update camera-derived state ───────────────────────────────────────
        if _cam is not None:
            _ori    = _cam.orientation_deg
            _motion = _cam.motion_direction
            with nav_lock:
                nav['orientation_deg'] = _ori
                nav['motion_dir']      = _motion

        if _blocked_memory is not None:
            _bp = _blocked_memory.count_blocked()
            with nav_lock:
                nav['blocked_paths'] = _bp

        # ── Read shared state ─────────────────────────────────────────────────
        with nav_lock:
            x, y          = nav['x'], nav['y']
            heading       = nav['heading']
            heading_valid = nav['heading_valid']
            lat, lon      = nav['lat'], nav['lon']
            target_lat    = nav['target_lat']
            target_lon    = nav['target_lon']
            tx            = nav['target_x']
            ty            = nav['target_y']
            front_dist    = nav['us_dist']
            hard_stop_cm  = nav['us_hard_stop_cm']
            warn_cm       = nav['us_warn_cm']

        obstacle_stop = front_dist is not None and front_dist < hard_stop_cm
        obstacle_slow = front_dist is not None and front_dist < warn_cm

        # ── No target → idle ──────────────────────────────────────────────────
        if target_lat is None and tx is None:
            motors.stop()
            with nav_lock:
                nav['decision']       = 'IDLE'
                nav['dist_to_target'] = None
            time.sleep(interval)
            continue

        # ── GPS or dead-reckoning target ──────────────────────────────────────
        if None not in (lat, lon, target_lat, target_lon):
            dist_to_target = get_distance_meters(lat, lon, target_lat, target_lon)
            bearing = get_bearing(lat, lon, target_lat, target_lon)
            with nav_lock:
                _sync_target_from_gps_locked()
                tx = nav['target_x']
                ty = nav['target_y']
        else:
            if tx is None or ty is None:
                motors.stop()
                with nav_lock:
                    nav['decision']       = 'WAIT_GPS'
                    nav['dist_to_target'] = None
                time.sleep(interval)
                continue
            dist_to_target = math.hypot(tx - x, ty - y)
            bearing = _bearing(x, y, tx, ty)

        h_error = _heading_error(heading, bearing)

        with nav_lock:
            nav['dist_to_target'] = dist_to_target
            if not heading_valid:
                nav['heading'] = bearing
                nav['heading_valid'] = True
                heading = bearing
                h_error = 0.0

        preferred_turn = None
        if h_error < -HEADING_TOL:
            preferred_turn = 'left'
        elif h_error > HEADING_TOL:
            preferred_turn = 'right'

        # ── Arrived ───────────────────────────────────────────────────────────
        if dist_to_target < ARRIVE_M:
            motors.stop()
            with nav_lock:
                nav['decision'] = 'ARRIVED'
            time.sleep(interval)
            continue

        # ── Obstacle handling ─────────────────────────────────────────────────
        if obstacle_stop or obstacle_slow:
            with nav_lock:
                nav['decision'] = 'STOP' if obstacle_stop else 'SLOW'

            # Check Gemma override: if Gemma recently said CONTINUE, drive through
            with _gemma_lock:
                override_active = time.monotonic() < _gemma_state['override_until']

            if override_active:
                motors.drive_forward(DRIVE_SPEED_SLOW)
                spd = SLOW_MPS
                with nav_lock:
                    nav['decision'] = 'GEMMA_CONT'
                    h_rad    = math.radians(nav['heading'])
                    nav['x'] += math.sin(h_rad) * spd * dt
                    nav['y'] += math.cos(h_rad) * spd * dt
                    _add_trail(nav['x'], nav['y'])
                time.sleep(interval)
                last_time = time.monotonic()
                continue

            # Fire async Gemma assessment (non-blocking, respects cooldown)
            _fire_gemma_query(front_dist if front_dist is not None else 0.0)

            # Adaptive scan to measure clearance in each direction
            readings     = _adaptive_scan(motors, sonar)
            center_dist  = readings.get(CRUISE_SERVO_ANGLE)
            center_clear = _clearance_value(center_dist)

            # Choose turn direction:
            # Use sensor-based preference, but override with blocked-path memory
            sensor_turn = _choose_turn_direction(readings, preferred_turn)
            if _blocked_memory is not None:
                sensor_heading = (heading - 45) % 360 if sensor_turn == 'left' else (heading + 45) % 360
                if _blocked_memory.is_blocked(x, y, sensor_heading):
                    # Sensor's choice is blocked — use memory's best alternative
                    turn = _blocked_memory.best_turn(x, y, heading, preferred_turn)
                else:
                    turn = sensor_turn
            else:
                turn = sensor_turn

            side_clear = _clearance_value(
                readings.get(45 if turn == 'left' else 135)
            )
            should_turn = (
                obstacle_stop
                or center_clear < hard_stop_cm
                or side_clear > center_clear + TURN_PREFERENCE_CM
                or abs(h_error) > HEADING_TOL
            )

            if should_turn:
                # Record this heading as blocked before turning away from it
                if _blocked_memory is not None:
                    _blocked_memory.record_blocked(x, y, heading)

                display_dist = front_dist if front_dist is not None else center_dist
                display_txt  = f"{display_dist:.0f}cm" if display_dist is not None else "N/A"

                if turn == 'backward':
                    # All forward paths blocked — reverse and replan
                    print(f"[Drive] All paths blocked ({display_txt}) — reversing")
                    motors.drive_backward()
                    with nav_lock:
                        h_rad = math.radians(nav['heading'])
                        back_dist = FORWARD_MPS * (AVOID_BACKUP_S + AVOID_TURN_S)
                        nav['x'] -= math.sin(h_rad) * back_dist
                        nav['y'] -= math.cos(h_rad) * back_dist
                        nav['decision'] = 'TURN'
                    time.sleep(AVOID_BACKUP_S + AVOID_TURN_S)
                    motors.stop()

                else:
                    if obstacle_stop or center_clear < hard_stop_cm:
                        print(f"[Drive] Obstacle {display_txt} — backup then turn {turn}")
                        motors.drive_backward()
                        time.sleep(AVOID_BACKUP_S)
                    else:
                        print(f"[Drive] Obstacle {display_txt} warn zone — turning {turn}")

                    if turn == 'left':
                        motors.turn_left()
                        with nav_lock:
                            nav['heading']       = (nav['heading'] - TURN_DPS * AVOID_TURN_S) % 360
                            nav['heading_valid'] = True
                            nav['decision']      = 'TURN'
                    else:
                        motors.turn_right()
                        with nav_lock:
                            nav['heading']       = (nav['heading'] + TURN_DPS * AVOID_TURN_S) % 360
                            nav['heading_valid'] = True
                            nav['decision']      = 'TURN'

                    time.sleep(AVOID_TURN_S)
                    motors.stop()

                last_time = time.monotonic()
                continue

            motors.drive_forward(DRIVE_SPEED_SLOW)
            spd = SLOW_MPS
            with nav_lock:
                nav['decision'] = 'SLOW'

        # ── Clear path: steer toward target ───────────────────────────────────
        elif abs(h_error) > HEADING_TOL:
            if h_error < 0:
                motors.turn_left()
                with nav_lock:
                    nav['heading']       = (nav['heading'] - TURN_DPS * interval) % 360
                    nav['heading_valid'] = True
                    nav['decision']      = 'TURN'
            else:
                motors.turn_right()
                with nav_lock:
                    nav['heading']       = (nav['heading'] + TURN_DPS * interval) % 360
                    nav['heading_valid'] = True
                    nav['decision']      = 'TURN'
            time.sleep(interval)
            continue

        else:
            speed = DRIVE_SPEED_SLOW if dist_to_target < 0.8 else DRIVE_SPEED_FULL
            motors.drive_forward(speed)
            spd = SLOW_MPS if dist_to_target < 0.8 else FORWARD_MPS
            with nav_lock:
                nav['decision'] = 'SLOW' if dist_to_target < 0.8 else 'NAVIGATE'

        # ── Dead-reckoning position update ────────────────────────────────────
        with nav_lock:
            h_rad    = math.radians(nav['heading'])
            nav['x'] += math.sin(h_rad) * spd * dt
            nav['y'] += math.cos(h_rad) * spd * dt
            _add_trail(nav['x'], nav['y'])

        time.sleep(interval)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global _running, _cam, _blocked_memory

    print("=== Rover Map Navigation ===")
    print(f"Dashboard:       http://10.10.10.90:{PORT}")
    print(f"Camera stream:   http://10.10.10.90:{CAM_SERVICE_PORT}/stream  (ngrok this port)")
    print(f"Depth view:      http://10.10.10.90:{CAM_SERVICE_PORT}/depth_snapshot")
    print("Click the map to send the rover to a location.")
    print("Ctrl+C to stop.\n")

    # ── Camera service (owns /dev/video*) ──────────────────────────────────────
    _cam = CameraService(index=CAMERA_INDEX, port=CAM_SERVICE_PORT)
    try:
        _cam.start()
        print(f"Camera service:  OK (port {CAM_SERVICE_PORT})")
    except Exception as exc:
        print(f"Camera service:  FAILED ({exc})")
        _cam = None

    # ── Blocked-path memory ────────────────────────────────────────────────────
    _blocked_memory = BlockedPathMemory()

    # ── Motors ─────────────────────────────────────────────────────────────────
    drive_enabled = True
    try:
        motors = MotorController()
        motors.send_command('V90')
        print(f"Motors:          OK ({motors.port})")
    except Exception as exc:
        motors = _NullMotorController()
        drive_enabled = False
        with nav_lock:
            nav['decision'] = 'UI_ONLY'
        print(f"Motors:          unavailable ({exc}) — UI-only mode")

    # ── Ultrasonic ─────────────────────────────────────────────────────────────
    try:
        sonar = UltrasonicSensor()
        print("Ultrasonic:      OK")
    except Exception as exc:
        sonar = _NullUltrasonicSensor()
        print(f"Ultrasonic:      unavailable ({exc})")

    # ── GPS ────────────────────────────────────────────────────────────────────
    try:
        gps = GPSReader()
        print("GPS:             OK")
    except Exception as exc:
        gps = None
        print(f"GPS:             unavailable ({exc})")

    # ── Start background threads ───────────────────────────────────────────────
    if drive_enabled:
        Thread(target=_sweep_loop, args=(motors, sonar), daemon=True).start()
    if gps is not None:
        Thread(target=_gps_loop, args=(gps,), daemon=True).start()

    # ── HTTP dashboard ─────────────────────────────────────────────────────────
    server = ThreadingHTTPServer(('0.0.0.0', PORT), _Handler)
    Thread(target=server.serve_forever, daemon=True).start()

    print("Ready.\n")

    def _shutdown(sig, frame):
        global _running
        _running = False

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        if drive_enabled:
            _drive_loop(motors, sonar)
        else:
            while _running:
                time.sleep(0.25)
    except Exception as exc:
        import traceback
        print("\n=== DRIVE LOOP CRASHED ===", flush=True)
        traceback.print_exc()
        print("==========================\n", flush=True)
        _running = False
    finally:
        _running = False
        try:
            motors.send_command('V90')
        except Exception:
            pass
        motors.stop()
        motors.close()
        sonar.close()
        if gps is not None:
            gps.close()
        if _cam is not None:
            _cam.stop()
        server.shutdown()
        print("\nStopped.")


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        import traceback
        print("\n=== FATAL ERROR ===", flush=True)
        traceback.print_exc()
        print("===================", flush=True)
        input("Press Enter to exit...")
    except KeyboardInterrupt:
        print("\nInterrupted.")

