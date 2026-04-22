#!/usr/bin/env python3
"""
Rubik Pi 3 Autonomous Rover — main entry point.

Three-tier control architecture
────────────────────────────────
  FAST (10 Hz)   Ultrasonic → hard reactive safety (always wins).
  MEDIUM         Navigator  → waypoint steering when path is clear.
  SLOW (~0.3 Hz) Gemma 4 E2B via llama-server → exploration planning.

GPS / position
──────────────
  When GPS_ENABLED=True, real lat/lon from a NMEA module is used.
  Otherwise the dead-reckoning (x, y) offset is projected from HOME_LAT/LON
  so the Leaflet map works immediately without hardware.

  Set a waypoint by clicking the map at http://<pi-ip>:5000 → Map tab.

Run:
  python main.py   (after starting llama-server — see config.py)

Stop:
  Ctrl+C  (motors stop cleanly)
"""

import signal
import sys
import time

from cognition.llm        import LLMPlanner
from cognition.memory     import Action, SpatialMemory
from cognition.navigator  import Navigator
from control.motors       import MotorController
from perception.camera     import Camera
from perception.gps        import GPS
from perception.ultrasonic import UltrasonicSensor
import dashboard.app as dashboard
from config import OBSTACLE_STOP_CM, OBSTACLE_TURN_CM, MOTOR_TURN_DURATION, GPS_ENABLED


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_context(
    detections, dist_cm: float, memory: SpatialMemory, nav: Navigator,
    lat: float, lon: float
) -> str:
    """Compose the text block that the LLM receives alongside the camera frame."""
    if detections:
        obj_summary = ", ".join(f"{d.label}({d.confidence:.2f}) at {d.position}" for d in detections)
    else:
        obj_summary = "nothing detected"

    vis = memory.visited_directions()
    visited_str   = ", ".join(k for k, v in vis.items() if v) or "none"
    unvisited_str = ", ".join(k for k, v in vis.items() if not v) or "none"
    nav_line      = nav.status_text(lat, lon) if nav.has_target else "No active waypoint"

    return (
        f"Ultrasonic distance ahead: {dist_cm:.1f} cm\n"
        f"Detected objects: {obj_summary}\n"
        f"Visited directions: {visited_str}\n"
        f"Unvisited directions: {unvisited_str}\n"
        f"{memory.position_summary()}\n"
        f"Navigation: {nav_line}\n"
        f"Recent actions: {memory.recent_actions()}"
    )


def reactive_override(dist_cm: float, memory: SpatialMemory) -> str | None:
    """
    Hard safety rules that override the LLM plan.
    Returns an action string if a rule fires, else None (defer to LLM).
    """
    if dist_cm < 0:
        # Sensor timeout — treat as unknown, keep current plan
        return None

    if dist_cm < OBSTACLE_STOP_CM:
        # Too close — back up
        return Action.BACKWARD

    if dist_cm < OBSTACLE_TURN_CM:
        # Getting close — turn toward the unvisited side
        vis = memory.visited_directions()
        return Action.TURN_LEFT if not vis.get("left") else Action.TURN_RIGHT

    return None  # path clear — let LLM decide


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    camera  = Camera()
    sonar   = UltrasonicSensor()
    motors  = MotorController()
    memory  = SpatialMemory()
    planner = LLMPlanner()
    nav     = Navigator()
    gps     = GPS()

    # Clean shutdown on Ctrl+C or SIGTERM
    def shutdown(sig, frame):
        print("\n[Main] Shutting down…")
        planner.stop()
        gps.stop()
        motors.stop()
        motors.close()
        camera.release()   # stops background thread then releases /dev/video*
        sonar.close()
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    camera.start()      # opens /dev/video0 once; background thread captures + runs YOLO
    gps.start()         # no-op when GPS_ENABLED=False
    planner.start()
    dashboard.start()
    print("[Main] Rover running — press Ctrl+C to stop.\n")

    LOOP_HZ         = 10
    loop_interval   = 1.0 / LOOP_HZ

    current_action  = Action.FORWARD
    action_start    = time.monotonic()

    while True:
        t0 = time.monotonic()

        # ── Perception ────────────────────────────────────────────────────────
        frame, detections = camera.read()
        dist_cm           = sonar.read_cm()

        # ── GPS / position ────────────────────────────────────────────────────
        if GPS_ENABLED:
            cur_lat, cur_lon, gps_fix = gps.position
        else:
            gps.update_from_deadreckoning(memory.x, memory.y)
            cur_lat, cur_lon, gps_fix = gps.position

        # ── Consume any waypoint set from the dashboard map ───────────────────
        new_target = dashboard.get_target()
        if new_target:
            nav.set_target(*new_target)

        # ── Feed LLM planner (non-blocking; planner runs in background) ───────
        context_text = build_context(detections, dist_cm, memory, nav, cur_lat, cur_lon)
        if frame is not None:
            planner.update_context(frame, context_text)

        # ── Decide action (priority: reactive > navigator > LLM) ──────────────
        prev_action = current_action
        override    = reactive_override(dist_cm, memory)
        if override is not None:
            current_action = override
        elif nav.has_target:
            nav_action = nav.preferred_action(cur_lat, cur_lon, memory.heading)
            current_action = nav_action if nav_action else planner.current_action
        else:
            current_action = planner.current_action

        # ── Record completed action to memory before switching ────────────────
        now             = time.monotonic()
        action_duration = now - action_start

        if current_action != prev_action:
            # Action changed — commit the elapsed time for the previous action
            if prev_action not in (Action.STOP,):
                memory.record_action(prev_action, action_duration)
            action_start = now
        elif action_duration >= MOTOR_TURN_DURATION and current_action in (
            Action.TURN_LEFT, Action.TURN_RIGHT
        ):
            # Commit incremental turn step so heading updates even if we keep turning
            memory.record_action(current_action, action_duration)
            action_start = now

        # ── Execute ───────────────────────────────────────────────────────────
        if current_action == Action.FORWARD:
            motors.forward()
        elif current_action == Action.BACKWARD:
            motors.backward()
        elif current_action == Action.TURN_LEFT:
            motors.turn_left()
        elif current_action == Action.TURN_RIGHT:
            motors.turn_right()
        else:
            motors.stop()

        # ── Update dashboard ──────────────────────────────────────────────────
        dashboard.update(
            frame_bgr   = frame,
            detections  = detections,
            dist_cm     = dist_cm,
            action      = current_action,
            llm_reason  = planner.last_reason,
            pos_lat     = cur_lat,
            pos_lon     = cur_lon,
            heading     = memory.heading,
            gps_fix     = gps_fix,
            cells       = len(memory._visited),
            nav_status  = nav.status_text(cur_lat, cur_lon) if nav.has_target else "No waypoint set",
            nav_arrived = nav.arrived,
            target      = nav.target,
        )

        # ── Timing ────────────────────────────────────────────────────────────
        elapsed   = time.monotonic() - t0
        sleep_for = max(0.0, loop_interval - elapsed)
        time.sleep(sleep_for)


if __name__ == "__main__":
    main()
