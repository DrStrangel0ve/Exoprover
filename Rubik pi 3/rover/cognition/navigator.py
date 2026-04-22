"""
Waypoint navigator.

Given a target (lat, lon) and the rover's current position + heading, this
module computes a preferred action to steer toward the waypoint.

The navigator does NOT override obstacle avoidance — it feeds a "preferred
direction" hint to the main loop, which is used only when the reactive layer
is idle (path clear) and the LLM plan agrees or is neutral.

Usage:
    nav = Navigator()
    nav.set_target(lat, lon)        # called from dashboard POST /set_target
    action = nav.preferred_action(cur_lat, cur_lon, heading_deg)
    dist   = nav.distance_m(cur_lat, cur_lon)
    nav.clear_target()              # called on arrival or manual cancel
"""

from perception.gps import bearing_to, haversine_distance
from config import ARRIVAL_RADIUS_M, NAV_TURN_THRESHOLD
from cognition.memory import Action


class Navigator:
    def __init__(self):
        self._target_lat: float | None = None
        self._target_lon: float | None = None
        self.arrived:     bool         = False

    # ── Public ────────────────────────────────────────────────────────────────

    def set_target(self, lat: float, lon: float) -> None:
        self._target_lat = lat
        self._target_lon = lon
        self.arrived     = False
        print(f"[Nav] Target set: ({lat:.6f}, {lon:.6f})")

    def clear_target(self) -> None:
        self._target_lat = None
        self._target_lon = None
        self.arrived     = False

    @property
    def has_target(self) -> bool:
        return self._target_lat is not None

    @property
    def target(self) -> tuple[float, float] | None:
        if self._target_lat is None:
            return None
        return self._target_lat, self._target_lon

    def distance_m(self, cur_lat: float, cur_lon: float) -> float | None:
        """Distance to target in metres, or None if no target."""
        if not self.has_target:
            return None
        return haversine_distance(cur_lat, cur_lon, self._target_lat, self._target_lon)

    def preferred_action(self, cur_lat: float, cur_lon: float, heading_deg: float) -> str | None:
        """
        Returns the preferred action to move toward the waypoint, or None if
        there is no active target.

        Logic:
          1. Arrived (within ARRIVAL_RADIUS_M) → STOP and clear target.
          2. Heading error > NAV_TURN_THRESHOLD → turn toward target.
          3. Otherwise → FORWARD.

        The main loop uses this as a soft suggestion, not a hard override.
        """
        if not self.has_target:
            return None

        dist = haversine_distance(cur_lat, cur_lon, self._target_lat, self._target_lon)

        if dist <= ARRIVAL_RADIUS_M:
            print(f"[Nav] Arrived! ({dist:.1f} m from target)")
            self.arrived = True
            self.clear_target()
            return Action.STOP

        desired_bearing   = bearing_to(cur_lat, cur_lon, self._target_lat, self._target_lon)
        heading_error     = _angle_diff(desired_bearing, heading_deg)

        if heading_error > NAV_TURN_THRESHOLD:
            return Action.TURN_RIGHT
        elif heading_error < -NAV_TURN_THRESHOLD:
            return Action.TURN_LEFT
        else:
            return Action.FORWARD

    def status_text(self, cur_lat: float, cur_lon: float) -> str:
        if not self.has_target:
            return "No waypoint set"
        dist = self.distance_m(cur_lat, cur_lon)
        return f"Navigating to ({self._target_lat:.5f}, {self._target_lon:.5f}) — {dist:.1f} m away"


def _angle_diff(target_deg: float, current_deg: float) -> float:
    """Signed shortest angular difference in degrees (range -180 to +180)."""
    diff = (target_deg - current_deg + 180) % 360 - 180
    return diff
