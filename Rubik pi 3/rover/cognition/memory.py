"""
Spatial memory via dead reckoning.

The rover tracks an estimated (x, y) position in metres and a heading in degrees
by integrating motor commands over time.  Without wheel encoders this drifts, but
it's accurate enough over a few minutes to avoid repeating the same path.

Grid cells are MEMORY_CELL_SIZE_M × MEMORY_CELL_SIZE_M squares.  Once a cell is
visited it stays in the set — the rover will prefer directions that lead to
unvisited cells.
"""

import math
from collections import deque

from config import FORWARD_SPEED_MPS, MEMORY_CELL_SIZE_M


class Action:
    FORWARD    = "FORWARD"
    BACKWARD   = "BACKWARD"
    TURN_LEFT  = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    STOP       = "STOP"
    ALL        = [FORWARD, BACKWARD, TURN_LEFT, TURN_RIGHT, STOP]


# Degrees the rover rotates per TURN_LEFT / TURN_RIGHT action step.
_TURN_STEP_DEG = 45


class SpatialMemory:
    """
    Tracks estimated position + heading and records visited grid cells.

    Coordinate system
    -----------------
    x increases eastward, y increases northward.
    Heading 0 ° = north, 90 ° = east, 180 ° = south, 270 ° = west.
    """

    def __init__(self):
        self.x:       float = 0.0
        self.y:       float = 0.0
        self.heading: float = 0.0          # degrees

        self._visited: set[tuple[int, int]] = set()
        self._history: deque[tuple[str, float]] = deque(maxlen=50)

        self._mark_visited()               # start cell is always visited

    # ── Public ────────────────────────────────────────────────────────────────

    def record_action(self, action: str, duration_s: float) -> None:
        """
        Call this after each motor command finishes to update the position
        estimate.  duration_s is how long the command ran in seconds.
        """
        self._history.append((action, duration_s))

        if action == Action.FORWARD:
            dist = FORWARD_SPEED_MPS * duration_s
            self.x += dist * math.sin(math.radians(self.heading))
            self.y += dist * math.cos(math.radians(self.heading))

        elif action == Action.BACKWARD:
            dist = FORWARD_SPEED_MPS * duration_s
            self.x -= dist * math.sin(math.radians(self.heading))
            self.y -= dist * math.cos(math.radians(self.heading))

        elif action == Action.TURN_LEFT:
            self.heading = (self.heading - _TURN_STEP_DEG) % 360

        elif action == Action.TURN_RIGHT:
            self.heading = (self.heading + _TURN_STEP_DEG) % 360

        self._mark_visited()

    def visited_directions(self) -> dict[str, bool]:
        """
        Returns which of the four relative directions (ahead / behind / left /
        right) lead to an already-visited grid cell.  The LLM uses this to
        prefer unvisited territory.
        """
        cx, cy = self._cell(self.x, self.y)
        rad    = math.radians(self.heading)

        # Unit vectors for each relative direction in world coordinates
        dirs = {
            "ahead":  ( math.sin(rad),       math.cos(rad)),
            "behind": (-math.sin(rad),      -math.cos(rad)),
            "left":   (-math.cos(rad),       math.sin(rad)),
            "right":  ( math.cos(rad),      -math.sin(rad)),
        }

        result: dict[str, bool] = {}
        for name, (dx, dy) in dirs.items():
            target = (
                cx + int(round(dx)),
                cy + int(round(dy)),
            )
            result[name] = target in self._visited
        return result

    def position_summary(self) -> str:
        cx, cy = self._cell(self.x, self.y)
        return (
            f"Grid position: ({cx}, {cy}), "
            f"heading: {self.heading:.0f}°, "
            f"unique cells visited: {len(self._visited)}"
        )

    def recent_actions(self) -> str:
        if not self._history:
            return "none"
        tail = list(self._history)[-6:]
        return ", ".join(f"{a}({d:.1f}s)" for a, d in tail)

    # ── Private ───────────────────────────────────────────────────────────────

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        return (
            int(math.floor(x / MEMORY_CELL_SIZE_M)),
            int(math.floor(y / MEMORY_CELL_SIZE_M)),
        )

    def _mark_visited(self) -> None:
        self._visited.add(self._cell(self.x, self.y))
