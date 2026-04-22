"""
Differential-drive motor controller.

Wiring (L298N example)
-----------------------
  Left wheel:   IN1 → MOTOR_LEFT_IN1,  IN2 → MOTOR_LEFT_IN2,  ENA → 5 V (full speed)
  Right wheel:  IN3 → MOTOR_RIGHT_IN1, IN4 → MOTOR_RIGHT_IN2, ENB → 5 V (full speed)

Speed control
-------------
For variable speed, connect ENA/ENB to PWM-capable GPIO pins and use a PWM
library (e.g. pigpio or /sys/class/pwm).  For a first bring-up, tying ENA/ENB
directly to 5 V gives full speed only, which is fine.

Enabling
--------
Set MOTORS_ENABLED = True in config.py once the wheels are physically wired.
Until then the controller logs every command instead of touching GPIO.
"""

from config import (
    MOTORS_ENABLED,
    GPIO_CHIP,
    MOTOR_LEFT_IN1, MOTOR_LEFT_IN2,
    MOTOR_RIGHT_IN1, MOTOR_RIGHT_IN2,
)

if MOTORS_ENABLED:
    import gpiod
    from gpiod.line import Direction, Value


class MotorController:
    def __init__(self):
        self._enabled = MOTORS_ENABLED
        if self._enabled:
            _all_lines = (
                MOTOR_LEFT_IN1, MOTOR_LEFT_IN2,
                MOTOR_RIGHT_IN1, MOTOR_RIGHT_IN2,
            )
            self._req = gpiod.request_lines(
                GPIO_CHIP,
                consumer="rover-motors",
                config={
                    line: gpiod.LineSettings(
                        direction=Direction.OUTPUT,
                        output_value=Value.INACTIVE,
                    )
                    for line in _all_lines
                },
            )
            print("[Motors] GPIO ready")
        else:
            print("[Motors] Simulation mode — no GPIO writes (MOTORS_ENABLED=False)")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _drive(self, l1: bool, l2: bool, r1: bool, r2: bool) -> None:
        if not self._enabled:
            return
        v, i = Value.ACTIVE, Value.INACTIVE
        self._req.set_values({
            MOTOR_LEFT_IN1:  v if l1 else i,
            MOTOR_LEFT_IN2:  v if l2 else i,
            MOTOR_RIGHT_IN1: v if r1 else i,
            MOTOR_RIGHT_IN2: v if r2 else i,
        })

    # ── Public commands ───────────────────────────────────────────────────────

    def stop(self) -> None:
        self._drive(False, False, False, False)
        if not self._enabled:
            print("[Motors] STOP")

    def forward(self) -> None:
        self._drive(True, False, True, False)
        if not self._enabled:
            print("[Motors] FORWARD")

    def backward(self) -> None:
        self._drive(False, True, False, True)
        if not self._enabled:
            print("[Motors] BACKWARD")

    def turn_left(self) -> None:
        """Spin counter-clockwise in place."""
        self._drive(False, True, True, False)
        if not self._enabled:
            print("[Motors] TURN_LEFT")

    def turn_right(self) -> None:
        """Spin clockwise in place."""
        self._drive(True, False, False, True)
        if not self._enabled:
            print("[Motors] TURN_RIGHT")

    def close(self) -> None:
        self.stop()
        if self._enabled and hasattr(self, "_req"):
            self._req.release()
