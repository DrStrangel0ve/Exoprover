"""
HC-SR04 ultrasonic distance sensor via libgpiod (gpiod v2).

Wiring:
  VCC  → 5V
  GND  → GND
  TRIG → GPIO line ULTRASONIC_TRIG_LINE
  ECHO → GPIO line ULTRASONIC_ECHO_LINE  (3.3 V logic; use a voltage divider if
          the Rubik Pi 3 GPIOs are 1.8 V tolerant only — check your board docs)

Find GPIO line numbers:
  gpioinfo /dev/gpiochip0
"""

import time

import gpiod
from gpiod.line import Direction, Value

from config import GPIO_CHIP, ULTRASONIC_TRIG_LINE, ULTRASONIC_ECHO_LINE


_ECHO_TIMEOUT_S = 0.03   # 30 ms ≈ 5 m max range; anything farther returns -1


class UltrasonicSensor:
    def __init__(self):
        self._trig = ULTRASONIC_TRIG_LINE
        self._echo = ULTRASONIC_ECHO_LINE
        self._req = gpiod.request_lines(
            GPIO_CHIP,
            consumer="rover-sonar",
            config={
                self._trig: gpiod.LineSettings(
                    direction=Direction.OUTPUT,
                    output_value=Value.INACTIVE,
                ),
                self._echo: gpiod.LineSettings(direction=Direction.INPUT),
            },
        )

    def read_cm(self) -> float:
        """
        Returns distance in centimetres.
        Returns -1.0 on timeout (nothing in range, or wiring issue).
        Note: Linux scheduling jitter gives ±2–5 cm error, which is fine for
        obstacle avoidance at 20–40 cm thresholds.
        """
        req   = self._req
        trig  = self._trig
        echo  = self._echo

        # 10 µs trigger pulse
        req.set_value(trig, Value.ACTIVE)
        time.sleep(0.00001)
        req.set_value(trig, Value.INACTIVE)

        deadline = time.monotonic() + _ECHO_TIMEOUT_S

        # Wait for ECHO to go HIGH
        while req.get_value(echo) == Value.INACTIVE:
            if time.monotonic() > deadline:
                return -1.0
        t_start = time.monotonic()

        # Wait for ECHO to go LOW
        while req.get_value(echo) == Value.ACTIVE:
            if time.monotonic() > deadline:
                return -1.0
        t_end = time.monotonic()

        distance_cm = ((t_end - t_start) * 34_300.0) / 2.0
        return round(distance_cm, 1)

    def close(self):
        self._req.release()
