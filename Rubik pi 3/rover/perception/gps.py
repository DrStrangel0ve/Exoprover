"""
GPS reader — NMEA serial (u-blox Neo-6M / Neo-8M or any NMEA-0183 module).

When GPS_ENABLED = False in config.py, position is estimated by projecting the
dead-reckoning (x, y) offset from SpatialMemory onto the HOME_LAT/LON anchor.
This means the Leaflet map works immediately, even without hardware.

Wiring (3.3 V logic — check your board's GPIO voltage tolerance):
  Module VCC  → 3.3 V or 5 V (check module datasheet)
  Module GND  → GND
  Module TX   → Pi UART RX (e.g. /dev/ttyUSB0 pin 2 if using a USB adapter)
  Module RX   → Pi UART TX (optional — only needed to send config commands)

Usage:
    gps = GPS()
    gps.start()
    lat, lon, fix = gps.position   # thread-safe
    gps.stop()
"""

import math
import threading
import time

from config import GPS_ENABLED, GPS_PORT, GPS_BAUD, HOME_LAT, HOME_LON

# Earth radius for coordinate projection
_R_EARTH_M = 6_371_000.0


class GPS:
    def __init__(self):
        self._lat:    float = HOME_LAT
        self._lon:    float = HOME_LON
        self._fix:    bool  = False
        self._lock    = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

    # ── Public ────────────────────────────────────────────────────────────────

    @property
    def position(self) -> tuple[float, float, bool]:
        """Returns (latitude, longitude, has_fix). Thread-safe."""
        with self._lock:
            return self._lat, self._lon, self._fix

    def update_from_deadreckoning(self, x_m: float, y_m: float) -> None:
        """
        Project dead-reckoning (x, y) offset in metres onto the HOME_LAT/LON
        anchor.  Called from the main loop when GPS_ENABLED=False (or no fix).

        Coordinate convention matches SpatialMemory:
          x increases eastward, y increases northward.
        """
        dlat = (y_m / _R_EARTH_M) * (180.0 / math.pi)
        dlon = (x_m / (_R_EARTH_M * math.cos(math.radians(HOME_LAT)))) * (180.0 / math.pi)
        with self._lock:
            self._lat = HOME_LAT + dlat
            self._lon = HOME_LON + dlon
            self._fix = False   # dead-reckoning, not a real GPS fix

    def start(self) -> None:
        if not GPS_ENABLED:
            return
        self._running = True
        self._thread  = threading.Thread(
            target=self._read_loop, daemon=True, name="gps-reader"
        )
        self._thread.start()
        print(f"[GPS] Reading NMEA from {GPS_PORT} @ {GPS_BAUD} baud")

    def stop(self) -> None:
        self._running = False

    # ── NMEA serial reader ────────────────────────────────────────────────────

    def _read_loop(self) -> None:
        try:
            import serial
        except ImportError:
            print("[GPS] pyserial not installed — run: pip install pyserial")
            return

        while self._running:
            try:
                with serial.Serial(GPS_PORT, GPS_BAUD, timeout=2) as ser:
                    print(f"[GPS] Serial port {GPS_PORT} opened")
                    while self._running:
                        line = ser.readline().decode("ascii", errors="replace").strip()
                        self._parse_nmea(line)

            except Exception as exc:
                print(f"[GPS] Serial error: {exc} — retrying in 3 s")
                time.sleep(3)

    def _parse_nmea(self, sentence: str) -> None:
        """Parse $GPRMC or $GNRMC sentences (most common from u-blox modules)."""
        try:
            if not sentence.startswith("$"):
                return
            # Validate checksum
            if "*" in sentence:
                data, chk = sentence[1:].rsplit("*", 1)
                calc = 0
                for c in data:
                    calc ^= ord(c)
                if calc != int(chk, 16):
                    return

            parts = sentence.split(",")
            tag   = parts[0][1:]   # strip leading $

            # $GPRMC / $GNRMC — Recommended Minimum Specific GPS Data
            if tag in ("GPRMC", "GNRMC"):
                status = parts[2]   # A = active, V = void
                if status != "A":
                    with self._lock:
                        self._fix = False
                    return

                lat_raw, lat_dir = parts[3], parts[4]
                lon_raw, lon_dir = parts[5], parts[6]

                lat = _nmea_to_decimal(lat_raw, lat_dir)
                lon = _nmea_to_decimal(lon_raw, lon_dir)

                with self._lock:
                    self._lat = lat
                    self._lon = lon
                    self._fix = True

            # $GPGGA / $GNGGA — also carries lat/lon + fix quality
            elif tag in ("GPGGA", "GNGGA"):
                fix_quality = int(parts[6]) if parts[6] else 0
                if fix_quality == 0:
                    with self._lock:
                        self._fix = False
                    return

                lat = _nmea_to_decimal(parts[2], parts[3])
                lon = _nmea_to_decimal(parts[4], parts[5])

                with self._lock:
                    self._lat = lat
                    self._lon = lon
                    self._fix = True

        except (IndexError, ValueError):
            pass   # malformed sentence — ignore silently


def _nmea_to_decimal(raw: str, direction: str) -> float:
    """Convert NMEA ddmm.mmmm or dddmm.mmmm to decimal degrees."""
    if not raw:
        return 0.0
    dot = raw.index(".")
    degrees = float(raw[:dot - 2])
    minutes = float(raw[dot - 2:])
    decimal = degrees + minutes / 60.0
    if direction in ("S", "W"):
        decimal = -decimal
    return decimal


# ── Utility used by navigator and dashboard ───────────────────────────────────

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Returns distance in metres between two lat/lon points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi       = math.radians(lat2 - lat1)
    dlam       = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return _R_EARTH_M * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def bearing_to(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Returns the initial bearing in degrees (0 = north, 90 = east) from
    point 1 to point 2.
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    x    = math.sin(dlam) * math.cos(phi2)
    y    = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return (math.degrees(math.atan2(x, y)) + 360) % 360
