# ─── Rubik Pi 3 Rover — Configuration ───────────────────────────────────────
# Edit values here; no other file needs changing for basic setup.

# ── GPIO ──────────────────────────────────────────────────────────────────────
# Find your chip:      ls /dev/gpiochip*
# Inspect line names:  gpioinfo /dev/gpiochip0
GPIO_CHIP = "/dev/gpiochip0"

# HC-SR04 ultrasonic sensor GPIO line numbers (NOT Raspberry Pi GPIO numbers —
# use the hardware line index shown by `gpioinfo`)
ULTRASONIC_TRIG_LINE = 23
ULTRASONIC_ECHO_LINE = 24

# L298N motor driver GPIO lines
# Left wheel:  IN1 + IN2  Right wheel: IN3 + IN4
MOTOR_LEFT_IN1  = 17
MOTOR_LEFT_IN2  = 27
MOTOR_RIGHT_IN1 = 22
MOTOR_RIGHT_IN2 = 10

# Set True only after wheels are physically wired up.
# When False the rover runs in simulation/log mode with no GPIO writes.
MOTORS_ENABLED = False

# ── Camera ────────────────────────────────────────────────────────────────────
CAMERA_INDEX  = 0      # /dev/video0
CAMERA_WIDTH  = 640
CAMERA_HEIGHT = 480
CAMERA_FPS    = 30

# ── YOLO26n ───────────────────────────────────────────────────────────────────
YOLO_MODEL      = "yolo26n.pt"   # downloaded automatically on first run
YOLO_CONFIDENCE = 0.40
YOLO_DEVICE     = "cpu"          # "cpu" or "0" for Qualcomm GPU (if Vulkan works)

# ── LLM — Gemma 4 E2B via llama-server (llama.cpp) ───────────────────────────
# llama-server runs as a separate process:
#   ./bin/llama-server -m models/gemma-4-E2B-it-Q4_K_M.gguf \
#       --device HTP0 -ngl 99 --host 0.0.0.0 --port 8080
#
# Q4_K_M uses ~1.5 GB RAM vs 7.2 GB for the fp16 version.
# HTP0 = Hexagon NPU; falls back to CPU automatically if not available.
LLAMA_SERVER_HOST  = "http://localhost:8080"
LLM_MODEL          = "gemma-4-e2b"   # name is informational only for llama-server
LLM_TIMEOUT_S      = 30              # max seconds to wait for one LLM response
LLM_CALL_INTERVAL  = 3.0            # seconds between planning calls

# GGUF model to download — Q4_K_M quantization (~1.5 GB)
# Download from: https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF
LLM_GGUF_REPO      = "unsloth/gemma-4-E2B-it-GGUF"
LLM_GGUF_FILE      = "gemma-4-E2B-it-Q4_K_M.gguf"

# ── Dashboard ─────────────────────────────────────────────────────────────────
DASHBOARD_HOST     = "0.0.0.0"   # accessible on local network
DASHBOARD_PORT     = 5000

# ── Rover behaviour ───────────────────────────────────────────────────────────
OBSTACLE_STOP_CM    = 20    # hard stop / reverse when obstacle < this
OBSTACLE_TURN_CM    = 40    # begin turning when obstacle < this
MOTOR_TURN_DURATION = 0.6   # seconds per in-place turn step

# ── Spatial memory (dead-reckoning) ──────────────────────────────────────────
# Calibrate FORWARD_SPEED_MPS once wheels are connected by measuring real travel.
FORWARD_SPEED_MPS  = 0.15   # estimated metres/second at full motor speed
MEMORY_CELL_SIZE_M = 0.30   # grid cell side length in metres

# ── GPS ───────────────────────────────────────────────────────────────────────
# Set GPS_ENABLED = True once a u-blox (or similar) NMEA module is connected.
# The module should be wired to a UART port, e.g. /dev/ttyUSB0 or /dev/ttyAMA0.
# When False, position is estimated from dead-reckoning anchored at HOME_LAT/LON.
GPS_ENABLED   = False
GPS_PORT      = "/dev/ttyUSB0"
GPS_BAUD      = 9600

# Home / anchor position in decimal degrees.
# Set this to wherever the rover starts — used as origin for dead-reckoning
# projection onto the map even before a GPS module is fitted.
HOME_LAT      = 37.7749    # example: San Francisco — change to your location
HOME_LON      = -122.4194

# ── Waypoint navigation ───────────────────────────────────────────────────────
ARRIVAL_RADIUS_M   = 2.0   # declare "arrived" when within this many metres
NAV_TURN_THRESHOLD = 15    # degrees — turn if heading error exceeds this
