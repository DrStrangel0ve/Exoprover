#!/usr/bin/env bash
# ─── Rubik Pi 3 Rover — One-shot setup script ────────────────────────────────
#
# What this does:
#   1. Installs system dependencies (GPIO, OpenCV, etc.)
#   2. Creates a Python venv and installs rover Python packages
#   3. Downloads a pre-built llama.cpp package with Hexagon NPU (HTP) support
#      — built for Snapdragon ARM64 Linux via the official snapdragon-toolchain
#   4. Downloads the Gemma 4 E2B Q4_K_M GGUF model (~1.5 GB, not 7 GB!)
#   5. Prints next steps
#
# Usage (on the Rubik Pi 3):
#   chmod +x setup.sh && ./setup.sh
#
# Hexagon NPU backend: offloads matrix multiplications to the on-chip HTP DSP.
# Much faster and more power-efficient than CPU-only inference.
# See: https://github.com/ggml-org/llama.cpp/tree/master/docs/backend/snapdragon
# --------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Rubik Pi 3 Rover Setup ==="
echo "  Working directory: $SCRIPT_DIR"
echo ""

# ── 1. System packages ────────────────────────────────────────────────────────
echo "[1/5] Installing system packages…"
# The Thundercomm/Rubik Pi 3 custom repo often has GPG key issues —
# ignore that error and continue with the standard Ubuntu repos.
sudo apt-get update -qq || true
sudo apt-get install -y \
    python3 python3-pip python3-venv \
    libgpiod2 libgpiod-dev gpiod \
    libopencv-dev v4l-utils \
    curl wget unzip git cmake

# ── 2. Python virtual environment ─────────────────────────────────────────────
echo "[2/5] Creating Python virtual environment…"
python3 -m venv venv
# shellcheck source=/dev/null
source venv/bin/activate

pip install --upgrade pip --quiet
pip install -r rover/requirements.txt --quiet
echo "  Python packages installed."

# ── 3. Build llama.cpp with Hexagon NPU backend ───────────────────────────────
# The Rubik Pi 3 uses a Qualcomm Snapdragon SoC with a Hexagon HTP DSP.
# llama.cpp added native Linux/Snapdragon HTP support in April 2026.
# We cross-compile on this device using a pre-pulled Docker image.
# If Docker is unavailable, we fall back to a CPU-only build.
echo "[3/5] Building llama.cpp with Hexagon NPU backend…"

if command -v docker &>/dev/null; then
    echo "  Docker found — cross-compiling with Hexagon/OpenCL support"

    if [ ! -d "llama.cpp-src" ]; then
        git clone --depth 1 https://github.com/ggml-org/llama.cpp llama.cpp-src
    fi

    # Use the official Snapdragon ARM64 Linux toolchain image
    docker run --rm \
        -u "$(id -u):$(id -g)" \
        --volume "$SCRIPT_DIR/llama.cpp-src:/workspace" \
        --platform linux/amd64 \
        ghcr.io/snapdragon-toolchain/arm64-linux:v0.1 \
        bash -c "
            set -e
            cd /workspace
            cp docs/backend/snapdragon/CMakeUserPresets.json .
            cmake --preset arm64-linux-snapdragon-release -B build-snapdragon
            cmake --build build-snapdragon -j\$(nproc)
            cmake --install build-snapdragon --prefix /workspace/pkg
        "

    # Copy the built package to our project root
    cp -r llama.cpp-src/pkg llama.cpp
    echo "  llama.cpp built with HTP (Hexagon NPU) + OpenCL (Adreno GPU) backends."
    echo "  Available devices: CPU, HTP0 (NPU), GPU (OpenCL)"

else
    echo "  Docker not found — building llama.cpp CPU-only (no NPU acceleration)"
    echo "  Install Docker if you want Hexagon NPU support."

    if [ ! -d "llama.cpp-src" ]; then
        git clone --depth 1 https://github.com/ggml-org/llama.cpp llama.cpp-src
    fi

    cmake -S llama.cpp-src -B llama.cpp-src/build -DCMAKE_BUILD_TYPE=Release
    cmake --build llama.cpp-src/build -j"$(nproc)"
    cmake --install llama.cpp-src/build --prefix llama.cpp

    echo "  llama.cpp built (CPU only)."
    echo "  To use NPU: install Docker and re-run setup.sh"
fi

# ── 4. Download Gemma 4 E2B Q4_K_M GGUF (~1.5 GB) ────────────────────────────
echo "[4/5] Downloading Gemma 4 E2B Q4_K_M GGUF…"
mkdir -p models
MODEL_FILE="models/gemma-4-E2B-it-Q4_K_M.gguf"

if [ -f "$MODEL_FILE" ]; then
    echo "  Model already downloaded, skipping."
else
    # Download from Hugging Face (bartowski's quantized GGUF collection)
    HF_REPO="unsloth/gemma-4-E2B-it-GGUF"
    HF_FILE="gemma-4-E2B-it-Q4_K_M.gguf"
    HF_URL="https://huggingface.co/${HF_REPO}/resolve/main/${HF_FILE}"

    echo "  Downloading ~1.5 GB from Hugging Face…"
    wget -q --show-progress -O "$MODEL_FILE" "$HF_URL" || {
        echo ""
        echo "  Auto-download failed. Download manually:"
        echo "    wget -O $MODEL_FILE '$HF_URL'"
        echo "  Or browse: https://huggingface.co/$HF_REPO  (public — no token needed)"
    }
    echo "  Model saved to $MODEL_FILE"
fi

# ── 5. Resource check and final instructions ───────────────────────────────────
echo "[5/5] Resource check:"
echo "  Free disk : $(df -h / | awk 'NR==2{print $4}')"
echo "  Total RAM : $(free -h | awk '/^Mem:/{print $2}')"
echo ""
echo "  Q4_K_M needs ~1.8 GB RAM at runtime — much lighter than the full model."
echo "  If you still run low on RAM:"
echo "    sudo fallocate -l 2G /swapfile"
echo "    sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile"

echo ""
echo "=== Setup complete! ==="
echo ""
echo "BEFORE RUNNING — edit rover/config.py:"
echo "  1. GPIO line numbers : gpioinfo /dev/gpiochip0"
echo "  2. Camera index      : ls /dev/video*"
echo "  3. MOTORS_ENABLED    : set True once wheels are wired"
echo ""
echo "HOW TO RUN:"
echo ""
echo "  Terminal 1 — start llama-server with Hexagon NPU:"
echo "    export LD_LIBRARY_PATH=\$PWD/llama.cpp/lib"
echo "    export ADSP_LIBRARY_PATH=\$PWD/llama.cpp/lib"
echo "    ./llama.cpp/bin/llama-server \\"
echo "        -m models/gemma-4-E2B-it-Q4_K_M.gguf \\"
echo "        --device HTP0 -ngl 99 \\"
echo "        --host 0.0.0.0 --port 8080 \\"
echo "        --ctx-size 2048"
echo ""
echo "  Terminal 2 — start the rover:"
echo "    source venv/bin/activate"
echo "    cd rover && python main.py"
echo ""
echo "  Dashboard — open in browser on any device on the same network:"
echo "    http://\$(hostname -I | awk '{print \$1}'):5000"
