#!/usr/bin/env bash
set -euo pipefail

echo "=========================================="
echo "  LolaServe Ubuntu Environment Setup"
echo "=========================================="

echo "[1/4] Installing C++17 toolchain & CMake/Ninja..."
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    ninja-build \
    git \
    pkg-config \
    python3-dev \
    python3-venv \
    python3-pip

echo "[2/4] Creating Python virtual environment (.venv)..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[3/4] Installing Python dependencies (editable + dev)..."
python -m pip install --upgrade pip
pip install -e ".[dev]"

echo "[4/4] Verifying toolchain & GPU..."
g++ --version | head -n 1
cmake --version | head -n 1
python --version
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "Warning: nvidia-smi not found. CPU/Roofline simulation mode will still work."
fi

echo "Done! Run 'source .venv/bin/activate' and './scripts/build_and_test.sh' to build."
