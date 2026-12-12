#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${BUILD_DIR:-build}"
ENABLE_ASAN="${ENABLE_ASAN:-OFF}"
BUILD_TYPE="${BUILD_TYPE:-RelWithDebInfo}"

if [ -d ".venv" ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

PYTHON_EXEC="$(which python3 || which python)"

if [ "${ENABLE_ASAN}" = "ON" ]; then
    BUILD_PYTHON="OFF"
else
    BUILD_PYTHON="ON"
fi

echo "[LolaServe] Configuring CMake (BUILD_TYPE=${BUILD_TYPE}, ASAN=${ENABLE_ASAN}, BUILD_PYTHON=${BUILD_PYTHON})"

cmake -S . -B "${BUILD_DIR}" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DLOLASERVE_ENABLE_ASAN="${ENABLE_ASAN}" \
    -DLOLASERVE_BUILD_PYTHON="${BUILD_PYTHON}" \
    -DPython_EXECUTABLE="${PYTHON_EXEC}"

echo "[LolaServe] Building..."
cmake --build "${BUILD_DIR}" -j "$(nproc)"

if [ -f "${BUILD_DIR}/CTestTestfile.cmake" ]; then
    echo "[LolaServe] Running C++ unit tests (CTest)..."
    ctest --test-dir "${BUILD_DIR}" --output-on-failure
fi

if [ "${BUILD_PYTHON}" = "ON" ] && [ -d "python/tests" ]; then
    echo "[LolaServe] Verifying C++17 pybind11 extension & running pytest..."
    python -c "from lolaserve.core_bridge import USING_CPP_CORE; assert USING_CPP_CORE, 'Expected C++17 core!'"
    pytest -v
fi

echo "[LolaServe] Build & tests completed successfully!"
