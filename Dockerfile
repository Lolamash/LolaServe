FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml CMakeLists.txt README.md ./
COPY cpp_core ./cpp_core
COPY python ./python
COPY frontend ./frontend

RUN pip install --no-cache-dir -e ".[dev]" && \
    cmake -S . -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DLOLASERVE_BUILD_TESTS=OFF \
      -DLOLASERVE_BUILD_PYTHON=ON \
      -DPython_EXECUTABLE="$(which python)" && \
    cmake --build build -j "$(nproc)"

EXPOSE 8000
ENV LOLASERVE_RUNNER=simulated_roofline
CMD ["python", "-m", "lolaserve.cli", "--host", "0.0.0.0", "--port", "8000"]
