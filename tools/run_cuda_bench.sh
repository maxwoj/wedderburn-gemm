#!/usr/bin/env bash
# wedderburn-gemm — One-Command NVIDIA Cloud GPU Build, Parity & Benchmark Runner
# Tested syntax for Google Colab (T4/L4/A100), GCP Spot VM (L4/A100/H100), or local Linux NVIDIA.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "[ERROR] nvcc not found. Run this script on an NVIDIA CUDA machine (see docs/CLOUD_NVIDIA_GOOGLE_GUIDE.md)."
  exit 1
fi

ARCH_FLAG="-arch=native"
if command -v nvidia-smi >/dev/null 2>&1; then
  CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  if [[ -n "$CAP" ]]; then
    ARCH_FLAG="-arch=sm_${CAP}"
  fi
fi

CXX_BIN="${CXX:-g++}"
mkdir -p build

echo "=== [1/4] Building zero-dependency C++20 wedderburn-gemm compiler (${CXX_BIN}) ==="
"${CXX_BIN}" -std=c++20 -O3 -Wall -Wextra -Werror -o build/wb_compile src/wb_compile.cpp

echo "=== [2/4] Generating portable CUDA + cuBLAS kernels -> build/gen_cuda/ ==="
./build/wb_compile build/gen_cuda --all --with-radical --cuda

echo "=== [3/4] Compiling tests/test_cuda_parity.cu (nvcc ${ARCH_FLAG}) ==="
nvcc -O3 -std=c++20 "${ARCH_FLAG}" tests/test_cuda_parity.cu -lcublas -o build/test_cuda_parity

echo "=== [4/4] Running full NVIDIA parity, C4-POLAR, Roofline & CirnoMars K=4 benchmarks ==="
./build/test_cuda_parity
