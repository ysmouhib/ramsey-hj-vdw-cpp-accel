#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/4] Configuring & Building Release C++20 ==="
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4

echo ""
echo "=== [2/4] Running Full C++20 Unit & Tamper-Rejection Suite ==="
ctest --test-dir build --output-on-failure -V

echo ""
echo "=== [3/4] Running Master Zero-Float Verifier (33 DRUP+LRAT + SOS + 33 Lean 4 Theorems) ==="
python3 -B verify_all.py

echo ""
echo "=== [4/4] Running Self-Contained Python / Scalar vs C++20 Speedup Benchmarks ==="
python3 -B benchmarks/compare_vs_python.py
