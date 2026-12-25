#!/usr/bin/env python3
"""Self-contained head-to-head wall-clock benchmark: Python reference kernels vs C++20 `bench_cpp_suite`."""
from __future__ import annotations

from fractions import Fraction
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_BIN = ROOT / "build" / "bench_cpp_suite"
sys.path.insert(0, str(ROOT / "campaigns"))

import verify_push_v2 as vp2  # noqa: E402


def py_exact_rational_solve_60x60() -> float:
    n = 60
    A = [[Fraction(0)] * n for _ in range(n)]
    b = [Fraction(i + 1, 7) for i in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                A[i][j] = Fraction(2 * n + i + 3, 5)
            elif abs(i - j) <= 3:
                A[i][j] = Fraction(((i * 3 + j) % 7) - 3, i + j + 2)
    t0 = time.perf_counter()
    aug = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        inv = Fraction(1) / aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] *= inv
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= fac * aug[col][j]
    return (time.perf_counter() - t0) * 1000.0


def py_kronecker_autocorr_K6241() -> float:
    K = 6241
    Q = [((i * 1103515245 + 12345) % 2000000000) - 1000000000 for i in range(K + 1)]
    t0 = time.perf_counter()
    _ = vp2.exact_int_autocorrelation(Q)
    return (time.perf_counter() - t0) * 1000.0


def py_verify_drup_bundled_365() -> float | None:
    cnf_p = ROOT / "campaigns" / "results" / "W_a2_3b2_4_2_N365.cnf"
    drup_p = ROOT / "campaigns" / "results" / "W_a2_3b2_4_2_N365.drup"
    if not (cnf_p.exists() and drup_p.exists()):
        return None
    t0 = time.perf_counter()
    _ = vp2.verify_drup_files(cnf_p, drup_p)
    return (time.perf_counter() - t0) * 1000.0


def main() -> None:
    if not BENCH_BIN.exists():
        raise SystemExit(f"Missing C++ benchmark binary: {BENCH_BIN}")

    proc = subprocess.run([str(BENCH_BIN)], cwd=ROOT, capture_output=True, text=True, check=True)
    cpp_ms: dict[str, float] = {}
    for line in proc.stdout.splitlines():
        print(line)
        parts = line.split()
        if len(parts) >= 4 and parts[0] == "BENCH":
            cpp_ms[parts[1]] = float(parts[2])

    print("\n=== Head-to-Head Python / Scalar Baseline vs C++20 Accelerated Suite ===")
    rows: list[tuple[str, float, float]] = []

    py_lu = py_exact_rational_solve_60x60()
    rows.append(("Pillar 1: Exact Rational LU 60x60 (Python Fraction vs C++ CRT)", py_lu, cpp_ms["pillar1_crt_lu_60x60"]))

    py_ntt = py_kronecker_autocorr_K6241()
    rows.append(("Pillar 1: Exact Autocorrelation K=6,241 (Python Kronecker vs C++ 3-Prime NTT)", py_ntt, cpp_ms["pillar1_ntt_autocorr_K6241"]))

    rows.append(("Pillar 2: Rabung Bitset Scan p=401,r=4 (Scalar C++ vs SIMD+OpenMP)", cpp_ms["pillar2_rabung_p401_r4_scalar"], cpp_ms["pillar2_rabung_p401_r4_avx512_omp"]))
    rows.append(("Pillar 2: Exact BW-18 Max-Cut DP N=36 (Scalar C++ vs SIMD+OpenMP)", cpp_ms["pillar2_bwk_dp_N36_bw18_scalar"], cpp_ms["pillar2_bwk_dp_N36_bw18_avx512"]))
    if "pillar2_ramsey_K5_n43_B64_rtx4060" in cpp_ms:
        rows.append(("Pillar 2: Ramsey K5 Clique-Delta n=43,B=64 (CPU OpenMP vs CUDA-PTX GPU)", cpp_ms["pillar2_ramsey_K5_n43_B64_cpu16t"], cpp_ms["pillar2_ramsey_K5_n43_B64_rtx4060"]))

    py_drup = py_verify_drup_bundled_365()
    if py_drup is not None and "pillar3_drup_verify_trim_W_a2_3b2_365" in cpp_ms:
        rows.append(("Pillar 3: W_a2_3b2(4,2)=365 2WL DRUP Verify+Trim (Python vs C++ Flat2WL)", py_drup, cpp_ms["pillar3_drup_verify_trim_W_a2_3b2_365"]))
        rows.append(("Pillar 3: W_a2_3b2(4,2)=365 Proof Replay (Python DRUP vs C++ O(1) LRAT)", py_drup, cpp_ms["pillar3_lrat_replay_W_a2_3b2_365"]))

    print(f"\n| {'Workload':<74s} | {'Baseline (ms)':>13s} | {'C++20 (ms)':>10s} | {'Speedup':>9s} |")
    print(f"| {'-'*74} | {'-'*13}:| {'-'*10}:| {'-'*9}:|")
    for label, base_t, fast_t in rows:
        sp = base_t / max(fast_t, 1e-6)
        print(f"| {label:<74s} | {base_t:13.2f} | {fast_t:10.2f} | {sp:8.1f}x |")


if __name__ == "__main__":
    main()
