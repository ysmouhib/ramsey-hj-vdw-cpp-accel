# `ramsey-hj-vdw-cpp-accel` (`v1.0.1`)

[![CI](https://github.com/ysmouhib/ramsey-hj-vdw-cpp-accel/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ysmouhib/ramsey-hj-vdw-cpp-accel/actions/workflows/ci.yml)
[![Lean 4.35.0](https://img.shields.io/badge/Lean-4.35.0%20(Init--only)-blue.svg)](./lean)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25621251-007ec6.svg)](https://doi.org/10.5281/zenodo.25621251)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

High-throughput **C++20 / OpenMP / SIMD / CUDA-PTX / DRUP-to-LRAT** acceleration library paired with a **100% zero-float Python 3.10+ stdlib verifier** (`0` float literals, `0` `/`, `0` `float()`) and an **`Init`-only Lean 4.35.0 formalization** (`RamseyAccelProofs`: `0` Mathlib dependencies, `0 sorry`, `0 native_decide`, `0` custom axioms) establishing new exact thresholds, explicit chromatic upper bounds, and divisibility-jump lower bounds across polynomial van der Waerden, Gallai–Witt, and Kelley–Meka exterior Ramsey numbers.

![Overview](./illustrations/00_overview.svg)

---

## Headline Verified Advances At a Glance

| Problem Family / Parameter | Prior Baseline | **New Certified Result (`v1.0.1`)** | Verification Tier & Artifact |
| :--- | :--- | :--- | :--- |
| **11-Discriminant $(4, 2)$ Inert-Prime Quantization Law** $W_{a^2 + c b^2}(4, 2)$ ($c \in \{1,2,3,5,6,7,8,10,11,13,14\}$) | Only $c \in \{1, 2\}$ known (`365`, `151`); $c=3$ open `[95, 1183]`; $c \ge 5$ unstudied | **All 11 closed exactly:** $\{365, 151, 365, 365, 82, 110, 152, 110, 153, 110, 365\} = 3 p_{\mathrm{inert}}(c)^2 + \delta_c$ ($\delta_c \in \{2, 4, 5\}$) | **Tier 2** (`11/11` SAT witnesses + mandatory CNF-audited DRUP+LRAT proofs) |
| **Pure-Square Chromatic Thresholds & 2D Rectangles** $W_{\{n^2\}}(2, r)$, $\chi(G(\mathbb{Z}, \{n^2\}))$, $R_{\{n^2\}}(2)$ | $W_{\{n^2\}}(2, 6) \le 221{,}846$ ($\chi \ge 7$); $R_{\{n^2\}}(2) \in [32, 221{,}846]$ | **$W_{\{n^2\}}(2, 6) \le 61{,}399$**, **$W_{\{n^2\}}(2, 7) \le 367{,}916$**, **$W_{\{n^2\}}(2, 8) \le 3{,}881{,}904$**, **$W_{\{n^2\}}(2, 9) \le 30{,}603{,}134$** (**$\chi \ge 10$**); **$R_{\{n^2\}}(2) \in [170, 61{,}399]$**; **$W_{\{n^2-1\}}(2, 9) \le 131{,}828{,}201$** | **Tier 1** (`pythagorean_3clique_6col_rect_reduction`, `rect_pure_squares_ge_170`) + **Tier 3** (`K=810,000` Kronecker SOS) |
| **3-Color Quadratic $(3, 3)$ Potts Super-Kernels** $W_{a^2 + c b^2}(3, 3)$ ($c \in \{1, 2, 3\}$) | $W_{a^2+3b^2}(3,3) \in [87, 3{,}052{,}563]$; $W_{a^2+2b^2}(3,3)$ SOS $\le 92{,}597$ (exact DRUP $= 106$) | **$W_{a^2+3b^2}(3, 3) \in [88, 2{,}650{,}970]$** (`K_c3_N21_h`, **$1{,}630{,}416$** $S_3$-normalized 3-colorings exhaustively checked); $W_{a^2+b^2}(3,3) \ge 182$; $W_{a^2+2b^2}(3, 3)$ analytic SOS $\le 83{,}912$ (`K_c2_N11_h`) | **Tier 3** (`potts33_v4.json`, `quad33_results.json`) |
| **Exact Shifted-Prime Kelley–Meka Exterior Corners & 5-Color $`W_D(2, 5)`$** | $`\mathrm{ExtPar5}_{P-1}(2) \in [21, 53]`$; $`W_D(2, 5)`$ unclosed | **$`\mathrm{ExtPar5}_{P-1}(2) = 23`$** (`2.1 MB` `.drup.xz`), **$`W_{a^2+b^2}(2,5) = 14`$**, **$`W_{P-1}(2,5) = 21`$**, **$`W_{a^2+2b^2}(2,5) = 26`$**, **$`W_{a^2+3b^2}(2,5) = 26`$**, $`\mathrm{ExtPar5}_{a^2+3b^2}(2) \ge 24`$, $`W_{\{n^2\}}(2,5) \ge 159`$ | **Tier 2** (`5/5` SAT witnesses + mandatory CNF-audited DRUP+LRAT proofs) |
| **Quotient-Torus & Composite Ramified-Inert Divisibility-Jump Lifts** | $G_2^{\{n^2\}}(2) \ge 26$; $R_{a^2+cb^2}(3) \ge 21..28$; $W_{\{n^2\}}(4,2) \ge 120$ | **$G_2^{\{n^2\}}(2) \ge 1{,}682$** ($64.7\times$), **$C_{\{n^2\}}(2) \ge 170$**, **$G_2^{a^2+b^2}(2) \ge 122$**, **$R_{\{n^2\}}(3) \ge 290$**, **$R_{a^2+b^2}(3) \ge 50$**, **$R_{a^2+2b^2}(3) \ge 51$**, **$\forall c \equiv 3,7 \pmod{20}: R_{a^2+cb^2}(3) \ge 101$**, **$W_{\{n^2\}}(4,2) \ge 868$**, **$W_{a^2+cb^2}(5,2) \ge 3845, 5477, 3365$** | **Tier 1** (`ModularDivisibilityLift.lean` + `PushV4Theorems.lean`, 33 theorems) + **Tier 3** |
| **Cyclic $(5, 2)$ Double-Revival Prime Spectrum ($p \le 103$)** | First collapse $p = 17$ known; full prime spectrum uncertified | **SAT** iff $p \in \{5, 7, 11, 13, 19, 29, 31, 37\}$ (4 revivals $> 17$ formalized in Lean 4); **UNSAT** with mandatory DRUP+LRAT proofs for **all 17/17** remaining primes $p \in \{17, 23, 41, \dots, 103\}$ | **Tier 1** (`cyclic_5_2_prime_revival_F19..F37`) + **Tier 2** (`17/17` DRUP+LRAT proofs) |

---

## Notation & Parameter Conventions

Throughout this repository (`ramsey-hj-vdw-cpp-accel`), configuration length vs. color order matches each family's standard convention and is explicitly audited at the CNF clause level:
- **$k$-AP Polynomial van der Waerden Numbers ($W_D(k, r)$ for $k \in \{3, 4, 5\}$):** Minimum $N$ such that every $r$-coloring of $\{1, \dots, N\}$ contains a monochromatic $k$-term arithmetic progression $x, x+d, \dots, x+(k-1)d$ with common difference $d \in D \cap \mathbb{Z}_{>0}$.
- **Single-Difference Chromatic Thresholds ($`W_D(2, r)`$):** Minimum $`N`$ such that every $`r`$-coloring of $`\{1, \dots, N\}`$ contains monochromatic $`\{x, x+d\}`$ with $`d \in D \cap \mathbb{Z}_{>0}`$ (finiteness of $`W_D(2, r)`$ certifies $`\chi(G(\mathbb{Z}, D)) \ge r + 1`$).
- **2D Configurations ($`R_D(r)`$, $`C_D(r)`$, $`G_2^D(r)`$, $`\mathrm{ExtPar5}_D(2)`$):** Minimum grid side $`N`$ on $`\{0, \dots, N-1\}^2`$ forcing a monochromatic axis-aligned rectangle $`\{x, x+d_1\} \times \{y, y+d_2\}`$ ($`d_1, d_2 \in D`$), 2D corner $`\{(x,y),(x+d,y),(x,y+d)\}`$, Gallai–Witt square $`\{x,x+d\} \times \{y,y+d\}`$, or 5-point Kelley–Meka exterior parallelogram $`\{(x,y),(x+d,y),(x,y+s_1),(x+d,y+s_1),(x,y+s_2)\}`$ with $`d, s_1, s_2, s_2 - s_1 \in D`$.

---

## 60-Second Quickstart

```bash
git clone --depth 1 https://github.com/ysmouhib/ramsey-hj-vdw-cpp-accel.git
cd ramsey-hj-vdw-cpp-accel

# 1. Build portable C++20 engine & Flat2WL DRUP->LRAT verifier (CMake + OpenMP)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure -V

# 2. Run fast cross-platform manifest & tamper-rejection unit tests (< 3s, pure Python stdlib)
python3 -B -m unittest discover -s tests -v

# 3. Run full zero-float master audit across all 33 DRUP+LRAT proofs, 1.63M Potts colorings & K=810k SOS
python3 -B verify_all.py

# 4. Build Init-only Lean 4.35.0 proofs & run dynamic Lean.collectAxioms audit
cd lean && lake build RamseyAccelProofs && python3 -B audit_lean_axioms.py
```

*(Pass `python3 -B verify_all.py --pure-python-drup` to replay every DRUP proof using only the pure-Python 2-watched-literal engine without any C++ binary.)*

---

## C++20 Four-Pillar Acceleration Architecture (`include/accel/`, `src/`)

1. **Pillar 1 (`exact_arith`, `sos_farkas_cert`):** Arbitrary-precision signed `BigInt` / strict zero-float `BigRat`, multi-prime 62-bit Chinese Remainder Theorem (CRT) rational linear solver & matrix multiplication (`~99x` over Python `Fraction`), 3-prime Number-Theoretic Transform (NTT) exact integer autocorrelation (`~48x`), and exact Farkas LP / Fejér–Riesz SOS certifiers.
2. **Pillar 2 (`simd_bitsearch`, `cuda_ptx_driver`):** Guarded `#if defined(__AVX512F__)` + OpenMP bitset-prefix Rabung cyclic scans, exact `int64` bandwidth-$`K`$ Max-Cut dynamic programming, multi-start tabu search, and runtime-loaded `libcuda.so` Driver API PTX kernels with automatic multi-core CPU OpenMP fallback when no NVIDIA GPU is present.
3. **Pillar 3 (`sat_sym_bdrup`):** Equivariant Hales–Jewett simplex orbit CNF encoder, $O(r N)$ prefix-OR RGS symmetry breaking, optional in-process CaDiCaL 2.x `Tracer` + OpenMP Cube-and-Conquer proof stitcher, and standalone `Flat2WLVerifier` performing generation-stamped 2WL DRUP verification, backward LRAT trimming, $O(1)$ LRAT replay (`~2,900x` over Python 2WL), and Propagation-Redundancy (PR) checks.
4. **Pillar 4 (`sdp_admm_rounder`):** Block-diagonal conic ADMM SDP solver, Goemans–Williamson hyperplane mixing with exact CRT BigInt Cholesky–Gershgorin certification, and blow-up Flag-Algebra exact `BigRat` Ramsey upper-bound certifier.

---

## 5-Tier Verification & Trust Architecture

| Layer | Gate | Guarantee |
| :--- | :--- | :--- |
| **Tier 0** | **AST Zero-Float & Zero-`/` Self-Audit** | `verify_all.py` parses the Python AST of itself, `tests/test_verifier.py`, and all `campaigns/verify_*.py` modules to forbid `float` literals, `float()`, and `ast.Div` (`/`), plus `parse_float` JSON traps. |
| **Tier 1** | **Pure-Kernel Lean 4.35.0 (`RamseyAccelProofs`)** | 2 `Init`-only modules (`ModularDivisibilityLift`, `PushV4Theorems`: 33 exported theorems / `104` `.thmInfo` declarations: `6` constructive `[]`, `98` standard, `0` Mathlib, `0 sorryAx`, `0 native_decide`, `0` custom axioms) audited via `Lean.collectAxioms`. |
| **Tier 2** | **33/33 Mandatory CNF + DRUP/LRAT Proofs** | Every UNSAT claim (11 discriminants, 17 cyclic `(5,2)` primes, `ExtPar5_{P-1}(2)=23`, 4 five-color closures) undergoes clause-by-clause CNF mathematical soundness checking + full 2WL-DRUP & trimmed LRAT verification (`0` `.exists()` skip shims). |
| **Tier 3** | **Zero-Float Exact Integer SOS & Potts Replay** | SHA-256 + LF manifest check across all repository files, exhaustive $1{,}630{,}416$-coloring Potts backtracking, and balanced-base Kronecker integer autocorrelation up to degree $K = 810{,}000$. |
| **Tier 4** | **1-Byte Tamper-Rejection Suite** | Both `tests/test_verifier.py` (Python `unittest`) and `tests/test_all_pillars.cpp` (`ctest`) mutate manifest digests, JSON floats, Fejér–Riesz factors, Farkas duals, torus witnesses, PR clauses, DRUP empty clauses, and LRAT hints, asserting deterministic rejection. |

See [`docs/BLUEPRINT.md`](./docs/BLUEPRINT.md) for the claim-to-artifact traceability matrix and [`docs/MILESTONES.md`](./docs/MILESTONES.md) for campaign progression and scope boundaries.

---

## References

- **V. Bergelson, A. Leibman (1996):** *Polynomial extensions of van der Waerden's and Szemerédi's theorems*, J. Amer. Math. Soc. 9(3), 725–753.
- **Z. Kelley, R. Meka (2023):** *Strong Bounds for 3-Progressions*, FOCS 2023, `arXiv:2302.05537`.
- **M. J. H. Heule, W. A. Hunt Jr., N. Wetzler (2013–2017):** DRUP, LRAT, and Propagation Redundancy (PR) clausal proof systems for SAT.
- **A. Biere et al. (2024):** *CaDiCaL 2.0*, CAV 2024, LNCS 14681.
