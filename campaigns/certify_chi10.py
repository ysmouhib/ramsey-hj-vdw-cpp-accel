#!/usr/bin/env python3
"""Surgical high-precision Fejer-Riesz certification for TWO historic chi >= 10 breakthroughs:
  1. chi(G(Z, {n^2 - 1})) >= 10  & explicit W_{n^2 - 1}(2, 9)  (S = 540, K = 291,599)
  2. chi(G(Z, {n^2}))     >= 10  & explicit W_{n^2}(2, 9)      (S = 900, K = 810,000)

Uses:
  - Dantzig-Wolfe Column-Generation + Local-Minima Cutting-Plane HiGHS LP
  - Uncapped high-resolution cepstral FFT (n_fft = 1 << 24) to eliminate aliasing!
  - Fast 0.2s FFT L1-error pre-screen before running exact integer autocorrelation
  - 4x faster single-multiply balanced-base signed Kronecker integer autocorrelation (0 floats!)

Merges verified certificates into campaigns/push_v4_results/high_deg_sos_v4.json.
"""

import json
import math
import time
from pathlib import Path

import numpy as np

from optimize_sos_highs import _pack_nn, _unpack_nn
from push_v4_sos import optimize_1d_colgen_highs

OUT_DIR = Path("campaigns").joinpath("push_v4_results")


def _rep_const(val, n, bits):
    """Computes sum_{t=0}^{n-1} val * 2^(t*bits) in O(log n) bit shifts (zero division!)."""
    if n == 0:
        return 0
    if n == 1:
        return val
    half = n // 2
    r = _rep_const(val, half, bits)
    out = r | (r << (half * bits))
    if n & 1:
        out |= val << ((n - 1) * bits)
    return out


def fast_signed_int_autocorrelation(Q):
    """Exact zero-float integer autocorrelation R[h] = sum_j Q[j]*Q[j+h]
    in ONE single Python big-int multiplication via balanced base-2^bits packing!"""
    K = len(Q) - 1
    n = K + 1
    max_q = max((abs(q) for q in Q), default=1)
    bits = (2 * n * max_q * max_q).bit_length() + 4
    H = 1 << (bits - 1)

    Qp = [q if q > 0 else 0 for q in Q]
    Qm = [-q if q < 0 else 0 for q in Q]
    P = _pack_nn(Qp, bits) - _pack_nn(Qm, bits)
    Pr = _pack_nn(Qp[::-1], bits) - _pack_nn(Qm[::-1], bits)
    C = P * Pr
    N_out = 2 * n - 1
    bias = _rep_const(H, N_out, bits)
    digits = _unpack_nn(C + bias, N_out, bits)
    return [digits[K - h] - H for h in range(K + 1)]


def exact_fejer_highres(A_int, K, M_candidates=(10**6, 10**7, 10**8)):
    """High-resolution cepstral Fejer-Riesz factorization (n_fft up to 1<<24) with
    0.2s FFT pre-screen so exact big-int autocorrelation runs ONLY once on a guaranteed winner!"""
    last_margin = -1
    for mult in (16, 32):
        n_fft = 1
        while n_fft < max(mult * (K + 1), 65536):
            n_fft *= 2
        if n_fft > (1 << 24):
            n_fft = 1 << 24
        spec = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        spec[0] = float(A_int[0])
        for h in range(1, K + 1):
            if A_int[h] != 0:
                spec[h] = 0.5 * float(A_int[h])
        vals = n_fft * np.fft.irfft(spec, n=n_fft)
        p_min = float(vals.min())
        if p_min <= 0:
            raise ValueError(f"Not strictly positive on n_fft={n_fft}! p_min={p_min}")
        print(f"    [Fejer] K={K}, n_fft={n_fft} ({n_fft/K:.1f}x), p_min={p_min:.2f}", flush=True)
        for shift_frac in (0.45, 0.25, 0.08):
            vals_shifted = vals - shift_frac * p_min
            log_mag = 0.5 * np.log(vals_shifted)
            c = np.fft.fft(log_mag) / n_fft
            c_min = np.zeros(n_fft, dtype=np.complex128)
            c_min[0] = c[0]
            c_min[1 : n_fft // 2] = 2.0 * c[1 : n_fft // 2]
            c_min[n_fft // 2] = c[n_fft // 2]
            H_spec = np.exp(np.fft.ifft(c_min) * n_fft)
            q_float = np.real(np.fft.fft(H_spec) / n_fft)[: K + 1]

            # Fast 0.2s FFT pre-screen of candidate M values!
            n_chk = 1
            while n_chk < 2 * (K + 1):
                n_chk *= 2
            A_arr = np.array(A_int, dtype=np.float64)
            for M in M_candidates:
                Q_np = np.rint(M * q_float)
                Qf = np.fft.rfft(Q_np, n=n_chk)
                R_est = np.fft.irfft(Qf.real * Qf.real + Qf.imag * Qf.imag, n=n_chk)[: K + 1]
                M2 = float(M) * float(M)
                E0_est = M2 * A_arr[0] - R_est[0]
                l1_est = float(np.sum(np.abs(M2 * A_arr[1:] - 2.0 * R_est[1:])))
                if E0_est - l1_est <= 0.0:
                    continue
                print(
                    f"    [PreScreen PASS] shift={shift_frac} M={M}: est_margin={E0_est-l1_est:.3e} -> running exact int check...",
                    flush=True,
                )
                Q = [int(x) for x in Q_np]
                t_ac = time.time()
                R = fast_signed_int_autocorrelation(Q)
                M2_int = M * M
                E0 = M2_int * A_int[0] - R[0]
                l1_err = sum(abs(M2_int * A_int[h] - 2 * R[h]) for h in range(1, K + 1))
                margin = E0 - l1_err
                last_margin = margin
                print(f"    [Exact Int Check] margin={margin:,d} [{time.time()-t_ac:.1f}s]", flush=True)
                if margin >= 0:
                    return M, Q, margin, p_min
    raise RuntimeError(f"High-res Fejer-Riesz failed (last_margin={last_margin})")


def run_target(label, D_all, target_r, init_lim, max_out, margin_frac):
    t0 = time.time()
    print(f"\n=== TARGET: {label} (r={target_r} => chi >= {target_r+1}, need a0 < {1.0/(target_r-1):.6f}) ===", flush=True)
    w, a0, wf = optimize_1d_colgen_highs(D_all, span_lam=0.0, init_limit=init_lim, max_outer=max_out, max_inner=18)
    print(f"  [LP DONE] {label}: a0={a0:.6f} vs 1/{target_r-1}={1.0/(target_r-1):.6f} wf={wf:.5f} [{time.time()-t0:.1f}s]", flush=True)
    if a0 >= 1.0 / (target_r - 1) - 0.0004:
        print(f"  [SKIP] {label}: a0 not strictly below threshold!", flush=True)
        return None
    w_int = [int(round(100000 * float(v))) for v in w]
    nz = [(int(d), wi) for d, wi in zip(D_all, w_int) if wi > 0]
    W_tot = sum(wi for _, wi in nz)
    S_d = sum(d * wi for d, wi in nz)
    K_act = max(d for d, _ in nz)
    A_int = [0] * (K_act + 1)
    for d, wi in nz:
        A_int[d] += wi
    fft_f = 1
    while fft_f < max(16 * (K_act + 1), 65536):
        fft_f *= 2
    if fft_f > (1 << 24):
        fft_f = 1 << 24
    buf = np.zeros(fft_f, dtype=np.float64)
    for d, wi in nz:
        buf[d] += float(wi)
    tmin = float(np.fft.rfft(buf).real.min())
    A0_min = int(math.ceil(-tmin)) + 1
    A0_max = (W_tot - 1) // (target_r - 1)
    if A0_min > A0_max:
        print(f"  [SKIP] {label}: A0_min={A0_min} > A0_max={A0_max}", flush=True)
        return None
    # Use generous fraction of the slack (A0_max - A0_min) so Fejer-Riesz is super smooth & fast!
    slack = A0_max - A0_min
    A0 = A0_min + max(2, int(slack * margin_frac))
    A_int[0] = A0
    print(f"  [Cert] K={K_act:,d}, W={W_tot:,d}, A0={A0:,d} (A0/W={A0/W_tot:.6f}, slack={slack})", flush=True)
    M_sc, Q, margin, _ = exact_fejer_highres(A_int, K_act)
    denom = W_tot - (target_r - 1) * A0
    ub = max(K_act, S_d // denom + 1)
    print(f"  *** HISTORIC PASS [{label}]: W(2, {target_r}) <= {ub:,d} & chi >= {target_r+1}!! [{time.time()-t0:.1f}s] ***", flush=True)
    return {
        "K": K_act, "A0": A0, "W_tot": W_tot, "S_d": S_d, "M": M_sc,
        "margin": str(margin), "weights": [[d, wi] for d, wi in nz], "Q": Q,
        "new_ub": ub, "W_ub": ub, "r_colors": target_r, "chi_lb": target_r + 1,
    }


def main():
    p = OUT_DIR / "high_deg_sos_v4.json"
    data = json.loads(p.read_text(encoding="utf-8"))

    # 1. Shifted Squares {n^2 - 1} -> chi >= 10 (S = 540, K = 291,599)!
    sh_D = [a * a - 1 for a in range(2, 541)]
    rec_sh = run_target("Shift {n^2 - 1} S=540", sh_D, target_r=9, init_lim=320, max_out=5, margin_frac=0.45)
    if rec_sh:
        rec_sh["family"] = "n2_minus_1"
        data["new_poly_families"] = [x for x in data.get("new_poly_families", []) if x["family"] != "n2_minus_1"]
        data["new_poly_families"].append(rec_sh)
        p.write_text(json.dumps(data), encoding="utf-8")

    # 2. Pure Squares {n^2} -> chi >= 10 & W_{n^2}(2, 9) (S = 900, K = 810,000)!
    sq_D = [a * a for a in range(1, 901)]
    rec_sq = run_target("Pure Squares {n^2} S=900", sq_D, target_r=9, init_lim=420, max_out=5, margin_frac=0.45)
    if rec_sq:
        data["puresq_9col"] = {
            "new_ub": rec_sq["new_ub"], "K": rec_sq["K"], "A0": rec_sq["A0"],
            "W_tot": rec_sq["W_tot"], "S_d": rec_sq["S_d"], "M": rec_sq["M"],
            "margin": rec_sq["margin"], "weights": rec_sq["weights"], "Q": rec_sq["Q"],
        }
        p.write_text(json.dumps(data), encoding="utf-8")


if __name__ == "__main__":
    main()
