#!/usr/bin/env python3
"""Research Push v3 — Fast Local-Minima Cutting-Plane HiGHS SOS + Super-Kernels (up to 715k colorings).

Targets:
  1A. Record (3,3) Potts Super-Kernels for a^2 + 2b^2 (N=11, 12, 13, 17, 19)
      + E_ker-aware optimization to slash W_{a^2+2b^2}(3,3) below 107,203 (targeting < 100,000!)
  1B. Record (3,3) Potts Super-Kernels for a^2 + 3b^2 (N=17, 19; up to 715,398 colorings!)
      + Deep M_max=600..3000 & spectral-shaped attack on FIRST-EVER W_{a^2+3b^2}(3,3) SOS bound!
  2.  High-Degree Pure-Square Sarkozy SOS:
      - Slash W_{n^2}(2,6) below 81,309
      - Slash W_{n^2}(2,7) below 1,015,952
      - Probe S up to 550 for W_{n^2}(2,8) & chi(G(Z, {n^2})) >= 9 (a0 < 1/7 = 0.142857)!
  3.  High-Degree 2D Tensor-Product SOS for R_{n^2}(2) (beating 2,701,133, targeting < 2,000,000!)

All output certificates are independently verified with ZERO floats by verify_push_v3.py.
"""

import json
import math
import struct
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from optimize_sos_highs import (
    build_highs_potts_kernel,
    exact_fejer_riesz_factor,
    is_quad,
)

OUT_DIR = Path("campaigns").joinpath("push_v3_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_3col_bin(path: Path):
    raw = path.read_bytes()
    n_cols, N = struct.unpack("<II", raw[:8])
    arr = np.frombuffer(raw, dtype=np.uint8, offset=8).reshape((n_cols, N))
    return arr, N


def optimize_trig_fast(items_lag_coeffs, spans, K_max, span_lam=0.0, max_rounds=24, tol=1.5e-4):
    """Vectorized, incremental strict-local-minima cutting-plane HiGHS LP:
       min a0 + span_lam * sum (span_i / K_max) * w_i
       s.t. a0 + sum w_i f_i(theta) >= 0,  sum w_i = 1, w_i >= 0."""
    m = len(items_lag_coeffs)
    fft_n = 1
    while fft_n < max(16 * (K_max + 1), 65536):
        fft_n *= 2
    if fft_n > (1 << 21):
        fft_n = 1 << 21

    # Pack ragged items_lag_coeffs into dense padded arrays (max_t x m) for vectorized cos eval!
    max_t = max(len(t) for t in items_lag_coeffs)
    H_mat = np.zeros((max_t, m), dtype=np.float64)
    CF_mat = np.zeros((max_t, m), dtype=np.float64)
    for i, terms in enumerate(items_lag_coeffs):
        for r, (h, cf) in enumerate(terms):
            H_mat[r, i] = float(h)
            CF_mat[r, i] = float(cf)

    def eval_rows(freq_idxs):
        th = (2.0 * np.pi / fft_n) * np.asarray(freq_idxs, dtype=np.float64)
        out = np.zeros((len(th), m), dtype=np.float64)
        for r in range(max_t):
            mask = CF_mat[r] != 0.0
            if np.any(mask):
                out[:, mask] += CF_mat[r, mask][None, :] * np.cos(np.outer(th, H_mat[r, mask]))
        return out

    init_set = set(int(x) for x in np.linspace(0, fft_n // 2, 512, dtype=int))
    for q in range(2, 36):
        for p in range(1, q // 2 + 1):
            init_set.add(int(round(fft_n * p / q)))
    active = sorted(init_set)
    active_set = set(active)
    C = eval_rows(active)

    c_obj = np.zeros(m + 1, dtype=np.float64)
    c_obj[0] = 1.0
    if span_lam > 0.0:
        for i in range(m):
            c_obj[i + 1] = span_lam * (spans[i] / float(K_max))

    w = None
    true_a0 = 1e9
    worst_freq = 0.0
    for rd in range(max_rounds):
        n_act = C.shape[0]
        res = linprog(
            c_obj,
            A_ub=np.hstack([-np.ones((n_act, 1)), -C]),
            b_ub=np.zeros(n_act, dtype=np.float64),
            A_eq=np.array([[0.0] + [1.0] * m]),
            b_eq=np.array([1.0]),
            bounds=[(0.0, 2.0)] + [(0.0, None)] * m,
            method="highs",
        )
        assert res.success, f"Trig LP failed: {res.message}"
        a0 = float(res.x[0])
        w = res.x[1:]
        buf = np.zeros(fft_n, dtype=np.float64)
        nz_idx = np.where(w > 1e-12)[0]
        for i in nz_idx:
            wi = float(w[i])
            for h, cf in items_lag_coeffs[i]:
                buf[h] += wi * cf
        vals = np.fft.rfft(buf).real
        min_idx = int(np.argmin(vals))
        true_a0 = -float(vals[min_idx])
        worst_freq = min_idx / float(fft_n)
        if true_a0 <= a0 + tol:
            break

        # Add ONLY distinct strict local minima (troughs) violating -a0!
        is_min = np.zeros(len(vals), dtype=bool)
        is_min[0] = vals[0] <= vals[1]
        is_min[-1] = vals[-1] <= vals[-2]
        is_min[1:-1] = (vals[1:-1] <= vals[:-2]) & (vals[1:-1] <= vals[2:])
        cand = np.where(is_min & (vals < -a0 - tol * 0.5))[0]
        if len(cand) == 0:
            cand = np.array([min_idx], dtype=np.int64)
        else:
            cand = cand[np.argsort(vals[cand])[:45]]
        new_freqs = [int(x) for x in cand if int(x) not in active_set]
        if not new_freqs:
            # Fall back to global min if not yet in active_set
            if min_idx not in active_set:
                new_freqs = [min_idx]
            else:
                break
        active.extend(new_freqs)
        active_set.update(new_freqs)
        C = np.vstack([C, eval_rows(new_freqs)])
    return w, true_a0, worst_freq


def solve_potts_kernel_from_bin(kid, family, coeff_b, bin_path: Path, steps, e_reg=0.0, spectral_reg=0.0, max_den=2500):
    t0 = time.time()
    if not bin_path.exists():
        print(f"  [SKIP] {bin_path.name} not found", flush=True)
        return None
    col_arr, N = load_3col_bin(bin_path)
    M = col_arr.shape[0]
    L = N - 1

    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    pidx = {p: k for k, p in enumerate(pairs)}
    orbits = []
    seen = set()
    for k, (i, j) in enumerate(pairs):
        if k in seen:
            continue
        rk = pidx[(N - 1 - j, N - 1 - i)]
        if rk == k:
            orbits.append([k])
            seen.add(k)
        else:
            orbits.append([k, rk])
            seen.add(k)
            seen.add(rk)
    O = len(orbits)
    orb_sz = np.array([len(o) for o in orbits], dtype=np.float64)
    orb_lag = np.array([pairs[o[0]][1] - pairs[o[0]][0] for o in orbits], dtype=np.int64)

    def eval_all_colorings(y_vec):
        out = np.zeros(M, dtype=np.float64)
        chunk = 100000
        for start in range(0, M, chunk):
            sub = col_arr[start : start + chunk]
            acc = np.zeros(sub.shape[0], dtype=np.float64)
            for oi, orb in enumerate(orbits):
                yv = float(y_vec[oi])
                if yv == 0.0:
                    continue
                for k in orb:
                    u, v = pairs[k]
                    acc += yv * np.where(sub[:, u] == sub[:, v], 2.0, -1.0)
            out[start : start + chunk] = acc
        return out

    def build_rows(idxs):
        sub = col_arr[idxs]
        A_sub = np.zeros((len(idxs), O), dtype=np.float64)
        for oi, orb in enumerate(orbits):
            s = np.zeros(len(idxs), dtype=np.int16)
            for k in orb:
                u, v = pairs[k]
                s += np.where(sub[:, u] == sub[:, v], 2, -1).astype(np.int16)
            A_sub[:, oi] = s
        return A_sub

    rng = np.random.default_rng(2026)
    active_idx = np.arange(M) if M <= 5000 else np.sort(rng.choice(M, size=3000, replace=False))

    spec_thetas = np.array([
        np.pi, np.pi / 2.0, 2.0 * np.pi / 3.0, 2.0 * np.pi / 5.0,
        4.0 * np.pi / 5.0, np.pi / 3.0, 2.0 * np.pi / 7.0, 4.0 * np.pi / 7.0, 6.0 * np.pi / 7.0,
    ])
    C_spec = np.zeros((len(spec_thetas), O), dtype=np.float64)
    for oi in range(O):
        C_spec[:, oi] = orb_sz[oi] * np.cos(orb_lag[oi] * spec_thetas)

    y = None
    for rnd in range(30):
        A_sub = build_rows(active_idx)
        n_act = len(active_idx)
        if spectral_reg > 0.0:
            c_obj = np.zeros(O + 2, dtype=np.float64)
            if e_reg > 0.0:
                c_obj[:O] = e_reg * orb_sz * (L - orb_lag) / float(L)
            c_obj[O] = 1.0
            c_obj[O + 1] = spectral_reg
            A_ub = np.vstack([
                np.hstack([A_sub, -np.ones((n_act, 1)), np.zeros((n_act, 1))]),
                np.hstack([-C_spec, np.zeros((len(spec_thetas), 1)), -np.ones((len(spec_thetas), 1))]),
            ])
            b_ub = np.zeros(n_act + len(spec_thetas), dtype=np.float64)
            A_eq = np.hstack([orb_sz.reshape(1, -1), np.zeros((1, 2))])
            bounds = [(0.0, None)] * O + [(None, None), (0.0, None)]
        else:
            c_obj = np.zeros(O + 1, dtype=np.float64)
            if e_reg > 0.0:
                c_obj[:O] = e_reg * orb_sz * (L - orb_lag) / float(L)
            c_obj[O] = 1.0
            A_ub = np.hstack([A_sub, -np.ones((n_act, 1))])
            b_ub = np.zeros(n_act, dtype=np.float64)
            A_eq = np.hstack([orb_sz.reshape(1, -1), np.zeros((1, 1))])
            bounds = [(0.0, None)] * O + [(None, None)]

        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.array([1.0]), bounds=bounds, method="highs")
        if not res.success:
            return None
        y = res.x[:O]
        t_val = float(res.x[O])
        all_vals = eval_all_colorings(y)
        worst = float(all_vals.max())
        if worst <= t_val + 1e-5 or len(active_idx) == M:
            break
        viol = np.where(all_vals > t_val + 1e-5)[0]
        top_v = viol[np.argsort(all_vals[viol])[-1000:]]
        active_idx = np.unique(np.concatenate([active_idx, top_v]))

    best = None
    for scale in (200, 500, 1000, 2000, max_den):
        yi = np.round(y * scale).astype(np.int64)
        W_try = int(np.sum(yi * orb_sz.astype(np.int64)))
        if W_try <= 0:
            continue
        mx = -10**18
        chunk = 100000
        for start in range(0, M, chunk):
            sub = col_arr[start : start + chunk]
            acc = np.zeros(sub.shape[0], dtype=np.int64)
            for oi, orb in enumerate(orbits):
                yv = int(yi[oi])
                if yv == 0:
                    continue
                for k in orb:
                    u, v = pairs[k]
                    acc += yv * np.where(sub[:, u] == sub[:, v], 2, -1)
            cm = int(acc.max())
            if cm > mx:
                mx = cm
        if mx < 0:
            g = math.gcd(-mx, int(np.gcd.reduce(yi)))
            yi //= g
            B_try = (-mx) // g
            W_try //= g
            beta = B_try / (2.0 * W_try)
            if best is None or beta > best[0] + 1e-7 or (abs(beta - best[0]) <= 1e-7 and W_try < best[1]):
                best = (beta, W_try, B_try, yi.copy())

    if best is None:
        return None
    beta, W_ker, B, yi = best
    nz_pairs = []
    lag_w = {}
    for oi, orb in enumerate(orbits):
        wv = int(yi[oi])
        if wv <= 0:
            continue
        for k in orb:
            u, v = pairs[k]
            nz_pairs.append([u, v, wv])
            h = v - u
            lag_w[h] = lag_w.get(h, 0) + wv
    E_ker = B * L + sum(2 * (L - h) * ch for h, ch in lag_w.items())
    print(
        f"  [SUPER-KER] {kid:16s}: N={N:2d} cols={M:7d} W={W_ker:5d} B={B:4d} "
        f"beta={beta:.6f} E={E_ker} E/2W={E_ker/(2*W_ker):.2f} [{time.time()-t0:.1f}s]",
        flush=True,
    )
    return {
        "id": kid, "family": family, "coeff_b": coeff_b, "N": N, "L": L, "steps": steps,
        "num_cols": M, "W_ker": W_ker, "B": B, "E_ker": E_ker, "pairs": nz_pairs,
        "_lag_w": lag_w, "_beta": beta,
    }


def certify_potts_sos_fast(cid, ker, M_max, span_lam=0.0, scale_int=40000):
    t0 = time.time()
    c_b = ker["coeff_b"]
    D_list = [d for d in range(1, M_max + 1) if is_quad(d, c_b)]
    lag_w = ker["_lag_w"]
    W_ker = ker["W_ker"]
    B = ker["B"]
    L = ker["L"]
    E_ker = ker["E_ker"]
    beta = ker["_beta"]
    max_lag = max(lag_w.keys())
    K_max = max_lag * D_list[-1]

    items = [[(h * d, ch / float(W_ker)) for h, ch in lag_w.items()] for d in D_list]
    w, a0_true, wf = optimize_trig_fast(items, D_list, K_max, span_lam=span_lam)
    print(f"    [LP {cid}] M={M_max:4d} lam={span_lam:.2f}: a0={a0_true:.6f} vs beta={beta:.6f} (worst_f={wf:.5f}) [{time.time()-t0:.1f}s]", flush=True)
    if a0_true >= beta * 0.992:
        return None

    w_int = [int(round(scale_int * float(v))) for v in w]
    nz = [(d, wi) for d, wi in zip(D_list, w_int) if wi > 0]
    W_tot = sum(wi for _, wi in nz)
    S_d = sum(d * wi for d, wi in nz)
    max_d = max(d for d, _ in nz)
    K_act = max_lag * max_d

    A_int = [0] * (K_act + 1)
    for d, wi in nz:
        for j, cj in lag_w.items():
            A_int[j * d] += wi * cj

    fft_f = 1
    while fft_f < max(32 * K_act, 65536):
        fft_f *= 2
    if fft_f > (1 << 22):
        fft_f = 1 << 22
    buf = np.zeros(fft_f, dtype=np.float64)
    for h in range(1, K_act + 1):
        if A_int[h] != 0:
            buf[h] = float(A_int[h])
    true_min = float(np.fft.rfft(buf).real.min())
    A0_min = int(math.ceil(-true_min)) + 1
    A0_max = (B * W_tot - 1) // 2
    if A0_min > A0_max:
        return None
    slack = A0_max - A0_min
    A0 = A0_min + max(1, slack // 6)
    A_int[0] = A0
    M_sc, Q, margin, _ = exact_fejer_riesz_factor(A_int, K_act)
    denom = B * W_tot - 2 * A0
    W_ub = max(L * max_d + 1, (E_ker * S_d) // denom + 1)
    print(f"    *** [SOS PASS] {cid}: W_{{{ker['family']}}}(3,3) <= {W_ub:,d} (K={K_act}, M={M_sc}) [{time.time()-t0:.1f}s] ***", flush=True)
    return {
        "id": cid, "kernel_id": ker["id"], "family": ker["family"], "coeff_b": c_b,
        "W_ub": W_ub, "K": K_act, "A0": A0, "W_tot": W_tot, "S_d": S_d, "max_d": max_d,
        "M": M_sc, "margin": str(margin), "weights": [[d, wi] for d, wi in nz], "Q": Q,
    }


def main():
    t_all = time.time()
    print("=== V3 PART 1A: E_KER-AWARE POTTS KERNELS & SLASHING W_{a^2+2b^2}(3,3) (PREV 107,203) ===", flush=True)
    c2_kernels = []
    # Small-L kernels (low E_ker / 2W!) + Super-Kernels (high beta!)
    for N_try, st in ((11, [1, 2, 3, 4]), (12, [1, 2, 3, 4]), (13, [1, 2, 3, 4, 6])):
        try:
            kk = build_highs_potts_kernel(f"K_c2_N{N_try}_h", "a2_2b2", 2, N_try, st, max_den=1500)
            c2_kernels.append(kk)
        except Exception as e:
            print(f"  [INFO] K_c2_N{N_try}_h: {e}", flush=True)
    k_c2_17 = solve_potts_kernel_from_bin("K_c2_N17_h", "a2_2b2", 2, OUT_DIR / "c2_N17.bin", [1, 2, 3, 4, 6, 8])
    k_c2_19 = solve_potts_kernel_from_bin("K_c2_N19_h", "a2_2b2", 2, OUT_DIR / "c2_N19.bin", [1, 2, 3, 4, 6, 8, 9])
    for k in (k_c2_17, k_c2_19):
        if k:
            c2_kernels.append(k)

    best_c2_sos = None
    for ker in c2_kernels:
        for M_max, lam in ((180, 0.08), (220, 0.10), (260, 0.14), (320, 0.18)):
            sr = certify_potts_sos_fast(f"W_a2_2b2_3_3_{ker['id']}_M{M_max}", ker, M_max, span_lam=lam)
            if sr and (best_c2_sos is None or sr["W_ub"] < best_c2_sos["W_ub"]):
                best_c2_sos = sr
    if best_c2_sos:
        print(f"  >>> BEST W_{{a^2+2b^2}}(3,3) <= {best_c2_sos['W_ub']:,d} (prev 107,203, via {best_c2_sos['kernel_id']})", flush=True)

    print("\n=== V3 PART 1B: SUPER-KERNELS & FIRST-EVER W_{a^2+3b^2}(3,3) SOS ATTACK ===", flush=True)
    k_c3_17 = solve_potts_kernel_from_bin("K_c3_N17_h", "a2_3b2", 3, OUT_DIR / "c3_N17.bin", [1, 3, 4, 7])
    k_c3_19 = solve_potts_kernel_from_bin("K_c3_N19_h", "a2_3b2", 3, OUT_DIR / "c3_N19.bin", [1, 3, 4, 7, 9])
    k_c3_19_sp = solve_potts_kernel_from_bin("K_c3_N19_sp", "a2_3b2", 3, OUT_DIR / "c3_N19.bin", [1, 3, 4, 7, 9], spectral_reg=0.45)

    best_c3_sos = None
    for ker in [k for k in (k_c3_19, k_c3_19_sp) if k is not None]:
        for M_max in (600, 1200, 2200):
            sr = certify_potts_sos_fast(f"W_a2_3b2_3_3_{ker['id']}_M{M_max}", ker, M_max, span_lam=0.0)
            if sr and (best_c3_sos is None or sr["W_ub"] < best_c3_sos["W_ub"]):
                best_c3_sos = sr
                break

    # Save unique winning/record kernels (keeps verify_push_v3 fast and clean!)
    keep_ids = set()
    kept_kernels = []
    all_cands = c2_kernels + [k for k in (k_c3_17, k_c3_19, k_c3_19_sp) if k is not None]
    needed = {k["id"] for k in (k_c2_17, k_c2_19, k_c3_17, k_c3_19) if k is not None}
    if best_c2_sos:
        needed.add(best_c2_sos["kernel_id"])
    if best_c3_sos:
        needed.add(best_c3_sos["kernel_id"])
    for ker in all_cands:
        if ker["id"] in needed and ker["id"] not in keep_ids:
            keep_ids.add(ker["id"])
            kept_kernels.append({k: v for k, v in ker.items() if not k.startswith("_")})

    sos_bounds = [s for s in (best_c2_sos, best_c3_sos) if s is not None]
    (OUT_DIR / "potts33_v3.json").write_text(
        json.dumps({"kernels": kept_kernels, "sos_bounds": sos_bounds}), encoding="utf-8"
    )

    print("\n=== V3 PART 2: HIGH-DEGREE PURE-SQUARE SARKOZY (W_{n^2}(2,6), W_{n^2}(2,7), & chi>=9 PROBE) ===", flush=True)
    best_sq6 = {"prev_ub": 81309, "new_ub": 81309}
    best_sq7 = {"prev_ub": 1015952, "new_ub": 1015952}
    best_sq8 = {"new_ub": -1}
    V_high = []

    configs_sq = [
        (180, 0.06), (210, 0.08),
        (260, 0.015), (285, 0.0), (285, 0.012),
        (320, 0.0), (320, 0.018), (360, 0.0), (360, 0.015),
        (400, 0.0), (460, 0.0), (540, 0.0),
    ]
    for Smax, lam in configs_sq:
        t0 = time.time()
        sqs = [a * a for a in range(1, Smax + 1)]
        K_max = Smax * Smax
        items = [[(d, 1.0)] for d in sqs]
        w, a0, wf = optimize_trig_fast(items, sqs, K_max, span_lam=lam, max_rounds=24)
        est_span = sum(d * float(v) for d, v in zip(sqs, w))
        est_ub7 = int(est_span / max(1e-9, 1.0 - 6.0 * a0)) if a0 < 1.0 / 6.0 else -1
        print(
            f"  [Sq High] S={Smax:3d} lam={lam:.3f} a0={a0:.6f} (1/6=0.16667, 1/7=0.14286) "
            f"est_ub7={est_ub7:,d} wf={wf:.5f} [{time.time()-t0:.1f}s]",
            flush=True,
        )

        # Only run exact Fejer-Riesz when Smax <= 400 OR it beats a record / cracks 8-color!
        want_cert = (Smax <= 360) or (a0 < 1.0 / 7.0 - 0.001) or (est_ub7 > 0 and est_ub7 < best_sq7["new_ub"] * 0.95)
        if not want_cert:
            continue

        w_int = [int(round(60000 * float(v))) for v in w]
        nz = [(d, wi) for d, wi in zip(sqs, w_int) if wi > 0]
        W_tot = sum(wi for _, wi in nz)
        S_d = sum(d * wi for d, wi in nz)
        K_act = max(d for d, _ in nz)
        A_int = [0] * (K_act + 1)
        for d, wi in nz:
            A_int[d] = wi
        fft_f = 1
        while fft_f < max(16 * K_act, 65536):
            fft_f *= 2
        if fft_f > (1 << 22):
            fft_f = 1 << 22
        buf = np.zeros(fft_f, dtype=np.float64)
        for d, wi in nz:
            buf[d] = float(wi)
        tmin = float(np.fft.rfft(buf).real.min())
        A0_min = int(math.ceil(-tmin)) + 1
        A0 = A0_min + max(2, W_tot // 700)
        A_int[0] = A0
        try:
            M_sc, Q, margin, _ = exact_fejer_riesz_factor(A_int, K_act)
        except Exception as exc:
            print(f"    [WARN] Fejer failed at S={Smax}: {exc}", flush=True)
            continue

        if Smax <= 360:
            V_high.append({
                "K": K_act, "A0": A0, "W_tot": W_tot, "S_span": S_d, "M": M_sc,
                "steps": [[d, wi] for d, wi in nz], "Q": Q,
            })

        if W_tot - 5 * A0 > 0:
            ub6 = max(K_act, S_d // (W_tot - 5 * A0) + 1)
            if ub6 < best_sq6["new_ub"]:
                best_sq6 = {
                    "prev_ub": 81309, "new_ub": ub6, "K": K_act, "A0": A0,
                    "W_tot": W_tot, "S_d": S_d, "M": M_sc, "margin": str(margin),
                    "weights": [[d, wi] for d, wi in nz], "Q": Q,
                }
                print(f"    *** NEW RECORD W_{{n^2}}(2, 6) <= {ub6:,d} (was 81,309!) ***", flush=True)

        if W_tot - 6 * A0 > 0:
            ub7 = max(K_act, S_d // (W_tot - 6 * A0) + 1)
            print(f"    -> W_{{n^2}}(2, 7) <= {ub7:,d} (A0/W={A0/W_tot:.5f}, K={K_act})", flush=True)
            if ub7 < best_sq7["new_ub"]:
                best_sq7 = {
                    "prev_ub": 1015952, "new_ub": ub7, "K": K_act, "A0": A0,
                    "W_tot": W_tot, "S_d": S_d, "M": M_sc, "margin": str(margin),
                    "weights": [[d, wi] for d, wi in nz], "Q": Q,
                }
                print(f"    *** NEW RECORD W_{{n^2}}(2, 7) <= {ub7:,d} (was 1,015,952!) ***", flush=True)

        if W_tot - 7 * A0 > 0:
            ub8 = max(K_act, S_d // (W_tot - 7 * A0) + 1)
            print(f"    *** HISTORIC! W_{{n^2}}(2, 8) <= {ub8:,d} & chi(G(Z,{{n^2}})) >= 9!! ***", flush=True)
            if best_sq8["new_ub"] < 0 or ub8 < best_sq8["new_ub"]:
                best_sq8 = {
                    "new_ub": ub8, "K": K_act, "A0": A0, "W_tot": W_tot, "S_d": S_d,
                    "M": M_sc, "margin": str(margin), "weights": [[d, wi] for d, wi in nz], "Q": Q,
                }

    print("\n=== V3 PART 3: HIGH-DEGREE 2D TENSOR SOS R_{n^2}(2) (PREV <= 2,701,133) ===", flush=True)
    U_high = []
    for Cmax, lam in ((265, 0.04), (290, 0.04), (290, 0.08), (315, 0.05), (345, 0.06)):
        t0 = time.time()
        sq_map = {k * k: k for k in range(1, Cmax + 1)}
        trs = []
        for a in range(1, Cmax + 1):
            for b in range(a + 1, Cmax + 1):
                c2 = a * a + b * b
                if c2 in sq_map:
                    trs.append((a, b, sq_map[c2]))
        K_max = Cmax * Cmax
        items = [[(a * a, 1.0 / 3.0), (b * b, 1.0 / 3.0), (c * c, 1.0 / 3.0)] for (a, b, c) in trs]
        spans = [c * c for (_, _, c) in trs]
        w, a0, _ = optimize_trig_fast(items, spans, K_max, span_lam=lam, max_rounds=24)
        w_int = [int(round(50000 * float(v))) for v in w]
        nz = [(trs[i], w_int[i]) for i in range(len(trs)) if w_int[i] > 0]
        Ku = max(c * c for (_, _, c), _ in nz)
        Au_int = [0] * (Ku + 1)
        Wu = 0
        Su = 0
        for (a, b, c), wi in nz:
            Au_int[a * a] += wi
            Au_int[b * b] += wi
            Au_int[c * c] += wi
            Wu += 3 * wi
            Su += wi * c * c
        fft_f = 1
        while fft_f < max(16 * Ku, 65536):
            fft_f *= 2
        if fft_f > (1 << 22):
            fft_f = 1 << 22
        buf = np.zeros(fft_f, dtype=np.float64)
        for h in range(1, Ku + 1):
            if Au_int[h] != 0:
                buf[h] = float(Au_int[h])
        tmin = float(np.fft.rfft(buf).real.min())
        Au = int(math.ceil(-tmin)) + max(2, int(round(0.0018 * Wu)))
        Au_int[0] = Au
        try:
            Mu, Qu, _, _ = exact_fejer_riesz_factor(Au_int, Ku)
        except Exception as exc:
            print(f"    [WARN] U Fejer failed at Cmax={Cmax}: {exc}", flush=True)
            continue
        print(f"  [U Pyth] Cmax={Cmax:3d} lam={lam:.2f} K_U={Ku:6d} gamma_U={Au/Wu:.5f} S_U/W_U={Su/Wu:.1f} [{time.time()-t0:.1f}s]", flush=True)
        U_high.append({
            "K": Ku, "A0": Au, "W_tot": Wu, "S_span": Su, "M": Mu,
            "triples": [[a, b, c, wi] for (a, b, c), wi in nz], "Q": Qu,
        })

    p2_ts = Path("campaigns/push_v2_results/tensor_sos_results.json")
    if p2_ts.exists():
        d2 = json.loads(p2_ts.read_text())
        if "U" in d2["rect_2d_tensor_sos"]:
            U_high.append(d2["rect_2d_tensor_sos"]["U"])
        if "V" in d2["rect_2d_tensor_sos"]:
            V_high.append(d2["rect_2d_tensor_sos"]["V"])

    best_rect = {"prev_ub": 2701133, "new_ub": 2701133}
    for u in U_high:
        for v in V_high:
            Wu, Wv, Au, Av = u["W_tot"], v["W_tot"], u["A0"], v["A0"]
            denom = 6 * (Wu - Au) * (Wv - Av) - 4 * Wu * Wv
            if denom <= 0:
                continue
            numer = 36 * Wv * u["S_span"] + 8 * Wu * v["S_span"]
            R_ub = max(u["K"], v["K"], numer // denom + 1)
            if R_ub < best_rect["new_ub"]:
                best_rect = {"prev_ub": 2701133, "new_ub": R_ub, "U": u, "V": v}
                prod = (Wu - Au) * (Wv - Av) / (Wu * Wv)
                print(
                    f"  *** NEW 2D TENSOR SOS RECORD! R_{{n^2}}(2) <= {R_ub:,d} "
                    f"(was 2,701,133! K_U={u['K']}, K_V={v['K']}, prod={prod:.5f}) ***",
                    flush=True,
                )

    (OUT_DIR / "high_deg_sos_v3.json").write_text(
        json.dumps({
            "puresq_6col": best_sq6,
            "puresq_7col": best_sq7,
            "puresq_8col": best_sq8,
            "rect_2d_tensor_sos": best_rect,
        }),
        encoding="utf-8",
    )
    print(f"\nDONE push_v3_sos in {time.time()-t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
