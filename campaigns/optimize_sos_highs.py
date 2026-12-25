#!/usr/bin/env python3
"""Offline HiGHS LP + Exact Integer Kronecker Fejer-Riesz SOS Certificate Generator.
Generates exact integer certificates (pairs, weights, A0, M, Q, W_ub / R_ub) for:
  1. Optimal Multiplicative-Semigroup (3, 3) Potts Kernels (c=2: a^2+2b^2, c=3: a^2+3b^2)
     + Record SOS Upper Bound on W_{a^2+2b^2}(3,3) (beating 111,941)
     + FIRST-EVER Zero-Float SOS Upper Bound on W_{a^2+3b^2}(3,3)!
  2. Span-Penalized 6-Color Pure-Square Sarkozy W_{n^2}(2,6) (beating 221,846)
  3. Span-Penalized 2D Tensor-Product SOS R_{n^2}(2) (beating 3,838,974)

All output certificates are independently verified with ZERO floats by verify_push_v2.py.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

OUT_DIR = Path("campaigns").joinpath("push_v2_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def is_quad(n: int, c: int) -> bool:
    if n <= 0:
        return False
    b = 0
    while c * b * b <= n:
        r = n - c * b * b
        a = math.isqrt(r)
        if a * a == r:
            return True
        b += 1
    return False


def _pack_nn(arr, bits):
    n = len(arr)
    if n == 0:
        return 0
    if n == 1:
        return int(arr[0])
    mid = n // 2
    return _pack_nn(arr[:mid], bits) | (_pack_nn(arr[mid:], bits) << (mid * bits))


def _unpack_nn(val, n, bits):
    if n == 0:
        return []
    if n == 1:
        return [val]
    mid = n // 2
    sh = mid * bits
    return _unpack_nn(val & ((1 << sh) - 1), mid, bits) + _unpack_nn(val >> sh, n - mid, bits)


def exact_int_autocorrelation(Q):
    K = len(Q) - 1
    n = K + 1
    Qp = [q if q > 0 else 0 for q in Q]
    Qm = [-q if q < 0 else 0 for q in Q]
    max_q = max(max(Qp, default=0), max(Qm, default=0), 1)
    bits = (n * max_q * max_q).bit_length() + 4

    def conv(A, B):
        return _unpack_nn(_pack_nn(A, bits) * _pack_nn(B, bits), len(A) + len(B) - 1, bits)

    cpp = conv(Qp, Qp[::-1])
    cmm = conv(Qm, Qm[::-1])
    cpm = conv(Qp, Qm[::-1])
    cmp = conv(Qm, Qp[::-1])
    return [cpp[K - h] + cmm[K - h] - cpm[K - h] - cmp[K - h] for h in range(K + 1)]


def exact_fejer_riesz_factor(A_int, K, M_candidates=(10**5, 10**6, 10**7, 10**8)):
    last_margin = -1
    for mult in (16, 64, 256):
        n_fft = 1
        while n_fft < max(mult * (K + 1), 4096):
            n_fft *= 2
        if n_fft > (1 << 22):
            n_fft = 1 << 22
        spec = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        spec[0] = float(A_int[0])
        for h in range(1, K + 1):
            if A_int[h] != 0:
                spec[h] = 0.5 * float(A_int[h])
        vals = n_fft * np.fft.irfft(spec, n=n_fft)
        p_min = float(vals.min())
        if p_min <= 0:
            raise ValueError(f"Not strictly positive on FFT grid! min={p_min}")
        vals_shifted = vals - 0.45 * p_min
        log_mag = 0.5 * np.log(vals_shifted)
        c = np.fft.fft(log_mag) / n_fft
        c_min = np.zeros(n_fft, dtype=np.complex128)
        c_min[0] = c[0]
        c_min[1 : n_fft // 2] = 2.0 * c[1 : n_fft // 2]
        c_min[n_fft // 2] = c[n_fft // 2]
        H = np.exp(np.fft.ifft(c_min) * n_fft)
        q_float = np.real(np.fft.fft(H) / n_fft)[: K + 1]
        for M in M_candidates:
            Q = [int(round(M * float(q))) for q in q_float]
            R = exact_int_autocorrelation(Q)
            M2 = M * M
            E0 = M2 * A_int[0] - R[0]
            l1_err = sum(abs(M2 * A_int[h] - 2 * R[h]) for h in range(1, K + 1))
            margin = E0 - l1_err
            last_margin = margin
            if margin >= 0:
                return M, Q, margin, p_min
    raise RuntimeError(f"Fejer-Riesz certification failed (last_margin={last_margin})")


def enum_3col_no_mono(N, steps):
    triples_at = [[] for _ in range(N)]
    for d in steps:
        for i in range(2 * d, N):
            triples_at[i].append((i - 2 * d, i - d))
    c = [0] * N
    out = []

    def bt(i, seen1):
        if i == N:
            out.append(tuple(c))
            return
        for col in range(3 if seen1 else 2):
            bad = False
            for a, b in triples_at[i]:
                if c[a] == col and c[b] == col:
                    bad = True
                    break
            if not bad:
                c[i] = col
                bt(i + 1, seen1 or (col == 1))

    bt(1, False)
    return out


def build_highs_potts_kernel(kid, family, coeff_b, N, steps, max_den=2000):
    t0 = time.time()
    cols = enum_3col_no_mono(N, steps)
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

    # Vectorized orbit Potts matrix (int8 -> float64)
    col_arr = np.array(cols, dtype=np.int8)
    M = len(cols)
    A_orb_int = np.zeros((M, O), dtype=np.int16)
    for oi, orb in enumerate(orbits):
        s = np.zeros(M, dtype=np.int16)
        for k in orb:
            u, v = pairs[k]
            s += np.where(col_arr[:, u] == col_arr[:, v], 2, -1).astype(np.int16)
        A_orb_int[:, oi] = s

    # Cutting-plane HiGHS LP when M > 4000, direct HiGHS otherwise!
    if M <= 6000:
        active_idx = np.arange(M)
    else:
        rng = np.random.default_rng(42)
        active_idx = np.sort(rng.choice(M, size=2500, replace=False))

    y = None
    for rnd in range(25):
        A_sub = A_orb_int[active_idx].astype(np.float64)
        res = linprog(
            np.append(np.zeros(O), 1.0),
            A_ub=np.hstack([A_sub, -np.ones((len(active_idx), 1))]),
            b_ub=np.zeros(len(active_idx)),
            A_eq=np.hstack([orb_sz.reshape(1, -1), np.zeros((1, 1))]),
            b_eq=np.array([1.0]),
            bounds=[(0.0, None)] * O + [(None, None)],
            method="highs",
        )
        assert res.success, f"LP failed for {kid}: {res.message}"
        y = res.x[:-1]
        t_val = float(res.x[-1])
        all_vals = A_orb_int.astype(np.float64) @ y
        worst_val = float(all_vals.max())
        if worst_val <= t_val + 1e-6 or len(active_idx) == M:
            break
        viol = np.where(all_vals > t_val + 1e-6)[0]
        top_v = viol[np.argsort(all_vals[viol])[-800:]]
        active_idx = np.unique(np.concatenate([active_idx, top_v]))

    best = None
    for scale in (80, 150, 300, 600, 1200, max_den):
        yi = np.round(y * scale).astype(np.int64)
        W_try = int(np.sum(yi * orb_sz.astype(np.int64)))
        if W_try <= 0:
            continue
        mx = int((A_orb_int.astype(np.int64) @ yi).max())
        if mx < 0:
            g = math.gcd(-mx, int(np.gcd.reduce(yi)))
            yi //= g
            B_try = (-mx) // g
            W_try //= g
            beta = B_try / (2.0 * W_try)
            if best is None or beta > best[0] + 1e-7 or (abs(beta - best[0]) <= 1e-7 and W_try < best[1]):
                best = (beta, W_try, B_try, yi.copy())
    assert best is not None, f"No positive integer Potts kernel for {kid}"
    beta, W_ker, B, yi = best
    L = N - 1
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
        f"  [HiGHS KER] {kid:14s}: N={N:2d} cols={M:6d} W={W_ker:4d} B={B:3d} "
        f"beta={beta:.6f} E={E_ker} [{time.time()-t0:.1f}s]",
        flush=True,
    )
    return {
        "id": kid,
        "family": family,
        "coeff_b": coeff_b,
        "N": N,
        "L": L,
        "steps": steps,
        "num_cols": M,
        "W_ker": W_ker,
        "B": B,
        "E_ker": E_ker,
        "pairs": nz_pairs,
        "_lag_w": lag_w,
        "_beta": beta,
    }


def optimize_trig_highs(items_lag_coeffs, spans, K_max, span_lam=0.0, max_rounds=24):
    """Exact HiGHS FFT-peak cutting-plane LP:
       min a0 + span_lam * sum (span_i / K_max) * w_i
       s.t. a0 + sum w_i f_i(theta) >= 0,  sum w_i = 1, w_i >= 0."""
    m = len(items_lag_coeffs)
    fft_n = 1
    while fft_n < max(16 * (K_max + 1), 65536):
        fft_n *= 2
    if fft_n > (1 << 21):
        fft_n = 1 << 21

    active = sorted(set(np.linspace(0, fft_n // 2, 1000, dtype=int)))
    for q in range(2, 32):
        for p in range(1, q // 2 + 1):
            active.append(int(round(fft_n * p / q)))
    active = sorted(set(active))

    c_obj = np.zeros(m + 1, dtype=np.float64)
    c_obj[0] = 1.0
    if span_lam > 0.0:
        for i in range(m):
            c_obj[i + 1] = span_lam * (spans[i] / float(K_max))

    w = None
    true_a0 = 1e9
    for rd in range(max_rounds):
        th = (2.0 * np.pi / fft_n) * np.array(active, dtype=np.float64)
        C = np.zeros((len(active), m), dtype=np.float64)
        for i, terms in enumerate(items_lag_coeffs):
            col = np.zeros(len(active), dtype=np.float64)
            for h, cf in terms:
                col += cf * np.cos(h * th)
            C[:, i] = col
        res = linprog(
            c_obj,
            A_ub=np.hstack([-np.ones((len(active), 1)), -C]),
            b_ub=np.zeros(len(active)),
            A_eq=np.array([[0.0] + [1.0] * m]),
            b_eq=np.array([1.0]),
            bounds=[(0.0, 2.0)] + [(0.0, None)] * m,
            method="highs",
        )
        assert res.success, f"Trig LP failed: {res.message}"
        a0 = float(res.x[0])
        w = res.x[1:]
        buf = np.zeros(fft_n, dtype=np.float64)
        for i, wi in enumerate(w):
            if wi > 1e-12:
                for h, cf in items_lag_coeffs[i]:
                    buf[h] += wi * cf
        vals = np.fft.rfft(buf).real
        true_a0 = -float(vals.min())
        if true_a0 <= a0 + 2e-4:
            break
        top = np.argsort(vals)[:60]
        active = sorted(set(active) | {int(x) for x in top})
    return w, true_a0


def certify_potts_sos_highs(cid, ker, M_max, span_lam=0.0, scale_int=40000):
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
    w, a0_true = optimize_trig_highs(items, D_list, K_max, span_lam=span_lam)
    print(f"    [LP {cid}] M={M_max} lam={span_lam}: a0={a0_true:.6f} vs beta={beta:.6f}", flush=True)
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
    A0 = A0_min + max(1, slack // 5)
    A_int[0] = A0

    M_scale, Q, margin, _ = exact_fejer_riesz_factor(A_int, K_act)
    denom = B * W_tot - 2 * A0
    W_ub = max(L * max_d + 1, (E_ker * S_d) // denom + 1)
    print(
        f"    *** [SOS PASS] {cid}: W_{{{ker['family']}}}(3,3) <= {W_ub:,d} "
        f"(K={K_act}, M={M_scale}, margin={margin:,d}) [{time.time()-t0:.1f}s] ***",
        flush=True,
    )
    return {
        "id": cid,
        "family": ker["family"],
        "coeff_b": c_b,
        "kernel_id": ker["id"],
        "K": K_act,
        "max_d": max_d,
        "W_ub": W_ub,
        "A0": A0,
        "W_tot": W_tot,
        "S_d": S_d,
        "M": M_scale,
        "margin": str(margin),
        "weights": [[d, wi] for d, wi in nz],
        "Q": Q,
    }


def main():
    t_all = time.time()
    print("=== PART 1: EXACT HiGHS MULTIPLICATIVE-SEMIGROUP (3, 3) POTTS KERNELS & SOS ===", flush=True)
    kernels = []
    sos_bounds = []

    # 1A: a^2 + 2b^2 super-kernels (steps {1,2,3,4,6,8})
    ker_c2_13 = build_highs_potts_kernel("K_c2_N13_h", "a2_2b2", 2, 13, [1, 2, 3, 4, 6], max_den=1500)
    ker_c2_15 = build_highs_potts_kernel("K_c2_N15_h", "a2_2b2", 2, 15, [1, 2, 3, 4, 6], max_den=2000)
    ker_c2_16 = build_highs_potts_kernel("K_c2_N16_h", "a2_2b2", 2, 16, [1, 2, 3, 4, 6], max_den=2000)
    kernels.extend([ker_c2_13, ker_c2_15, ker_c2_16])

    best_c2_sos = None
    for ker in (ker_c2_13, ker_c2_15, ker_c2_16):
        for M_max, lam in ((140, 0.0), (180, 0.02), (240, 0.04), (320, 0.06)):
            sr = certify_potts_sos_highs(f"W_a2_2b2_3_3_{ker['id']}_M{M_max}", ker, M_max, span_lam=lam)
            if sr and (best_c2_sos is None or sr["W_ub"] < best_c2_sos["W_ub"]):
                best_c2_sos = sr
    if best_c2_sos:
        sos_bounds.append(best_c2_sos)

    # 1B: a^2 + 3b^2 FIRST-EVER Potts Kernels & FIRST-EVER Zero-Float SOS Upper Bound!
    ker_c3_13 = build_highs_potts_kernel("K_c3_N13_h", "a2_3b2", 3, 13, [1, 3, 4], max_den=1500)
    ker_c3_15 = build_highs_potts_kernel("K_c3_N15_h", "a2_3b2", 3, 15, [1, 3, 4, 7], max_den=2500)
    kernels.extend([ker_c3_13, ker_c3_15])

    best_c3_sos = None
    for M_max, lam in ((320, 0.0), (500, 0.0), (750, 0.01), (1100, 0.02)):
        sr = certify_potts_sos_highs(f"W_a2_3b2_3_3_{ker_c3_15['id']}_M{M_max}", ker_c3_15, M_max, span_lam=lam)
        if sr and (best_c3_sos is None or sr["W_ub"] < best_c3_sos["W_ub"]):
            best_c3_sos = sr
            break  # Found first! Also try one tighter span_lam below
    if best_c3_sos:
        sr2 = certify_potts_sos_highs(f"W_a2_3b2_3_3_{ker_c3_15['id']}_opt", ker_c3_15, best_c3_sos["max_d"] + 150, span_lam=0.015)
        if sr2 and sr2["W_ub"] < best_c3_sos["W_ub"]:
            best_c3_sos = sr2
        sos_bounds.append(best_c3_sos)

    # Save Module 1 HiGHS kernels + SOS into potts33_breakthrough.json (merging or writing dedicated file)
    clean_kernels = [{k: v for k, v in ker.items() if not k.startswith("_")} for ker in kernels]
    (OUT_DIR / "potts33_highs.json").write_text(
        json.dumps({"kernels": clean_kernels, "sos_bounds": sos_bounds}, indent=2), encoding="utf-8"
    )

    print("\n=== PART 2: SPAN-PENALIZED 6-COLOR PURE-SQUARE W_{n^2}(2, 6) (PREV <= 221,846) ===", flush=True)
    best_sq6 = {"prev_ub": 221846, "new_ub": 221846, "weights": [], "Q": []}
    for Dmax in (100, 115, 130, 145):
        sqs = [a * a for a in range(1, Dmax + 1)]
        K_max = Dmax * Dmax
        items = [[(d, 1.0)] for d in sqs]
        for lam in (0.0, 0.04, 0.10, 0.18):
            w, a0 = optimize_trig_highs(items, sqs, K_max, span_lam=lam)
            if a0 >= 0.1995:
                continue
            w_int = [int(round(50000 * float(v))) for v in w]
            nz = [(d, wi) for d, wi in zip(sqs, w_int) if wi > 0]
            W_tot = sum(wi for _, wi in nz)
            S_d = sum(d * wi for d, wi in nz)
            K_act = max(d for d, _ in nz)
            A_int = [0] * (K_act + 1)
            for d, wi in nz:
                A_int[d] = wi
            fft_f = 1
            while fft_f < max(32 * K_act, 65536):
                fft_f *= 2
            if fft_f > (1 << 22):
                fft_f = 1 << 22
            buf = np.zeros(fft_f, dtype=np.float64)
            for d, wi in nz:
                buf[d] = float(wi)
            tmin = float(np.fft.rfft(buf).real.min())
            A0_min = int(math.ceil(-tmin)) + 1
            A0_max = (W_tot - 1) // 5
            if A0_min > A0_max:
                continue
            A0 = A0_min + max(1, (A0_max - A0_min) // 5)
            A_int[0] = A0
            try:
                M_sc, Q, margin, _ = exact_fejer_riesz_factor(A_int, K_act)
            except Exception:
                continue
            ub = max(K_act, S_d // (W_tot - 5 * A0) + 1)
            print(f"  [6-Col Sq] D={Dmax} lam={lam:.2f} A0/W={A0/W_tot:.5f} => W_{{n^2}}(2,6) <= {ub:,d}", flush=True)
            if ub < best_sq6["new_ub"]:
                best_sq6 = {
                    "prev_ub": 221846,
                    "new_ub": ub,
                    "K": K_act,
                    "A0_half": A0,
                    "M": M_sc,
                    "weights": [[d, wi] for d, wi in nz],
                    "Q": Q,
                }
                print(f"  *** NEW RECORD W_{{n^2}}(2,6) <= {ub:,d} (was 221,846!) ***", flush=True)

    print("\n=== PART 3: SPAN-PENALIZED 2D TENSOR SOS R_{n^2}(2) (PREV <= 3,838,974) ===", flush=True)
    U_cands = []
    for Cmax in (185, 225, 260):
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
        for lam in (0.0, 0.03, 0.08):
            w, a0 = optimize_trig_highs(items, spans, K_max, span_lam=lam)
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
            Au = int(math.ceil(-tmin)) + max(2, int(round(0.002 * Wu)))
            Au_int[0] = Au
            try:
                Mu, Qu, _, _ = exact_fejer_riesz_factor(Au_int, Ku)
            except Exception:
                continue
            print(f"  [U Pyth] Cmax={Cmax} lam={lam:.2f} K_U={Ku} gamma_U={Au/Wu:.5f} S_U/W_U={Su/Wu:.1f}", flush=True)
            U_cands.append(
                {
                    "K": Ku,
                    "A0": Au,
                    "W_tot": Wu,
                    "S_span": Su,
                    "M": Mu,
                    "triples": [[a, b, c, wi] for (a, b, c), wi in nz],
                    "Q": Qu,
                }
            )

    V_cands = []
    for Smax in (165, 210, 250):
        sqs = [a * a for a in range(1, Smax + 1)]
        K_max = Smax * Smax
        items = [[(d, 1.0)] for d in sqs]
        for lam in (0.0, 0.03, 0.08):
            w, a0 = optimize_trig_highs(items, sqs, K_max, span_lam=lam)
            w_int = [int(round(50000 * float(v))) for v in w]
            nz = [(sqs[i], w_int[i]) for i in range(len(sqs)) if w_int[i] > 0]
            Kv = max(d for d, _ in nz)
            Av_int = [0] * (Kv + 1)
            Wv = 0
            Sv = 0
            for d, wi in nz:
                Av_int[d] = wi
                Wv += wi
                Sv += wi * d
            fft_f = 1
            while fft_f < max(16 * Kv, 65536):
                fft_f *= 2
            if fft_f > (1 << 22):
                fft_f = 1 << 22
            buf = np.zeros(fft_f, dtype=np.float64)
            for d, wi in nz:
                buf[d] = float(wi)
            tmin = float(np.fft.rfft(buf).real.min())
            Av = int(math.ceil(-tmin)) + max(2, int(round(0.002 * Wv)))
            Av_int[0] = Av
            try:
                Mv, Qv, _, _ = exact_fejer_riesz_factor(Av_int, Kv)
            except Exception:
                continue
            print(f"  [V Sq  ] Smax={Smax} lam={lam:.2f} K_V={Kv} gamma_V={Av/Wv:.5f} S_V/W_V={Sv/Wv:.1f}", flush=True)
            V_cands.append(
                {
                    "K": Kv,
                    "A0": Av,
                    "W_tot": Wv,
                    "S_span": Sv,
                    "M": Mv,
                    "steps": [[d, wi] for d, wi in nz],
                    "Q": Qv,
                }
            )

    best_rect = {"prev_ub": 3838974, "new_ub": 3838974}
    for u in U_cands:
        for v in V_cands:
            Wu, Wv, Au, Av = u["W_tot"], v["W_tot"], u["A0"], v["A0"]
            denom = 6 * (Wu - Au) * (Wv - Av) - 4 * Wu * Wv
            if denom <= 0:
                continue
            numer = 36 * Wv * u["S_span"] + 8 * Wu * v["S_span"]
            R_ub = max(u["K"], v["K"], numer // denom + 1)
            if R_ub < best_rect["new_ub"]:
                best_rect = {"prev_ub": 3838974, "new_ub": R_ub, "U": u, "V": v}
                prod = (Wu - Au) * (Wv - Av) / (Wu * Wv)
                print(
                    f"  *** NEW 2D TENSOR SOS RECORD! R_{{n^2}}(2) <= {R_ub:,d} "
                    f"(was 3,838,974! K_U={u['K']}, K_V={v['K']}, prod={prod:.5f}) ***",
                    flush=True,
                )

    (OUT_DIR / "tensor_sos_results.json").write_text(
        json.dumps({"puresq_6col": best_sq6, "rect_2d_tensor_sos": best_rect}), encoding="utf-8"
    )
    print(f"\nDONE HiGHS SOS optimization in {time.time()-t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
