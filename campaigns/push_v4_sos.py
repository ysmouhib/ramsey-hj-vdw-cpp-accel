#!/usr/bin/env python3
"""Research Push v4 — Dantzig-Wolfe Column-Generation + Local-Minima Cutting-Plane HiGHS SOS.

Breakthrough targets:
  1. Pure Squares {n^2}:
     - Column-generation SOS up to S=900 attacking chi(G(Z, {n^2})) >= 10 & explicit W_{n^2}(2, 9)!
     - Slash W_{n^2}(2, 6) (and via Pythagorean 3-clique projection: R_{n^2}(2) & H_{n^2}(2,2)) < 60,000!
     - Slash W_{n^2}(2, 8) well below 3,881,904!
  2. Potts (3, 3) Super-Kernels:
     - Crush W_{a^2+3b^2}(3, 3) SOS BELOW the published 3,052,563 frontier (using K_c3_N19/N20/N21 + span_lam)!
     - Slash W_{a^2+2b^2}(3, 3) BELOW 92,597 (targeting < 80,000 via N=9,10,11 E_ker-optimal kernels)!
  3. Brand-New Polynomial Distance Families (First-Ever Zero-Float Fejer-Riesz SOS):
     - Shifted Squares {n^2 - 1}: explicit W_{n^2-1}(2, r) & chi(G(Z, {n^2-1})) >= r + 1!

All output certificates are independently verified with ZERO floats by verify_push_v4.py.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from optimize_sos_highs import (
    build_highs_potts_kernel,
    exact_fejer_riesz_factor,
    is_quad,
)
from push_v3_sos import (
    certify_potts_sos_fast,
    optimize_trig_fast,
    solve_potts_kernel_from_bin,
)

OUT_DIR = Path("campaigns").joinpath("push_v4_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def optimize_1d_colgen_highs(D_all, span_lam=0.0, init_limit=300, max_outer=8, max_inner=20, tol=1.5e-4):
    """Dantzig-Wolfe Column-Generation + Strict-Local-Minima Cutting-Plane HiGHS LP
    for 1D single-step families D_all = [d_1, ..., d_M] (up to K = 1,000,000!)."""
    D_arr = np.asarray(D_all, dtype=np.int64)
    M_all = len(D_arr)
    K_max = int(D_arr[-1])

    fft_n = 1
    while fft_n < max(8 * (K_max + 1), 65536):
        fft_n *= 2
    if fft_n > (1 << 23):
        fft_n = 1 << 23

    # Initial columns: small indices + evenly spaced + highly-divisible indices
    if M_all <= init_limit:
        col_idx = list(range(M_all))
    else:
        chosen = set(range(min(180, M_all)))
        # Add indices whose 1-based rank is divisible by 6, 10, 12, 15, or 30
        for i in range(M_all):
            r = i + 1
            if r % 6 == 0 or r % 10 == 0 or r % 15 == 0:
                chosen.add(i)
        if len(chosen) > init_limit + 120:
            # Subsample evenly beyond 180
            rest = sorted(x for x in chosen if x >= 180)
            step = max(1, len(rest) // init_limit)
            chosen = set(range(180)) | set(rest[::step])
        col_idx = sorted(chosen)

    init_f = set(int(x) for x in np.linspace(0, fft_n // 2, 512, dtype=int))
    for q in range(2, 42):
        for p in range(1, q // 2 + 1):
            init_f.add(int(round(fft_n * p / q)))
    active_f = sorted(init_f)
    active_f_set = set(active_f)

    best_w_full = None
    best_a0 = 1e9
    best_wf = 0.0

    for outer in range(max_outer):
        D_sub = D_arr[col_idx].astype(np.float64)
        m = len(col_idx)
        th = (2.0 * np.pi / fft_n) * np.asarray(active_f, dtype=np.float64)
        C = np.cos(np.outer(th, D_sub))

        c_obj = np.zeros(m + 1, dtype=np.float64)
        c_obj[0] = 1.0
        if span_lam > 0.0:
            c_obj[1:] = span_lam * (D_sub / float(K_max))

        res = None
        w_sub = None
        true_a0 = 1e9
        wf = 0.0
        for rd in range(max_inner):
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
            assert res.success, f"ColGen LP failed: {res.message}"
            a0 = float(res.x[0])
            w_sub = res.x[1:]
            buf = np.zeros(fft_n, dtype=np.float64)
            nz = np.where(w_sub > 1e-12)[0]
            buf[D_arr[col_idx][nz]] = w_sub[nz]
            vals = np.fft.rfft(buf).real
            min_idx = int(np.argmin(vals))
            true_a0 = -float(vals[min_idx])
            wf = min_idx / float(fft_n)
            if true_a0 <= a0 + tol:
                break

            is_min = np.zeros(len(vals), dtype=bool)
            is_min[0] = vals[0] <= vals[1]
            is_min[-1] = vals[-1] <= vals[-2]
            is_min[1:-1] = (vals[1:-1] <= vals[:-2]) & (vals[1:-1] <= vals[2:])
            cand = np.where(is_min & (vals < -a0 - tol * 0.5))[0]
            if len(cand) == 0:
                cand = np.array([min_idx], dtype=np.int64)
            else:
                cand = cand[np.argsort(vals[cand])[:45]]
            new_f = [int(x) for x in cand if int(x) not in active_f_set]
            if not new_f:
                if min_idx not in active_f_set:
                    new_f = [min_idx]
                else:
                    break
            active_f.extend(new_f)
            active_f_set.update(new_f)
            th_new = (2.0 * np.pi / fft_n) * np.asarray(new_f, dtype=np.float64)
            C = np.vstack([C, np.cos(np.outer(th_new, D_sub))])

        if true_a0 < best_a0:
            best_a0 = true_a0
            best_wf = wf
            best_w_full = np.zeros(M_all, dtype=np.float64)
            best_w_full[col_idx] = w_sub

        if M_all <= len(col_idx) or outer + 1 == max_outer:
            break

        # Dual pricing over ALL M_all columns using active dual multipliers mu >= 0!
        mu = -res.ineqlin.marginals
        nz_f = np.where(mu > 1e-10)[0]
        if len(nz_f) == 0:
            break
        mu_nz = mu[nz_f]
        th_nz = (2.0 * np.pi / fft_n) * np.asarray([active_f[j] for j in nz_f], dtype=np.float64)
        # Dual score for column i: sum_j mu_j * cos(D_i * th_j) - span_lam * D_i / K_max
        # (Wait: in minimization with c_i = span_lam * D_i / K_max, reduced cost is c_i - nu - sum mu_j C_{j,i},
        #  so entering columns MAXIMIZE sum_j mu_j C_{j,i} - c_i!)
        scores = mu_nz @ np.cos(np.outer(th_nz, D_arr.astype(np.float64)))
        if span_lam > 0.0:
            scores -= span_lam * (D_arr.astype(np.float64) / float(K_max))
        cur_set = set(col_idx)
        nu = float(res.eqlin.marginals[0])  # optimal value of dual (nu ~ a0 + lam*mean_span)
        # Check max violation among excluded columns
        mask_out = np.array([i not in cur_set for i in range(M_all)], dtype=bool)
        if not np.any(mask_out):
            break
        out_idx = np.where(mask_out)[0]
        out_scores = scores[out_idx]
        # Threshold: best current active column score
        act_max = float(scores[col_idx].max())
        order = np.argsort(out_scores)[::-1]
        entering = [int(out_idx[k]) for k in order[:70] if out_scores[k] > act_max - 5e-4]
        if not entering:
            break
        # Keep all currently nonzero columns + top entering columns (prune stale zero columns if > 480)
        keep = [col_idx[i] for i in range(len(col_idx)) if w_sub[i] > 1e-9]
        if len(keep) + len(entering) < 350:
            keep = col_idx
        col_idx = sorted(set(keep) | set(entering))

    return best_w_full, best_a0, best_wf


def certify_1d_sos_from_weights(D_all, w, scale_int=60000, margin_div=700, M_cands=(10**5, 10**6, 10**7)):
    w_int = [int(round(scale_int * float(v))) for v in w]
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
    if fft_f > (1 << 23):
        fft_f = 1 << 23
    buf = np.zeros(fft_f, dtype=np.float64)
    for d, wi in nz:
        buf[d] += float(wi)
    tmin = float(np.fft.rfft(buf).real.min())
    A0_min = int(math.ceil(-tmin)) + 1
    A0 = A0_min + max(2, W_tot // margin_div)
    A_int[0] = A0
    M_sc, Q, margin, _ = exact_fejer_riesz_factor(A_int, K_act, M_candidates=M_cands)
    return {
        "K": K_act, "A0": A0, "W_tot": W_tot, "S_d": S_d, "M": M_sc,
        "margin": str(margin), "weights": [[d, wi] for d, wi in nz], "Q": Q,
    }


def main():
    t_all = time.time()

    # =========================================================================
    # PART 1: POTTS (3,3) SUPER-KERNELS — CRUSH W_{a^2+2b^2}(3,3) < 92,597
    #         AND CRUSH W_{a^2+3b^2}(3,3) BELOW PUBLISHED 3,052,563!
    # =========================================================================
    print("=== V4 PART 1A: E_KER-OPTIMAL W_{a^2+2b^2}(3,3) (PREV 92,597) ===", flush=True)
    c2_kers = []
    for N_try, st in ((9, [1, 2, 3, 4]), (10, [1, 2, 3, 4]), (11, [1, 2, 3, 4])):
        try:
            kk = build_highs_potts_kernel(f"K_c2_N{N_try}_h", "a2_2b2", 2, N_try, st, max_den=1500)
            c2_kers.append(kk)
        except Exception as e:
            print(f"  [INFO] K_c2_N{N_try}_h: {e}", flush=True)

    best_c2 = {"W_ub": 92597}
    for ker in c2_kers:
        for M_max, lam in ((340, 0.16), (400, 0.20), (480, 0.25)):
            sr = certify_potts_sos_fast(f"W_a2_2b2_3_3_{ker['id']}_M{M_max}", ker, M_max, span_lam=lam)
            if sr and sr["W_ub"] < best_c2["W_ub"]:
                best_c2 = sr
                print(f"    *** NEW RECORD W_{{a^2+2b^2}}(3,3) <= {sr['W_ub']:,d} (was 92,597!) ***", flush=True)

    print("\n=== V4 PART 1B: CRUSH W_{a^2+3b^2}(3,3) BELOW PUBLISHED 3,052,563 ===", flush=True)
    c3_kers = []
    # Load K_c3_N19_h from v3 + build K_c3_N20_h / K_c3_N21_h from v4 .bin dumps!
    pillar3_potts = Path("campaigns/push_v3_results/potts33_v3.json")
    if pillar3_potts.exists():
        for kk in json.loads(pillar3_potts.read_text())["kernels"]:
            if kk["id"] == "K_c3_N19_h":
                lw = {}
                for u, v, wv in kk["pairs"]:
                    lw[v - u] = lw.get(v - u, 0) + wv
                kk["_lag_w"] = lw
                kk["_beta"] = kk["B"] / (2.0 * kk["W_ker"])
                c3_kers.append(kk)
    for kid, bname in (("K_c3_N20_h", "c3_N20.bin"), ("K_c3_N21_h", "c3_N21.bin")):
        bp = OUT_DIR / bname
        if bp.exists():
            kk = solve_potts_kernel_from_bin(kid, "a2_3b2", 3, bp, [1, 3, 4, 7, 9], max_den=2500)
            if kk:
                c3_kers.append(kk)

    best_c3 = {"W_ub": 6620453}
    for ker in sorted(c3_kers, key=lambda x: -x["_beta"]):
        for M_max, lam in ((1400, 0.004), (1700, 0.008), (2000, 0.012), (2400, 0.015)):
            sr = certify_potts_sos_fast(f"W_a2_3b2_3_3_{ker['id']}_M{M_max}", ker, M_max, span_lam=lam)
            if sr and sr["W_ub"] < best_c3["W_ub"]:
                best_c3 = sr
                print(f"    *** NEW RECORD W_{{a^2+3b^2}}(3,3) <= {sr['W_ub']:,d} (v3: 6.62M, pub: 3.05M!) ***", flush=True)

    keep_k = []
    seen_k = set()
    needed = set()
    if "kernel_id" in best_c2:
        needed.add(best_c2["kernel_id"])
    if "kernel_id" in best_c3:
        needed.add(best_c3["kernel_id"])
    for kk in c3_kers:
        if kk["id"] in ("K_c3_N20_h", "K_c3_N21_h"):
            needed.add(kk["id"])
    for kk in c2_kers + c3_kers:
        if kk["id"] in needed and kk["id"] not in seen_k:
            seen_k.add(kk["id"])
            keep_k.append({k: v for k, v in kk.items() if not k.startswith("_")})
    sos_potts = [s for s in (best_c2, best_c3) if "kernel_id" in s]
    (OUT_DIR / "potts33_v4.json").write_text(
        json.dumps({"kernels": keep_k, "sos_bounds": sos_potts}), encoding="utf-8"
    )

    # =========================================================================
    # PART 2: PURE SQUARES {n^2} — SLASH W(2,6)/R(2) < 60k, SLASH W(2,8),
    #         AND ATTACK chi(G(Z,{n^2})) >= 10 / W_{n^2}(2, 9)!
    # =========================================================================
    print("\n=== V4 PART 2: PURE SQUARES — W(2,6)/R(2) < 60k, W(2,8), & chi >= 10 ATTACK ===", flush=True)
    best_sq6 = {"prev_ub": 65279, "new_ub": 65279}
    best_sq8 = {"prev_ub": 3881904, "new_ub": 3881904}
    best_sq9 = {"new_ub": -1}

    # 2A: Fine sweep for W_{n^2}(2,6) -> directly gives R_{n^2}(2) <= W_{n^2}(2,6) & H_{n^2}(2,2) <= W+25!
    for Smax, lam in ((190, 0.09), (205, 0.11), (225, 0.13), (245, 0.15)):
        t0 = time.time()
        sqs = [a * a for a in range(1, Smax + 1)]
        w, a0, wf = optimize_1d_colgen_highs(sqs, span_lam=lam)
        if a0 < 0.198:
            cert = certify_1d_sos_from_weights(sqs, w, scale_int=60000, margin_div=900)
            W_tot, A0, S_d, K_act = cert["W_tot"], cert["A0"], cert["S_d"], cert["K"]
            if W_tot - 5 * A0 > 0:
                ub6 = max(K_act, S_d // (W_tot - 5 * A0) + 1)
                print(f"  [Sq6] S={Smax} lam={lam:.2f} a0={a0:.5f} => W_{{n^2}}(2,6) & R_{{n^2}}(2) <= {ub6:,d} [{time.time()-t0:.1f}s]", flush=True)
                if ub6 < best_sq6["new_ub"]:
                    best_sq6 = dict(cert, prev_ub=65279, new_ub=ub6)
                    print(f"    *** NEW RECORD W_{{n^2}}(2,6) & R_{{n^2}}(2) <= {ub6:,d}! ***", flush=True)

    # 2B: Column-generation high-S sweep for W_{n^2}(2,8) & chi >= 10 (W_{n^2}(2,9): a0 < 1/8 = 0.125)!
    for Smax, lam in ((560, 0.008), (640, 0.006), (720, 0.0), (840, 0.0), (960, 0.0)):
        t0 = time.time()
        sqs = [a * a for a in range(1, Smax + 1)]
        w, a0, wf = optimize_1d_colgen_highs(sqs, span_lam=lam, init_limit=320, max_outer=7)
        print(
            f"  [Sq ColGen] S={Smax:3d} lam={lam:.3f} a0={a0:.6f} (1/7=0.14286, 1/8=0.12500) "
            f"wf={wf:.5f} [{time.time()-t0:.1f}s]",
            flush=True,
        )
        want_cert = (Smax <= 640 and a0 < 1.0 / 7.0 - 0.001) or (a0 < 1.0 / 8.0 - 0.0005)
        if not want_cert:
            continue
        try:
            cert = certify_1d_sos_from_weights(sqs, w, scale_int=80000, margin_div=1000, M_cands=(10**6, 10**7, 10**8))
        except Exception as exc:
            print(f"    [WARN] Fejer failed at S={Smax}: {exc}", flush=True)
            continue
        W_tot, A0, S_d, K_act = cert["W_tot"], cert["A0"], cert["S_d"], cert["K"]
        if W_tot - 7 * A0 > 0:
            ub8 = max(K_act, S_d // (W_tot - 7 * A0) + 1)
            print(f"    -> W_{{n^2}}(2, 8) <= {ub8:,d} (A0/W={A0/W_tot:.5f}, K={K_act})", flush=True)
            if ub8 < best_sq8["new_ub"]:
                best_sq8 = dict(cert, prev_ub=3881904, new_ub=ub8)
                print(f"    *** NEW RECORD W_{{n^2}}(2, 8) <= {ub8:,d} (was 3,881,904!) ***", flush=True)
        if W_tot - 8 * A0 > 0:
            ub9 = max(K_act, S_d // (W_tot - 8 * A0) + 1)
            print(f"    *** HISTORIC! W_{{n^2}}(2, 9) <= {ub9:,d} & chi(G(Z,{{n^2}})) >= 10!! ***", flush=True)
            if best_sq9["new_ub"] < 0 or ub9 < best_sq9["new_ub"]:
                best_sq9 = dict(cert, new_ub=ub9)
                break

    # =========================================================================
    # PART 3: BRAND-NEW FAMILIES — PURE CUBES {n^3} & SHIFTED SQUARES {n^2 - 1}
    # =========================================================================
    print("\n=== V4 PART 3: FIRST-EVER PURE CUBES {n^3} & SHIFTED SQUARES {n^2 - 1} CHROMATIC SOS ===", flush=True)
    new_families = []

    # 3A. Pure Cubes {n^3}: test S = 35, 50, 65 (K <= 274,625)
    best_cube_r = 0
    best_cube_rec = None
    for Smax in (35, 50, 65):
        t0 = time.time()
        cubes = [a * a * a for a in range(1, Smax + 1)]
        w, a0, wf = optimize_1d_colgen_highs(cubes, span_lam=0.0, init_limit=100, max_outer=2)
        print(f"  [Cubes n^3] S={Smax:2d} K={cubes[-1]:6d} a0={a0:.6f} (1/r_max => r={int(1.0/max(a0,1e-9))+1}) [{time.time()-t0:.1f}s]", flush=True)
        if a0 < 0.48:
            try:
                cert = certify_1d_sos_from_weights(cubes, w, scale_int=60000, margin_div=800)
                W_tot, A0, S_d, K_act = cert["W_tot"], cert["A0"], cert["S_d"], cert["K"]
                # Max r such that W_tot - (r - 1) * A0 > 0
                r_max = (W_tot - 1) // A0 + 1
                if r_max >= 2 and W_tot - (r_max - 1) * A0 > 0:
                    ub = max(K_act, S_d // (W_tot - (r_max - 1) * A0) + 1)
                    print(f"    *** [CUBES PASS] W_{{n^3}}(2, {r_max}) <= {ub:,d} & chi(G(Z,{{n^3}})) >= {r_max+1}! ***", flush=True)
                    if r_max > best_cube_r or (r_max == best_cube_r and (best_cube_rec is None or ub < best_cube_rec["W_ub"])):
                        best_cube_r = r_max
                        best_cube_rec = dict(cert, family="cubes", r_colors=r_max, chi_lb=r_max + 1, W_ub=ub)
            except Exception as exc:
                print(f"    [WARN] Cubes Fejer failed at S={Smax}: {exc}", flush=True)
    if best_cube_rec:
        new_families.append(best_cube_rec)

    # 3B. Shifted Squares {n^2 - 1 : n >= 2}: ZERO local obstructions -> huge chromatic lower bound!
    best_sh_r = 0
    best_sh_rec = None
    for Smax in (120, 220, 340, 460):
        t0 = time.time()
        shsqs = [a * a - 1 for a in range(2, Smax + 1)]
        w, a0, wf = optimize_1d_colgen_highs(shsqs, span_lam=0.0, init_limit=300, max_outer=6)
        r_est = int(1.0 / max(a0, 1e-9)) + 1
        print(f"  [Shift n^2-1] S={Smax:3d} K={shsqs[-1]:6d} a0={a0:.6f} (est chi >= {r_est+1}) [{time.time()-t0:.1f}s]", flush=True)
        try:
            cert = certify_1d_sos_from_weights(shsqs, w, scale_int=80000, margin_div=900, M_cands=(10**6, 10**7))
            W_tot, A0, S_d, K_act = cert["W_tot"], cert["A0"], cert["S_d"], cert["K"]
            r_max = (W_tot - 1) // A0 + 1
            if r_max >= 2 and W_tot - (r_max - 1) * A0 > 0:
                ub = max(K_act, S_d // (W_tot - (r_max - 1) * A0) + 1)
                print(f"    *** [SHIFT-SQ PASS] W_{{n^2-1}}(2, {r_max}) <= {ub:,d} & chi(G(Z,{{n^2-1}})) >= {r_max+1}! ***", flush=True)
                if r_max > best_sh_r or (r_max == best_sh_r and (best_sh_rec is None or ub < best_sh_rec["W_ub"])):
                    best_sh_r = r_max
                    best_sh_rec = dict(cert, family="n2_minus_1", r_colors=r_max, chi_lb=r_max + 1, W_ub=ub)
        except Exception as exc:
            print(f"    [WARN] Shift-sq Fejer failed at S={Smax}: {exc}", flush=True)
    if best_sh_rec:
        new_families.append(best_sh_rec)

    (OUT_DIR / "high_deg_sos_v4.json").write_text(
        json.dumps({
            "puresq_6col": best_sq6,
            "puresq_8col": best_sq8,
            "puresq_9col": best_sq9,
            "new_poly_families": new_families,
        }),
        encoding="utf-8",
    )
    print(f"\nDONE push_v4_sos in {time.time()-t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
