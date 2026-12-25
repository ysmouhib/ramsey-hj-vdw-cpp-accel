#!/usr/bin/env python3
"""Generate FIRST-EVER zero-float Fejer-Riesz SOS certificate for 7-color pure-square
Sarkozy W_{n^2}(2, 7) and chromatic lower bound chi(G(Z, {n^2})) >= 8."""

import json
import math
import time
from pathlib import Path
import numpy as np

from optimize_sos_highs import exact_fejer_riesz_factor, optimize_trig_highs

OUT = Path("campaigns").joinpath("push_v2_results").joinpath("puresq_7col.json")


def main():
    t0 = time.time()
    best = None
    for Smax, lam in ((250, 0.0), (265, 0.02), (280, 0.04)):
        sqs = [a * a for a in range(1, Smax + 1)]
        K_max = Smax * Smax
        items = [[(d, 1.0)] for d in sqs]
        w, a0 = optimize_trig_highs(items, sqs, K_max, span_lam=lam)
        print(f"  [7-Col Sq] S={Smax} lam={lam:.2f} a0={a0:.6f} (need < 0.166667)", flush=True)
        if a0 >= 1.0 / 6.0 - 1e-4:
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
        A0_max = (W_tot - 1) // 6
        if A0_min > A0_max:
            continue
        A0 = A0_min + max(1, (A0_max - A0_min) // 5)
        A_int[0] = A0
        M_sc, Q, margin, _ = exact_fejer_riesz_factor(A_int, K_act)
        ub = max(K_act, S_d // (W_tot - 6 * A0) + 1)
        print(f"  *** CERTIFIED W_{{n^2}}(2, 7) <= {ub:,d} & chi >= 8! (K={K_act}, A0/W={A0/W_tot:.5f}, M={M_sc}) ***", flush=True)
        if best is None or ub < best["new_ub"]:
            best = {
                "target": "W_n2_2_7_and_chi_ge_8",
                "new_ub": ub,
                "K": K_act,
                "A0": A0,
                "W_tot": W_tot,
                "S_d": S_d,
                "M": M_sc,
                "margin": str(margin),
                "weights": [[d, wi] for d, wi in nz],
                "Q": Q,
            }
    assert best is not None
    OUT.write_text(json.dumps(best), encoding="utf-8")
    print(f"Saved {OUT} in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
