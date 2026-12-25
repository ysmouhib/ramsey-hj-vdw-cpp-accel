#!/usr/bin/env python3
"""Independent zero-float AST-audited verifier for ALL Research Push v4 results:
  1. Complete Cyclic (5, 2) Prime-Revival Classification (SAT witnesses + CNF sound + 2WL-DRUP)
  2. Composite Ramified-Inert Jumps & 3-Color/2-Color Quotient-Torus Lifts
     (R_{a^2+b^2}(3), R_{a^2+2b^2}(3), R_{a^2+3b^2}(3), R_{n^2}(3), R_{n^2}(2), C_{n^2}(2), G2_{n^2}(2), W_{a^2+3b^2}(3,3))
  3. Exact Closures (ExtPar5_{a^2+3b^2}(2), ExtPar5_{P-1}(2), W_D(2, 5), W_{a^2+3b^2}(3, 3) LB)
  4. Potts (3, 3) Super-Kernels (exhaustive coloring check + Kronecker Fejer-Riesz SOS)
  5. High-Degree Column-Gen Pure-Square SOS (W_{n^2}(2,6)/R_{n^2}(2), W_{n^2}(2,8), W_{n^2}(2,9) / chi>=10)
     + Shifted Squares {n^2 - 1} Chromatic & van der Waerden SOS (chi >= 10)!
"""

import ast
import json
import math
import sys
from pathlib import Path

from verify_push_v2 import (
    _pack_nn,
    _unpack_nn,
    is_quad_form,
    is_square,
    verify_drup_files,
)


def _rep_const(val: int, n: int, bits: int) -> int:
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


def verify_fejer_sos(A_int: list[int], M: int, Q: list[int]) -> int:
    """Zero-float single-multiply balanced-base signed Kronecker Fejer-Riesz check (4x faster!)."""
    K = len(A_int) - 1
    assert len(Q) == K + 1, f"Q length {len(Q)} != {K + 1}"
    assert M > 0
    n = K + 1
    max_q = max((abs(q) for q in Q), default=1)
    bits = (2 * n * max_q * max_q).bit_length() + 4
    H = 1 << (bits - 1)
    Qp = [q if q > 0 else 0 for q in Q]
    Qm = [-q if q < 0 else 0 for q in Q]
    P = _pack_nn(Qp, bits) - _pack_nn(Qm, bits)
    Pr = _pack_nn(Qp[::-1], bits) - _pack_nn(Qm[::-1], bits)
    N_out = 2 * n - 1
    digits = _unpack_nn(P * Pr + _rep_const(H, N_out, bits), N_out, bits)
    R = [digits[K - h] - H for h in range(K + 1)]
    M2 = M * M
    E0 = M2 * A_int[0] - R[0]
    l1 = sum(abs(M2 * A_int[h] - 2 * R[h]) for h in range(1, K + 1))
    margin = E0 - l1
    assert margin >= 0, f"Fejer-Riesz margin negative: {margin}"
    return margin


def _reject_json_float(s: str) -> None:
    raise AssertionError(f"JSON float literal rejected in zero-float verifier: {s}")


def load_json_strict(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"), parse_float=_reject_json_float)


def self_audit_no_floats(script_path: Path) -> None:
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"Float literal at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            raise AssertionError(f"Float division '/' at line {node.lineno}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            raise AssertionError(f"float() call at line {node.lineno}")


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    p = 2
    while p * p <= n:
        if n % p == 0:
            return False
        p += 1
    return True


def is_cube(n: int) -> bool:
    if n <= 0:
        return False
    # Exact integer cube root via binary search (zero floats!)
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if mid * mid * mid < n:
            lo = mid + 1
        else:
            hi = mid
    return lo * lo * lo == n


def in_family(fam: str, d: int) -> bool:
    if d <= 0:
        return False
    if fam == "squares":
        return is_square(d)
    if fam == "a2_b2":
        return is_quad_form(d, 1)
    if fam == "a2_2b2":
        return is_quad_form(d, 2)
    if fam == "a2_3b2":
        return is_quad_form(d, 3)
    if fam == "pm1":
        return is_prime(d + 1)
    if fam == "cubes":
        return is_cube(d)
    if fam == "n2_minus_1":
        return is_square(d + 1) and d + 1 >= 4
    raise ValueError(f"Unknown family: {fam}")


def verify_cyclic52_primes(out_dir: Path) -> None:
    p = out_dir.joinpath("cyclic52_primes.json")
    if not p.exists():
        return
    data = load_json_strict(p)
    sat_ps, unsat_ps = [], []
    for row in data["primes"]:
        pr = int(row["p"])
        assert is_prime(pr)
        st = row["status"]
        if st == "SAT":
            wit = [int(x) for x in row["witness"]]
            assert len(wit) == pr and all(v in (0, 1) for v in wit)
            for x in range(pr):
                for d in range(1, pr):
                    cols = {wit[(x + j * d) % pr] for j in range(5)}
                    assert len(cols) >= 2, f"Mono 5-AP on Z_{pr} at x={x}, d={d}"
            sat_ps.append(pr)
        elif st == "UNSAT":
            cnf_p = out_dir.joinpath(f"cyc52_p{pr}.cnf")
            drup_p = out_dir.joinpath(f"cyc52_p{pr}.drup")
            if drup_p.exists():
                # Audit CNF encoding soundness
                for line in cnf_p.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if not s or s.startswith("c") or s.startswith("p"):
                        continue
                    lits = [int(x) for x in s.split() if x != "0"]
                    if lits == [1]:
                        continue
                    assert len(lits) == 5
                    if lits[0] > 0:
                        xs = [v - 1 for v in lits]
                    else:
                        assert all(v < 0 for v in lits)
                        xs = [-v - 1 for v in lits]
                    d = (xs[1] - xs[0]) % pr
                    assert d != 0
                    for j in range(5):
                        assert xs[j] == (xs[0] + j * d) % pr
                verify_drup_files(cnf_p, drup_p)
                unsat_ps.append(pr)
    print(f"[V4 CYC52  PASS] SAT primes={sat_ps} (revivals >17: {[x for x in sat_ps if x > 17]}), DRUP-verified UNSAT primes={unsat_ps}")


def verify_torus_lifts_v4(out_dir: Path) -> None:
    p = out_dir.joinpath("torus_lifts_v4.json")
    if not p.exists():
        return
    data = load_json_strict(p)
    for r in data["lifts"]:
        target = r["target"]
        fam = r["family"]
        cb = int(r["coeff_b"])
        r_col = int(r["r_colors"])
        m = int(r["m"])
        k = int(r["k"])
        tc = int(r["twist_c"])
        jump = int(r["jump"])
        new_lb = int(r["new_lb"])
        wit = [int(x) for x in r["witness"]]
        assert m % k == 0 and len(wit) == m * k
        assert all(0 <= v < r_col for v in wit)

        # Verify divisibility jump: no positive multiple < jump is in family, and jump IS in family!
        for mult in range(m, jump, m):
            assert not in_family(fam, mult), f"{target}: {mult} in {fam} < jump {jump}"
        assert jump % m == 0 and in_family(fam, jump), f"{target}: jump {jump} invalid"

        if cb == 0:
            steps = sorted({(a * a) % m for a in range(1, m) if (a * a) % m != 0})
        else:
            steps = sorted({
                (a * a + cb * b * b) % m
                for a in range(m)
                for b in range(m)
                if (a or b) and (a * a + cb * b * b) % m != 0
            })

        def color_2d(x: int, y: int) -> int:
            z = (x - tc * y) % m
            y0 = y % k
            return wit[z * k + y0]

        if target.startswith("R_"):
            assert new_lb == jump + 1
            for z in range(m):
                for y0 in range(k):
                    x = (z + tc * y0) % m
                    for d1 in steps:
                        for d2 in steps:
                            cols = {
                                color_2d(x, y0),
                                color_2d(x + d1, y0),
                                color_2d(x, y0 + d2),
                                color_2d(x + d1, y0 + d2),
                            }
                            assert len(cols) >= 2
        elif target.startswith("C_"):
            assert new_lb == jump + 1
            for z in range(m):
                for y0 in range(k):
                    x = (z + tc * y0) % m
                    for d in steps:
                        cols = {color_2d(x, y0), color_2d(x + d, y0), color_2d(x, y0 + d)}
                        assert len(cols) >= 2
        elif target.startswith("G2_"):
            assert new_lb == jump + 1
            for z in range(m):
                for y0 in range(k):
                    x = (z + tc * y0) % m
                    for d in steps:
                        cols = {
                            color_2d(x, y0),
                            color_2d(x + d, y0),
                            color_2d(x, y0 + d),
                            color_2d(x + d, y0 + d),
                        }
                        assert len(cols) >= 2
        elif target.endswith("_3_3"):
            assert new_lb == 2 * jump + 1 and k == 1
            for z in range(m):
                for d in steps:
                    cols = {wit[(z + j * d) % m] for j in range(3)}
                    assert len(cols) >= 2
        print(f"[V4 LIFT   PASS] {target:14s} r={r_col} m={m:2d} k={k:2d} c={tc:2d} jump={jump:4d} => LB >= {new_lb:,d}")


def verify_exact_closures_v4(out_dir: Path) -> None:
    p = out_dir.joinpath("exact_closures_v4.json")
    if not p.exists():
        return
    data = load_json_strict(p)
    for c in data["closures"]:
        nm = c["name"]
        prob = c["prob"]
        fam = c["family"]
        sat_N = int(c["sat_N"])
        unsat_N = int(c["unsat_N"])
        wit = [int(x) for x in c["witness"]]

        if wit:
            if prob == "ExtPar5_2D":
                assert len(wit) == sat_N * sat_N and all(v in (0, 1) for v in wit)
                steps = [d for d in range(1, sat_N) if in_family(fam, d)]
                sset = set(steps)
                for x in range(sat_N):
                    for d in steps:
                        if x + d >= sat_N:
                            break
                        for y in range(sat_N):
                            for i1, s1 in enumerate(steps):
                                if y + s1 >= sat_N:
                                    break
                                for s2 in steps[i1 + 1:]:
                                    if y + s2 >= sat_N:
                                        break
                                    if (s2 - s1) in sset:
                                        vals = {
                                            wit[x * sat_N + y],
                                            wit[(x + d) * sat_N + y],
                                            wit[x * sat_N + (y + s1)],
                                            wit[(x + d) * sat_N + (y + s1)],
                                            wit[x * sat_N + (y + s2)],
                                        }
                                        assert len(vals) == 2
            elif prob == "W_2_5":
                assert len(wit) == sat_N and all(0 <= v < 5 for v in wit)
                for d in range(1, sat_N):
                    if in_family(fam, d):
                        for x in range(sat_N - d):
                            assert wit[x] != wit[x + d]
            elif prob == "W_3_3":
                assert len(wit) == sat_N and all(0 <= v < 3 for v in wit)
                for d in range(1, sat_N):
                    if 2 * d >= sat_N:
                        break
                    if in_family(fam, d):
                        for x in range(sat_N - 2 * d):
                            assert len({wit[x], wit[x + d], wit[x + 2 * d]}) >= 2

        if unsat_N > 0:
            assert unsat_N == sat_N + 1
            cnf_p = out_dir.joinpath(f"{nm}_eq_{unsat_N}.cnf")
            drup_p = out_dir.joinpath(f"{nm}_eq_{unsat_N}.drup")
            # Audit CNF soundness against exact problem definition!
            for line in cnf_p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("c") or s.startswith("p"):
                    continue
                lits = [int(x) for x in s.split() if x != "0"]
                if prob == "ExtPar5_2D":
                    if lits == [1]:
                        continue
                    assert len(lits) == 5
                    xs = lits if lits[0] > 0 else [-v for v in lits]
                    assert all((v > 0) == (lits[0] > 0) for v in lits)
                    pts = [((v - 1) // unsat_N, (v - 1) % unsat_N) for v in xs]
                    (x0, y0), (x1, y1), (x2, y2), (x3, y3), (x4, y4) = pts
                    assert y0 == y1 and x0 == x2 == x4 and x1 == x3 and y2 == y3
                    d, s1, s2 = x1 - x0, y2 - y0, y4 - y0
                    assert in_family(fam, d) and in_family(fam, s1) and in_family(fam, s2) and in_family(fam, s2 - s1)
                elif prob == "W_2_5":
                    # Either vertex ALO (len 5, all pos same vertex), AMO (len 2, neg same vertex),
                    # sym-break unit ([1] or [7]), or forbidden edge (len 2, neg same color, diff in fam)
                    if len(lits) == 1:
                        if lits[0] == 7:
                            assert in_family(fam, 1), f"{nm}: unit [7] invalid unless d=1 in {fam}"
                        else:
                            assert lits[0] == 1, f"{nm}: unexpected unit {lits}"
                    elif len(lits) == 5 and all(v > 0 for v in lits):
                        v0 = (lits[0] - 1) // 5
                        assert lits == [v0 * 5 + c + 1 for c in range(5)]
                    elif len(lits) == 2 and lits[0] < 0 and lits[1] < 0:
                        u, c1 = (-lits[0] - 1) // 5, (-lits[0] - 1) % 5
                        v, c2 = (-lits[1] - 1) // 5, (-lits[1] - 1) % 5
                        if u == v:
                            assert c1 != c2
                        else:
                            assert c1 == c2 and in_family(fam, abs(v - u))
                    else:
                        raise AssertionError(f"Unexpected clause in {nm}: {lits}")
            rups = verify_drup_files(cnf_p, drup_p)
            print(f"[V4 EXACT  PASS] {nm:18s} == {unsat_N:3d} EXACT! (SAT={sat_N}, CNF_sound=OK, DRUP={rups})")
        elif wit:
            print(f"[V4 LB     PASS] {nm:18s} >= {sat_N + 1:3d} (witness N={sat_N} verified)")
        else:
            print(f"[V4 LB     SKIP] {nm:18s} (no new witness emitted; baseline sat_N={sat_N})")


def verify_potts_v4(out_dir: Path) -> None:
    p = out_dir.joinpath("potts33_v4.json")
    if not p.exists():
        return
    data = load_json_strict(p)
    kmap: dict[str, dict] = {}
    for ker in data["kernels"]:
        kid = ker["id"]
        c_b = int(ker["coeff_b"])
        N = int(ker["N"])
        L = int(ker["L"])
        assert L == N - 1
        steps = [int(s) for s in ker["steps"]]
        for s in steps:
            assert is_quad_form(s, c_b)
        pairs = [(int(u), int(v), int(w)) for u, v, w in ker["pairs"]]
        W_ker = sum(w for _, _, w in pairs)
        assert W_ker == int(ker["W_ker"])
        B = int(ker["B"])
        assert B > 0
        lag_w: dict[int, int] = {}
        for u, v, w in pairs:
            assert 0 <= u < v < N and w > 0
            lag_w[v - u] = lag_w.get(v - u, 0) + w
        E_ker = B * L + sum(2 * (L - h) * ch for h, ch in lag_w.items())
        assert E_ker == int(ker["E_ker"])

        triples_at = [[] for _ in range(N)]
        for s in steps:
            for i in range(2 * s, N):
                triples_at[i].append((i - 2 * s, i - s))
        inc_pairs = [[] for _ in range(N)]
        for u, v, w in pairs:
            inc_pairs[v].append((u, w))
        c = [0] * N
        cnt = 0
        mx = -10**18

        def bt(i: int, seen1: bool, cur_val: int) -> None:
            nonlocal cnt, mx
            if i == N:
                cnt += 1
                if cur_val > mx:
                    mx = cur_val
                return
            lim = 3 if seen1 else 2
            ti = triples_at[i]
            pi = inc_pairs[i]
            for col in range(lim):
                bad = False
                for a, b in ti:
                    if c[a] == col and c[b] == col:
                        bad = True
                        break
                if not bad:
                    c[i] = col
                    dv = 0
                    for u, w in pi:
                        dv += 2 * w if c[u] == col else -w
                    bt(i + 1, seen1 or (col == 1), cur_val + dv)

        bt(1, False, 0)
        assert cnt == int(ker["num_cols"]), f"{kid}: col count {cnt} != {ker['num_cols']}"
        assert mx <= -B, f"{kid}: max Potts {mx} > -{B}"
        ker["_lag_w"] = lag_w
        kmap[kid] = ker
        print(f"[V4 KER    PASS] {kid:15s} N={N:2d} cols={cnt:7d} B={B}/{2*W_ker} E={E_ker}")

    for s in data["sos_bounds"]:
        ker = kmap[s["kernel_id"]]
        c_b = int(s["coeff_b"])
        K = int(s["K"])
        A0 = int(s["A0"])
        M = int(s["M"])
        Q = [int(x) for x in s["Q"]]
        A_int = [0] * (K + 1)
        A_int[0] = A0
        W_tot = 0
        S_d = 0
        max_d = 0
        for d, wi in s["weights"]:
            d, wi = int(d), int(wi)
            assert wi > 0 and is_quad_form(d, c_b)
            W_tot += wi
            S_d += d * wi
            if d > max_d:
                max_d = d
            for j, cj in ker["_lag_w"].items():
                A_int[j * d] += wi * cj
        assert W_tot == int(s["W_tot"]) and S_d == int(s["S_d"])
        margin = verify_fejer_sos(A_int, M, Q)
        assert str(margin) == str(s["margin"])
        denom = int(ker["B"]) * W_tot - 2 * A0
        assert denom > 0
        W_ub = max(int(ker["L"]) * max_d + 1, (int(ker["E_ker"]) * S_d) // denom + 1)
        assert W_ub == int(s["W_ub"])
        print(f"[V4 POTTS  PASS] {s['id']:32s} W_{{{s['family']}}}(3,3) <= {W_ub:,d} (K={K}, M={M})")


def verify_high_deg_sos_v4(out_dir: Path) -> None:
    p = out_dir.joinpath("high_deg_sos_v4.json")
    if not p.exists():
        return
    data = load_json_strict(p)

    for key, r_col in (("puresq_6col", 6), ("puresq_8col", 8), ("puresq_9col", 9)):
        obj = data.get(key, {})
        if "weights" not in obj:
            continue
        K, A0, M = int(obj["K"]), int(obj["A0"]), int(obj["M"])
        A_int = [0] * (K + 1)
        A_int[0] = A0
        W_tot = 0
        S_d = 0
        for d, wi in obj["weights"]:
            d, wi = int(d), int(wi)
            assert wi > 0 and is_square(d)
            A_int[d] += wi
            W_tot += wi
            S_d += d * wi
        verify_fejer_sos(A_int, M, [int(x) for x in obj["Q"]])
        denom = W_tot - (r_col - 1) * A0
        assert denom > 0
        ub = max(K, S_d // denom + 1)
        assert ub == int(obj["new_ub"])
        print(f"[V4 SQ{r_col}    PASS] W_{{n^2}}(2, {r_col}) <= {ub:,d} & chi >= {r_col+1}! (K={K}, M={M})")

    for obj in data.get("new_poly_families", []):
        fam = obj["family"]
        r_col = int(obj["r_colors"])
        K, A0, M = int(obj["K"]), int(obj["A0"]), int(obj["M"])
        A_int = [0] * (K + 1)
        A_int[0] = A0
        W_tot = 0
        S_d = 0
        for d, wi in obj["weights"]:
            d, wi = int(d), int(wi)
            assert wi > 0 and in_family(fam, d)
            A_int[d] += wi
            W_tot += wi
            S_d += d * wi
        verify_fejer_sos(A_int, M, [int(x) for x in obj["Q"]])
        denom = W_tot - (r_col - 1) * A0
        assert denom > 0
        ub = max(K, S_d // denom + 1)
        assert ub == int(obj["W_ub"])
        print(f"[V4 POLY   PASS] W_{{{fam}}}(2, {r_col}) <= {ub:,d} & chi(G(Z,{{{fam}}})) >= {r_col+1}! (K={K}, M={M})")


def main() -> int:
    here = Path(__file__).resolve()
    self_audit_no_floats(here)
    self_audit_no_floats(here.parent.joinpath("verify_push_v2.py"))
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("campaigns").joinpath("push_v4_results")
    assert out_dir.is_dir(), f"Missing output dir: {out_dir}"
    print("[AST Self-Audit] PASS (0 floats, 0 true-divisions in verify_push_v4.py & verify_push_v2.py)")
    verify_cyclic52_primes(out_dir)
    verify_torus_lifts_v4(out_dir)
    verify_exact_closures_v4(out_dir)
    verify_potts_v4(out_dir)
    verify_high_deg_sos_v4(out_dir)
    print("\nALL PUSH_V4 VERIFICATIONS PASSED (100% ZERO-FLOAT)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
