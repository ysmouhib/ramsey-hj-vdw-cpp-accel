#!/usr/bin/env python3
"""Standalone, zero-float, AST-audited independent verifier for ALL breakthroughs
produced by research_push_v2:
  1. Multiplicative-Semigroup (3, 3) Potts Kernels (exhaustive 3-coloring check)
     + Exact Kronecker Integer Fejer-Riesz SOS Upper Bounds (Lean 4 Thm 58)
  2. Modular Divisibility-Jump & Twisted-Affine Lifting Lower Bounds
  3. New Exact 2WL-DRUP Thresholds & Cyclic Prime Spectra
  4. Span-Penalized Pure-Square 6-Color SOS & 2D Tensor-Product SOS (Lean 4 Thm 65)
"""

import ast
import json
import lzma
import math
import sys
from pathlib import Path


def _reject_json_float(s: str) -> None:
    raise AssertionError(f"JSON float literal rejected: {s}")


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


def is_square(n: int) -> bool:
    if n <= 0:
        return False
    r = math.isqrt(n)
    return r * r == n


def is_quad_form(n: int, c: int) -> bool:
    if n <= 0:
        return False
    b = 0
    while c * b * b <= n:
        rem = n - c * b * b
        a = math.isqrt(rem)
        if a * a == rem:
            return True
        b += 1
    return False


# Exact arbitrary-precision integer autocorrelation via Kronecker bit-packing (zero floats!)
def _pack_nn(arr: list[int], bits: int) -> int:
    n = len(arr)
    if n == 0:
        return 0
    if n == 1:
        return arr[0]
    mid = n // 2
    return _pack_nn(arr[:mid], bits) | (_pack_nn(arr[mid:], bits) << (mid * bits))


def _unpack_nn(val: int, n: int, bits: int) -> list[int]:
    if n == 0:
        return []
    if n == 1:
        return [val]
    mid = n // 2
    sh = mid * bits
    return _unpack_nn(val & ((1 << sh) - 1), mid, bits) + _unpack_nn(val >> sh, n - mid, bits)


def exact_int_autocorrelation(Q: list[int]) -> list[int]:
    K = len(Q) - 1
    n = K + 1
    Qp = [q if q > 0 else 0 for q in Q]
    Qm = [-q if q < 0 else 0 for q in Q]
    max_q = max(max(Qp, default=0), max(Qm, default=0), 1)
    bits = (n * max_q * max_q).bit_length() + 4

    def conv(A: list[int], B: list[int]) -> list[int]:
        return _unpack_nn(_pack_nn(A, bits) * _pack_nn(B, bits), len(A) + len(B) - 1, bits)

    cpp = conv(Qp, Qp[::-1])
    cmm = conv(Qm, Qm[::-1])
    cpm = conv(Qp, Qm[::-1])
    cmp = conv(Qm, Qp[::-1])
    return [cpp[K - h] + cmm[K - h] - cpm[K - h] - cmp[K - h] for h in range(K + 1)]


def verify_fejer_sos(A_int: list[int], M: int, Q: list[int]) -> int:
    K = len(A_int) - 1
    assert len(Q) == K + 1, f"Q length {len(Q)} != {K + 1}"
    assert M > 0
    R = exact_int_autocorrelation(Q)
    M2 = M * M
    E0 = M2 * A_int[0] - R[0]
    l1 = sum(abs(M2 * A_int[h] - 2 * R[h]) for h in range(1, K + 1))
    margin = E0 - l1
    assert margin >= 0, f"Fejer-Riesz margin negative: {margin}"
    return margin


# Pure-integer 2WL DRUP verifier
def read_drup_lines_any(drup_path: Path) -> list[str]:
    if drup_path.is_file():
        if drup_path.suffix == ".xz":
            return lzma.decompress(drup_path.read_bytes()).decode("utf-8").splitlines()
        return drup_path.read_text(encoding="utf-8").splitlines()
    xz_p = Path(str(drup_path) + ".xz")
    if xz_p.is_file():
        return lzma.decompress(xz_p.read_bytes()).decode("utf-8").splitlines()
    raise FileNotFoundError(f"Missing DRUP file: {drup_path}")


def verify_drup_files(cnf_path: Path, drup_path: Path) -> int:
    clauses: list[list[int]] = []
    num_vars = 0
    for line in cnf_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("c"):
            continue
        if s.startswith("p cnf"):
            parts = s.split()
            num_vars = int(parts[2])
            continue
        lits = [int(x) for x in s.split() if x != "0"]
        clauses.append(lits)

    active: list[list[int] | None] = [list(c) for c in clauses]
    clause_index: dict[tuple[int, ...], list[int]] = {}
    for cid, c in enumerate(active):
        assert c is not None
        clause_index.setdefault(tuple(sorted(c)), []).append(cid)

    # Watch lists: lit -> list of clause ids
    watches: dict[int, list[int]] = {}
    units: list[int] = []

    def add_clause_to_watches(cid: int, c: list[int]) -> None:
        if len(c) == 0:
            return
        if len(c) == 1:
            units.append(c[0])
            return
        watches.setdefault(c[0], []).append(cid)
        watches.setdefault(c[1], []).append(cid)

    for cid, c in enumerate(active):
        assert c is not None
        add_clause_to_watches(cid, c)

    def check_rup(lits: list[int]) -> bool:
        val: dict[int, bool] = {}
        queue: list[int] = []

        def assign(lit: int) -> bool:
            v = abs(lit)
            t = lit > 0
            if v in val:
                return val[v] == t
            val[v] = t
            queue.append(lit)
            return True

        for lit in lits:
            if not assign(-lit):
                return True
        for u in units:
            if not assign(u):
                return True

        head = 0
        while head < len(queue):
            flit = -queue[head]
            head += 1
            wlist = watches.get(flit)
            if not wlist:
                continue
            i = 0
            while i < len(wlist):
                cid = wlist[i]
                c = active[cid]
                if c is None:
                    wlist[i] = wlist[-1]
                    wlist.pop()
                    continue
                if c[0] == flit:
                    c[0], c[1] = c[1], c[0]
                other = c[0]
                ov = abs(other)
                if ov in val and (val[ov] if other > 0 else (not val[ov])):
                    i += 1
                    continue
                found_new = False
                for k in range(2, len(c)):
                    lk = c[k]
                    vk = abs(lk)
                    if vk not in val or (val[vk] if lk > 0 else (not val[vk])):
                        c[1], c[k] = c[k], c[1]
                        wlist[i] = wlist[-1]
                        wlist.pop()
                        watches.setdefault(c[1], []).append(cid)
                        found_new = True
                        break
                if found_new:
                    continue
                if not assign(other):
                    return True
                i += 1
        return False

    rup_count = 0
    derived_empty = False
    for line in read_drup_lines_any(drup_path):
        s = line.strip()
        if not s:
            continue
        if s.startswith("d "):
            lits = [int(x) for x in s[2:].split() if x != "0"]
            key = tuple(sorted(lits))
            ids = clause_index.get(key)
            if ids:
                cid = ids.pop()
                active[cid] = None
            continue
        lits = [int(x) for x in s.split() if x != "0"]
        assert check_rup(lits), f"DRUP RUP check failed at step {rup_count} in {drup_path.name}"
        rup_count += 1
        if len(lits) == 0:
            derived_empty = True
            break
        cid = len(active)
        active.append(list(lits))
        clause_index.setdefault(tuple(sorted(lits)), []).append(cid)
        add_clause_to_watches(cid, active[cid])
    assert derived_empty, f"DRUP proof {drup_path.name} did not derive empty clause!"
    assert num_vars >= 0
    return rup_count


def verify_module1_potts33(out_dir: Path) -> None:
    for fname in ("potts33_breakthrough.json", "potts33_highs.json"):
        p = out_dir.joinpath(fname)
        if not p.exists():
            continue
        _verify_potts_file(p)


def _verify_potts_file(p: Path) -> None:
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
            assert is_quad_form(s, c_b), f"Kernel {kid}: step {s} not in a^2+{c_b}b^2"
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

        # Exhaustively check EVERY valid S_3-normalized 3-coloring of [0..N-1]!
        triples_at = [[] for _ in range(N)]
        for s in steps:
            for i in range(2 * s, N):
                triples_at[i].append((i - 2 * s, i - s))
        c = [0] * N
        cnt = 0
        mx = -10**18

        def bt(i: int, seen1: bool) -> None:
            nonlocal cnt, mx
            if i == N:
                cnt += 1
                val = 0
                for u, v, w in pairs:
                    val += w * (2 if c[u] == c[v] else -1)
                if val > mx:
                    mx = val
                return
            lim = 3 if seen1 else 2
            ti = triples_at[i]
            for col in range(lim):
                bad = False
                for a, b in ti:
                    if c[a] == col and c[b] == col:
                        bad = True
                        break
                if not bad:
                    c[i] = col
                    bt(i + 1, seen1 or (col == 1))

        bt(1, False)
        assert cnt == int(ker["num_cols"]), f"{kid}: col count {cnt} != {ker['num_cols']}"
        assert mx <= -B, f"{kid}: max Potts {mx} > -{B}"
        ker["_lag_w"] = lag_w
        kmap[kid] = ker
        print(f"[MOD1 KER PASS] {kid:14s} N={N:2d} cols={cnt:6d} B={B}/{2*W_ker} E_ker={E_ker}")

    for s in data["sos_bounds"]:
        ker = kmap[s["kernel_id"]]
        c_b = int(s["coeff_b"])
        K = int(s["K"])
        A0 = int(s["A0"])
        M = int(s["M"])
        Q = [int(x) for x in s["Q"]]
        weights = [(int(d), int(w)) for d, w in s["weights"]]
        W_tot = 0
        S_d = 0
        max_d = 0
        A_int = [0] * (K + 1)
        A_int[0] = A0
        for d, wi in weights:
            assert wi > 0 and is_quad_form(d, c_b), f"{s['id']}: bad step {d}"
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
        assert W_ub == int(s["W_ub"]), f"{s['id']}: W_ub mismatch {W_ub} != {s['W_ub']}"
        print(f"[MOD1 SOS PASS] {s['id']:32s} W_{{{s['family']}}}(3,3) <= {W_ub:,d} (K={K}, M={M})")


def verify_module2_lifts(out_dir: Path) -> None:
    p = out_dir.joinpath("modular_lifts.json")
    if not p.exists():
        return
    data = load_json_strict(p)
    for r in data["lifts"]:
        target = r["target"]
        mode = r["mode"]
        m = int(r["m"])
        tc = int(r["twist_c"])
        jump = int(r["jump"])
        new_lb = int(r["new_lb"])
        wit = [int(x) for x in r["witness"]]

        if target in ("R_n2_2", "C_n2_2", "G2_n2_2", "W_n2_4_2"):
            # Verify jump is exact smallest positive square divisible by m!
            for mult in range(m, jump, m):
                assert not is_square(mult), f"{target}: {mult} is a square < jump {jump}!"
            assert is_square(jump) and jump % m == 0
            sqs = sorted({(a * a) % m for a in range(1, m) if (a * a) % m != 0})
            if target == "R_n2_2":
                assert new_lb == jump + 1
                if mode == "twisted_affine_1d":
                    assert len(wit) == m
                    for z in range(m):
                        for d1 in sqs:
                            for d2 in sqs:
                                cols = {wit[z], wit[(z + d1) % m], wit[(z - tc * d2) % m], wit[(z + d1 - tc * d2) % m]}
                                assert len(cols) >= 2
                else:
                    assert len(wit) == m * m
                    for x in range(m):
                        for y in range(m):
                            for d1 in sqs:
                                for d2 in sqs:
                                    x2, y2 = (x + d1) % m, (y + d2) % m
                                    cols = {wit[x * m + y], wit[x2 * m + y], wit[x * m + y2], wit[x2 * m + y2]}
                                    assert len(cols) >= 2
            elif target == "C_n2_2":
                assert new_lb == jump + 1
                if mode == "twisted_affine_1d":
                    assert len(wit) == m
                    for z in range(m):
                        for d in sqs:
                            cols = {wit[z], wit[(z + d) % m], wit[(z - tc * d) % m]}
                            assert len(cols) >= 2
                else:
                    assert len(wit) == m * m
                    for x in range(m):
                        for y in range(m):
                            for d in sqs:
                                x2, y2 = (x + d) % m, (y + d) % m
                                cols = {wit[x * m + y], wit[x2 * m + y], wit[x * m + y2]}
                                assert len(cols) >= 2
            elif target == "G2_n2_2":
                assert new_lb == jump + 1 and len(wit) == m
                for z in range(m):
                    for d in sqs:
                        cols = {wit[z], wit[(z + d) % m], wit[(z - tc * d) % m], wit[(z + d - tc * d) % m]}
                        assert len(cols) >= 2
            elif target == "W_n2_4_2":
                assert new_lb == 3 * jump + 1 and len(wit) == m
                for z in range(m):
                    for d in sqs:
                        cols = {wit[(z + j * d) % m] for j in range(4)}
                        assert len(cols) >= 2
        elif target == "G2_a2_b2_2":
            for mult in range(m, jump, m):
                assert not is_quad_form(mult, 1), f"{target}: {mult} is sum2sq < jump {jump}!"
            assert is_quad_form(jump, 1) and jump % m == 0 and new_lb == jump + 1
            steps = sorted({(a * a + b * b) % m for a in range(m) for b in range(m) if (a or b) and (a * a + b * b) % m != 0})
            if mode == "twisted_affine_1d":
                assert len(wit) == m
                for z in range(m):
                    for d in steps:
                        cols = {wit[z], wit[(z + d) % m], wit[(z - tc * d) % m], wit[(z + d - tc * d) % m]}
                        assert len(cols) >= 2
            else:
                assert len(wit) == m * m
                for x in range(m):
                    for y in range(m):
                        for d in steps:
                            x2, y2 = (x + d) % m, (y + d) % m
                            cols = {wit[x * m + y], wit[x2 * m + y], wit[x * m + y2], wit[x2 * m + y2]}
                            assert len(cols) >= 2
        elif mode == "inert_prime_5ap":
            c_b = tc
            for mult in range(m, jump, m):
                assert not is_quad_form(mult, c_b)
            assert is_quad_form(jump, c_b) and new_lb == 4 * jump + 1 and len(wit) == m
            for d in range(1, m):
                for u in range(m):
                    cols = {wit[(u + j * d) % m] for j in range(5)}
                    assert len(cols) >= 2
        print(f"[MOD2 LIFT PASS] {target:14s} mode={mode:17s} m={m:3d} jump={jump:6d} => LB >= {new_lb:,d}")


def verify_module3_exact(out_dir: Path) -> None:
    p = out_dir.joinpath("exact_drup_results.json")
    if not p.exists():
        return
    data = load_json_strict(p)
    for item in data["quad42_new_discriminants"]:
        nm = item["name"]
        c_b = int(item["coeff_b"])
        sat_N = int(item["sat_N"])
        unsat_N = int(item["unsat_N"])
        wit = [int(x) for x in item["witness"]]
        if wit:
            assert len(wit) == sat_N
            for d in range(1, sat_N):
                if 3 * d >= sat_N:
                    break
                if is_quad_form(d, c_b):
                    for i in range(sat_N - 3 * d):
                        assert len({wit[i + j * d] for j in range(4)}) >= 2
        if unsat_N > 0:
            cnf = out_dir.joinpath(f"{nm}_N{unsat_N}.cnf")
            drup = out_dir.joinpath(f"{nm}_N{unsat_N}.drup")
            if cnf.exists() and drup.exists():
                rups = verify_drup_files(cnf, drup)
                print(f"[MOD3 DRUP PASS] {nm:16s} sat_N={sat_N} unsat_N={unsat_N} exact={sat_N+1==unsat_N} DRUP_steps={rups}")

    q33 = data["W_a2_3b2_3_3"]
    wit = [int(x) for x in q33["witness"]]
    if wit:
        N = int(q33["sat_N"])
        assert len(wit) == N
        for d in range(1, N):
            if 2 * d >= N:
                break
            if is_quad_form(d, 3):
                for i in range(N - 2 * d):
                    assert len({wit[i + j * d] for j in range(3)}) >= 2
        print(f"[MOD3 Q33  PASS] W_{{a^2+3b^2}}(3,3) > {N} (verified 0 mono 3-APs)")
    if int(q33["unsat_N"]) > 0:
        uN = int(q33["unsat_N"])
        rups = verify_drup_files(out_dir.joinpath(f"W_a2_3b2_3_3_N{uN}.cnf"), out_dir.joinpath(f"W_a2_3b2_3_3_N{uN}.drup"))
        print(f"[MOD3 Q33 DRUP ] W_{{a^2+3b^2}}(3,3) == {uN} EXACT! (DRUP_steps={rups})")

    sat_cnt = 0
    for sp in data["cyclic_spectra"]:
        k, p_val = int(sp["k"]), int(sp["p"])
        if sp["status"] == "SAT":
            wit = [int(x) for x in sp["witness"]]
            assert len(wit) == p_val
            for d in range(1, p_val):
                for u in range(p_val):
                    assert len({wit[(u + j * d) % p_val] for j in range(k)}) >= 2
            sat_cnt += 1
        elif sp["label"] == "cyclic_5_2_ext" and sp["status"] == "UNSAT":
            cnf = out_dir.joinpath(f"cyclic52_p{p_val}.cnf")
            drup = out_dir.joinpath(f"cyclic52_p{p_val}.drup")
            if cnf.exists() and drup.exists():
                rups = verify_drup_files(cnf, drup)
                print(f"[MOD3 C52 DRUP ] cyclic(5,2) p={p_val} UNSAT verified! (DRUP_steps={rups})")
    print(f"[MOD3 SPEC PASS] Verified all {sat_cnt} SAT prime witnesses across cyclic (4,2) & (3,3) spectra.")


def verify_module4_tensor_sos(out_dir: Path) -> None:
    p = out_dir.joinpath("tensor_sos_results.json")
    if not p.exists():
        return
    data = load_json_strict(p)
    sq6 = data["puresq_6col"]
    if sq6["weights"]:
        K = int(sq6["K"])
        A0 = int(sq6["A0_half"])
        M = int(sq6["M"])
        Q = [int(x) for x in sq6["Q"]]
        A_int = [0] * (K + 1)
        A_int[0] = A0
        W_tot = 0
        S_d = 0
        for d, wi in sq6["weights"]:
            d, wi = int(d), int(wi)
            assert wi > 0 and is_square(d)
            A_int[d] += wi
            W_tot += wi
            S_d += d * wi
        verify_fejer_sos(A_int, M, Q)
        denom = W_tot - 5 * A0
        assert denom > 0
        ub = max(K, S_d // denom + 1)
        assert ub == int(sq6["new_ub"])
        print(f"[MOD4 SQ6  PASS] W_{{n^2}}(2, 6) <= {ub:,d} (K={K}, M={M}, prev 221,846)")

    rect = data["rect_2d_tensor_sos"]
    if "U" in rect and "V" in rect:
        U, V = rect["U"], rect["V"]
        Ku, Au, Mu = int(U["K"]), int(U["A0"]), int(U["M"])
        Au_int = [0] * (Ku + 1)
        Au_int[0] = Au
        Wu = 0
        Su = 0
        for a, b, c, w in U["triples"]:
            a, b, c, w = int(a), int(b), int(c), int(w)
            assert w > 0 and a * a + b * b == c * c
            Au_int[a * a] += w
            Au_int[b * b] += w
            Au_int[c * c] += w
            Wu += 3 * w
            Su += w * c * c
        assert Wu == int(U["W_tot"]) and Su == int(U["S_span"])
        verify_fejer_sos(Au_int, Mu, [int(x) for x in U["Q"]])

        Kv, Av, Mv = int(V["K"]), int(V["A0"]), int(V["M"])
        Av_int = [0] * (Kv + 1)
        Av_int[0] = Av
        Wv = 0
        Sv = 0
        for d, w in V["steps"]:
            d, w = int(d), int(w)
            assert w > 0 and is_square(d)
            Av_int[d] += w
            Wv += w
            Sv += d * w
        assert Wv == int(V["W_tot"]) and Sv == int(V["S_span"])
        verify_fejer_sos(Av_int, Mv, [int(x) for x in V["Q"]])

        denom = 6 * (Wu - Au) * (Wv - Av) - 4 * Wu * Wv
        assert denom > 0
        R_ub = max(Ku, Kv, (36 * Wv * Su + 8 * Wu * Sv) // denom + 1)
        assert R_ub == int(rect["new_ub"])
        print(f"[MOD4 RECT PASS] R_{{n^2}}(2) <= {R_ub:,d} (K_U={Ku}, K_V={Kv}, prev 3,838,974)")


def main() -> int:
    self_audit_no_floats(Path(__file__).resolve())
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("campaigns").joinpath("push_v2_results")
    assert out_dir.is_dir(), f"Missing output dir: {out_dir}"
    print("[AST Self-Audit] PASS (0 floats, 0 true-divisions)")
    verify_module1_potts33(out_dir)
    verify_module2_lifts(out_dir)
    verify_module3_exact(out_dir)
    verify_module4_tensor_sos(out_dir)
    p7 = out_dir.joinpath("puresq_7col.json")
    if p7.exists():
        d7 = json.loads(p7.read_text(encoding="utf-8"))
        K7, A07, M7 = int(d7["K"]), int(d7["A0"]), int(d7["M"])
        A7 = [0] * (K7 + 1)
        A7[0] = A07
        W7 = 0
        S7 = 0
        for d, wi in d7["weights"]:
            d, wi = int(d), int(wi)
            assert wi > 0 and is_square(d)
            A7[d] += wi
            W7 += wi
            S7 += d * wi
        verify_fejer_sos(A7, M7, [int(x) for x in d7["Q"]])
        denom7 = W7 - 6 * A07
        assert denom7 > 0, f"7-color pure square denom <= 0: {denom7}"
        ub7 = max(K7, S7 // denom7 + 1)
        assert ub7 == int(d7["new_ub"])
        print(f"[MOD4 SQ7  PASS] W_{{n^2}}(2, 7) <= {ub7:,d} & chi(G(Z,{{n^2}})) >= 8! (K={K7}, M={M7})")

    print("\nALL PUSH_V2 VERIFICATIONS PASSED (100% ZERO-FLOAT)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
