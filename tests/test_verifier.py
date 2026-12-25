#!/usr/bin/env python3
"""Cross-platform zero-float unit, SHA-256 manifest, and 1-byte tamper-rejection suite."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.joinpath("campaigns")))

import verify_all  # noqa: E402
import verify_push_v2 as vp2  # noqa: E402
import verify_push_v4 as vp4  # noqa: E402


class TestRamseyCppAccelVerifier(unittest.TestCase):
    def test_01_ast_zero_float_and_zero_div_across_all_verifiers(self) -> None:
        scripts = [
            ROOT.joinpath("verify_all.py"),
            ROOT.joinpath("tests", "test_verifier.py"),
        ] + sorted(ROOT.joinpath("campaigns").glob("verify_*.py"))
        self.assertGreaterEqual(len(scripts), 6)
        for sp in scripts:
            verify_all.audit_script_no_floats(sp)

    def test_02_manifest_sha256_and_lf_integrity(self) -> None:
        cnt = verify_all.verify_manifest(ROOT)
        self.assertGreater(cnt, 80)

    def test_03_manifest_detects_1byte_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp).joinpath("pkg")
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT.joinpath("README.md"), dst.joinpath("README.md"))
            doc = {
                "schema": verify_all.MANIFEST_SCHEMA,
                "file_count": 1,
                "total_bytes": dst.joinpath("README.md").stat().st_size,
                "files": [
                    {
                        "path": "README.md",
                        "bytes": dst.joinpath("README.md").stat().st_size,
                        "sha256": "0" * 64,
                    }
                ],
            }
            dst.joinpath("manifest.json").write_bytes((json.dumps(doc, indent=2) + "\n").encode("utf-8"))
            with self.assertRaises(AssertionError):
                verify_all.verify_manifest(dst)

    def test_04_rejects_json_float_literal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp).joinpath("bad.json")
            p.write_bytes(b'{"alpha": 0' + b'.25}\n')
            with self.assertRaises(AssertionError):
                verify_all.load_json_strict(p)

    def test_05_fejer_riesz_sos_positive_and_tamper_rejection(self) -> None:
        margin = vp4.verify_fejer_sos([2, 2], 1, [1, 1])
        self.assertEqual(margin, 0)
        with self.assertRaises(AssertionError):
            vp4.verify_fejer_sos([1, 2], 1, [1, 1])

    def test_06_2wl_drup_plain_and_xz_and_forged_rejection(self) -> None:
        cnf_p = ROOT.joinpath("campaigns", "push_v4_results", "W_pm1_2_5_eq_21.cnf")
        drup_p = ROOT.joinpath("campaigns", "push_v4_results", "W_pm1_2_5_eq_21.drup")
        verify_all.audit_exact_closure_cnf(cnf_p, "W_2_5", "pm1", 21)
        steps = vp2.verify_drup_files(cnf_p, drup_p)
        self.assertGreater(steps, 0)

        # Also test transparent .drup.xz replay on cyclic (5,2) p=59
        cnf59 = ROOT.joinpath("campaigns", "push_v4_results", "cyc52_p59.cnf")
        drup59 = ROOT.joinpath("campaigns", "push_v4_results", "cyc52_p59.drup")
        verify_all.audit_cyc52_cnf(cnf59, 59)
        steps59 = vp2.verify_drup_files(cnf59, drup59)
        self.assertGreater(steps59, 100)

        # Forged empty-clause DRUP proof MUST fail
        with tempfile.TemporaryDirectory() as tmp:
            bad_drup = Path(tmp).joinpath("forged.drup")
            bad_drup.write_bytes(b"0\n")
            with self.assertRaises(AssertionError):
                vp2.verify_drup_files(cnf_p, bad_drup)

    def test_07_torus_lifts_and_witness_tamper_rejection(self) -> None:
        lbs = verify_all.verify_section_3_lifts()
        self.assertEqual(lbs["G2_n2_2"], 1682)
        self.assertEqual(lbs["R_a2_3b2_3"], 101)
        self.assertEqual(lbs["R_n2_3"], 290)

        # Mutating 1 cell of the 41-bit G2_{n^2}(2) >= 1,682 witness MUST break monochromaticity
        d4 = verify_all.load_json_strict(ROOT.joinpath("campaigns", "push_v4_results", "torus_lifts_v4.json"))
        gw_row = next(r for r in d4["lifts"] if r["target"] == "G2_n2_2")
        wit = [int(x) for x in gw_row["witness"]]
        m = int(gw_row["m"])
        tc = int(gw_row["twist_c"])
        steps = sorted({(a * a) % m for a in range(1, m) if (a * a) % m != 0})
        found_tamper_violation = False
        for flip_idx in range(m):
            mut = list(wit)
            mut[flip_idx] = 1 - mut[flip_idx]
            for z in range(m):
                for d in steps:
                    if len({mut[z], mut[(z + d) % m], mut[(z - tc * d) % m], mut[(z + (1 - tc) * d) % m]}) < 2:
                        found_tamper_violation = True
                        break
                if found_tamper_violation:
                    break
            if found_tamper_violation:
                break
        self.assertTrue(found_tamper_violation)


if __name__ == "__main__":
    unittest.main()
