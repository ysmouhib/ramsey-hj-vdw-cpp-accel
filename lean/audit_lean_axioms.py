#!/usr/bin/env python3
"""Dynamic Lean 4.35.0 kernel axiom and source-hygiene auditor (`Lean.collectAxioms`)."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys

FORBIDDEN_DECL_RE = re.compile(r"(?m)^[ \t]*(?:axiom|sorry)\b")
SORRY_TOKEN_RE = re.compile(r"\bsorry\b")


def find_lake() -> str:
    w = shutil.which("lake")
    if w:
        return w
    for name in ("lake", "lake.exe"):
        cand = Path.home() / ".elan" / "bin" / name
        if cand.is_file():
            return str(cand)
    raise RuntimeError("`lake` executable not found on PATH or ~/.elan/bin")


def strip_lean_comments_and_strings(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_string = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif ch == '"':
                in_string = False
                out.append(" ")
                i += 1
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
        elif ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == '"':
            in_string = True
            out.append(" ")
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def lint_lean_sources(lean_dir: Path, tier1_only: set[str] | None = None) -> tuple[int, list[str]]:
    errors: list[str] = []
    lean_files = sorted(
        p for p in lean_dir.rglob("*.lean")
        if ".lake" not in p.parts and "build" not in p.parts
    )
    for path in lean_files:
        raw = path.read_bytes()
        if b"\r\n" in raw:
            errors.append(f"{path}: CRLF line endings detected")
        masked = strip_lean_comments_and_strings(raw.decode("utf-8", errors="replace"))
        for m in FORBIDDEN_DECL_RE.finditer(masked):
            line_no = masked.count("\n", 0, m.start()) + 1
            errors.append(f"{path}:{line_no}: forbidden top-level `{m.group(0).strip()}`")
        for m in SORRY_TOKEN_RE.finditer(masked):
            line_no = masked.count("\n", 0, m.start()) + 1
            errors.append(f"{path}:{line_no}: `sorry` token in proof")
        if tier1_only is None or path.stem in tier1_only:
            if re.search(r"\bnative_decide\b", masked):
                errors.append(f"{path}: `native_decide` is forbidden in Tier-1 module")
    return len(lean_files), errors


def run_kernel_collect_axioms(
    lean_dir: Path,
    root_modules: list[str],
    prefixes: list[str],
    tier2_prefixes: list[str],
    skip_build: bool = False,
) -> dict[str, object]:
    lake_bin = find_lake()
    if not skip_build:
        subprocess.run([lake_bin, "build", *root_modules], cwd=lean_dir, check=True)

    imports = "\n".join(f"import {mod}" for mod in root_modules)
    pfx_lit = ", ".join(f'"{p}"' for p in prefixes)
    t2_lit = ", ".join(f'"{p}"' for p in tier2_prefixes)

    driver = f"""import Lean
{imports}

def matchesAnyPrefix (s : String) (pfxs : List String) : Bool :=
  pfxs.any (fun p => s.startsWith p)

open Lean in
#eval show Elab.Command.CommandElabM Unit from do
  let env ← getEnv
  let pfxs : List String := [{pfx_lit}]
  let tier2Pfxs : List String := [{t2_lit}]
  let allowedStd : List String := ["propext", "Classical.choice", "Quot.sound"]
  let allowedT2 : List String := allowedStd ++ ["Lean.ofReduceBool", "Lean.trustCompiler"]
  let mut total := 0
  let mut constructive := 0
  let mut standard := 0
  let mut tier2 := 0
  let mut bad := 0
  for (name, cinfo) in env.constants.toList do
    match cinfo with
    | ConstantInfo.thmInfo _ =>
      match env.getModuleIdxFor? name with
      | some idx =>
        let modName := (env.header.moduleNames[idx.toNat]!).toString
        if matchesAnyPrefix modName pfxs then
          total := total + 1
          let axsArr ← collectAxioms name
          let axs : List String := axsArr.toList.map toString
          let isT2 := matchesAnyPrefix modName tier2Pfxs
          if axs.isEmpty then
            constructive := constructive + 1
          else if axs.all (fun a => allowedStd.contains a) then
            standard := standard + 1
          else if isT2 && axs.all (fun a => allowedT2.contains a) then
            tier2 := tier2 + 1
          else
            bad := bad + 1
            IO.eprintln s!"FORBIDDEN_AXIOMS {{modName}} {{name}} {{axs}}"
      | none => pure ()
    | _ => pure ()
  IO.println s!"SUMMARY total={{total}} constructive={{constructive}} standard={{standard}} tier2={{tier2}} bad={{bad}}"
  if bad != 0 || total == 0 then
    throwError s!"Axiom audit failed: total={{total}}, bad={{bad}}"
"""
    proc = subprocess.run(
        [lake_bin, "env", "lean", "--stdin"],
        input=driver,
        cwd=lean_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Lean 4.35.0 modules via collectAxioms.")
    parser.add_argument("--lean-dir", default=Path(__file__).resolve().parent, type=Path)
    parser.add_argument("--root-module", action="append", default=None)
    parser.add_argument("--prefix", action="append", default=None)
    parser.add_argument("--tier2-prefix", action="append", default=[])
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    if not args.root_module:
        args.root_module = ["RamseyAccelProofs"]
    if not args.prefix:
        args.prefix = ["RamseyAccelProofs"]

    tier2_stems = {p.rsplit(".", 1)[-1] for p in args.tier2_prefix}
    all_lean = {
        p.stem for p in args.lean_dir.rglob("*.lean")
        if ".lake" not in p.parts and p.stem not in tier2_stems
    }
    count, errs = lint_lean_sources(args.lean_dir, tier1_only=all_lean)
    if errs:
        for err in errs:
            print(f"[STATIC FAIL] {err}", file=sys.stderr)
        return 1
    print(f"[STATIC PASS] {count} Lean source files clean (LF, 0 sorry, 0 native_decide, 0 custom axiom).")

    if args.static_only:
        return 0

    res = run_kernel_collect_axioms(
        args.lean_dir, args.root_module, args.prefix, args.tier2_prefix, skip_build=args.skip_build
    )
    if res["stderr"]:
        print(res["stderr"], file=sys.stderr)
    print(res["stdout"])
    return int(res["returncode"])


if __name__ == "__main__":
    raise SystemExit(main())
