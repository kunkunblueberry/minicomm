#!/usr/bin/env python3
"""Verify iron-cage compile-time header shadowing and .o symbol whitelist."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

CASES = [
    ("pos_clean.cpp", "pass", None),
    ("neg_thread.cpp", "compile_fail", "FORBIDDEN: #include <thread>"),
    ("neg_mutex.cpp", "compile_fail", "FORBIDDEN: #include <mutex>"),
    ("neg_static.cpp", "symbol_fail", "implicit-lifecycle"),
    ("neg_alloc.cpp", "symbol_fail", "gpu-resource"),
    ("neg_socket.cpp", "symbol_fail", "bootstrap-socket"),
]


def run_case(cxx, cuda_includes, source_root, cage_dir, tmp_dir, filename, mode, expected_err):
    src = cage_dir / filename
    rel = src.relative_to(source_root)
    obj = tmp_dir / f"{rel.as_posix()}.o"
    obj.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        cxx,
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(source_root / "cmake" / "forbid"),
        "-I",
        str(source_root / "include"),
    ]
    for inc in cuda_includes:
        if inc:
            cmd.extend(["-I", inc])
    cmd.extend(["-c", str(src), "-o", str(obj)])

    comp = subprocess.run(cmd, capture_output=True, text=True)
    if mode == "compile_fail":
        if comp.returncode == 0:
            return False, f"{filename}: expected compile failure, but compiled cleanly"
        if expected_err not in comp.stderr:
            return False, (
                f"{filename}: compile failed, but stderr missing '{expected_err}':\n{comp.stderr}"
            )
        return True, f"{filename}: PASS (compile blocked: {expected_err})"

    if comp.returncode != 0:
        return False, f"{filename}: unexpected compile failure:\n{comp.stderr}"

    sym_cmd = [
        sys.executable,
        str(source_root / "cmake" / "check_symbols.py"),
        "--source-root",
        str(source_root),
        "--obj-dir",
        str(tmp_dir),
        "--sources",
        str(src),
    ]
    sym = subprocess.run(sym_cmd, capture_output=True, text=True)

    if mode == "pass":
        if sym.returncode != 0:
            return False, f"{filename}: expected check_symbols PASS, got failure:\n{sym.stderr}"
        return True, f"{filename}: PASS (compile + check_symbols clean)"

    if mode == "symbol_fail":
        if sym.returncode == 0:
            return False, f"{filename}: expected check_symbols failure, but passed"
        if expected_err not in sym.stderr:
            return False, (
                f"{filename}: check_symbols failed, but stderr missing '{expected_err}':\n"
                f"{sym.stderr}"
            )
        return True, f"{filename}: PASS (symbol blocked: {expected_err})"

    return False, f"{filename}: unknown mode {mode}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--cxx", required=True)
    ap.add_argument("--cuda-include", action="append", default=[])
    args = ap.parse_args()

    source_root = Path(args.source_root).resolve()
    cage_dir = source_root / "tests" / "cage"

    failures = 0
    with tempfile.TemporaryDirectory(prefix="minicomm_cage_") as tmp:
        tmp_dir = Path(tmp)
        for filename, mode, expected_err in CASES:
            ok, msg = run_case(
                args.cxx,
                args.cuda_include,
                source_root,
                cage_dir,
                tmp_dir,
                filename,
                mode,
                expected_err,
            )
            stream = sys.stdout if ok else sys.stderr
            stream.write(f"[cage] {msg}\n")
            if not ok:
                failures += 1

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
