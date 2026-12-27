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


STRUCT_NEG_CASES = [
    (
        "neg_unauthorized_struct.cuh",
        "namespace minicomm { struct FakeChannel { void* p; }; }\n",
        "unauthorized-struct",
    ),
    (
        "neg_comment_digit_attr.cuh",
        "namespace minicomm { constexpr int kN = 1'000; struct/**/[[nodiscard]] Sneaky final { int x; }; }\n",
        "unauthorized-struct",
    ),
    (
        "resources.hpp",
        "namespace minicomm { class CommResources { public: struct BufferSlot { PeerBufferView v; }; }; }\n",
        "unauthorized-struct",
    ),
    (
        "neg_dup_rank_brace.cuh",
        "namespace minicomm { struct MoEShape { alignas(4) int rank{}; int max_tokens; }; }\n",
        "duplicate-topology-field",
    ),
    (
        "neg_dup_rank_paren_init.cuh",
        "namespace minicomm { struct MoEShape { int rank = int(0); }; }\n",
        "duplicate-topology-field",
    ),
    (
        "neg_dup_world_size_multi.cuh",
        "namespace minicomm { struct MoEShape { int x = 0, world_size = 1; }; }\n",
        "duplicate-topology-field",
    ),
    (
        "neg_nested_bag.cuh",
        "namespace minicomm { struct MoERoutePlan { void f() {} alignas(16) PeerMem data{}; }; }\n",
        "nested-pod-bag",
    ),
    (
        "neg_nested_elaborated.cuh",
        "namespace minicomm { struct MoERoutePlan { struct PeerMem data; }; }\n",
        "nested-pod-bag",
    ),
    (
        "neg_inherit_bag.cuh",
        "namespace minicomm { struct MoERoutePlan : PeerMem { int x; }; }\n",
        "nested-pod-bag",
    ),
    (
        "neg_class_bypass.cuh",
        "namespace minicomm { class SneakyChannel final { void* p; }; }\n",
        "unauthorized-struct",
    ),
    (
        "neg_kernel_param.cuh",
        "namespace minicomm { __global__ __launch_bounds__(128) void bad_k(PeerBufferView v) {} }\n",
        "forbidden-kernel-param",
    ),
    (
        "neg_line_limit.cuh",
        "// pad\n" * 501,
        "header-line-limit",
    ),
]


def run_struct_cage_tests(source_root, tmp_dir):
    checker = source_root / "cmake" / "check_structs.py"
    failures = 0

    # Positive check against real include/minicomm/
    pos = subprocess.run(
        [sys.executable, str(checker), "--include-dir", str(source_root / "include" / "minicomm")],
        capture_output=True,
        text=True,
    )
    if pos.returncode != 0:
        sys.stderr.write(f"[cage] struct_pos_real: FAIL:\n{pos.stderr}\n")
        failures += 1
    else:
        sys.stdout.write("[cage] struct_pos_real: PASS (include/minicomm clean)\n")

    # Negative checks: each rule & edge case verified independently + --artifact deletion.
    for filename, content, expected_err in STRUCT_NEG_CASES:
        case_dir = tmp_dir / filename.replace(".", "_")
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / filename).write_text(content, encoding="utf-8")
        dummy_art = case_dir / "libdummy.a"
        dummy_art.write_text("dummy", encoding="utf-8")
        res = subprocess.run(
            [
                sys.executable,
                str(checker),
                "--include-dir",
                str(case_dir),
                "--artifact",
                str(dummy_art),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 or expected_err not in res.stderr or dummy_art.exists():
            sys.stderr.write(
                f"[cage] {filename}: expected failure containing '{expected_err}' and artifact "
                f"deleted, rc={res.returncode}, art_exists={dummy_art.exists()}, stderr:\n{res.stderr}\n"
            )
            failures += 1
        else:
            sys.stdout.write(f"[cage] {filename}: PASS (struct blocked + artifact removed: {expected_err})\n")
    return failures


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
        failures += run_struct_cage_tests(source_root, tmp_dir)

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
