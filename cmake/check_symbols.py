#!/usr/bin/env python3
"""Enforce minicomm iron-cage symbol and lifecycle whitelists on compiled .o files."""

import argparse
import subprocess
import sys
from pathlib import Path

U_RULES = [
    (
        "threads",
        set(),
        (
            "std::thread::_M_start_thread",
            "pthread_create",
            "std::__future_base",
            "GOMP_parallel",
            "omp_set_num_threads",
        ),
        {"clone", "__clone", "clone3", "syscall"},
    ),
    (
        "bootstrap-socket",
        {"src/bootstrap.cpp"},
        (),
        {
            "socket",
            "bind",
            "listen",
            "accept",
            "accept4",
            "connect",
            "send",
            "recv",
            "sendto",
            "recvfrom",
            "sendmsg",
            "recvmsg",
            "poll",
            "ppoll",
            "unlink",
            "unlinkat",
        },
    ),
    (
        "gpu-resource",
        {"src/resources.cpp"},
        (
            "cuMemCreate",
            "cuMemMap",
            "cuMemUnmap",
            "cuMemAddress",
            "cuMemRelease",
            "cuMemExport",
            "cuMemImport",
            "cuMemRetain",
            "cuMemSetAccess",
            "cuMemGetAllocationGranularity",
            "cuMemAlloc",
            "cuMemFree",
            "cuIpc",
            "cudaIpc",
            "cudaMalloc",
            "cudaHostAlloc",
            "cudaFree",
            "cudaSetDevice",
            "cudaDeviceSynchronize",
            "cudaMemset",
            "cudaMemset2D",
            "cudaMemset3D",
        ),
        set(),
    ),
    (
        "host-sync",
        set(),
        (
            "cudaStreamSynchronize",
            "cudaEventSynchronize",
            "cuStreamSynchronize",
            "cuEventSynchronize",
            "cuCtxSynchronize",
        ),
        set(),
    ),
    (
        "sync-copy",
        set(),
        ("cuMemcpy",),
        {
            "cudaMemcpy",
            "cudaMemcpy2D",
            "cudaMemcpy2DAsync",
            "cudaMemcpy3D",
            "cudaMemcpy3DAsync",
            "cudaMemcpyToSymbol",
            "cudaMemcpyFromSymbol",
        },
    ),
    (
        "dynamic-load",
        set(),
        ("cuGetProcAddress",),
        {"dlopen", "dlsym"},
    ),
]

LOCK_PFX = (
    "std::mutex",
    "std::recursive_mutex",
    "std::timed_mutex",
    "std::shared_mutex",
    "std::condition_variable",
    "pthread_mutex_",
    "pthread_rwlock_",
    "pthread_spin_",
    "pthread_cond_",
    "pthread_once",
    "__once_proxy",
    "sem_wait",
    "sem_timedwait",
    "sem_trywait",
    "sem_clockwait",
    "sem_init",
    "sem_open",
)

MUT_KINDS = set("bBdDgGsSu")
ALLOW_STATIC = {("src/resources.cpp", "minicomm::g_runtime_gate")}


def rm_artifact(path):
    if path and Path(path).exists():
        Path(path).unlink()


def find_objs(obj_dir, src_rels):
    objs = [(p.relative_to(obj_dir).as_posix(), p) for p in obj_dir.rglob("*.o")]
    if not objs:
        raise RuntimeError(f"No .o files found under {obj_dir}")
    out = {}
    for src in src_rels:
        hits = [p for rel, p in objs if rel == f"{src}.o" or rel.endswith(f"/{src}.o")]
        if len(hits) != 1:
            raise RuntimeError(f"Expected 1 object for '{src}', found {len(hits)}")
        out[src] = hits[0]
    return out


def check_obj(src, obj_path):
    res = subprocess.run(["nm", "-C", str(obj_path)], capture_output=True, text=True, check=True)
    bad = []
    for line in res.stdout.splitlines():
        s = line.strip()
        if s.startswith(("U ", "w ")):
            kind, sym = s[0], s[2:].strip().split("@")[0]
        else:
            parts = s.split(None, 2)
            if len(parts) != 3:
                continue
            kind, sym = parts[1], parts[2].split("@")[0]

        if kind in ("U", "w", "W") and any(sym.startswith(p) for p in LOCK_PFX):
            bad.append(f"[check_symbols] FORBIDDEN: {src} -> '{sym}' (locks) | allowed: none")

        if kind in ("U", "w"):
            for rule, allow, pfxs, exacts in U_RULES:
                if src not in allow and (sym in exacts or any(sym.startswith(p) for p in pfxs)):
                    allowed_str = ", ".join(sorted(allow)) if allow else "none"
                    bad.append(
                        f"[check_symbols] FORBIDDEN: {src} -> '{sym}' ({rule}) | allowed: {allowed_str}"
                    )
            if sym.startswith("minicomm::reset_runtime_freeze_for_test"):
                bad.append(
                    f"[check_symbols] FORBIDDEN: {src} -> '{sym}' (test-only-freeze-reset) | allowed: none"
                )

        if kind in MUT_KINDS:
            if (src, sym) in ALLOW_STATIC:
                continue
            if (
                sym.startswith(
                    (
                        "__",
                        ".",
                        "std::__",
                        "guard variable for __",
                        "typeinfo for ",
                        "typeinfo name for ",
                        "vtable for ",
                    )
                )
                or sym == "completed.0"
            ):
                continue
            tag = "local static guard" if sym.startswith("guard variable for ") else "mutable global/static"
            bad.append(
                f"[check_symbols] FORBIDDEN: {src} -> '{sym}' (implicit-lifecycle: {tag}) | allowed: none"
            )
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--obj-dir", required=True)
    ap.add_argument("--artifact")
    ap.add_argument("--sources", nargs="+", required=True)
    args = ap.parse_args()

    root = Path(args.source_root).resolve()
    srcs = [Path(s).resolve().relative_to(root).as_posix() for s in args.sources]
    try:
        obj_map = find_objs(Path(args.obj_dir).resolve(), srcs)
    except Exception as exc:
        rm_artifact(args.artifact)
        sys.stderr.write(f"[check_symbols] ERROR: {exc}\n")
        return 1

    bad = [m for src, obj in obj_map.items() for m in check_obj(src, obj)]
    if bad:
        rm_artifact(args.artifact)
        sys.stderr.write("\n".join(bad) + "\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
