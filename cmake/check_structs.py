#!/usr/bin/env python3
"""Enforce minicomm first-principles struct invariants on public headers.

Rules enforced:
  1. unauthorized-struct:      Only whitelisted structs/classes may be defined in include/minicomm/.
  2. duplicate-topology-field: Only CommGroup/ResourceConfig/PeerBufferView may declare
                               `rank` or `world_size` fields.
  3. nested-pod-bag:           No struct/class (except CommResources::BufferSlot) may embed or
                               inherit CommGroup/PeerCtrl/PeerMem/MoEShape/PeerBufferView.
  4. forbidden-kernel-param:   No __global__ kernel may take PeerBufferView or ResourceConfig.
  5. header-line-limit:        Every header in include/minicomm/ must be <= 500 lines.
"""

import argparse
import re
import sys
from pathlib import Path

ALLOWED_STRUCTS = {
    # On-GPU wire/state layouts (3)
    "SignalSlot",
    "ChannelCtrl",
    "LLPacket",
    # Orthogonal kernel PODs (4)
    "CommGroup",
    "PeerCtrl",
    "PeerMem",
    "MoEShape",
    # Directed / local-view PODs (3)
    "P2PChannel",
    "MoERoutePlan",
    "MoEDispatchRecv",
    # Host-only resource / telemetry structs & classes (6)
    "Bootstrap",
    "CommResources",
    "ResourceConfig",
    "PeerBufferView",
    "BufferSlot",  # private inside CommResources (scoped to resources.hpp)
    "WrapStats",
}

SCOPED_ALLOWED = {"BufferSlot": "resources.hpp"}
TOPOLOGY_FIELD_OWNERS = {"CommGroup", "ResourceConfig", "PeerBufferView"}
NON_NESTABLE_PODS = {"CommGroup", "PeerCtrl", "PeerMem", "MoEShape", "PeerBufferView"}
NESTING_EXEMPT = {"BufferSlot"}
FORBIDDEN_KERNEL_PARAMS = {"PeerBufferView", "ResourceConfig"}
MAX_HEADER_LINES = 500


def strip_comments_and_strings(text: str) -> str:
    """Remove C/C++ comments and string/char literals while preserving newlines & token breaks."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out.append(" ")
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            out.append(" ")
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif c == '"' or (c == "'" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))):
            quote = c
            out.append(" ")
            i += 1
            while i < n and text[i] != quote:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_member_stmts(body: str):
    """Extract top-level member declaration statements from a struct/class body."""
    stmts = []
    stmt_start = 0
    depth = 0
    for idx, ch in enumerate(body):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                chunk = body[stmt_start : idx + 1].strip()
                # If `{...}` closed an inline method/constructor body (has `(` before `{`),
                # advance `stmt_start` so a following member declaration isn't glued onto it.
                head = chunk.split("{", 1)[0]
                if "(" in head:
                    stmt_start = idx + 1
        elif ch == ";" and depth == 0:
            stmt = body[stmt_start:idx].strip()
            stmt_start = idx + 1
            if stmt:
                stmts.append(stmt)
    return stmts


def check_header(path: Path, rel_name: str):
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    errors = []

    if len(lines) > MAX_HEADER_LINES:
        errors.append(
            f"[check_structs] FORBIDDEN: {rel_name} has {len(lines)} lines > {MAX_HEADER_LINES} "
            f"(header-line-limit)"
        )

    clean = strip_comments_and_strings(raw)

    # 1-3: Check every struct/class definition (excluding `enum class`).
    type_re = re.compile(
        r"(?<!\benum\s)\b(struct|class)\s+(?:alignas\s*\([^)]*\)\s+)?"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\bfinal\b\s*)?(:[^{;]+)?\{"
    )
    for m in type_re.finditer(clean):
        kw = m.group(1)
        name = m.group(2)
        bases = m.group(3) or ""
        brace_open = m.end() - 1
        brace_close = find_matching(clean, brace_open, "{", "}")
        if brace_close < 0:
            continue
        body = clean[brace_open + 1 : brace_close]
        line_no = clean.count("\n", 0, m.start()) + 1

        allowed_file = SCOPED_ALLOWED.get(name)
        if name not in ALLOWED_STRUCTS or (allowed_file is not None and rel_name != allowed_file):
            errors.append(
                f"[check_structs] FORBIDDEN: {rel_name}:{line_no} defines '{kw} {name}' "
                f"(unauthorized-struct) | use orthogonal CommGroup/PeerCtrl/PeerMem/MoEShape PODs"
            )

        if name not in NESTING_EXEMPT and bases:
            for pod in sorted(NON_NESTABLE_PODS):
                if re.search(rf"\b{pod}\b", bases):
                    errors.append(
                        f"[check_structs] FORBIDDEN: {rel_name}:{line_no} '{kw} {name}' "
                        f"inherits '{pod}' (nested-pod-bag) | pass orthogonal PODs directly"
                    )

        for stmt in extract_member_stmts(body):
            # Strip access specifiers (`public:`, `private:`, `protected:`) before inspecting.
            stmt = re.sub(r"^(?:(?:public|private|protected)\s*:\s*)+", "", stmt).strip()
            if not stmt or "(" in stmt:  # skip methods / constructors / static_assert
                continue
            if stmt.startswith(("using ", "typedef ", "friend ", "enum ", "struct ", "class ")):
                continue

            # Rule 2: forbid duplicated `rank` or `world_size` fields (including `int rank{}`).
            if name not in TOPOLOGY_FIELD_OWNERS:
                decl_part = re.sub(r"\{[^{}]*\}", "", stmt.split("=")[0]).strip()
                if re.search(r"\b(?:rank|world_size)\b(?:\s*\[[^\]]*\])?\s*(?:,|$)", decl_part):
                    errors.append(
                        f"[check_structs] FORBIDDEN: {rel_name}:{line_no} '{kw} {name}' "
                        f"declares topology field in '{stmt}' (duplicate-topology-field) | "
                        f"pass CommGroup instead"
                    )

            # Rule 3: forbid embedding orthogonal PODs inside another struct/class.
            if name not in NESTING_EXEMPT:
                for pod in sorted(NON_NESTABLE_PODS):
                    if re.search(rf"\b{pod}\b", stmt):
                        errors.append(
                            f"[check_structs] FORBIDDEN: {rel_name}:{line_no} '{kw} {name}' "
                            f"embeds '{pod}' (nested-pod-bag) | pass orthogonal PODs directly"
                        )

    # 4: Check every __global__ kernel parameter list (stripping __launch_bounds__ first).
    clean_kern = re.sub(r"\b__launch_bounds__\s*\([^)]*\)", " ", clean)
    global_re = re.compile(r"\b__global__\b[^{;]*?\(")
    for m in global_re.finditer(clean_kern):
        paren_open = m.end() - 1
        paren_close = find_matching(clean_kern, paren_open, "(", ")")
        if paren_close < 0:
            continue
        params = clean_kern[paren_open + 1 : paren_close]
        line_no = clean_kern.count("\n", 0, m.start()) + 1
        for bad_type in sorted(FORBIDDEN_KERNEL_PARAMS):
            if re.search(rf"\b{bad_type}\b", params):
                errors.append(
                    f"[check_structs] FORBIDDEN: {rel_name}:{line_no} __global__ kernel takes "
                    f"'{bad_type}' (forbidden-kernel-param) | pass CommGroup + PeerMem/PeerCtrl"
                )

    return errors


def rm_artifact(path):
    if path and Path(path).exists():
        Path(path).unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-dir", required=True)
    ap.add_argument("--artifact")
    args = ap.parse_args()

    try:
        inc_dir = Path(args.include_dir).resolve()
        if not inc_dir.is_dir():
            raise RuntimeError(f"include dir not found: {inc_dir}")
        headers = sorted(
            p for p in inc_dir.rglob("*") if p.is_file() and p.suffix in (".hpp", ".cuh", ".h")
        )
        if not headers:
            raise RuntimeError(f"no headers found under {inc_dir}")
        all_errors = []
        for h in headers:
            rel = h.relative_to(inc_dir).as_posix()
            all_errors.extend(check_header(h, rel))
    except Exception as exc:
        rm_artifact(args.artifact)
        sys.stderr.write(f"[check_structs] ERROR: {exc}\n")
        return 1

    if all_errors:
        rm_artifact(args.artifact)
        sys.stderr.write("\n".join(all_errors) + "\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
