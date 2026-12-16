#!/usr/bin/env python3
# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Move C++ kernels that `cudaq::sample` launches to the output they declare.

A universal kernel declares the type of its output and logs it with
`log_output`; the compiler adds no output of its own. A kernel that `sample`
counted relied on the compiler's: a bare `mz(q);` made the bits of `q` the
sample. For each such kernel this tool

  * gives the kernel the output `std::vector<bool>`, the output `sample`
    counts: a struct derives from `cudaq::EntryPoint<std::vector<bool>>`, and a
    free function takes `self`, a `cudaq::EntryPoint<std::vector<bool>> &`, as
    its first parameter and is wrapped with `cudaq::make_entry_point` where it
    is sampled.
  * replaces the bare `mz(q);` with the logging of the bits it measured:
    `log_output(cudaq::to_bools(mz(q)));` for a register, and a one-element
    vector for a single qubit.

The calls of `sample`, `sample_async`, `observe` and `observe_async` do not
change: they accept a kernel that declares its output. For `observe` the term
index `i` of the observable is the i-th logged measurement, so logging a register
in allocation order keeps the meaning that index `i` had: qubit `i`.

It reads text, not syntax trees, so it rewrites only the simple shape (a kernel
with exactly one `mz`, a bare statement of the kernel body that measures a
register or qubit the kernel allocates) and leaves the rest alone, with the
reason. The rest is for a person.

Usage:
  cpp_sample_codemod.py (--survey | --in-place) PATH [PATH ...]
"""

import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cpp_run_codemod import (mask, matching, split_arguments, cpp_files,
                             trimmed)

OUTPUT = "std::vector<bool>"


class Kernel:

    def __init__(self, name, kind):
        self.name = name
        self.kind = kind  # "function" or "struct"
        self.calls = []


def find_kernels(text, masked):
    kernels = []
    # A free function: `__qpu__ void name(...) {`.
    for m in re.finditer(
            r"(?m)^(?P<indent>[ \t]*)__qpu__\s+void\s+(?P<name>\w+)\s*\(",
            masked):
        open_paren = m.end() - 1
        close = matching(masked, open_paren, "(", ")")
        brace = masked.find("{", close)
        if close < 0 or brace < 0 or masked[close + 1:brace].strip():
            continue
        k = Kernel(m.group("name"), "function")
        k.name_span = (m.start("name"), m.end("name"))
        k.params = (open_paren + 1, close)
        k.body = (brace, matching(masked, brace, "{", "}"))
        kernels.append(k)
    # A struct: `operator()(...) __qpu__ {` in `struct NAME {`.
    for m in re.finditer(r"(?m)^(?P<indent>[ \t]*)struct\s+(?P<name>\w+)\s*\{",
                         masked):
        end = matching(masked, m.end() - 1, "{", "}")
        inner = masked[m.end():end]
        op = re.search(r"operator\(\)\s*\((?P<p>[^)]*)\)\s*__qpu__\s*\{", inner)
        if not op:
            continue
        k = Kernel(m.group("name"), "struct")
        k.head = (m.start("name"), m.end("name"))
        k.params = (m.end() + op.start("p"), m.end() + op.end("p"))
        brace = m.end() + op.end() - 1
        k.body = (brace, matching(masked, brace, "{", "}"))
        kernels.append(k)
    return kernels


def top_level(masked, body, at):
    """Whether \\p at is a statement of the body itself, not of a block in it."""
    depth = 0
    for i in range(body[0], at):
        if masked[i] == "{":
            depth += 1
        elif masked[i] == "}":
            depth -= 1
    return depth == 1


GATES = {
    "h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "r1", "u3", "swap", "ccx",
    "cx", "cy", "cz", "ch", "crx", "cry", "crz", "cr1", "sx", "sxdg", "sdg",
    "tdg", "reset", "exp_pauli", "for", "if", "while", "switch", "size", "ctrl",
    "adj", "range", "qvector", "qarray", "qubit", "static_cast", "sizeof"
}


def implicit_register(masked, k):
    """For a kernel that measures nothing, `sample` measured the qubits it
    allocated, in order. If the kernel allocates one register or qubit and
    only applies gates, the one thing to log is that: as (at, name, kind,
    "implicit"), with `at` the end of the body. Otherwise the reason."""
    body = masked[k.body[0]:k.body[1] + 1]
    allocs = list(
        re.finditer(
            r"(?m)^[ \t]*cudaq::(qvector|qarray|qubit)\s*(<[^;(]*>)?\s+(\w+)\s*"
            r"(\(|\{|;)", body))
    others = len(re.findall(r"\bcudaq::(qvector|qarray|qubit|qview)\b", body))
    if len(allocs) != 1 or others != 1:
        return f"{others} allocation(s) in a form that is not simple"
    mine = allocs[0].group(3)
    for m in re.finditer(r"\b(\w+)\s*(<[^;()]*>)?\s*\(", body[1:]):
        name = m.group(1)
        if name not in GATES and name not in (k.name, mine):
            return f"calls `{name}`, which may measure"
    if re.search(r"\breturn\b", body):
        return "has a return statement"
    name = allocs[0].group(3)
    kind = "qubit" if allocs[0].group(1) == "qubit" else "register"
    at = k.body[1]
    return (at, at, name, kind, "implicit")


def measured_register(masked, k):
    """The one bare `mz(X);` of the kernel, as (start, end, X, kind), or the
    reason there is none. `kind` is "register" or "qubit"."""
    body = masked[k.body[0]:k.body[1] + 1]
    if re.search(r"\bm[xy]\s*\(|\bmeasure\w*\s*\(|\bmz\s*<", body):
        return "measures in another basis, or by another call"
    all_mz = list(re.finditer(r"\bmz\s*\(", body))
    if not all_mz:
        return implicit_register(masked, k)
    bare = list(re.finditer(r"(?m)^[ \t]*mz\(\s*(\w+)\s*\)\s*;", body))
    if len(all_mz) != 1:
        return f"{len(all_mz)} measurements"
    if len(bare) != 1:
        return "the measurement is not a bare statement"
    m = bare[0]
    start = k.body[0] + m.start()
    # Skip the leading whitespace of the statement.
    start += len(m.group(0)) - len(m.group(0).lstrip())
    end = k.body[0] + m.end()
    if not top_level(masked, k.body, start):
        return "the measurement is in a nested block"
    name = m.group(1)
    scope = masked[k.params[0]:k.params[1]] + body
    if re.search(r"\b(qvector|qarray|qview)\s*(<[^;(]*>)?\s*" + name + r"\b",
                 scope):
        # A register argument has the same declaration form; require the kernel
        # to allocate it, so that its size is its own.
        if re.search(r"\b(qvector|qarray)\s*(<[^;(]*>)?\s*" + name + r"\b",
                     body):
            return (start, end, name, "register")
        return "the register is an argument"
    if re.search(r"\bqubit\s+" + name + r"\b", body):
        return (start, end, name, "qubit")
    return f"cannot tell what `{name}` is"


def analyze(text):
    masked = mask(text)
    if 'R"' in text:
        return [], [(0, "-", "skipped: a raw string literal")]
    if re.search(
            r"(?m)^\s*//\s*RUN:.*(\bcudaq-(quake|opt|translate)\b|"
            r"-save-temps|--input-file)", text):
        return [], [(0, "-", "skipped: a lit test that checks the IR")]
    if "explicit_measurements" in masked:
        return [], [(0, "-", "skipped: uses explicit_measurements")]
    kernels = find_kernels(text, masked)
    calls = []
    for m in re.finditer(r"\bcudaq::(sample|sample_async|observe|observe_async)\s*\(", masked):
        close = matching(masked, m.end() - 1, "(", ")")
        calls.append((m.start(), m.end() - 1, close))
    # Every other algorithm that a kernel can be passed to: it would run the
    # measurement that is added, or look for none.
    others = []
    for m in re.finditer(r"\bcudaq::(?!sample\b|sample_async\b|observe\b|observe_async\b)(\w+)\s*\(",
                         masked):
        close = matching(masked, m.end() - 1, "(", ")")
        others.append((m.group(1), m.end() - 1, close))
    plan, report = [], []
    bodies = [k.body for k in kernels]
    for k in kernels:
        line = text.count(
            "\n", 0, k.name_span[0] if k.kind == "function" else k.head[0]) + 1
        found = measured_register(masked, k)
        if isinstance(found, str):
            report.append((line, k.name, "skipped: " + found))
            continue
        k.mz = found
        # How the kernel is used.
        sampled, other = [], []
        for u in re.finditer(r"\b" + re.escape(k.name) + r"\b", masked):
            decl = (k.kind == "function" and k.name_span[0] <= u.start() <
                    k.name_span[1]) or (k.kind == "struct" and
                                        k.head[0] <= u.start() < k.head[1])
            if decl:
                continue
            if any(b[0] <= u.start() <= b[1] for b in bodies):
                other.append(u)
                continue
            inside = [c for c in calls if c[1] < u.start() < c[2]]
            (sampled if inside else other).append((u, inside))
        if any(not isinstance(o, tuple) for o in other):
            report.append((line, k.name, "skipped: called from a kernel"))
            continue
        launchers = sorted({
            n for (u, _) in other for (n, a, b) in others if a < u.start() < b
        })
        if launchers:
            report.append((line, k.name,
                           "skipped: also launched by " + ", ".join(launchers)))
            continue
        # A use outside a `sample` call is a variable, a launch by another
        # algorithm, or a declaration: a person decides whether it still works.
        if other and k.kind == "function":
            report.append(
                (line, k.name, "skipped: used other than by `sample`"))
            continue
        if not sampled and not other:
            report.append((line, k.name, "skipped: never sampled"))
            continue
        ok = True
        for (u, inside) in sampled:
            call = inside[0]
            args = split_arguments(masked, text, call[1] + 1, call[2])
            where = [i for i, (a, b) in enumerate(args) if a <= u.start() < b]
            expr = text[args[where[0]][0]:args[where[0]][1]].strip() \
                if where else ""
            if k.kind == "function" and expr != k.name:
                ok = False
        if not ok:
            report.append((line, k.name,
                           "skipped: not the kernel argument of a `sample`"))
            continue
        k.sampled = sampled
        plan.append(k)
        report.append((line, k.name, "migrated"))
    return plan, report


def rewrite(text, plan):
    masked = mask(text)
    edits = []
    for k in plan:
        start, end, name, kind = k.mz[:4]
        implicit = len(k.mz) > 4
        indent_start = text.rfind("\n", 0, start) + 1
        indent = text[indent_start:start]
        if implicit:
            # Insert before the closing brace, indented like the last statement.
            prev = text[:start].rstrip()
            line_start = prev.rfind("\n") + 1
            indent = re.match(r"[ \t]*", prev[line_start:]).group(0)
        scope = text[k.body[0]:k.body[1]]
        bits = "bits" if not re.search(r"\bbits\b", scope) else "sample_bits"
        log = "log_output"
        if k.kind == "struct":
            edits.append(
                (k.head[1], k.head[1], f" : cudaq::EntryPoint<{OUTPUT}>"))
        else:
            p0, p1 = k.params
            has = bool(text[p0:p1].strip()) and text[p0:p1].strip() != "void"
            self_param = f"cudaq::EntryPoint<{OUTPUT}> &self"
            edits.append((p0, p0, self_param + ", ") if has else (p0, p1,
                                                                  self_param))
            log = "self.log_output"
        if kind == "register":
            rep = f"{log}(cudaq::to_bools(mz({name})));"
        else:
            rep = (f"bool {bits}_0 = mz({name});\n"
                   f"{indent}{OUTPUT} {bits}(1);\n"
                   f"{indent}{bits}[0] = {bits}_0;\n"
                   f"{indent}{log}({bits});")
        if implicit:
            rep = "\n" + indent + rep
            # The closing brace stays on its own line, as it was.
            start = end = len(text[:start].rstrip())
        edits.append((start, end, rep))
        if k.kind == "function":
            for (u, inside) in k.sampled:
                edits.append((u.start(), u.end(),
                              f"cudaq::make_entry_point<{OUTPUT}>({k.name})"))
    for s, e, rep in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
        text = text[:s] + rep + text[e:]
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--survey", action="store_true")
    ap.add_argument("--in-place", action="store_true")
    ap.add_argument("--only", help="a file with the paths to rewrite")
    args = ap.parse_args()
    if not (args.survey or args.in_place):
        ap.error("one of --survey, --in-place is required")
    only = set(open(args.only).read().split()) if args.only else None
    migrated = skipped = changed = 0
    for path in cpp_files(args.paths):
        text = open(path, errors="replace").read()
        if not re.search(r"\bcudaq::(sample|observe)(_async)?\s*\(", text):
            continue
        plan, report = analyze(text)
        for line, name, msg in report:
            print(f"{path}:{line}: {name}: {msg}")
            if msg == "migrated":
                migrated += 1
            else:
                skipped += 1
        if plan and args.in_place and (only is None or path in only):
            open(path, "w").write(rewrite(text, plan))
            subprocess.run(["clang-format", "-i", path], check=False)
            changed += 1
    print(
        f"\n{migrated} kernel(s) migrated, {skipped} left alone"
        f"{', ' + str(changed) + ' file(s) written' if args.in_place else ''}")


if __name__ == "__main__":
    sys.exit(main())
