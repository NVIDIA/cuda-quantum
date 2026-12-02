#!/usr/bin/env python3
# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Move Python kernels that `cudaq.sample` launches to the output they declare.

A universal kernel declares the type of its output and logs it with
`cudaq.log_output`; the compiler adds no output of its own. `cudaq.sample`
counts the bits of a kernel that declares `output=list[bool]`, in the order they
are logged. A kernel that `sample` counted before relied on the compiler's
output instead, which this tool makes explicit. For each such kernel it

  * declares `@cudaq.kernel(output=list[bool])`, and
  * logs the bits that were counted:
      - a bare `mz(q)` of the kernel's one register or qubit becomes
        `cudaq.log_output(cudaq.to_bools(mz(q)))` (a register) or
        `cudaq.log_output([bool(mz(q))])` (a qubit), and
      - a kernel with no measurement, whose qubits `sample` measured at the end,
        measures and logs its one register or qubit as its last statement.

The calls of `sample`, `sample_async`, `observe` and `observe_async` do not
change. For `observe` the term index `i` of the observable is the i-th logged
measurement, so logging a register in allocation order keeps the meaning that
index `i` had: qubit `i`.

It reads syntax trees, not text, so it rewrites only the simple shapes and
leaves the rest alone, with the reason. In particular it leaves a kernel that
has several allocations (an output is constructed from one `log_output`, and a
kernel cannot concatenate lists), measures in another basis or by name, calls
another function, returns a value, or is also launched by another algorithm.

Usage:
  python_sample_codemod.py (--survey | --in-place) PATH [PATH ...]
"""

import argparse
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from python_run_codemod import (OTHER_LAUNCHERS, Scopes, kernel_decorator,
                                python_files)

OUTPUT = "list[bool]"
ALLOCATORS = {"qvector": "register", "qreg": "register", "qubit": "qubit"}
# What a kernel that measures nothing may call: gates and the ones that can do
# no measuring. Any other call may be a kernel that measures.
GATES = {
    "h", "x", "y", "z", "s", "t", "sdg", "tdg", "rx", "ry", "rz", "r1", "u3",
    "swap", "ccx", "cx", "cy", "cz", "ch", "crx", "cry", "crz", "cr1", "sx",
    "sxdg", "reset", "exp_pauli", "range", "len", "int", "float", "bool", "abs",
    "min", "max", "sum", "list", "enumerate", "zip", "reversed", "round"
}
MEASURE_NAMES = {"mz", "mx", "my", "measure"}


def is_cudaq(node, names):
    return (isinstance(node, ast.Attribute) and node.attr in names and
            isinstance(node.value, ast.Name) and node.value.id == "cudaq")


def allocation_kind(stmt):
    """('register' | 'qubit', name) if \\p stmt is `NAME = cudaq.alloc(...)`."""
    if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and
            isinstance(stmt.targets[0], ast.Name) and
            isinstance(stmt.value, ast.Call) and
            is_cudaq(stmt.value.func, ALLOCATORS)):
        return ALLOCATORS[stmt.value.func.attr], stmt.targets[0].id
    return None


def calls_in(fn):
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            yield node


def callee(call):
    """The name a call refers to, with `x.ctrl` and `cudaq.f` resolved to the
    last name of the chain, or None."""
    f = call.func
    while isinstance(f, ast.Attribute):
        if isinstance(f.value, ast.Name) and f.value.id == "cudaq":
            return "cudaq." + f.attr
        f = f.value
    return f.id if isinstance(f, ast.Name) else None


def is_measure(call):
    c = callee(call)
    return c is not None and c.split(".")[-1] in MEASURE_NAMES


def returns_value(fn):
    for node in ast.walk(fn):
        if isinstance(node, ast.Return):
            return True
    return False


def plan_for(fn, text):
    """What to do to the kernel \\p fn: ('bare', stmt, kind, name) or
    ('implicit', kind, name); otherwise the reason it is left alone, a str."""
    if fn.returns is not None:
        return "returns a value"
    if returns_value(fn):
        return "has a return statement"
    if any(isinstance(n, (ast.Try, ast.With, ast.AsyncWith))
           for n in ast.walk(fn)):
        return "has a `with` or `try` statement"
    # The allocations: they are found anywhere, to see any that is not simple.
    allocs = []
    for stmt in fn.body:
        a = allocation_kind(stmt)
        if a:
            allocs.append((a[0], a[1], stmt))
    alloc_calls = [
        c for c in calls_in(fn) if is_cudaq(c.func, set(ALLOCATORS) | {
            "qview", "qubit", "qvector", "qreg", "qarray"})
    ]
    if len(alloc_calls) != len(allocs):
        return "allocates other than as a statement of the body"
    if len(allocs) != 1:
        return f"{len(allocs)} allocations"
    kind, name, alloc_stmt = allocs[0]
    # A kernel argument that is a register or a qubit has a size of its own.
    measures = [c for c in calls_in(fn) if is_measure(c)]
    if not measures:
        for c in calls_in(fn):
            cn = callee(c)
            if cn is None:
                return "calls something that is not a name"
            if cn.startswith("cudaq."):
                if cn in ("cudaq.qvector", "cudaq.qubit", "cudaq.qreg"):
                    continue
                return f"calls {cn}"
            if cn not in GATES:
                return f"calls `{cn}`, which may measure"
        # A trailing statement would follow a conditional return: none here.
        if fn.body and isinstance(fn.body[-1], ast.Pass):
            return "ends in `pass`"
        return ("implicit", kind, name)
    if len(measures) != 1:
        return f"{len(measures)} measurements"
    bare = [
        s for s in fn.body
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and
        is_measure(s.value)
    ]
    if len(bare) != 1:
        return "the measurement is not a bare statement of the body"
    call = bare[0].value
    if callee(call) != "mz":
        return "measures in another basis"
    if len(call.args) != 1 or call.keywords:
        return "measures with a name or by other arguments"
    if not (isinstance(call.args[0], ast.Name) and call.args[0].id == name):
        return "the measurement is not of the allocated qubits"
    return ("bare", bare[0], kind, name)


def analyze(path, text):
    tree = ast.parse(text)
    if any(line.lstrip().startswith(("# RUN:", "// RUN:"))
           for line in text.splitlines()):
        return {}, [(1, "-", "skipped: a lit test that checks the IR")]
    scopes = Scopes(tree)
    kernels = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and kernel_decorator(n) is not None
    ]
    sampled = []  # (call, definition, name)
    other = {}  # definition -> launchers
    called = set()  # kernels another kernel calls
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and
                f.value.id == "cudaq" and node.args and
                isinstance(node.args[0], ast.Name)):
            d = scopes.resolve(node, node.args[0].id)
            if f.attr in ("sample", "sample_async", "observe", "observe_async"):
                if any(kw.arg == "explicit_measurements" for kw in node.keywords):
                    other.setdefault(d, set()).add("explicit_measurements")
                sampled.append((node, d, node.args[0].id))
            elif d is not None and (f.attr in OTHER_LAUNCHERS or
                                    f.attr in ("run", "run_async")):
                other.setdefault(d, set()).add(f.attr)
        if isinstance(f, ast.Name):
            d = scopes.resolve(node, f.id)
            if d is not None and d in kernels:
                parent = node
                while parent in scopes.parent:
                    parent = scopes.parent[parent]
                    if (isinstance(parent, ast.FunctionDef) and
                            parent in kernels and parent is not d):
                        called.add(d)
                        break
    # Every use of a kernel's name that is not the kernel argument of a sample:
    # passing it to `get_unitary`, `synthesize`, a decorator, or storing it all
    # depend on what the kernel is, and a person decides if it still works.
    sample_args = {id(c.args[0]) for (c, _, _) in sampled}
    for k in kernels:
        scope = scopes.scope_of(k)
        for node in ast.walk(scope if scope is not None else tree):
            if (isinstance(node, ast.Name) and node.id == k.name and
                    isinstance(node.ctx, ast.Load) and
                    id(node) not in sample_args):
                other.setdefault(k, set()).add("another use")
    plan, report, seen = {}, [], set()
    for call, d, name in sampled:
        if d is None:
            report.append((call.lineno, name, "skipped: not defined here"))
            continue
        if d in seen:
            continue
        seen.add(d)
        dec = kernel_decorator(d)
        if dec is None:
            reason = "not a `cudaq.kernel` function"
        elif isinstance(dec, ast.Call) and any(
                kw.arg == "output" for kw in dec.keywords):
            reason = "already declares its output"
        elif other.get(d):
            reason = "also launched by " + ", ".join(sorted(other[d]))
        elif d in called:
            reason = "called by another kernel"
        else:
            reason = plan_for(d, text)
        if isinstance(reason, str):
            report.append((d.lineno, name, "skipped: " + reason))
        else:
            plan[d] = reason
            report.append((d.lineno, name, "migrated"))
    return plan, report


def log_statement(kind, name):
    if kind == "register":
        return f"cudaq.log_output(cudaq.to_bools(mz({name})))"
    return f"cudaq.log_output([bool(mz({name}))])"


def rewrite(text, plan):
    lines = text.splitlines(keepends=True)
    edits = []  # (start_line, start_col, end_line, end_col, replacement)
    for fn, how in plan.items():
        dec = kernel_decorator(fn)
        if isinstance(dec, ast.Call):
            line, col = dec.end_lineno, dec.end_col_offset - 1
            has = bool(dec.args or dec.keywords)
            edits.append(
                (line, col, line, col, (", " if has else "") +
                 f"output={OUTPUT}"))
        else:
            edits.append((dec.end_lineno, dec.end_col_offset, dec.end_lineno,
                          dec.end_col_offset, f"(output={OUTPUT})"))
        if how[0] == "bare":
            stmt, kind, name = how[1], how[2], how[3]
            edits.append((stmt.lineno, stmt.col_offset, stmt.end_lineno,
                          stmt.end_col_offset, log_statement(kind, name)))
        else:
            kind, name = how[1], how[2]
            last = fn.body[-1]
            indent = " " * last.col_offset
            edits.append((last.end_lineno, len(lines[last.end_lineno - 1].rstrip("\n")),
                          last.end_lineno,
                          len(lines[last.end_lineno - 1].rstrip("\n")),
                          "\n" + indent + log_statement(kind, name)))
    for sl, sc, el, ec, rep in sorted(edits, reverse=True):
        head = "".join(lines[:sl - 1]) + lines[sl - 1][:sc]
        tail = lines[el - 1][ec:] + "".join(lines[el:])
        lines = (head + rep + tail).splitlines(keepends=True)
    return "".join(lines)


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
    reasons = {}
    for path in python_files(args.paths):
        try:
            text = open(path).read()
            plan, report = analyze(path, text)
        except (SyntaxError, UnicodeDecodeError) as e:
            print(f"{path}: cannot parse: {e}", file=sys.stderr)
            continue
        for line, name, msg in report:
            if msg == "migrated":
                migrated += 1
            else:
                skipped += 1
                reasons[msg] = reasons.get(msg, 0) + 1
            if args.survey:
                print(f"{path}:{line}: {name}: {msg}")
        if plan and args.in_place and (only is None or path in only):
            new = rewrite(text, plan)
            ast.parse(new)
            open(path, "w").write(new)
            changed += 1
    print(f"\n{migrated} kernel(s) migrated, {skipped} left alone"
          f"{', ' + str(changed) + ' file(s) written' if args.in_place else ''}")
    for msg, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {n:4}  {msg}")


if __name__ == "__main__":
    sys.exit(main())
