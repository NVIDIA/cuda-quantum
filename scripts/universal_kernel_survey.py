#!/usr/bin/env python3
# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Survey the files that a move to universal kernels touches.

A universal kernel declares its output type and logs one record per execution
with `log_output`; the compiler adds no output of its own. Code that relied on
the compiler's implicit output has to change. This tool reads the tracked files
and sorts each into a category that says how it has to change. It is read-only
and heuristic: it matches text, not syntax trees, and it reports the evidence
for every decision so that a classification can be checked.

Categories, the first that applies wins:

  unaffected          Nothing launched. No launcher call and no pipeline test.
  pipeline            A compiler test of the passes the move removes
                      (injection, implicit measurement, the run stack).
  implementation      The library itself (bindings, runtime). Changes with the
                      launchers, not as a test to migrate.
  legacy-feature      Uses what the move removes: named registers,
                      `explicit_measurements`, per-register counts. Rewritten
                      or dropped, not ported.
  observe             `observe` needs its own design: a kernel with no
                      measurement, a spin operator, a logged-measurement order.
  state               `get_state`, `draw`, `unitary` and the like take no
                      samples: whether they need an output is undecided.
  run-return          `run` of a kernel that returns a value. The value moves
                      to a `log_output`, and the return value stays free.
  sample-implicit     `sample` of a kernel that measures nothing: it relied on
                      the compiler to measure every qubit.
  sample-explicit     `sample` of a kernel that measures. Add a `log_output` of
                      the bits. Expected strings may change order. A
                      mid-circuit measurement used for control flow is noted:
                      the old counts included it, the new ones do not.
  compile-only        Kernels, but nothing launches them in this file.

Usage:
  universal_kernel_survey.py [--root DIR] [--csv FILE] [--list CATEGORY]
                             [--evidence PATH] [PATH ...]
"""

import argparse
import collections
import csv
import os
import re
import subprocess
import sys

DEFAULT_DIRS = [
    "cudaq/test", "targettests", "runtime/test", "unittests", "python/tests",
    "python/examples", "examples", "docs/sphinx/examples",
    "docs/sphinx/snippets", "docs/sphinx/using", "python/runtime", "libs",
    "scripts", "tools"
]
EXTENSIONS = (".cpp", ".h", ".py", ".qke", ".ipynb", ".rst")
SKIP_PARTS = ("/tpls/", "/build/", "/node_modules/")

# What each feature looks like. Every pattern is searched with re.MULTILINE.
FEATURES = {
    # Launchers.
    "sample":
        r"(cudaq::sample\b|cudaq\.sample\b|ptsbe::sample\b|\bsample_async\b|cudaq::sample_n)",
    "run":
        r"(cudaq::run\b|cudaq\.run\b|\brun_async\b)",
    "observe":
        r"(cudaq::observe\b|cudaq\.observe\b|\bobserve_async\b|observe_n)",
    "state":
        r"(cudaq::get_state\b|cudaq\.get_state\b|cudaq::draw\b|cudaq\.draw\b|"
        r"cudaq::unitary\b|cudaq\.unitary\b|resource_count|estimate_resources|"
        r"cudaq::overlap|cudaq\.overlap|\bget_state_async\b)",
    # Kernels.
    "kernel":
        r"(__qpu__|@cudaq\.kernel|cudaq::make_kernel|cudaq\.make_kernel|"
        r"cudaq::kernel_builder)",
    "measure":
        r"(\b(mz|mx|my)\s*\(|\bmeasure_result\b|cudaq\.measure|\.mz\b|"
        r"\bmz\()",
    # What the move removes.
    "named_register":
        r"(\b(mz|mx|my)\s*\([^)]*,\s*\"[^\"]+\"|\b(mz|mx|my)\s*\([^)]*,\s*'[^']+'"
        r"|\b(mz|mx|my)\s*\([^)]*register_name)",
    "explicit_measurements":
        r"explicit_measurements",
    "register_counts":
        r"(register_names|get_register_counts|get_marginal_counts|"
        r"get_sequential_data|\.count\([^)]*,[^)]*\"[^\"]+\"[^)]*\)|"
        r"\.most_probable\([^)]*\"[^\"]+\")",
    "feedback":
        r"(\bif\s*\(\s*(mz|mx|my)\s*\(|\bif\s+(mz|mx|my)\s*\()",
    # Pipeline.
    "pipeline":
        r"(add-measurements|"
        r"quake\.cudaq_run|cudaq_run|run-semantics|genRunStack|"
        r"compilerGenerated|ReturnToOutputLog|return-to-output-log)",
    # Already migrated.
    "migrated":
        r"(EntryPoint<|log_output\s*\(|policy::run|policy::sample)",
    "returns_value":
        r"(__qpu__\s+(?!void\b)(bool|int|double|float|long|std::vector<[^>]+>|"
        r"std::pair|std::tuple|[A-Za-z_][\w:<>]*)\s+[A-Za-z_]\w*\s*\(|"
        r"->\s*(bool|int|float|list\[[^\]]+\]|tuple\[[^\]]+\])\s*:)",
}
COMPILED = {k: re.compile(v, re.MULTILINE) for k, v in FEATURES.items()}


def tracked_files(root, dirs):
    """The files git tracks under \\p dirs. The tool never reads a build tree."""
    out = subprocess.run(["git", "ls-files", "--"] + dirs,
                         cwd=root,
                         capture_output=True,
                         text=True,
                         check=True).stdout.splitlines()
    return [
        f for f in out
        if f.endswith(EXTENSIONS) and not any(p in "/" + f for p in SKIP_PARTS)
    ]


def read(root, path):
    try:
        with open(os.path.join(root, path), errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def features_of(text):
    """Map each feature to the number of times it occurs in \\p text."""
    return {k: len(p.findall(text)) for k, p in COMPILED.items()}


def classify(path, f):
    """Return (category, reasons) for a file whose feature counts are \\p f."""
    launches = f["sample"] + f["run"] + f["observe"] + f["state"]
    if path.startswith(("python/runtime/", "scripts/", "tools/")):
        return "implementation", []
    # An IR test of the passes the move removes. Only `.qke` and tests that run
    # a pass check them; a source file that merely mentions a name does not.
    if f["pipeline"] and (path.endswith(".qke") or "/Optimizer/" in path or
                          "/CodeGen/" in path or path.endswith(".td")):
        return "pipeline", ["names a pass or attribute the move removes"]
    if not launches:
        if f["kernel"] and not path.endswith(".qke"):
            return "compile-only", ["kernels, and nothing launches them"]
        return "unaffected", []
    reasons = []
    for name in ("named_register", "explicit_measurements", "register_counts"):
        if f[name]:
            reasons.append(f"{name} x{f[name]}")
    if reasons:
        return "legacy-feature", reasons
    if f["observe"]:
        return "observe", [f"observe x{f['observe']}"]
    if f["state"] and not (f["sample"] or f["run"]):
        return "state", [f"state x{f['state']}"]
    if f["run"]:
        why = [f"run x{f['run']}"]
        if f["returns_value"]:
            why.append("kernel returns a value")
        return "run-return", why
    if f["sample"] and not f["measure"]:
        return "sample-implicit", ["sample, and no measurement"]
    if f["sample"]:
        why = [f"sample x{f['sample']}, mz x{f['measure']}"]
        if f["feedback"]:
            why.append(f"mid-circuit feedback x{f['feedback']}")
        return "sample-explicit", why
    return "unaffected", []


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", default=".", help="repository root")
    ap.add_argument("--csv", help="write one row per file to this file")
    ap.add_argument("--list", metavar="CATEGORY", help="list the files in it")
    ap.add_argument("--evidence",
                    metavar="PATH",
                    help="print the feature counts and category of one file")
    ap.add_argument("paths", nargs="*", help="directories (default: all)")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    dirs = args.paths or DEFAULT_DIRS
    files = tracked_files(root, dirs)
    rows = []
    for path in sorted(files):
        f = features_of(read(root, path))
        category, reasons = classify(path, f)
        migrated = bool(f["migrated"])
        rows.append({
            "path": path,
            "category": category,
            "migrated": migrated,
            "reasons": "; ".join(reasons),
            **{
                k: v for k, v in f.items()
            }
        })

    if args.evidence:
        for r in rows:
            if r["path"] == args.evidence:
                for k, v in r.items():
                    print(f"{k:24} {v}")
                return 0
        print(
            f"{args.evidence}: not a tracked file under the scanned "
            "directories",
            file=sys.stderr)
        return 1

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    if args.list:
        for r in rows:
            if r["category"] == args.list:
                print(f"{r['path']}\t{r['reasons']}")
        return 0

    # The summary: category by area (the first two path components).
    def area(p):
        parts = p.split("/")
        return "/".join(parts[:2]) if parts[0] in ("docs",
                                                   "python") else parts[0]

    cats = [
        "implementation", "pipeline", "legacy-feature", "observe", "state",
        "run-return", "sample-implicit", "sample-explicit", "compile-only",
        "unaffected"
    ]
    table = collections.defaultdict(collections.Counter)
    for r in rows:
        table[area(r["path"])][r["category"]] += 1
    width = max(len(a) for a in table) + 2
    print(f"{'area':{width}}" + "".join(f"{c[:13]:>14}" for c in cats) +
          f"{'total':>8}")
    totals = collections.Counter()
    for a in sorted(table):
        line = f"{a:{width}}"
        for c in cats:
            line += f"{table[a][c]:>14}"
            totals[c] += table[a][c]
        print(line + f"{sum(table[a].values()):>8}")
    print(f"{'total':{width}}" + "".join(f"{totals[c]:>14}" for c in cats) +
          f"{sum(totals.values()):>8}")
    migrated = sum(1 for r in rows if r["migrated"])
    print(f"\nalready using EntryPoint/log_output/policies: {migrated}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
