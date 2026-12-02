#!/usr/bin/env python3
# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Move C++ kernels that `cudaq::run` launches to the output they declare.

A universal kernel declares the type of its output and logs it with
`log_output`. A kernel that was launched with `cudaq::run` returned its output,
so for each such kernel this tool

  * gives the kernel an output type: a free function takes `self`, a
    `cudaq::EntryPoint<T> &`, as its first parameter and is wrapped with
    `cudaq::make_entry_point<T>` where it is launched. A struct derives from
    `cudaq::EntryPoint<T>`.
  * replaces each `return value;` with `log_output(value); return;`.
  * replaces `cudaq::run(shots, kernel, args...)` with
    `cudaq::launch(cudaq::policy::run<T>{shots}, kernel, args...)`. A noise model
    becomes `.with_noise(model)` of the policy, and `run_async(qpu, ...)` becomes
    `launch_async` with `.on_qpu(qpu)`.

It reads text, not syntax trees, so it rewrites only the simple shapes and
leaves the rest alone, with the reason. A kernel is left alone if its type is
not a scalar or a vector of scalars, if anything but a plain `cudaq::run` uses
it (another kernel, `sample`, a declaration), or if its body has a
lambda. The rest is for a person.

Usage:
  cpp_run_codemod.py (--survey | --in-place) PATH [PATH ...]
"""

import argparse
import os
import re
import subprocess
import sys

SCALARS = {
    "bool", "char", "short", "int", "long", "unsigned", "unsigned int",
    "long long", "float", "double", "std::size_t", "size_t", "std::int8_t",
    "std::int16_t", "std::int32_t", "std::int64_t", "std::uint8_t",
    "std::uint16_t", "std::uint32_t", "std::uint64_t", "int8_t", "int16_t",
    "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t"
}


def normalize(type_text):
    return re.sub(r"\s+", " ", type_text.strip()).replace(" >", ">")


def supported(type_text):
    t = normalize(type_text)
    if t in SCALARS:
        return True
    m = re.fullmatch(r"std::vector<\s*(.+?)\s*>", t)
    return bool(m and normalize(m.group(1)) in SCALARS)


def mask(text):
    """\\p text with comments and the insides of string and character literals
    blanked out, so that a scan sees only code. The length is unchanged."""
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if text[k] != "\n":
                    out[k] = " "
            i = j
        elif c in "\"'":
            # A raw string is not handled: such a file is left alone.
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            for k in range(i + 1, min(j, n)):
                if text[k] != "\n":
                    out[k] = " "
            i = j + 1
        else:
            i += 1
    return "".join(out)


def matching(masked, at, open_c, close_c):
    """The index of the bracket that closes the one at \\p at."""
    depth = 0
    for i in range(at, len(masked)):
        if masked[i] == open_c:
            depth += 1
        elif masked[i] == close_c:
            depth -= 1
            if depth == 0:
                return i
    return -1


def split_arguments(masked, text, start, end):
    """The top-level arguments between \\p start and \\p end, as (begin, end)."""
    args, depth, begin = [], 0, start
    for i in range(start, end):
        c = masked[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            args.append((begin, i))
            begin = i + 1
    if text[begin:end].strip():
        args.append((begin, end))
    return args


class Kernel:

    def __init__(self, name, out_type, kind):
        self.name = name
        self.out_type = normalize(out_type)
        self.kind = kind  # "function" or "struct"
        self.edits = []  # (start, end, replacement)
        self.reason = None
        self.run_calls = []


def trimmed(text, start, end):
    """The span [start, end) without the whitespace at either end."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end)


def find_kernels(text, masked):
    kernels = []
    # A free function: `__qpu__ T name(...) {`.
    for m in re.finditer(
            r"(?m)^(?P<indent>[ \t]*)__qpu__\s+(?P<ret>[\w:<>,\s]+?)\s+"
            r"(?P<name>\w+)\s*\(", masked):
        if m.group("ret").strip() in ("void", ""):
            continue
        if "operator" in m.group("name"):
            continue
        open_paren = m.end() - 1
        close = matching(masked, open_paren, "(", ")")
        brace = masked.find("{", close)
        between = masked[close + 1:brace].strip() if brace >= 0 else "x"
        if close < 0 or brace < 0 or between:
            continue
        k = Kernel(m.group("name"), m.group("ret"), "function")
        k.ret_span = trimmed(text, m.start("ret"), m.end("ret"))
        k.name_span = (m.start("name"), m.end("name"))
        k.params = (open_paren + 1, close)
        k.body = (brace, matching(masked, brace, "{", "}"))
        kernels.append(k)
    # A struct: `T operator()(...) __qpu__ {` in `struct NAME`.
    for m in re.finditer(
            r"(?m)^(?P<indent>[ \t]*)struct\s+(?P<name>\w+)\s*\{", masked):
        end = matching(masked, m.end() - 1, "{", "}")
        inner = masked[m.end():end]
        op = re.search(
            r"(?P<ret>[\w:<>,\s]+?)\s+operator\(\)\s*\((?P<p>[^)]*)\)\s*"
            r"__qpu__\s*\{", inner)
        if not op or op.group("ret").strip() == "void":
            continue
        k = Kernel(m.group("name"), op.group("ret"), "struct")
        k.struct_open = m.end() - 1
        k.struct_head = (m.start("name"), m.end("name"))
        k.ret_span = trimmed(text, m.end() + op.start("ret"),
                             m.end() + op.end("ret"))
        k.params = (m.end() + op.start("p"), m.end() + op.end("p"))
        brace = m.end() + op.end() - 1
        k.body = (brace, matching(masked, brace, "{", "}"))
        kernels.append(k)
    return kernels


def returns_in(masked, body):
    """The `return` statements of a body: (start, end_of_semicolon)."""
    out = []
    for m in re.finditer(r"\breturn\b", masked[body[0]:body[1]]):
        start = body[0] + m.start()
        depth, i = 0, body[0] + m.end()
        while i < body[1]:
            c = masked[i]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            elif c == ";" and depth == 0:
                out.append((start, i + 1))
                break
            i += 1
    return out


def analyze(text):
    masked = mask(text)
    kernels = find_kernels(text, masked)
    report = []
    if "R\"" in text:
        return [], [(0, "-", "skipped: a raw string literal")]
    # A test of the IR checks the code the kernel makes, and a change to the
    # kernel changes it, so the checks are redone by hand.
    if re.search(r"(?m)^\s*//\s*RUN:.*(\bcudaq-(quake|opt|translate)\b|"
                 r"-save-temps|--input-file)", text):
        return [], [(0, "-", "skipped: a lit test that checks the IR")]
    # Every use of each name.
    run_calls = []
    for m in re.finditer(r"\bcudaq::(run|run_async)\s*\(", masked):
        close = matching(masked, m.end() - 1, "(", ")")
        run_calls.append((m.start(), m.end() - 1, close, m.group(1)))
    plan = []
    for k in kernels:
        line = text.count("\n", 0, k.name_span[0] if k.kind == "function" else
                          k.struct_head[0]) + 1
        if not supported(k.out_type):
            report.append((line, k.name, "skipped: returns " + k.out_type))
            continue
        body_text = masked[k.body[0]:k.body[1]]
        if re.search(r"\[[^\]]*\]\s*(\(|\{|mutable|->)", body_text) and \
                re.search(r"\[\s*[&=]?[\w\s,&=*]*\]\s*(\([^)]*\))?\s*(mutable)?\s*(->[^{]*)?\{", body_text):
            report.append((line, k.name, "skipped: a lambda in the body"))
            continue
        uses = [
            m for m in re.finditer(r"\b" + re.escape(k.name) + r"\b", masked)
        ]
        calls, other = [], []
        for u in uses:
            if k.kind == "function" and k.name_span[0] <= u.start(
            ) < k.name_span[1]:
                continue
            if k.kind == "struct" and k.struct_head[0] <= u.start(
            ) < k.struct_head[1]:
                continue
            inside = [c for c in run_calls if c[1] < u.start() < c[2]]
            if inside:
                calls.append((inside[0], u))
            else:
                other.append(u)
        if other:
            report.append((line, k.name,
                           "skipped: used other than by `cudaq::run`"))
            continue
        if not calls:
            report.append((line, k.name, "skipped: never launched by run"))
            continue
        ok = True
        for (call, u) in calls:
            args = split_arguments(masked, text, call[1] + 1, call[2])
            # `run(shots, [noise,] kernel, ...)` and
            # `run_async(qpu, shots, [noise,] kernel, ...)`.
            first = 2 if call[3] == "run_async" else 1
            where = [
                i for i, (a, b) in enumerate(args) if a <= u.start() < b
            ]
            if len(args) <= first or not where or where[0] not in (first,
                                                                   first + 1):
                ok = False
                break
            expr = text[args[where[0]][0]:args[where[0]][1]].strip()
            if expr not in (k.name, k.name + "{}", k.name + "()"):
                ok = False
                break
        if not ok:
            report.append((line, k.name,
                           "skipped: not the kernel argument of a plain run"))
            continue
        rets = returns_in(masked, k.body)
        if not rets:
            report.append((line, k.name, "skipped: no return statement"))
            continue
        bad = None
        for (s, e) in rets:
            expr = text[s + len("return"):e - 1].strip()
            if not expr:
                bad = "a bare return"
                break
            if re.match(r"(mz|mx|my)\s*\(", expr) and \
                    normalize(k.out_type) != "bool":
                bad = "returns a measurement as " + k.out_type
                break
        if bad:
            report.append((line, k.name, "skipped: " + bad))
            continue
        k.run_calls = calls
        plan.append(k)
        report.append((line, k.name, "migrated"))
    return plan, report


def rewrite(text, plan):
    masked = mask(text)
    edits = []
    T_of = {}
    for k in plan:
        T = k.out_type
        T_of[k.name] = T
        # The signature.
        if k.kind == "function":
            edits.append((k.ret_span[0], k.ret_span[1], "void"))
            p0, p1 = k.params
            has_params = bool(text[p0:p1].strip()) and text[p0:p1].strip() != "void"
            self_param = f"cudaq::EntryPoint<{T}> &self"
            if has_params:
                edits.append((p0, p0, self_param + ", "))
            else:
                edits.append((p0, p1, self_param))
            log = "self.log_output"
        else:
            edits.append((k.ret_span[0], k.ret_span[1], "void"))
            edits.append((k.struct_head[1], k.struct_head[1],
                          f" : cudaq::EntryPoint<{T}>"))
            log = "log_output"
        for (s, e) in returns_in(masked, k.body):
            expr = text[s + len("return"):e - 1].strip()
            if T == "bool" and re.match(r"(mz|mx|my)\s*\(", expr):
                expr = f"static_cast<bool>({expr})"
            before = masked[:s].rstrip()
            braces = not before.endswith((";", "{", "}", ":"))
            last = not masked[e:k.body[1]].strip()
            stmt = f"{log}({expr});" + ("" if last else " return;")
            edits.append((s, e, "{ " + stmt + " }" if braces else stmt))
    # The calls of run and run_async.
    seen = set()
    for k in plan:
        for (call, u) in k.run_calls:
            if call in seen:
                continue
            seen.add(call)
            start, open_paren, close, which = call
            args = split_arguments(masked, text, open_paren + 1, close)
            T = T_of[k.name]
            first = 2 if which == "run_async" else 1
            noise = None
            kernel_at = first
            if not (args[first][0] <= u.start() < args[first][1]) and \
                    len(args) > first + 1:
                # The argument before the kernel is a noise model.
                noise = text[args[first][0]:args[first][1]].strip()
                kernel_at = first + 1
            kernel_expr = text[args[kernel_at][0]:args[kernel_at][1]].strip()
            if k.kind == "function":
                kernel_expr = f"cudaq::make_entry_point<{T}>({k.name})"
            shots = text[args[first - 1][0]:args[first - 1][1]].strip()
            policy = f"cudaq::policy::run<{T}>{{{shots}}}"
            if which == "run_async":
                qpu = text[args[0][0]:args[0][1]].strip()
                policy += f".on_qpu({qpu})"
            if noise:
                policy += f".with_noise({noise})"
            rest = "".join("," + text[a:b] for a, b in args[kernel_at + 1:])
            launcher = "launch_async" if which == "run_async" else "launch"
            edits.append((start, close + 1,
                          f"cudaq::{launcher}({policy}, {kernel_expr}{rest})"))
    for s, e, rep in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
        text = text[:s] + rep + text[e:]
    return text


def cpp_files(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in sorted(files):
                    if f.endswith((".cpp", ".h")):
                        yield os.path.join(root, f)
        elif p.endswith((".cpp", ".h")):
            yield p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--survey", action="store_true")
    ap.add_argument("--in-place", action="store_true")
    args = ap.parse_args()
    if not (args.survey or args.in_place):
        ap.error("one of --survey, --in-place is required")
    migrated = skipped = changed = 0
    for path in cpp_files(args.paths):
        text = open(path, errors="replace").read()
        if "cudaq::run" not in text:
            continue
        plan, report = analyze(text)
        for line, name, msg in report:
            print(f"{path}:{line}: {name}: {msg}")
            if msg == "migrated":
                migrated += 1
            else:
                skipped += 1
        if plan and args.in_place:
            open(path, "w").write(rewrite(text, plan))
            subprocess.run(["clang-format", "-i", path], check=False)
            changed += 1
    print(f"\n{migrated} kernel(s) migrated, {skipped} left alone"
          f"{', ' + str(changed) + ' file(s) written' if args.in_place else ''}")


if __name__ == "__main__":
    sys.exit(main())
