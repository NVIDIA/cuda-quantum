#!/usr/bin/env python3
# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Rewrite Python kernels that are passed to `cudaq.run` to declare their output.

`cudaq.run` collects the output of a kernel, which the kernel declares with
`@cudaq.kernel(output=T)` and logs with `cudaq.log_output`. Before that, it
collected the return value. For each entry kernel that a file passes to
`cudaq.run`, this tool declares the output type, and logs each returned value
before it is returned. The return value is untouched: it is a functional result,
and a caller may still use it.

    @cudaq.kernel                       @cudaq.kernel(output=bool)
    def k() -> bool:                    def k() -> bool:
        ...                                 ...
        return mz(q)           ==>          _cudaq_result = bool(mz(q))
                                            cudaq.log_output(_cudaq_result)
                                            return _cudaq_result

The edits are made to the text, so the formatting and the comments of the file
are kept. A kernel is left alone, with the reason reported, if the rewrite is
not mechanical: it returns a type that is not a bool, an int, a float or a list
of them, it is also used by another launcher or called by another kernel (so
that declaring an output would change what that use does), or a `return`
shares its line with other code. A kernel that `cudaq.run_async` launches is
migrated like one that `cudaq.run` launches.

Usage:
  python_run_codemod.py --survey PATH...        report what would change
  python_run_codemod.py --out DIR PATH...       write the changed files to DIR
  python_run_codemod.py --in-place PATH...      change the files
"""

import argparse
import ast
import os
import sys

SCALARS = {"bool", "int", "float"}
NUMPY_SCALARS = {
    "int8", "int16", "int32", "int64", "float32", "float64", "uint8", "uint16",
    "uint32", "uint64"
}


def scalar_name(node):
    """`int`, `np.int32` and the like as written, or None if \\p node is not an
    annotation of a scalar."""
    if isinstance(node, ast.Name) and node.id in SCALARS:
        return node.id
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and
            node.value.id in ("np", "numpy") and node.attr in NUMPY_SCALARS):
        return f"{node.value.id}.{node.attr}"
    return None


# Launchers that make a kernel an entry point with the implicit output of the
# compiler. A kernel that one of them launches is not migrated here.
OTHER_LAUNCHERS = {
    "sample", "sample_async", "observe", "observe_async", "get_state",
    "get_state_async", "draw", "estimate", "estimate_resources", "unitary",
    "vqe", "translate", "evolve", "evolve_async", "compile", "ptsbe"
}
RESULT = "_cudaq_result"
# Migrate a kernel of a lit test even if the file refers to it other than by
# launching it. Set by `--migrate-referenced`, for a file known not to check its
# IR.
MIGRATE_REFERENCED = False


def is_cudaq_attr(node, name):
    return (isinstance(node, ast.Attribute) and node.attr == name and
            isinstance(node.value, ast.Name) and node.value.id == "cudaq")


def supported_annotation(node):
    """The annotation of a return type that this tool can declare as output."""
    if scalar_name(node):
        return True
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and
            node.value.id in ("list", "List") and scalar_name(node.slice)):
        return True
    return tuple_members(node) is not None


def tuple_members(node):
    """The scalar member annotations of `tuple[a, b, ...]`, or None."""
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and
            node.value.id in ("tuple", "Tuple") and
            isinstance(node.slice, ast.Tuple) and node.slice.elts and
            all(scalar_name(e) for e in node.slice.elts)):
        return list(node.slice.elts)
    return None


def is_dataclass_decorator(node):
    if isinstance(node, ast.Call):
        node = node.func
    return ((isinstance(node, ast.Name) and node.id == "dataclass") or
            (isinstance(node, ast.Attribute) and node.attr == "dataclass"))


def dataclass_fields(cls):
    """The (name, annotation) of each field of a dataclass of scalars, in the
    order of the constructor, or None."""
    if not any(is_dataclass_decorator(d) for d in cls.decorator_list):
        return None
    fields = []
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(
                stmt.target, ast.Name):
            ann = stmt.annotation
            if not scalar_name(ann):
                return None
            fields.append((stmt.target.id, ann))
        elif isinstance(stmt, (ast.Pass, ast.Expr)):
            continue
        else:
            return None
    return fields or None


def resolve_dataclass(fn, annotation, scopes):
    """The fields of the dataclass that \\p annotation names, found in the
    nearest scope around \\p fn that declares it, or None."""
    if not isinstance(annotation, ast.Name) or scalar_name(annotation):
        return None
    node = fn
    while node in scopes.parent:
        node = scopes.parent[node]
        for stmt in getattr(node, "body", []):
            if isinstance(stmt, ast.ClassDef) and stmt.name == annotation.id:
                return dataclass_fields(stmt)
    return None


def referenced_elsewhere(fn, scopes):
    """True if the scope that declares \\p fn uses its name other than as the
    kernel argument of a `cudaq.run` or `cudaq.run_async`, such as to print or
    synthesize it: the lit test may then check its IR."""
    scope = scopes.parent.get(fn)
    if scope is None:
        return True
    launched = set()
    for node in ast.walk(scope):
        if (isinstance(node, ast.Call) and node.args and
                isinstance(node.func, ast.Attribute) and
                node.func.attr in ("run", "run_async") and
                isinstance(node.func.value, ast.Name) and
                node.func.value.id == "cudaq"):
            launched.add(id(node.args[0]))
    for node in ast.walk(scope):
        if (isinstance(node, ast.Name) and node.id == fn.name and
                isinstance(node.ctx, ast.Load) and id(node) not in launched):
            return True
    return False


def kernel_decorator(fn):
    """The `cudaq.kernel` decorator of \\p fn, or None."""
    for dec in fn.decorator_list:
        if is_cudaq_attr(dec, "kernel"):
            return dec
        if isinstance(dec, ast.Call) and is_cudaq_attr(dec.func, "kernel"):
            return dec
    return None


class Scopes(ast.NodeVisitor):
    """Parent links, so that a name can be resolved to the nearest definition."""

    def __init__(self, tree):
        self.parent = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parent[child] = node

    def resolve(self, call, name):
        """The kernel definition that \\p name refers to at \\p call."""
        node = call
        while node in self.parent:
            node = self.parent[node]
            if isinstance(node, (ast.FunctionDef, ast.Module)):
                best = None
                for stmt in ast.walk(node):
                    if (isinstance(stmt, ast.FunctionDef) and
                            stmt.name == name and stmt is not node and
                            stmt.lineno < call.lineno and
                            self.scope_of(stmt) is node):
                        if best is None or stmt.lineno > best.lineno:
                            best = stmt
                if best is not None:
                    return best
        return None

    def scope_of(self, node):
        while node in self.parent:
            node = self.parent[node]
            if isinstance(node, (ast.FunctionDef, ast.Module)):
                return node
        return None


MEASURES = {"mz", "mx", "my"}


def is_measure_call(node):
    func = node.func if isinstance(node, ast.Call) else None
    if isinstance(func, ast.Name):
        return func.id in MEASURES
    return (isinstance(func, ast.Attribute) and func.attr in MEASURES and
            isinstance(func.value, ast.Name) and func.value.id == "cudaq")


def assignments_in(fn, name):
    """The values assigned to the simple variable \\p name in \\p fn."""
    values = []

    def walk(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.Lambda, ast.ClassDef)):
                continue
            if (isinstance(child, ast.Assign) and len(child.targets) == 1 and
                    isinstance(child.targets[0], ast.Name) and
                    child.targets[0].id == name):
                values.append(child.value)
            walk(child)

    walk(fn)
    return values


def is_measurement(expr, fn, _seen=None):
    """Whether \\p expr is a measurement, or a variable that only ever holds one.

    A measurement is a handle, and a `return` converts a handle implicitly. The
    output is a classical value, so the conversion has to be written. A variable
    may be assigned from another variable that holds a measurement."""
    if is_measure_call(expr):
        return True
    if isinstance(expr, ast.Name):
        seen = _seen if _seen is not None else set()
        if expr.id in seen:
            return True  # a loop of assignments adds nothing new
        seen.add(expr.id)
        values = assignments_in(fn, expr.id)
        return bool(values) and all(is_measurement(v, fn, seen) for v in values)
    return False


def inspects_run_clone(fn, scopes):
    """Whether the function that defines \\p fn looks at the `.run` clone."""
    scope = scopes.scope_of(fn)
    if scope is None:
        return False
    for node in ast.walk(scope):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str) and
                node.value.endswith(".run")):
            return True
    return False


def expects_an_error(fn, scopes):
    """True if \\p fn is defined inside `with pytest.raises(...)`."""
    node = fn
    while node in scopes.parent:
        node = scopes.parent[node]
        if isinstance(node, ast.With):
            for item in node.items:
                call = item.context_expr
                if (isinstance(call, ast.Call) and
                        isinstance(call.func, ast.Attribute) and
                        call.func.attr == "raises"):
                    return True
    return False


def returns_of(fn):
    """The `return` statements of \\p fn, not those of a function in it."""
    out = []

    def walk(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.Lambda, ast.ClassDef)):
                continue
            if isinstance(child, ast.Return):
                out.append(child)
            walk(child)

    walk(fn)
    return out


def analyze(path, text):
    """Return (plan, report) for the file \\p path with contents \\p text.

    plan maps a kernel definition to the annotation it declares. report is a
    list of (line, name, message) for every kernel that is passed to run."""
    tree = ast.parse(text)
    # A lit test checks the IR of its kernels, and a change to a kernel changes
    # the IR, so the checks need to be redone by hand.
    is_lit_test = any(line.lstrip().startswith(("# RUN:", "// RUN:"))
                      for line in text.splitlines())
    scopes = Scopes(tree)
    run_calls = []  # (call, definition or None, name)
    other_uses = {}  # definition -> set of launcher names
    called_by_name = {}  # definition -> True if another kernel calls it

    kernels = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and kernel_decorator(n) is not None
    ]

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        launcher = None
        if (isinstance(func, ast.Attribute) and
                isinstance(func.value, ast.Name) and func.value.id == "cudaq"):
            launcher = func.attr
        if launcher is not None and node.args and isinstance(
                node.args[0], ast.Name):
            definition = scopes.resolve(node, node.args[0].id)
            if launcher in ("run", "run_async"):
                run_calls.append((node, definition, node.args[0].id))
            elif launcher in OTHER_LAUNCHERS and definition is not None:
                other_uses.setdefault(definition, set()).add(launcher)
        # A kernel called by name from another kernel.
        if isinstance(func, ast.Name):
            definition = scopes.resolve(node, func.id)
            if definition is not None and definition in kernels:
                parent = node
                while parent in scopes.parent:
                    parent = scopes.parent[parent]
                    if (isinstance(parent, ast.FunctionDef) and
                            parent in kernels and parent is not definition):
                        called_by_name[definition] = True
                        break

    plan = {}
    report = []
    seen = set()
    for call, definition, name in run_calls:
        key = (definition.lineno if definition else None, name)
        if is_lit_test and (definition is None or
                            (not MIGRATE_REFERENCED and
                             referenced_elsewhere(definition, scopes))):
            report.append(
                (call.lineno, name, "skipped: a lit test that checks the IR"))
            continue
        if definition is None:
            report.append(
                (call.lineno, name, "kernel is not defined in this file"))
            continue
        if kernel_decorator(definition) is None:
            report.append((call.lineno, name, "not a `cudaq.kernel` function"))
            continue
        if key in seen:
            continue
        seen.add(key)
        reason = None
        dec = kernel_decorator(definition)
        if isinstance(dec, ast.Call) and any(
                kw.arg == "output" for kw in dec.keywords):
            reason = "already declares its output"
        elif definition.returns is None:
            reason = "no return annotation"
        elif not (supported_annotation(definition.returns) or
                  resolve_dataclass(definition, definition.returns, scopes)):
            reason = "returns " + ast.unparse(definition.returns)
        elif expects_an_error(definition, scopes):
            # The test is about what the compiler does with this kernel as
            # written, such as its return annotation.
            reason = "defined where the test expects an error"
        elif other_uses.get(definition):
            reason = "also launched by " + ", ".join(
                sorted(other_uses[definition]))
        elif called_by_name.get(definition):
            reason = "called by another kernel"
        else:
            lines = text.splitlines()
            is_bool_like = (
                isinstance(definition.returns, ast.Name) and
                definition.returns.id == "bool") or (
                    isinstance(definition.returns, ast.Subscript) and
                    isinstance(definition.returns.slice, ast.Name) and
                    definition.returns.slice.id == "bool")
            members = tuple_members(definition.returns)
            fields = resolve_dataclass(definition, definition.returns, scopes)
            if inspects_run_clone(definition, scopes):
                reason = "the test looks at the `.run` clone"
            elif fields is not None:
                definition.dataclass_fields = fields
                for ret in returns_of(definition):
                    v = ret.value
                    if v is None:
                        reason = "a bare return"
                        break
                    if isinstance(v, ast.Call):
                        if not (isinstance(v.func, ast.Name) and
                                v.func.id == definition.returns.id and
                                not v.keywords and len(v.args) == len(fields)):
                            reason = "returns a dataclass built another way"
                            break
                        for el, (_, ty) in zip(v.args, fields):
                            if is_measurement(
                                    el,
                                    definition) and scalar_name(ty) != "bool":
                                reason = ("returns a measurement as " +
                                          scalar_name(ty) +
                                          ": an implicit conversion")
                    elif not isinstance(v, ast.Name):
                        reason = "returns a dataclass that is not built or named"
                        break
                    line = lines[ret.lineno - 1]
                    if line[:ret.col_offset].strip():
                        reason = "a return shares its line with other code"
                        break
                    end = lines[ret.end_lineno - 1][ret.end_col_offset:].strip()
                    if end and not end.startswith("#"):
                        reason = "a return shares its line with other code"
                        break
                if reason is None and not returns_of(definition):
                    reason = "no return statement"
            elif members is not None:
                for ret in returns_of(definition):
                    if ret.value is None:
                        reason = "a bare return"
                        break
                    if isinstance(ret.value, ast.Tuple):
                        if len(ret.value.elts) != len(members):
                            reason = "a tuple of another size"
                            break
                        for el, ty in zip(ret.value.elts, members):
                            if is_measurement(
                                    el,
                                    definition) and scalar_name(ty) != "bool":
                                reason = ("returns a measurement as " +
                                          scalar_name(ty) +
                                          ": an implicit conversion")
                    elif not isinstance(ret.value, ast.Name):
                        reason = "returns a tuple that is not a literal or a name"
                        break
                    line = lines[ret.lineno - 1]
                    if line[:ret.col_offset].strip():
                        reason = "a return shares its line with other code"
                        break
                    end = lines[ret.end_lineno - 1][ret.end_col_offset:].strip()
                    if end and not end.startswith("#"):
                        reason = "a return shares its line with other code"
                        break
                if reason is None and not returns_of(definition):
                    reason = "no return statement"
            for ret in returns_of(definition):
                if reason:
                    break
                if (ret.value is not None and not is_bool_like and
                        is_measurement(ret.value, definition)):
                    reason = ("returns a measurement as " +
                              ast.unparse(definition.returns) +
                              ": an implicit conversion")
                    break
                if ret.value is None:
                    reason = "a bare return"
                    break
                line = lines[ret.lineno - 1]
                if line[:ret.col_offset].strip():
                    reason = "a return shares its line with other code"
                    break
                end = lines[ret.end_lineno - 1][ret.end_col_offset:].strip()
                if end and not end.startswith("#"):
                    reason = "a return shares its line with other code"
                    break
            if reason is None and not returns_of(definition):
                reason = "no return statement"
        if reason:
            report.append((definition.lineno, name, "skipped: " + reason))
        else:
            plan[definition] = definition.returns
            report.append((definition.lineno, name, "migrated"))
    return plan, report


def rewrite(text, plan):
    """The text with each kernel in \\p plan changed."""
    lines = text.splitlines(keepends=True)
    edits = []  # (start_line, start_col, end_line, end_col, replacement)

    def segment(node):
        return ast.get_source_segment(text, node)

    for fn, annotation in plan.items():
        out_type = segment(annotation)
        dec = kernel_decorator(fn)
        if isinstance(dec, ast.Call):
            # `cudaq.kernel(...)`: add the argument before the closing paren.
            close_line, close_col = dec.end_lineno, dec.end_col_offset - 1
            has_args = bool(dec.args or dec.keywords)
            edits.append((close_line, close_col, close_line, close_col,
                          (", " if has_args else "") + f"output={out_type}"))
        else:
            edits.append((dec.end_lineno, dec.end_col_offset, dec.end_lineno,
                          dec.end_col_offset, f"(output={out_type})"))
        is_bool = isinstance(annotation, ast.Name) and annotation.id == "bool"
        is_bool_list = (isinstance(annotation, ast.Subscript) and
                        isinstance(annotation.slice, ast.Name) and
                        annotation.slice.id == "bool")
        # Drop `-> T`: the kernel returns nothing now.
        line = lines[annotation.lineno - 1]
        arrow = line.rfind("->", 0, annotation.col_offset)
        if arrow >= 0 and annotation.end_lineno == annotation.lineno:
            start = len(line[:arrow].rstrip())
            edits.append((annotation.lineno, start, annotation.lineno,
                          annotation.end_col_offset, ""))
        members = tuple_members(annotation)
        fields = getattr(fn, "dataclass_fields", None)
        for ret in returns_of(fn):
            if fields is not None:
                indent = lines[ret.lineno - 1][:ret.col_offset]
                stmts = []
                if isinstance(ret.value, ast.Call):
                    values = []
                    for el, (_, ty) in zip(ret.value.args, fields):
                        v = segment(el)
                        if scalar_name(ty) == "bool" and is_measurement(el, fn):
                            v = f"bool({v})"
                        values.append(v)
                else:
                    stmts.append(f"{RESULT} = {segment(ret.value)}")
                    values = [f"{RESULT}.{name}" for name, _ in fields]
                stmts += [f"cudaq.log_output({v})" for v in values]
                stmts.append("return")
                edits.append((ret.lineno, ret.col_offset, ret.end_lineno,
                              ret.end_col_offset, f"\n{indent}".join(stmts)))
                continue
            if members is not None:
                indent = lines[ret.lineno - 1][:ret.col_offset]
                stmts = []
                # `log_output` converts each member to its declared type, as a
                # return did.
                if isinstance(ret.value, ast.Tuple):
                    values = []
                    for el, ty in zip(ret.value.elts, members):
                        v = segment(el)
                        if scalar_name(ty) == "bool" and is_measurement(el, fn):
                            v = f"bool({v})"
                        values.append(v)
                else:
                    stmts.append(f"{RESULT} = {segment(ret.value)}")
                    values = [f"{RESULT}[{i}]" for i in range(len(members))]
                stmts += [f"cudaq.log_output({v})" for v in values]
                stmts.append("return")
                edits.append((ret.lineno, ret.col_offset, ret.end_lineno,
                              ret.end_col_offset, f"\n{indent}".join(stmts)))
                continue
            expr = segment(ret.value)
            value = expr
            if is_bool_list and isinstance(ret.value, ast.List):
                # A list of values that are bits: each measurement handle is
                # discriminated, as a return did.
                value = "[" + ", ".join(f"bool({segment(el)})" if
                                        is_measurement(el, fn) else segment(el)
                                        for el in ret.value.elts) + "]"
            elif is_measurement(ret.value, fn):
                if is_bool:
                    value = f"bool({expr})"
                elif is_bool_list:
                    value = f"cudaq.to_bools({expr})"
            indent = lines[ret.lineno - 1][:ret.col_offset]
            # The value moves to the output. The kernel was launched only by
            # `run` and called by no kernel, so nothing else reads the return
            # value, and a returned vector does not lower to every profile.
            replacement = (f"{RESULT} = {value}\n"
                           f"{indent}cudaq.log_output({RESULT})\n"
                           f"{indent}return")
            edits.append((ret.lineno, ret.col_offset, ret.end_lineno,
                          ret.end_col_offset, replacement))

    # Apply from the end of the file, so that earlier positions stay valid.
    for sl, sc, el, ec, rep in sorted(edits, reverse=True):
        head = "".join(lines[:sl - 1]) + lines[sl - 1][:sc]
        tail = lines[el - 1][ec:] + "".join(lines[el:])
        merged = head + rep + tail
        lines = merged.splitlines(keepends=True)
    return "".join(lines)


def rewrite_direct_calls(text):
    """The text with each `cudaq.run(kernel, args..., shots_count=N)` of a kernel
    that declares no output changed to `[kernel(args...) for _ in range(N)]`.
    A kernel whose IR a test checks keeps its code, and a kernel that returns a
    value can be called directly: the call is one execution, and the result is
    the list of what each returned. Used for a file that checks the IR of the
    kernels it runs."""
    tree = ast.parse(text)
    scopes = Scopes(tree)
    edits = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and node.args and isinstance(
                node.func, ast.Attribute) and node.func.attr == "run" and
                isinstance(node.func.value, ast.Name) and node.func.value.id
                == "cudaq" and isinstance(node.args[0], ast.Name)):
            continue
        definition = scopes.resolve(node, node.args[0].id)
        dec = kernel_decorator(definition) if definition else None
        if dec is None or (isinstance(dec, ast.Call) and
                           any(kw.arg == "output" for kw in dec.keywords)):
            continue
        keywords = {kw.arg: kw.value for kw in node.keywords}
        if set(keywords) - {"shots_count"}:
            continue
        count = (ast.get_source_segment(text, keywords["shots_count"])
                 if "shots_count" in keywords else "100")
        args = ", ".join(ast.get_source_segment(text, a) for a in node.args[1:])
        name = node.args[0].id
        edits.append(
            (node.lineno, node.col_offset, node.end_lineno, node.end_col_offset,
             f"[{name}({args}) for _ in range({count})]"))
    lines = text.splitlines(keepends=True)
    for sl, sc, el, ec, rep in sorted(edits, reverse=True):
        head = "".join(lines[:sl - 1]) + lines[sl - 1][:sc]
        tail = lines[el - 1][ec:] + "".join(lines[el:])
        lines = (head + rep + tail).splitlines(keepends=True)
    return "".join(lines), len(edits)


def python_files(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in sorted(files):
                    if f.endswith(".py"):
                        yield os.path.join(root, f)
        elif p.endswith(".py"):
            yield p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--survey", action="store_true")
    ap.add_argument("--out",
                    help="write the changed files under this directory")
    ap.add_argument("--in-place", action="store_true")
    ap.add_argument("--direct-call",
                    action="store_true",
                    help="change the runs of kernels that declare no output "
                    "to direct calls, for a test that checks their IR")
    ap.add_argument("--migrate-referenced",
                    action="store_true",
                    help="migrate a kernel of a lit test that the file also "
                    "prints or synthesizes")
    ap.add_argument("--root",
                    default=".",
                    help="paths under --out are relative "
                    "to this directory")
    args = ap.parse_args()
    global MIGRATE_REFERENCED
    MIGRATE_REFERENCED = args.migrate_referenced
    if not (args.survey or args.out or args.in_place):
        ap.error("one of --survey, --out, --in-place is required")

    if args.direct_call:
        total = 0
        for path in python_files(args.paths):
            text = open(path).read()
            new, n = rewrite_direct_calls(text)
            if n and args.in_place:
                open(path, "w").write(new)
            total += n
            if n:
                print(f"{path}: {n} run(s) changed to direct calls")
        print(f"\n{total} run(s) changed")
        return 0

    migrated = skipped = changed_files = 0
    reasons = {}
    for path in python_files(args.paths):
        try:
            text = open(path).read()
            plan, report = analyze(path, text)
        except (SyntaxError, UnicodeDecodeError) as e:
            print(f"{path}: cannot parse: {e}", file=sys.stderr)
            continue
        if not report:
            continue
        for line, name, message in report:
            if message == "migrated":
                migrated += 1
            else:
                skipped += 1
                reasons[message] = reasons.get(message, 0) + 1
            if args.survey:
                print(f"{path}:{line}: {name}: {message}")
        if plan and not args.survey:
            new = rewrite(text, plan)
            ast.parse(new)  # the result must still be Python
            changed_files += 1
            if args.in_place:
                open(path, "w").write(new)
            else:
                target = os.path.join(args.out,
                                      os.path.relpath(path, args.root))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                open(target, "w").write(new)
    print(
        f"\n{migrated} kernel(s) migrated, {skipped} left alone"
        f"{', ' + str(changed_files) + ' file(s) written' if changed_files else ''}"
    )
    for message, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {n:4}  {message}")


if __name__ == "__main__":
    main()
