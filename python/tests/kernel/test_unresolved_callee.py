# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import subprocess
import sys
import textwrap

import pytest

# A kernel that calls a function declared with `external=True` but defined
# nowhere cannot be linked by the JIT. That used to abort the whole process
# from C++ with "Expected<T> must be checked", so each case runs in its own
# interpreter. A regression then fails one test and does not take pytest down.

PROGRAM = textwrap.dedent('''
    import cudaq

    @cudaq.kernel(external=True)
    def no_such_first(n: int) -> None:
        ...

    @cudaq.kernel(external=True)
    def no_such_second(n: int) -> int:
        ...

    @cudaq.kernel
    def caller(n: int) -> int:
        q = cudaq.qubit()
        no_such_first(n)
        h(q)
        return no_such_second(n)

    try:
        cudaq.compile(caller, 3)
    except RuntimeError as e:
        print("RAISED:", e)
    else:
        print("NOT-RAISED")
''')


def run(program, tmp_path):
    # Kernels need source that `inspect` can recover, so use a file.
    script = tmp_path / "program.py"
    script.write_text(program)
    return subprocess.run([sys.executable, "-W", "ignore",
                           str(script)],
                          capture_output=True,
                          text=True,
                          timeout=300)


def test_unresolved_callee_raises_instead_of_aborting(tmp_path):
    result = run(PROGRAM, tmp_path)
    # A negative return code is death by a signal, as with an abort.
    assert result.returncode == 0, result.stderr[-2000:]
    assert "RAISED:" in result.stdout, result.stdout + result.stderr


def test_unresolved_callee_is_named_in_the_error(tmp_path):
    result = run(PROGRAM, tmp_path)
    raised = [l for l in result.stdout.splitlines() if l.startswith("RAISED:")]
    assert raised, result.stdout + result.stderr[-2000:]
    assert "no_such_first" in raised[0]
    assert "no_such_second" in raised[0]


def test_resolved_callees_are_not_reported(tmp_path):
    # Runtime functions that the kernel really uses must not show up as
    # missing, so a kernel with only resolvable calls still compiles.
    program = textwrap.dedent('''
        import cudaq

        @cudaq.kernel
        def fine(n: int) -> int:
            q = cudaq.qvector(2)
            h(q[0])
            x.ctrl(q[0], q[1])
            mz(q)
            return n

        cudaq.compile(fine, 3)
        print("COMPILED")
    ''')
    result = run(program, tmp_path)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "COMPILED" in result.stdout
