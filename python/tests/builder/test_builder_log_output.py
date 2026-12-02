# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import pytest

import cudaq
from cudaq import spin

# A kernel made with `cudaq.make_kernel` declares the type of its output with
# `make_kernel(..., output=T)` and logs it with one call of `log_output`, as a
# `@cudaq.kernel(output=T)` does. Nothing is implicit: the bits are the ones
# logged, in the order they are logged.


def test_bits_are_in_log_order():
    kernel = cudaq.make_kernel(output=list[bool])
    q = kernel.qalloc(2)
    kernel.x(q[1])
    kernel.log_output([kernel.mz(q[1]), kernel.mz(q[0])])

    assert dict(cudaq.sample(kernel, shots_count=50).items()) == {"10": 50}


def test_a_register_is_logged_whole():
    kernel = cudaq.make_kernel(output=list[bool])
    q = kernel.qalloc(3)
    kernel.x(q[0])
    kernel.x(q[2])
    kernel.log_output(kernel.mz(q))

    assert dict(cudaq.sample(kernel, shots_count=50).items()) == {"101": 50}


def test_an_unlogged_qubit_is_not_in_the_result():
    kernel = cudaq.make_kernel(output=list[bool])
    q = kernel.qalloc(3)
    kernel.x(q[2])
    kernel.log_output([kernel.mz(q[2])])

    assert dict(cudaq.sample(kernel, shots_count=20).items()) == {"1": 20}


def test_arguments_and_broadcast():
    kernel, angle = cudaq.make_kernel(float, output=list[bool])
    q = kernel.qalloc(2)
    kernel.rx(angle, q[0])
    kernel.log_output(kernel.mz(q))

    assert dict(cudaq.sample(kernel, 3.14159, shots_count=10).items()) == {
        "10": 10
    }
    results = cudaq.sample(kernel, [3.14159, 0.0], shots_count=10)
    assert [dict(r.items()) for r in results] == [{"10": 10}, {"00": 10}]


def test_observe_uses_the_logged_qubits():
    kernel = cudaq.make_kernel(output=list[bool])
    q = kernel.qalloc(2)
    kernel.x(q[1])
    kernel.log_output([kernel.mz(q[1]), kernel.mz(q[0])])

    # Position 0 of the log is q1, and position 1 is q0.
    assert cudaq.observe(kernel, spin.z(0)).expectation() == pytest.approx(-1.0)
    assert cudaq.observe(kernel, spin.z(1)).expectation() == pytest.approx(1.0)


def test_the_output_type_is_recorded():
    kernel = cudaq.make_kernel(output=list[bool])
    assert kernel.output == list[bool]
    assert "cudaq-output-type" in str(kernel.module)
    assert cudaq.make_kernel().output is None


def test_log_output_needs_a_declared_output():
    kernel = cudaq.make_kernel()
    q = kernel.qalloc()
    with pytest.raises(RuntimeError, match="declares the type of its output"):
        kernel.log_output(kernel.mz(q))


def test_the_output_is_logged_in_one_call():
    kernel = cudaq.make_kernel(output=list[bool])
    q = kernel.qalloc(2)
    kernel.log_output(kernel.mz(q))
    with pytest.raises(RuntimeError, match="called once"):
        kernel.log_output(kernel.mz(q))


def test_only_measurements_are_logged():
    kernel = cudaq.make_kernel(output=list[bool])
    kernel.qalloc()
    with pytest.raises(RuntimeError, match="takes the result of a measurement"):
        kernel.log_output(7)


def test_a_register_and_a_qubit_are_not_logged_together():
    kernel = cudaq.make_kernel(output=list[bool])
    register = kernel.qalloc(2)
    qubit = kernel.qalloc()
    with pytest.raises(RuntimeError, match="list=\\[bool\\]|output=list"):
        kernel.log_output([kernel.mz(register), kernel.mz(qubit)])


def test_a_bool_output_is_not_sampled():
    kernel = cudaq.make_kernel(output=bool)
    q = kernel.qalloc()
    kernel.log_output(kernel.mz(q))
    with pytest.raises(RuntimeError, match="list\\[bool\\]"):
        cudaq.sample(kernel)


def test_the_output_type_is_checked():
    with pytest.raises(TypeError):
        cudaq.make_kernel(output=set)
