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

# `cudaq.observe` of a kernel that declares its output observes the qubits that
# the kernel logs: the index of a term of the observable is the position of a
# logged measurement, in the order the kernel logged them.


def test_positions_are_the_logged_qubits():

    @cudaq.kernel(output=list[bool])
    def prepared():
        q = cudaq.qvector(2)
        x(q[1])  # q0 is |0>, q1 is |1>.
        b1 = mz(q[1])
        b0 = mz(q[0])
        cudaq.log_output([bool(b1), bool(b0)])

    # Position 0 is q1, and position 1 is q0.
    assert cudaq.observe(prepared, spin.z(0)).expectation() == pytest.approx(-1)
    assert cudaq.observe(prepared, spin.z(1)).expectation() == pytest.approx(1)
    assert cudaq.observe(prepared, spin.z(0) * spin.z(1)).expectation(
    ) == pytest.approx(-1)


def test_arguments_shots_and_async():

    @cudaq.kernel(output=list[bool])
    def rotated(theta: float):
        q = cudaq.qvector(2)
        ry(theta, q[1])
        cudaq.log_output([bool(mz(q[1]))])

    # <Z> of ry(pi) |0> is -1, and a shots-based observe agrees.
    assert cudaq.observe(rotated, spin.z(0),
                         3.14159).expectation() == pytest.approx(-1, abs=1e-3)
    shots = cudaq.observe(rotated, spin.z(0), 3.14159, shots_count=20000)
    assert shots.expectation() == pytest.approx(-1, abs=0.05)
    assert cudaq.observe_async(rotated, spin.z(0),
                               3.14159).get().expectation() == pytest.approx(
                                   -1, abs=1e-3)


def test_entangled_state_with_a_permuted_log():
    """X, Y and Z terms of a state that is not a basis state, logged in an order
    that is not the order of the qubits."""

    @cudaq.kernel(output=list[bool])
    def ansatz(t: float):
        q = cudaq.qvector(3)
        ry(t, q[0])
        x.ctrl(q[0], q[1])
        rx(0.7 * t, q[2])
        x.ctrl(q[2], q[1])
        b2 = mz(q[2])
        b0 = mz(q[0])
        b1 = mz(q[1])
        cudaq.log_output([bool(b2), bool(b0), bool(b1)])

    h = (0.5 * spin.x(0) * spin.x(1) + 0.25 * spin.y(1) * spin.y(2) +
         0.75 * spin.z(0) + 0.3 * spin.z(2) * spin.x(1) -
         0.2 * spin.y(0) * spin.z(2))
    assert cudaq.observe(ansatz, h, 0.9).expectation() == pytest.approx(
        0.448, abs=2e-3)


def test_an_observable_past_the_log_is_an_error():

    @cudaq.kernel(output=list[bool])
    def one():
        q = cudaq.qvector(2)
        cudaq.log_output([bool(mz(q[0]))])

    with pytest.raises(RuntimeError, match="position 1"):
        cudaq.observe(one, spin.z(1))


def test_a_reused_qubit_cannot_be_observed():

    @cudaq.kernel(output=list[bool])
    def reused():
        q = cudaq.qvector(1)
        b = mz(q[0])
        x(q[0])
        cudaq.log_output([bool(b)])

    with pytest.raises(RuntimeError, match="not used again"):
        cudaq.observe(reused, spin.z(0))
