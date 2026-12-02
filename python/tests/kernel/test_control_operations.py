# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import numpy as np
import pytest

import cudaq
from cudaq import spin


def test_ctrl_x():
    """Tests the accuracy of the overloads for the controlled-X gate."""

    @cudaq.kernel
    def ctrl_x_kernel():
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)

        # Overload 1: one control qubit, one target.
        # 2-qubit controlled operation with control in 0-state.
        cx(qubits[0], qubits[1])
        # 2-qubit controlled operation with control in 1-state.
        x(qubits[2])
        cx(qubits[2], qubits[3])

        # Overload 2: list of control qubits, one target.
        # The last qubit in `qubits` is still in 0-state, as is our
        # `control` register. A controlled gate between them should
        # have no impact.
        cx([controls[0], controls[1]], qubits[4])

        # Overload 3: register of control qubits, one target.
        # Now place `control` register in 1-state and perform another
        # controlled operation on the final qubit.
        x(controls)
        cx(controls, qubits[4])

    counts = cudaq.sample(ctrl_x_kernel)
    print(counts)

    # State of system should now be `|qubits, controls> = |00111 11>`.
    assert counts["0011111"] == 1000


@pytest.mark.parametrize("negated", [False, True])
def test_empty_control_register(negated):

    @cudaq.kernel
    def cnot(control: cudaq.qubit, target: cudaq.qubit, open_control: bool):
        if open_control:
            x.ctrl(~control, target)
        else:
            x.ctrl(control, target)

    @cudaq.kernel
    def kernel(n: int, register_on: bool, scalar_on: bool, open_control: bool):
        qreg = cudaq.qvector(n)
        ancilla = cudaq.qubit()
        target = cudaq.qubit()
        if register_on:
            x(qreg)
        if scalar_on:
            x(ancilla)
        # Specialization gives X both register and scalar controls.
        cudaq.control(cnot, qreg, ancilla, target, open_control)

    shots = 10
    for n in (0, 2):
        for register_on in (False, True):
            for scalar_on in (False, True):
                counts = cudaq.sample(kernel,
                                      n,
                                      register_on,
                                      scalar_on,
                                      negated,
                                      shots_count=shots)
                target_on = (scalar_on != negated) and (n == 0 or register_on)
                expected = ("1" if register_on else "0") * n
                expected += "1" if scalar_on else "0"
                expected += "1" if target_on else "0"
                assert len(counts) == 1
                assert counts[expected] == shots


def test_gate_list_comprehension_filter():
    """Tests that `if` filters of a gate-applying list comprehension are
    honored."""

    @cudaq.kernel(output=list[bool])
    def never():
        qs = cudaq.qvector(3)
        [x(q) for q in qs if False]
        cudaq.log_output(cudaq.to_bools(mz(qs)))

    counts = cudaq.sample(never)
    assert counts["000"] == 1000

    @cudaq.kernel(output=list[bool])
    def skip_one(skip: int):
        qs = cudaq.qvector(3)
        [x(qs[i]) for i in range(3) if i != skip]
        cudaq.log_output(cudaq.to_bools(mz(qs)))

    counts = cudaq.sample(skip_one, 1)
    assert counts["101"] == 1000

    @cudaq.kernel(output=list[bool])
    def two_filters():
        qs = cudaq.qvector(4)
        [x(qs[i]) for i in range(4) if i > 0 if i < 3]
        cudaq.log_output(cudaq.to_bools(mz(qs)))

    counts = cudaq.sample(two_filters)
    assert counts["0110"] == 1000

    @cudaq.kernel(output=list[bool])
    def ctrl_filter():
        qs = cudaq.qvector(4)
        x(qs[0])
        [x.ctrl(qs[0], qs[i]) for i in range(1, 4) if i != 2]
        cudaq.log_output(cudaq.to_bools(mz(qs)))

    counts = cudaq.sample(ctrl_filter)
    assert counts["1101"] == 1000


@pytest.mark.parametrize("adjoint", [False, True])
def test_mixed_open_controls_match_x_conjugation(adjoint):
    cudaq.register_operation("open_control_matrix",
                             np.array([1, 1j, 1, -1j]) / np.sqrt(2))

    @cudaq.kernel
    def gates(q: cudaq.qview, expand: bool):
        if expand:
            x(q[0])
            ry.ctrl(0.23, q[1], q[0], q[2])
            u3.ctrl(0.42, -0.17, 0.38, q[0], q[1], q[2])
            open_control_matrix.ctrl(q[1], q[0], q[3])
            swap.ctrl(q[0], q[1], q[2], q[3])
            x(q[0])
        else:
            ry.ctrl(0.23, q[1], ~q[0], q[2])
            u3.ctrl(0.42, -0.17, 0.38, ~q[0], q[1], q[2])
            open_control_matrix.ctrl(q[1], ~q[0], q[3])
            swap.ctrl(~q[0], q[1], q[2], q[3])

    @cudaq.kernel
    def kernel(expand: bool, inverse: bool):
        q = cudaq.qvector(4)
        for i in range(4):
            ry(0.31 * (i + 1), q[i])
            rz(-0.19 * (i + 1), q[i])
        if inverse:
            cudaq.adjoint(gates, q, expand)
        else:
            gates(q, expand)

    expected = np.asarray(cudaq.get_state(kernel, True, adjoint))
    actual = np.asarray(cudaq.get_state(kernel, False, adjoint))
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_ctrl_x_list_comprehension():
    """Tests x.ctrl with list comprehension."""

    @cudaq.kernel(output=list[bool])
    def kernel1():
        qs = cudaq.qvector(3)
        x(qs[0])
        x(qs[1])
        x.ctrl([qs[i] for i in [0, 1]], qs[2])
        cudaq.log_output(cudaq.to_bools(mz(qs)))

    counts = cudaq.sample(kernel1)
    assert counts["111"] == 1000

    @cudaq.kernel(output=list[bool])
    def kernel2():
        qs = cudaq.qvector(3)
        x(qs[0])
        x(qs[1])
        x.ctrl([qs[i] for i in range(2)], qs[2])
        cudaq.log_output(cudaq.to_bools(mz(qs)))

    counts = cudaq.sample(kernel2)
    assert counts["111"] == 1000

    @cudaq.kernel(output=list[bool])
    def kernel3():
        qs = cudaq.qvector(3)
        x(qs[0])
        x(qs[1])
        cont = [0, 1]
        x.ctrl([qs[i] for i in cont], qs[2])
        cudaq.log_output(cudaq.to_bools(mz(qs)))

    counts = cudaq.sample(kernel3)
    assert counts["111"] == 1000

    @cudaq.kernel
    def ctrl_with_param(qs: cudaq.qvector, indices: list[int]):
        x.ctrl([qs[i] for i in indices], qs[2])

    @cudaq.kernel
    def kernel4():
        qs = cudaq.qvector(3)
        x(qs[0])
        x(qs[1])
        ctrl_with_param(qs, [0, 1])

    counts = cudaq.sample(kernel4)
    assert counts["111"] == 1000


def test_ctrl_y():
    """Tests the accuracy of the overloads for the controlled-Y gate."""

    @cudaq.kernel
    def ctrl_y_kernel():
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)

        # Overload 1: one control qubit, one target.
        # 2-qubit controlled operation with control in 0-state.
        cy(qubits[0], qubits[1])
        # 2-qubit controlled operation with control in 1-state.
        x(qubits[2])
        cy(qubits[2], qubits[3])

        # Overload 2: list of control qubits, one target.
        # The last qubit in `qubits` is still in 0-state, as is our
        # `control` register. A controlled gate between them should
        # have no impact.
        cy([controls[0], controls[1]], qubits[4])

        # Overload 3: register of control qubits, one target.
        # Now place `control` register in 1-state and perform another
        # controlled operation on the final qubit.
        x(controls)
        cy(controls, qubits[4])

    counts = cudaq.sample(ctrl_y_kernel)
    print(counts)

    # State of system should now be `|qubits, controls> = |00111 11>`.
    assert counts["0011111"] == 1000


def test_ctrl_z():
    """Tests the accuracy of the overloads for the controlled-Z gate."""

    @cudaq.kernel
    def ctrl_z_kernel():
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)

        # Overload 1: one control qubit, one target.
        # 2-qubit controlled operation with control in 0-state.
        cz(qubits[0], qubits[1])
        # 2-qubit controlled operation with control in 1-state.
        x(qubits[2])
        cz(qubits[2], qubits[3])

        # Overload 2: list of control qubits, one target.
        # The last qubit in `qubits` is still in 0-state, as is our
        # `control` register. A controlled gate between them should
        # have no impact.
        cz([controls[0], controls[1]], qubits[4])

        # Overload 3: register of control qubits, one target.
        # Now place `control` register in 1-state and perform another
        # controlled operation on the final qubit.
        x(controls)
        cz(controls, qubits[4])

    counts = cudaq.sample(ctrl_z_kernel)
    print(counts)

    # The phase should not affect the final state of any target qubits,
    # leaving us with the total state: `|qubits, controls> = |00100 11>`.
    assert counts["0010011"] == 1000


def test_ctrl_h():
    """Tests the accuracy of the overloads for the controlled-H gate."""
    cudaq.set_random_seed(4)

    @cudaq.kernel
    def ctrl_h_kernel():
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)

        # Overload 1: one control qubit, one target.
        # 2-qubit controlled operation with control in 0-state.
        ch(qubits[0], qubits[1])
        # 2-qubit controlled operation with control in 1-state.
        x(qubits[2])
        ch(qubits[2], qubits[3])

        # Overload 2: list of control qubits, one target.
        # The last qubit in `qubits` is still in 0-state, as is our
        # `control` register. A controlled gate between them should
        # have no impact.
        ch([controls[0], controls[1]], qubits[4])

        # Overload 3: register of control qubits, one target.
        # Now place `control` register in 1-state and perform another
        # controlled operation on the final qubit.
        x(controls)
        ch(controls, qubits[4])

    counts1 = cudaq.sample(ctrl_h_kernel)
    print(counts1)

    # Our first two qubits remain untouched, while `qubits[2]` is rotated
    # to 1, and `qubits[3]` receives a Hadamard. This results in a nearly 50/50
    # split of measurements on `qubits[3]` between 0 and 1.
    # The controlled Hadamard on `qubits[4]` also results in a 50/50 split of its
    # measurements between 0 and 1.
    assert counts1["0011011"] >= 225 and counts1["0011011"] <= 275
    assert counts1["0011111"] >= 225 and counts1["0011111"] <= 275
    assert counts1["0010011"] >= 225 and counts1["0010011"] <= 275
    assert counts1["0010111"] >= 225 and counts1["0010111"] <= 275
    assert counts1["0011011"] + counts1["0011111"] + counts1[
        "0010011"] + counts1["0010111"] == 1000

    @cudaq.kernel
    def kernel():
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)
        ch(qubits[0], qubits[1])
        x(qubits[2])
        ch(qubits[2], qubits[3])
        ch([controls[0], controls[1]], qubits[4])
        x(controls)
        ch(controls, qubits[4])
        h(qubits[3])
        h(qubits[4])

    counts2 = cudaq.sample(kernel)
    print(counts2)
    assert counts2["0010011"] == 1000


def test_ctrl_s():
    """Tests the accuracy of the overloads for the controlled-S gate."""

    @cudaq.kernel
    def ctrl_s_kernel():
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)

        # Overload 1: one control qubit, one target.
        # 2-qubit controlled operation with control in 0-state.
        cs(qubits[0], qubits[1])
        # 2-qubit controlled operation with control in 1-state.
        x(qubits[2])
        cs(qubits[2], qubits[3])

        # Overload 2: list of control qubits, one target.
        # The last qubit in `qubits` is still in 0-state, as is our
        # `control` register. A controlled gate between them should
        # have no impact.
        cz([controls[0], controls[1]], qubits[4])

        # Overload 3: register of control qubits, one target.
        # Now place `control` register in 1-state and perform another
        # controlled operation on the final qubit.
        x(controls)
        cz(controls, qubits[4])

    counts = cudaq.sample(ctrl_s_kernel)
    print(counts)

    # The phase should not affect the final state of any target qubits,
    # leaving us with the total state: `|qubits, controls> = |00100 11>`.
    assert counts["0010011"] == 1000


def test_ctrl_t():
    """Tests the accuracy of the overloads for the controlled-T gate."""

    @cudaq.kernel
    def ctrl_t_kernel():
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)

        # Overload 1: one control qubit, one target.
        # 2-qubit controlled operation with control in 0-state.
        ct(qubits[0], qubits[1])
        # 2-qubit controlled operation with control in 1-state.
        x(qubits[2])
        ct(qubits[2], qubits[3])

        # Overload 2: list of control qubits, one target.
        # The last qubit in `qubits` is still in 0-state, as is our
        # `control` register. A controlled gate between them should
        # have no impact.
        cz([controls[0], controls[1]], qubits[4])

        # Overload 3: register of control qubits, one target.
        # Now place `control` register in 1-state and perform another
        # controlled operation on the final qubit.
        x(controls)
        cz(controls, qubits[4])

    counts = cudaq.sample(ctrl_t_kernel)
    print(counts)

    # The phase should not affect the final state of any target qubits,
    # leaving us with the total state: `|qubits, controls> = |00100 11>`.
    assert counts["0010011"] == 1000


def test_cr1_gate():
    """Tests the accuracy of the overloads for the controlled-r1 gate."""

    @cudaq.kernel
    def cr1_kernel(angle: float):
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)

        # Overload 1: one control qubit, one target.
        # 2-qubit controlled operation with control in 0-state.
        # Testing the `QuakeValue` parameter overload.
        cr1(angle, qubits[0], qubits[1])
        # 2-qubit controlled operation with control in 1-state.
        # Testing the `float` parameter overload.
        x(qubits[2])
        cr1(angle, qubits[2], qubits[3])

        # Overload 2: register of control qubits, one target.
        # Now place `control` register in 1-state and perform another
        # controlled operation on the final qubit.
        x(controls)
        # `QuakeValue` parameter.
        cr1(angle, controls, qubits[4])
        # `float` parameter that we set = 0.0 so it doesn't impact state.
        cr1(0.0, controls, qubits[4])

    counts = cudaq.sample(cr1_kernel, np.pi)
    print(counts)

    # The phase should not affect the final state of any target qubits,
    # leaving us with the total state: `|qubits, controls> = |00100 11>`.
    assert counts["0010011"] == 1000


def test_crx_gate():
    """Tests the accuracy of the overloads for the controlled-rx gate."""

    @cudaq.kernel
    def crx_kernel(angle: float):
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)

        # Overload 1: one control qubit, one target.
        # 2-qubit controlled operation with control in 0-state.
        # Testing the `QuakeValue` parameter overload.
        crx(angle, qubits[0], qubits[1])
        # 2-qubit controlled operation with control in 1-state.
        # Testing the `float` parameter overload.
        x(qubits[2])
        crx(angle, qubits[2], qubits[3])

        # Overload 2: register of control qubits, one target.
        # Now place `control` register in 1-state and perform another
        # controlled operation on the final qubit.
        x(controls)
        # `QuakeValue` parameter.
        crx(angle, controls, qubits[4])
        # `float` parameter that we set = 0.0 so it doesn't impact state.
        crx(0.0, controls, qubits[4])

    counts = cudaq.sample(crx_kernel, np.pi)
    print(counts)

    # State of system should now be `|qubits, controls> = |00111 11>`.
    assert counts["0011111"] == 1000


def test_cry_gate():
    """Tests the accuracy of the overloads for the controlled-ry gate."""

    @cudaq.kernel
    def cry_kernel(angle: float):
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)

        # Overload 1: one control qubit, one target.
        # 2-qubit controlled operation with control in 0-state.
        # Testing the `QuakeValue` parameter overload.
        cry(angle, qubits[0], qubits[1])
        # 2-qubit controlled operation with control in 1-state.
        # Testing the `float` parameter overload.
        x(qubits[2])
        cry(angle, qubits[2], qubits[3])

        # Overload 2: register of control qubits, one target.
        # Now place `control` register in 1-state and perform another
        # controlled operation on the final qubit.
        x(controls)
        # `QuakeValue` parameter.
        cry(angle, controls, qubits[4])
        # `float` parameter that we set = 0.0 so it doesn't impact state.
        cry(0.0, controls, qubits[4])

    counts = cudaq.sample(cry_kernel, np.pi)
    print(counts)

    # State of system should now be `|qubits, controls> = |00111 11>`.
    assert counts["0011111"] == 1000


def test_crz_gate():
    """Tests the accuracy of the overloads for the controlled-rz gate."""

    @cudaq.kernel
    def crz_kernel(angle: float):
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)

        # 2-qubit controlled operation with control in 0-state.
        # Testing the `QuakeValue` parameter overload.
        crz(angle, qubits[0], qubits[1])
        # 2-qubit controlled operation with control in 1-state.
        # Testing the `float` parameter overload.
        x(qubits[2])
        crz(angle, qubits[2], qubits[3])

        # Overload 2: register of control qubits, one target.
        # Now place `control` register in 1-state and perform another
        # controlled operation on the final qubit.
        x(controls)
        # `QuakeValue` parameter.
        crz(angle, controls, qubits[4])
        # `float` parameter that we set = 0.0 so it doesn't impact state.
        crz(0.0, controls, qubits[4])

    counts = cudaq.sample(crz_kernel, np.pi)
    print(counts)

    # The phase should not affect the final state of any target qubits,
    # leaving us with the total state: `|qubits, controls> = |00100 11>`.
    assert counts["0010011"] == 1000
