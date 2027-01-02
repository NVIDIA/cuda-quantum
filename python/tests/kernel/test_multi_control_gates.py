# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import math

import cudaq


def assert_only_bitstring(counts, bitstring, shots=1000):
    """Assert that every shot produced the expected bitstring.

    CUDA-Q bitstrings list qubit 0 first (leftmost), followed by the
    remaining qubits in allocation order.
    """
    assert len(list(counts)) == 1
    assert counts[bitstring] == shots
    assert sum(counts.values()) == shots


def test_ctrl_x_multi_control():
    """Test register-controlled-X applied to each target individually."""

    @cudaq.kernel
    def kernel():
        controls = cudaq.qvector(2)
        targets = cudaq.qvector(3)

        # Put controls in |11> state
        x(controls)

        # Apply CX to each target individually
        for t in targets:
            cx(controls, t)

    counts = cudaq.sample(kernel)
    # All 5 qubits should be |1>
    assert_only_bitstring(counts, "11111")


def test_ctrl_x_single_control():
    """Test single-controlled-X applied to each target individually."""

    @cudaq.kernel
    def kernel():
        control = cudaq.qubit()
        targets = cudaq.qvector(3)

        x(control)
        for t in targets:
            cx(control, t)

    counts = cudaq.sample(kernel)
    # Control + 3 targets = 4 qubits all |1>
    assert_only_bitstring(counts, "1111")


def test_ctrl_y_multi_control():
    """Test register-controlled-Y applied to each target individually."""

    @cudaq.kernel
    def kernel():
        controls = cudaq.qvector(2)
        targets = cudaq.qvector(2)

        x(controls)
        for t in targets:
            cy(controls, t)

    counts = cudaq.sample(kernel)
    # 4 qubits all |1>
    assert_only_bitstring(counts, "1111")


def test_ctrl_z_multi_control():
    """Test register-controlled-Z applied to each target individually."""

    @cudaq.kernel
    def kernel():
        controls = cudaq.qvector(2)
        targets = cudaq.qvector(2)

        x(controls)
        for t in targets:
            cz(controls, t)

    counts = cudaq.sample(kernel)
    # Phase gate doesn't change computational basis state
    assert_only_bitstring(counts, "1100")


def test_ctrl_h_multi_control():
    """Test register-controlled-H applied to each target individually."""

    @cudaq.kernel
    def kernel():
        controls = cudaq.qvector(2)
        targets = cudaq.qvector(2)

        x(controls)
        for t in targets:
            ch(controls, t)

    cudaq.set_random_seed(42)
    counts = cudaq.sample(kernel, shots_count=10000)
    # The controls stay in |11>; each target is independently in |0> or |1>,
    # so exactly these four outcomes are possible.
    expected = {"1100", "1101", "1110", "1111"}
    assert set(counts) == expected
    assert sum(counts.values()) == 10000
    assert all(counts[bitstring] > 0 for bitstring in expected)
    # Every target must be measured in both |0> and |1>.
    for position in (2, 3):
        zeros = sum(counts[key] for key in counts if key[position] == "0")
        ones = sum(counts[key] for key in counts if key[position] == "1")
        assert zeros > 0, f"target at position {position} was never |0>"
        assert ones > 0, f"target at position {position} was never |1>"
        assert zeros + ones == 10000


def test_crx_multi_control():
    """Test register-controlled-RX applied to each target individually."""

    @cudaq.kernel
    def kernel(angle: float):
        controls = cudaq.qvector(2)
        targets = cudaq.qvector(2)

        x(controls)
        for t in targets:
            crx(angle, controls, t)

    counts = cudaq.sample(kernel, math.pi)
    # 4 qubits all |1> (RX(pi) = X up to phase)
    assert_only_bitstring(counts, "1111")


def test_cry_multi_control():
    """Test register-controlled-RY applied to each target individually."""

    @cudaq.kernel
    def kernel(angle: float):
        controls = cudaq.qvector(2)
        targets = cudaq.qvector(2)

        x(controls)
        for t in targets:
            cry(angle, controls, t)

    counts = cudaq.sample(kernel, math.pi)
    # RY(pi) = Y up to phase, so targets should be |1>
    assert_only_bitstring(counts, "1111")


def test_crz_multi_control():
    """Test register-controlled-RZ applied to each target individually."""

    @cudaq.kernel
    def kernel(angle: float):
        controls = cudaq.qvector(2)
        targets = cudaq.qvector(2)

        x(controls)
        for t in targets:
            crz(angle, controls, t)

    counts = cudaq.sample(kernel, math.pi)
    # Phase gate doesn't change computational basis
    assert_only_bitstring(counts, "1100")


def test_ctrl_custom_gate_multi_control():
    """Test a custom multi-controlled gate applied to each target."""

    @cudaq.kernel
    def my_controlled_gate(ctrl: cudaq.qvector, target: cudaq.qubit):
        x.ctrl(ctrl, target)

    @cudaq.kernel
    def kernel():
        controls = cudaq.qvector(2)
        targets = cudaq.qvector(3)

        x(controls)
        for t in targets:
            my_controlled_gate(controls, t)

    counts = cudaq.sample(kernel)
    assert_only_bitstring(counts, "11111")


def test_multi_control_with_list_of_controls():
    """Test multiple controls supplied as a Python list."""

    @cudaq.kernel
    def kernel():
        controls = cudaq.qvector(3)
        targets = cudaq.qvector(2)

        x(controls[0])
        x(controls[2])
        # Use list comprehension for controls
        ctrl_list = [controls[i] for i in [0, 2]]
        for t in targets:
            cx(ctrl_list, t)

    counts = cudaq.sample(kernel)
    # controls[0] and controls[2] are |1>, targets should be flipped
    assert_only_bitstring(counts, "10111")


def test_multi_control_control_count():
    """Test that the number of controls affects multi-controlled behavior."""

    @cudaq.kernel
    def kernel(n_controls: int):
        controls = cudaq.qvector(n_controls)
        target = cudaq.qubit()

        x(controls)
        cx(controls, target)

    # 1 control
    counts1 = cudaq.sample(kernel, 1)
    assert_only_bitstring(counts1, "11")

    # 2 controls
    counts2 = cudaq.sample(kernel, 2)
    assert_only_bitstring(counts2, "111")

    # 3 controls
    counts3 = cudaq.sample(kernel, 3)
    assert_only_bitstring(counts3, "1111")


def test_multi_control_empty_controls():
    """Test multi-controlled gates with an empty control register."""

    @cudaq.kernel
    def kernel(n: int):
        controls = cudaq.qvector(n)
        targets = cudaq.qvector(2)

        # Put targets in |1>
        x(targets)
        for t in targets:
            cx(controls, t)

    counts = cudaq.sample(kernel, 0)
    # With zero controls the controlled gate degenerates to a plain X gate,
    # so each target is flipped a second time and ends up back in |0>.
    assert_only_bitstring(counts, "00")


def test_mixed_scalar_and_register_controls():
    """Test a mix of register and scalar controls."""

    @cudaq.kernel
    def kernel():
        control_reg = cudaq.qvector(2)
        control_scalar = cudaq.qubit()
        target_reg = cudaq.qvector(2)

        x(control_reg)
        x(control_scalar)
        # Apply CX to each target individually with mixed controls
        for t in target_reg:
            cx([*control_reg, control_scalar], t)

    counts = cudaq.sample(kernel)
    # All 5 qubits should be |1>
    assert_only_bitstring(counts, "11111")
