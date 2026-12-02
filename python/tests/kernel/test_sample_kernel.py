# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import sys, os
import math

import pytest
import numpy as np
from typing import Callable, List

import cudaq


@pytest.fixture(autouse=True)
def run_and_clear_registries():
    yield
    cudaq.__clearKernelRegistries()


def test_simple_sampling_ghz():
    """Test that we can build a very simple kernel and sample it."""

    @cudaq.kernel
    def simple(numQubits: int):
        qubits = cudaq.qvector(numQubits)
        h(qubits.front())
        for i, qubit in enumerate(qubits.front(numQubits - 1)):
            x.ctrl(qubit, qubits[i + 1])

    print(simple)
    counts = cudaq.sample(simple, 10)
    assert len(counts) == 2
    assert '0' * 10 in counts and '1' * 10 in counts


def test_simple_sampling_qpe():
    """Test that we can build up a set of kernels, compose them, and sample."""

    @cudaq.kernel
    def iqft(qubits: cudaq.qview):
        N = qubits.size()
        for i in range(N // 2):
            swap(qubits[i], qubits[N - i - 1])

        for i in range(N - 1):
            h(qubits[i])
            j = i + 1
            for y in range(i, -1, -1):
                r1.ctrl(-np.pi / 2**(j - y), qubits[j], qubits[y])

        h(qubits[N - 1])

    @cudaq.kernel
    def tGate(qubit: cudaq.qubit):
        t(qubit)

    @cudaq.kernel
    def xGate(qubit: cudaq.qubit):
        x(qubit)

    @cudaq.kernel
    def qpe(nC: int, nQ: int, statePrep: Callable[[cudaq.qubit], None],
            oracle: Callable[[cudaq.qubit], None]):
        q = cudaq.qvector(nC + nQ)
        countingQubits = q.front(nC)
        stateRegister = q.back()
        statePrep(stateRegister)
        h(countingQubits)
        for i in range(nC):
            for j in range(2**i):
                cudaq.control(oracle, [countingQubits[i]], stateRegister)
        iqft(countingQubits)
        mz(countingQubits)

    cudaq.set_random_seed(13)
    counts = cudaq.sample(qpe, 3, 1, xGate, tGate)
    assert len(counts) == 1
    assert '100' in counts

    counts_async = cudaq.sample_async(qpe, 3, 1, xGate, tGate).get()
    assert len(counts_async) == 1
    assert '100' in counts_async

    # Test that we can define kernels after the
    # definition of a composable kernel like qpe
    # and use them as input (they get added to the
    # MLIR ModuleOp)
    @cudaq.kernel
    def xGateAfterKernel(qubit: cudaq.qubit):
        x(qubit)

    counts = cudaq.sample(qpe, 3, 1, xGateAfterKernel, tGate)
    assert len(counts) == 1
    assert '100' in counts


def test_broadcast():
    """Test that sample and observe broadcasting works."""

    @cudaq.kernel(output=list[bool])
    def circuit(inSize: int):
        qubits = cudaq.qvector(inSize)
        h(qubits[0])
        for i in range(inSize - 1):
            x.ctrl(qubits[i], qubits[i + 1])
        cudaq.log_output(cudaq.to_bools(mz(qubits)))

    cudaq.set_random_seed(13)
    allCounts = cudaq.sample(circuit, [3, 4, 5, 6, 7])
    first0 = '000'
    first1 = '111'
    for c in allCounts:
        print(c)
        assert first0 in c and first1 in c
        first0 += '0'
        first1 += '1'

    np.random.seed(13)
    testNpArray = np.random.randint(3, high=8, size=6)
    print(testNpArray)
    allCounts = cudaq.sample(circuit, testNpArray)
    for i, c in enumerate(allCounts):
        print(c)
        assert '0' * testNpArray[i] in c and '1' * testNpArray[i] in c

    @cudaq.kernel(output=list[bool])
    def circuit(angles: List[float]):
        q = cudaq.qvector(2)
        rx(angles[0], q[0])
        ry(angles[1], q[0])
        x.ctrl(q[0], q[1])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    runtimeAngles = np.array([[1.41075134, 1.16822118], [1.4269374, 1.61847813],
                              [2.67020804,
                               2.05479927], [2.09230621, 1.11112451],
                              [1.57397959, 2.27463287], [1.38422446, 2.4457557],
                              [2.44441489,
                               2.51129809], [1.98279822, 2.38289909],
                              [2.48570709, 2.27008174], [3.05499814,
                                                         1.4933275]])
    allCounts = cudaq.sample(circuit, runtimeAngles)
    for i, c in enumerate(allCounts):
        print(runtimeAngles[i, :], c)
        assert len(c) == 2


def test_broadcastPy39Plus():

    @cudaq.kernel(output=list[bool])
    def circuit(angles: list[float]):
        q = cudaq.qvector(2)
        rx(angles[0], q[0])
        ry(angles[1], q[0])
        x.ctrl(q[0], q[1])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    runtimeAngles = np.array([[1.41075134, 1.16822118], [1.4269374, 1.61847813],
                              [2.67020804,
                               2.05479927], [2.09230621, 1.11112451],
                              [1.57397959, 2.27463287], [1.38422446, 2.4457557],
                              [2.44441489,
                               2.51129809], [1.98279822, 2.38289909],
                              [2.48570709, 2.27008174], [3.05499814,
                                                         1.4933275]])
    allCounts = cudaq.sample(circuit, runtimeAngles)
    for i, c in enumerate(allCounts):
        print(runtimeAngles[i, :], c)
        assert len(c) == 2


@pytest.fixture
def broadcast_rotation_kernel():

    @cudaq.kernel
    def circuit(t: float, omega: float):
        q = cudaq.qubit()
        rx(omega, q)

    return circuit


@pytest.mark.parametrize("first_arg",
                         [[0.0, 0.1], np.array([0.0, 0.1])],
                         ids=["list", "ndarray"])
def test_broadcast_scalar_argument(broadcast_rotation_kernel, first_arg):
    """Reject a scalar mixed into a broadcast instead of replacing it with 0."""
    circuit = broadcast_rotation_kernel
    with pytest.raises(RuntimeError, match="must be a list or ndarray"):
        cudaq.sample(circuit, first_arg, math.pi)

    hamiltonian = cudaq.spin.z(0)
    with pytest.raises(RuntimeError, match="must be a list or ndarray"):
        cudaq.observe(circuit, hamiltonian, first_arg, math.pi)

    builder, _, omega = cudaq.make_kernel(float, float)
    q = builder.qalloc(1)
    builder.rx(omega, q)
    with pytest.raises(RuntimeError, match="must be a list or ndarray"):
        cudaq.sample(builder, first_arg, math.pi)

    with pytest.raises(RuntimeError, match="must be a list or ndarray"):
        cudaq.ptsbe.sample(circuit, first_arg, math.pi)


def test_broadcast_2d_array_with_scalar_argument():

    @cudaq.kernel
    def circuit(theta: float, angles: list[float]):
        q = cudaq.qubit()
        rx(theta, q)
        ry(angles[0], q)

    builder, theta, angles = cudaq.make_kernel(float, list[float])
    q = builder.qalloc(1)
    builder.rx(theta, q)
    builder.ry(angles[0], q)

    # A 2D array triggers broadcasting even when it is not the first argument.
    angle_sets = np.array([[0.0], [0.1]])
    for kernel, operation in [(circuit, "observe"),
                              (builder, "sample or observe")]:
        message = (rf"2D array argument provided for an {operation} broadcast, "
                   r"but argument 0 .* must be a list\.$")
        with pytest.raises(RuntimeError, match=message):
            cudaq.sample(kernel, math.pi, angle_sets)


def test_broadcast_argument_sets(broadcast_rotation_kernel):
    circuit = broadcast_rotation_kernel

    # Too few argument sets raise a meaningful error instead of IndexError.
    message = r"Broadcast argument 1 provides 1 argument sets, but 2 are required\."
    for short_arg in ([math.pi], np.array([math.pi])):
        with pytest.raises(RuntimeError, match=message):
            cudaq.sample(circuit, [0.0, 0.1], short_arg)

    # Extra entries are ignored, matching the existing truncation of
    # excess rows in 2D matrix arguments.
    allCounts = cudaq.sample(circuit, [0.0], [math.pi, math.pi])
    assert len(allCounts) == 1 and '1' in allCounts[0]

    # Broadcasting over all-list arguments still works.
    allCounts = cudaq.sample(circuit, [0.0, 0.1], [0.0, math.pi])
    assert len(allCounts) == 2
    assert '0' in allCounts[0] and '1' not in allCounts[0]
    assert '1' in allCounts[1] and '0' not in allCounts[1]

    results = cudaq.observe(circuit, cudaq.spin.z(0), [0.0, 0.1],
                            [0.0, math.pi])
    assert [r.expectation() for r in results] == pytest.approx([1.0, -1.0])


def test_list_pauli_word_not_broadcast():
    """
    Test that list[pauli_word] arguments are not incorrectly detected as 
    broadcast arguments. This is a regression test for a bug where
    list[pauli_word] was missing from the broadcast detection whitelist,
    causing the list elements to be iterated as separate argument sets
    instead of passing the whole list as a single argument.
    """

    @cudaq.kernel(output=list[bool])
    def kernel_pauli_list(words: list[cudaq.pauli_word]):
        qreg = cudaq.qvector(2)
        exp_pauli(0.1, qreg, words[0])
        cudaq.log_output(cudaq.to_bools(mz(qreg)))

    # Test with list of pauli_word objects
    words_obj = [cudaq.pauli_word("ZZ"), cudaq.pauli_word("XX")]
    counts = cudaq.sample(kernel_pauli_list, words_obj)
    assert len(counts) > 0

    # Test with list of strings (auto-converted to pauli_word)
    words_str = ["ZZ", "XX"]
    counts = cudaq.sample(kernel_pauli_list, words_str)
    assert len(counts) > 0


def test_sample_async():

    @cudaq.kernel()
    def kernel0(i: int):
        q = cudaq.qubit()
        x(q)

    future = cudaq.sample_async(kernel0, 5, qpu_id=0)
    sample_result = future.get()
    assert '1' in sample_result and len(sample_result) == 1


def test_conditional_bare_return():

    @cudaq.kernel
    def kernel(skip: bool):
        q = cudaq.qubit()

        if skip:
            return
        x(q)

    counts = cudaq.sample(kernel, True, shots_count=100)
    assert '0' in counts and len(counts) == 1

    counts = cudaq.sample(kernel, False, shots_count=100)
    assert '1' in counts and len(counts) == 1


def test_composite_conditional_bare_return():

    @cudaq.kernel
    def kernel(value: int):
        q = cudaq.qubit()
        if value != 1 and value != 2:
            return
        x(q)

    counts = cudaq.sample(kernel, 0, shots_count=100)
    assert '0' in counts and len(counts) == 1

    for value in [1, 2]:
        counts = cudaq.sample(kernel, value, shots_count=100)
        assert '1' in counts and len(counts) == 1


def test_bare_return_in_loop():

    @cudaq.kernel
    def kernel(n: int):
        q = cudaq.qubit()
        for i in range(n):
            if i == 2:
                return
            x(q)

    counts = cudaq.sample(kernel, 1, shots_count=100)
    assert '1' in counts and len(counts) == 1

    counts = cudaq.sample(kernel, 3, shots_count=100)
    assert '0' in counts and len(counts) == 1


def test_function_scope_bare_return():

    @cudaq.kernel(output=list[bool])
    def kernel():
        q = cudaq.qubit()
        cudaq.log_output([bool(mz(q))])

        return
        x(q)

    counts = cudaq.sample(kernel, shots_count=100)
    assert '0' in counts and len(counts) == 1


def test_register_spanning_several_measurements():
    """Measuring a slice and measuring in a loop both give several
    measurements one name. Sampling returns one register per name, with one
    bit per measurement."""

    @cudaq.kernel
    def kernel():
        q = cudaq.qvector(4)
        x(q[0])
        x(q[3])
        pair = mz(q[0:2])
        for i in range(2, 4):
            mz(q[i], register_name="tail")

    counts = cudaq.sample(kernel, shots_count=10)
    assert sorted(counts.register_names) == ["__global__", "pair", "tail"]
    assert dict(counts.get_register_counts("pair").items()) == {"10": 10}
    assert dict(counts.get_register_counts("tail").items()) == {"01": 10}


# leave for gdb debugging
if __name__ == "__main__":
    loc = os.path.abspath(__file__)
    pytest.main([loc, "-s"])
