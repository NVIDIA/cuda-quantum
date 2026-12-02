# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import cudaq
import pytest
from cudaq import spin
import numpy as np
from typing import List

pytestmark = pytest.mark.xdist_group("quantinuum_emulation")


def requires_openfermion():
    open_fermion_found = True
    try:
        import openfermion, openfermionpyscf
    except:
        open_fermion_found = False
    return pytest.mark.skipif(not open_fermion_found,
                              reason=f"openfermion is not installed")


def assert_close(want, got, tolerance=1.0e-1) -> bool:
    return abs(want - got) < tolerance


@pytest.fixture(scope="function", autouse=True)
def configureTarget(quantinuum_emulation_creds):
    cudaq.set_target('quantinuum', emulate='true')

    yield "Running the tests."

    cudaq.reset_target()


def test_quantinuum_sample():
    cudaq.set_random_seed(13)

    # Create the kernel we'd like to execute on Quantinuum
    @cudaq.kernel
    def simple():
        qubits = cudaq.qvector(2)
        h(qubits[0])
        x.ctrl(qubits[0], qubits[1])
        mz(qubits)

    print(simple)
    # Run sample synchronously, this is fine
    # here in testing since we are targeting a mock
    # server. In reality you'd probably not want to
    # do this with the remote job queue.
    counts = cudaq.sample(simple)
    assert (len(counts) == 2)
    assert ('00' in counts)
    assert ('11' in counts)

    # Run sample, but do so asynchronously. This enters
    # the execution job into the remote Quantinuum job queue.
    future = cudaq.sample_async(simple)
    # We could go do other work, but since this
    # is a mock server, get the result
    counts = future.get()
    assert (len(counts) == 2)
    assert ('00' in counts)
    assert ('11' in counts)


def test_quantinuum_observe():
    cudaq.set_random_seed(13)

    # Create the parameterized ansatz
    @cudaq.kernel
    def ansatz(theta: float):
        qreg = cudaq.qvector(2)
        x(qreg[0])
        ry(theta, qreg[1])
        x.ctrl(qreg[1], qreg[0])

    # Define its spin Hamiltonian.
    hamiltonian = 5.907 - 2.1433 * spin.x(0) * spin.x(1) - 2.1433 * spin.y(
        0) * spin.y(1) + .21829 * spin.z(0) - 6.125 * spin.z(1)

    # Run the observe task on quantinuum synchronously
    res = cudaq.observe(ansatz, hamiltonian, .59, shots_count=100000)
    assert assert_close(-1.7, res.expectation())

    # Launch it asynchronously, enters the job into the queue
    future = cudaq.observe_async(ansatz, hamiltonian, .59, shots_count=100000)
    # Retrieve the results (since we're emulating)
    res = future.get()
    assert assert_close(-1.7, res.expectation())


def test_observe():
    cudaq.set_random_seed(13)

    @cudaq.kernel
    def ansatz():
        q = cudaq.qvector(1)

    molecule = 5.0 - 1.0 * spin.x(0)
    res = cudaq.observe(ansatz, molecule, shots_count=10000)
    print(res.expectation())
    assert assert_close(5.0, res.expectation())


def test_quantinuum_exp_pauli():
    cudaq.set_random_seed(13)

    # Create the parameterized ansatz
    @cudaq.kernel
    def ansatz(theta: float):
        qreg = cudaq.qvector(2)
        x(qreg[0])
        exp_pauli(theta, qreg, "XY")

    print(ansatz)
    # Define its spin Hamiltonian.
    hamiltonian = 5.907 - 2.1433 * spin.x(0) * spin.x(1) - 2.1433 * spin.y(
        0) * spin.y(1) + .21829 * spin.z(0) - 6.125 * spin.z(1)

    # Run the observe task on quantinuum synchronously
    res = cudaq.observe(ansatz, hamiltonian, .59 * -0.5, shots_count=100000)
    sync_expectation = res.expectation()
    assert assert_close(-1.7, sync_expectation)

    # Launch it asynchronously, enters the job into the queue
    future = cudaq.observe_async(ansatz,
                                 hamiltonian,
                                 .59 * -0.5,
                                 shots_count=100000)
    # Retrieve the results (since we're emulating)
    res = future.get()
    async_expectation = res.expectation()
    assert assert_close(-1.7, async_expectation)


def test_u3_emulatation():

    @cudaq.kernel
    def check_x():
        q = cudaq.qubit()
        u3(np.pi, np.pi, np.pi / 2, q)

    counts = cudaq.sample(check_x)


def test_u3_ctrl_emulation():

    @cudaq.kernel
    def kernel():
        control = cudaq.qubit()
        target = cudaq.qubit()
        u3.ctrl(0.0, np.pi / 2, np.pi, control, target)

    result = cudaq.sample(kernel)


def test_quantinuum_state_synthesis():

    @cudaq.kernel
    def init(n: int):
        q = cudaq.qvector(n)
        x(q[0])

    @cudaq.kernel
    def kernel(s: cudaq.State):
        q = cudaq.qvector(s)
        x(q[1])

    s = cudaq.get_state(init, 2)
    s = cudaq.get_state(kernel, s)
    counts = cudaq.sample(kernel, s)
    assert '10' in counts
    assert len(counts) == 1


def test_exp_pauli():

    @cudaq.kernel
    def test():
        q = cudaq.qvector(2)
        exp_pauli(1.0, q, "XX")

    counts = cudaq.sample(test)
    assert '00' in counts
    assert '11' in counts
    assert not '01' in counts
    assert not '10' in counts


def test_exp_pauli_param():

    @cudaq.kernel
    def test_param(w: cudaq.pauli_word):
        q = cudaq.qvector(2)
        exp_pauli(1.0, q, w)

    counts = cudaq.sample(test_param, cudaq.pauli_word("XX"))
    assert '00' in counts
    assert '11' in counts
    assert not '01' in counts
    assert not '10' in counts


def test_exp_pauli_zz():

    @cudaq.kernel
    def kernel(theta: float):
        q = cudaq.qvector(2)
        h(q[0])
        h(q[1])
        exp_pauli(theta, q, "ZZ")
        h(q[0])
        h(q[1])
        mz(q)

    counts = cudaq.sample(kernel, np.pi / 2)
    counts.dump()
    assert len(counts) == 1
    assert '11' in counts


def test_list_complex_param():

    @cudaq.kernel
    def kernel(coefficients: list[complex]):
        q = cudaq.qvector(2)
        for i in range(len(coefficients)):
            exp_pauli(coefficients[i].real, q, "XX")

    counts = cudaq.sample(kernel, [10. + 0.j, 30. + 0.j])
    assert "00" in counts
    assert "11" in counts
    assert not '01' in counts
    assert not '10' in counts


def test_1q_unitary_synthesis():

    cudaq.register_operation("custom_h",
                             1. / np.sqrt(2.) * np.array([1, 1, 1, -1]))
    cudaq.register_operation("custom_x", np.array([0, 1, 1, 0]))

    @cudaq.kernel
    def basic_x():
        qubit = cudaq.qubit()
        custom_x(qubit)

    counts = cudaq.sample(basic_x)
    assert len(counts) == 1 and "1" in counts

    @cudaq.kernel
    def basic_h():
        qubit = cudaq.qubit()
        custom_h(qubit)

    counts = cudaq.sample(basic_h)
    assert "0" in counts and "1" in counts

    @cudaq.kernel
    def bell():
        qubits = cudaq.qvector(2)
        custom_h(qubits[0])
        custom_x.ctrl(qubits[0], qubits[1])

    counts = cudaq.sample(bell)
    assert len(counts) == 2
    assert "00" in counts and "11" in counts

    cudaq.register_operation("custom_s", np.array([1, 0, 0, 1j]))
    cudaq.register_operation("custom_s_adj", np.array([1, 0, 0, -1j]))

    @cudaq.kernel
    def kernel():
        q = cudaq.qubit()
        h(q)
        custom_s.adj(q)
        custom_s_adj(q)
        h(q)

    counts = cudaq.sample(kernel)
    assert counts["1"] == 1000


def test_2q_unitary_synthesis():

    cudaq.register_operation(
        "custom_cnot",
        np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0]))

    @cudaq.kernel
    def bell_pair():
        qubits = cudaq.qvector(2)
        h(qubits[0])
        custom_cnot(qubits[0], qubits[1])

    counts = cudaq.sample(bell_pair)
    assert len(counts) == 2
    assert "00" in counts and "11" in counts

    cudaq.register_operation(
        "custom_cz", np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0,
                               -1]))

    @cudaq.kernel
    def ctrl_z_kernel():
        qubits = cudaq.qvector(5)
        controls = cudaq.qvector(2)
        custom_cz(qubits[1], qubits[0])
        x(qubits[2])
        custom_cz(qubits[3], qubits[2])
        x(controls)

    counts = cudaq.sample(ctrl_z_kernel)
    assert counts["0010011"] == 1000


def test_3q_unitary_synthesis():
    cudaq.register_operation(
        "toffoli",
        np.array([
            1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
            0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0
        ]))

    @cudaq.kernel
    def test_toffoli():
        q = cudaq.qvector(3)
        x(q)
        toffoli(q[0], q[1], q[2])

    # The 3-qubit custom operation is now lowered via Quantum Shannon
    # decomposition, so the kernel runs on the emulated hardware target.
    # Starting from |111>, the Toffoli flips the target back to |110>.
    counts = cudaq.sample(test_toffoli)
    assert len(counts) == 1
    assert "110" in counts


@requires_openfermion()
def test_observe_chemistry():
    geometry = [('H', (0., 0., 0.)), ('H', (0., 0., .7474))]
    molecule, data = cudaq.chemistry.create_molecular_hamiltonian(
        geometry, 'sto-3g', 1, 0)

    qubit_count = data.n_orbitals * 2

    @cudaq.kernel
    def kernel(thetas: list[float]):
        qubits = cudaq.qvector(qubit_count)

    result = cudaq.observe(kernel, molecule, [.0, .0, .0, .0], shots_count=1000)

    expectation = result.expectation()
    assert_close(expectation, 0.707)


def test_run():

    # Set the targeted QPU machine that supports `run`, i.e., QIR output.
    cudaq.set_target('quantinuum', machine='Helios-1SC', emulate='true')

    @cudaq.kernel(output=int)
    def simple(numQubits: int):
        qubits = cudaq.qvector(numQubits)
        h(qubits.front())
        for i, qubit in enumerate(qubits.front(numQubits - 1)):
            x.ctrl(qubit, qubits[i + 1])
        result = 0
        for i in range(numQubits):
            if mz(qubits[i]):
                result += 1
        _cudaq_result = result
        cudaq.log_output(_cudaq_result)
        return

    shots = 100
    qubitCount = 4
    results = cudaq.run(simple, qubitCount, shots_count=shots)
    print(results)
    assert len(results) == shots
    non_zero_count = 0
    for result in results:
        assert result == 0 or result == qubitCount  # 00..0 or 1...11
        if result == qubitCount:
            non_zero_count += 1
    assert non_zero_count > 0

    @cudaq.kernel(output=list[bool])
    def kernel_with_conditional():
        var = [True, True]
        q0 = cudaq.qubit()
        q1 = cudaq.qubit()
        var[0] = mz(q0)
        var[1] = mz(q1)
        _cudaq_result = var
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run(kernel_with_conditional, shots_count=2)
    assert len(results) == 2
    for res in results:
        assert len(res) == 2
        assert res[0] is False
        assert res[1] is False


def test_run_consecutive_conditions():
    # O3 folds the two `if`s into a `switch`, which the adaptive profile
    # rejects unless it is lowered back to compares and branches.
    cudaq.set_target('quantinuum', machine='Helios-1SC', emulate='true')

    @cudaq.kernel
    def bits_to_int(bits: list[bool]) -> int:
        val = 0
        for i in range(len(bits)):
            val |= bits[i] << i
        return val

    @cudaq.kernel(output=bool)
    def lookup():
        q = cudaq.qvector(4)
        x(q[0])
        x(q[2])
        code = bits_to_int(mz(q[0:3]))
        if code == 5:
            x(q[3])
        if code == 3:
            z(q[3])
        _cudaq_result = bool(mz(q[3]))
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run(lookup, shots_count=2)
    assert results == [True, True]


def test_quantinuum_state_preparation():

    @cudaq.kernel
    def kernel(vec: List[complex]):
        qubits = cudaq.qvector(vec)

    state = [1. / np.sqrt(2.), 1. / np.sqrt(2.), 0., 0.]
    counts = cudaq.sample(kernel, state)
    assert '00' in counts
    assert '10' in counts
    assert not '01' in counts
    assert not '11' in counts

    state = [1. / np.sqrt(2.), 1. / np.sqrt(2.), 0., 0., 0., 0., 0., 0.]
    counts = cudaq.sample(kernel, state)
    assert '000' in counts
    assert '100' in counts
    assert not '001' in counts
    assert not '010' in counts
    assert not '011' in counts
    assert not '101' in counts
    assert not '110' in counts
    assert not '111' in counts


@pytest.mark.parametrize('n_qubits', [3, 5])
def test_state_preparation_complex_amplitudes(n_qubits):

    @cudaq.kernel
    def prepare(amplitudes: List[complex]):
        q = cudaq.qvector(amplitudes)

    rng = np.random.default_rng(41 + n_qubits)
    amplitudes = (rng.normal(size=2**n_qubits) +
                  1j * rng.normal(size=2**n_qubits))
    amplitudes /= np.linalg.norm(amplitudes)
    # X and Y expectations check relative phases as well as magnitudes after
    # state preparation has been synthesized into gates for the target.
    for prefix in ['XYZ', 'YZX', 'ZXY']:
        op = cudaq.SpinOperator.from_word(prefix + 'I' * (n_qubits - 3))
        expected = np.vdot(amplitudes, op.to_matrix() @ amplitudes).real
        cudaq.set_random_seed(23)
        actual = cudaq.observe(prepare,
                               op,
                               amplitudes.tolist(),
                               shots_count=100000).expectation()
        assert abs(actual - expected) < 0.015


def test_named_reg_in_sample(capfd):

    @cudaq.kernel
    def foo():
        q = cudaq.qubit()
        x(q)
        var = mz(q)

    cudaq.sample(foo).dump()
    captured = capfd.readouterr()
    assert "WARNING" in captured.err


def test_sample_with_conditional():

    @cudaq.kernel
    def foo():
        q = cudaq.qvector(2)
        h(q[0])
        if (mz(q[0])):
            x(q[1])
        mz(q)

    with pytest.raises(RuntimeError) as e:
        cudaq.sample(foo)
    assert "no longer support" in repr(e)


# leave for gdb debugging
if __name__ == "__main__":
    loc = os.path.abspath(__file__)
    pytest.main([loc, "-s"])


def test_list_literal_loop():
    """A loop over a list literal uses the elements of the list as qubit
    indices, which the target needs to be constants once the loop is unrolled."""

    @cudaq.kernel(output=list[bool])
    def kernel():
        q = cudaq.qvector(6)
        for i in [0, 2, 4]:
            x(q[i])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(kernel, shots_count=10)
    assert counts["101010"] == 10


def test_run_finds_the_shots_of_a_list_output():
    """The emulator runs all the shots at once and its log marks none of them.
    A list is logged whole, and its `ARRAY` record says how long it is, so the
    output type is enough to find where each shot ends."""
    cudaq.set_target('quantinuum', machine='Helios-1SC', emulate='true')

    @cudaq.kernel(output=list[bool])
    def whole_list():
        var = [True, True]
        q0 = cudaq.qubit()
        q1 = cudaq.qubit()
        var[0] = mz(q0)
        var[1] = mz(q1)
        cudaq.log_output(var)

    @cudaq.kernel(output=list[bool])
    def measured_register():
        q = cudaq.qvector(3)
        x(q[0])
        x(q[2])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    @cudaq.kernel(output=list[bool])
    def branches(c: bool):
        q = cudaq.qvector(2)
        x(q[1])
        if c:
            cudaq.log_output(cudaq.to_bools(mz(q)))
            return
        cudaq.log_output([bool(mz(q[0]))])

    @cudaq.kernel(output=list[int])
    def size_depends_on_an_argument(n: int):
        q = cudaq.qubit()
        mz(q)
        values = [i for i in range(n)]
        cudaq.log_output(values)

    assert cudaq.run(whole_list, shots_count=3) == [[False, False]] * 3
    assert cudaq.run(measured_register,
                     shots_count=3) == [[True, False, True]] * 3
    assert cudaq.run(branches, True, shots_count=3) == [[False, True]] * 3
    assert cudaq.run(branches, False, shots_count=3) == [[False]] * 3
    assert cudaq.run(size_depends_on_an_argument, 3,
                     shots_count=2) == [[0, 1, 2]] * 2
    assert cudaq.run(size_depends_on_an_argument, 0, shots_count=2) == [[], []]


def test_run_finds_the_shots_of_a_struct_output():
    """The log of the emulator marks no shot. A struct is one scalar record for
    each member, and the output type says how many, so the shots are found."""
    cudaq.set_target('quantinuum', machine='Helios-1SC', emulate='true')

    @cudaq.kernel(output=tuple[bool, int, float])
    def three_members():
        q = cudaq.qubit()
        x(q)
        b = bool(mz(q))
        cudaq.log_output(b)
        cudaq.log_output(5)
        cudaq.log_output(0.5)

    assert cudaq.run(three_members, shots_count=3) == [(True, 5, 0.5)] * 3
