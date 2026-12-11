# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import cudaq, pytest, os
import numpy as np
from cudaq import spin
from typing import List
from conftest import QUANTINUUM_MOCK_PORT

pytestmark = pytest.mark.xdist_group("quantinuum_mock")


def assert_close(got) -> bool:
    return got < -1.1 and got > -2.2


@pytest.fixture(scope="function", autouse=True)
def configureTarget(quantinuum_mock_server):
    cudaq.set_target('quantinuum',
                     url='http://localhost:{}'.format(QUANTINUUM_MOCK_PORT),
                     credentials=quantinuum_mock_server,
                     project='mock_project_id',
                     machine='Helios-1SC')

    yield "Running the test."
    cudaq.reset_target()


def test_quantinuum_sample():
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
    counts.dump()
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

    # Ok now this is the most likely scenario, launch the
    # job asynchronously, this puts it in the queue, now
    # you can take the future and persist it to file for later.
    future = cudaq.sample_async(simple)
    print(future)

    # Persist the future to a file (or here a string,
    # could write this string to file for later)
    futureAsString = str(future)

    # Later you can come back and read it in and get
    # the results, which are now present because the job
    # made it through the queue
    futureReadIn = cudaq.AsyncSampleResult(futureAsString)
    counts = futureReadIn.get()
    assert (len(counts) == 2)
    assert ('00' in counts)
    assert ('11' in counts)


def test_quantinuum_observe():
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
    res = cudaq.observe(ansatz, hamiltonian, .59)
    assert assert_close(res.expectation())

    # Launch it asynchronously, enters the job into the queue
    future = cudaq.observe_async(ansatz, hamiltonian, .59)
    # Retrieve the results (since we're on a mock server)
    res = future.get()
    assert assert_close(res.expectation())

    # Launch the job async, job goes in the queue, and
    # we're free to dump the future to file
    future = cudaq.observe_async(ansatz, hamiltonian, .59)
    print(future)
    futureAsString = str(future)

    # Later you can come back and read it in
    # You must provide the spin_op so we can reconstruct
    # the results from the term job ids.
    futureReadIn = cudaq.AsyncObserveResult(futureAsString, hamiltonian)
    res = futureReadIn.get()
    assert assert_close(res.expectation())


def test_quantinuum_u3_decomposition():

    @cudaq.kernel
    def kernel():
        qubit = cudaq.qubit()
        u3(0.0, np.pi / 2, np.pi, qubit)
        mz(qubit)

    result = cudaq.sample(kernel)


def test_quantinuum_u3_ctrl_decomposition():

    @cudaq.kernel
    def kernel():
        control = cudaq.qubit()
        target = cudaq.qubit()
        u3.ctrl(0.0, np.pi / 2, np.pi, control, target)
        mz(control)
        mz(target)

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
        mz(q)

    s = cudaq.get_state(init, 2)
    counts = cudaq.sample(kernel, s)
    counts.dump()
    assert '11' in counts
    assert len(counts) == 1


def test_exp_pauli():

    @cudaq.kernel
    def test():
        q = cudaq.qvector(2)
        exp_pauli(1.0, q, "XX")
        mz(q)

    counts = cudaq.sample(test)
    assert '00' in counts
    assert '11' in counts
    assert not '01' in counts
    assert not '10' in counts


def test_run():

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


def test_run_async():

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
    future = cudaq.run_async(simple, qubitCount, shots_count=shots)
    results = future.get()
    print(results)
    assert len(results) == shots
    non_zero_count = 0
    for result in results:
        assert result == 0 or result == qubitCount  # 00..0 or 1...11
        if result == qubitCount:
            non_zero_count += 1
    assert non_zero_count > 0


def test_quantinuum_state_preparation():

    @cudaq.kernel
    def kernel(vec: List[complex]):
        qubits = cudaq.qvector(vec)
        mz(qubits)

    state = [1. / np.sqrt(2.), 1. / np.sqrt(2.), 0., 0.]
    counts = cudaq.sample(kernel, state)
    assert '00' in counts
    assert '10' in counts
    assert not '01' in counts
    assert not '11' in counts


def test_quantinuum_dem_from_kernel_target_independent():

    @cudaq.kernel(output=int)
    def kernel():
        q0, q1, q2 = cudaq.qubit(), cudaq.qubit(), cudaq.qubit()
        x(q0)
        x(q1)
        x(q2)
        m0 = mz(q0)
        m1 = mz(q1)
        m2 = mz(q2)
        cudaq.detector(m0, m1, m2)
        cudaq.logical_observable(m0)
        _cudaq_result = m0 ^ m1 ^ m2
        cudaq.log_output(_cudaq_result)
        return

    result = cudaq.dem_from_kernel(kernel)
    assert "detector D0" in result.dem
    assert "logical_observable L0" in result.dem

    results = cudaq.run(kernel, shots_count=10)
    assert len(results) == 10
    assert all(1 == r for r in results)


def test_quantinuum_sample_named_registers():
    # Result labels are register names, not indices: `r1` and `r00000`, or
    # `ra%0` and `rb%0`, used to claim the same index.

    @cudaq.kernel
    def named_and_unnamed():
        q = cudaq.qvector(2)
        x(q[0])
        r1 = mz(q[0])
        mz(q[1])

    @cudaq.kernel
    def two_registers():
        a = cudaq.qvector(2)
        b = cudaq.qvector(2)
        x(a[0])
        x(b[1])
        ra = mz(a)
        rb = mz(b)

    assert cudaq.sample(named_and_unnamed, shots_count=10)["10"] == 10
    assert cudaq.sample(two_registers, shots_count=10)["1001"] == 10


# leave for gdb debugging
if __name__ == "__main__":
    loc = os.path.abspath(__file__)
    pytest.main([loc, "-s"])
