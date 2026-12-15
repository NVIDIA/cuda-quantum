# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
import pytest
import cudaq


@pytest.fixture(autouse=True)
def ptsbe_target():
    cudaq.set_target("density-matrix-cpu")
    cudaq.set_random_seed(42)
    yield
    cudaq.reset_target()


@pytest.fixture
def depol_noise():
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("x", cudaq.Depolarization2(0.1), num_controls=1)
    return noise


@pytest.fixture
def bell_kernel():

    @cudaq.kernel
    def bell():
        q = cudaq.qvector(2)
        h(q[0])
        x.ctrl(q[0], q[1])
        mz(q)

    return bell


@pytest.fixture
def rotation_kernel():

    @cudaq.kernel
    def rotation(angle: float):
        q = cudaq.qvector(1)
        ry(angle, q[0])
        mz(q)

    return rotation


@pytest.fixture
def x_op_kernel():

    @cudaq.kernel
    def x_op():
        q = cudaq.qvector(1)
        x(q[0])
        mz(q)

    return x_op


@pytest.fixture
def phase_flip_kernel():

    @cudaq.kernel
    def phase_flip():
        q = cudaq.qvector(1)
        h(q[0])
        z(q[0])
        h(q[0])
        mz(q)

    return phase_flip


@pytest.fixture
def cnot_echo_kernel():

    @cudaq.kernel(disable_quantum_optimization=True)
    def cnot_echo():
        q = cudaq.qvector(2)
        x.ctrl(q[0], q[1])
        x.ctrl(q[0], q[1])
        mz(q)

    return cnot_echo


@pytest.fixture
def mcm_kernel():

    @cudaq.kernel
    def mcm():
        q = cudaq.qvector(2)
        h(q[0])
        b = mz(q[0])
        if b:
            x(q[1])
        mz(q)

    return mcm


@pytest.fixture
def reset_kernel():

    @cudaq.kernel
    def with_reset():
        q = cudaq.qvector(2)
        x(q[0])
        reset(q[0])
        x(q[1])
        mz(q)

    return with_reset


@pytest.fixture
def measure_twice_kernel():

    @cudaq.kernel
    def measure_twice():
        q = cudaq.qubit()
        h(q)
        mz(q)
        h(q)
        mz(q)

    return measure_twice


@pytest.fixture
def kernel_with_apply_noise():

    @cudaq.kernel
    def with_apply_noise():
        q = cudaq.qvector(1)
        h(q[0])
        cudaq.apply_noise(cudaq.DepolarizationChannel, 0.05, q[0])
        mz(q)

    return with_apply_noise
