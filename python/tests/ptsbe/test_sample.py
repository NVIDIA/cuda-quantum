# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
import cudaq
import pytest


def test_ptsbe_sample_result_total_shots_matches_requested(
        depol_noise, bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=depol_noise,
                                shots_count=100)
    assert sum(result.count(bs) for bs in result) == 100


def test_ptsbe_sample_single_shot(depol_noise, bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=depol_noise,
                                shots_count=1)
    assert sum(result.count(bs) for bs in result) == 1
    assert len(result) >= 1


def test_ptsbe_sample_large_shots(depol_noise, bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=depol_noise,
                                shots_count=2000)
    assert sum(result.count(bs) for bs in result) == 2000


def test_ptsbe_sample_returns_sample_result(depol_noise, bell_kernel):
    strategy = cudaq.ptsbe.ExhaustiveSamplingStrategy()
    result = cudaq.ptsbe.sample(
        bell_kernel,
        noise_model=depol_noise,
        shots_count=100,
        sampling_strategy=strategy,
    )
    assert isinstance(result, cudaq.SampleResult)
    assert len(result) > 0


def test_ptsbe_sample_custom_shots(depol_noise, bell_kernel):
    result = cudaq.ptsbe.sample(
        bell_kernel,
        noise_model=depol_noise,
        shots_count=50,
    )
    assert isinstance(result, cudaq.SampleResult)
    assert sum(result.count(bs) for bs in result) == 50


def test_ptsbe_sample_with_apply_noise_in_kernel(kernel_with_apply_noise):
    result = cudaq.ptsbe.sample(
        kernel_with_apply_noise,
        shots_count=100,
    )
    assert sum(result.count(bs) for bs in result) == 100
    assert len(result) >= 1


def test_ptsbe_sequential_data_empty_by_default(depol_noise, bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=depol_noise,
                                shots_count=10)
    seq = result.get_sequential_data()
    assert len(seq) == 0


def test_ptsbe_sequential_data_populated_when_requested(depol_noise,
                                                        bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=depol_noise,
                                shots_count=10,
                                include_sequential_data=True)
    seq = result.get_sequential_data()
    assert len(seq) == 10
    for bs in seq:
        assert len(bs) == 2


def _assert_noise_free_bell(result, shots):
    assert sum(result.count(bs) for bs in result) == shots
    assert result.count("00") + result.count("11") == shots
    assert result.count("00") > 0.4 * shots
    assert result.count("11") > 0.4 * shots


def test_ptsbe_sample_without_noise_model(bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel, shots_count=1000)
    _assert_noise_free_bell(result, 1000)


def test_ptsbe_sample_empty_noise_model(bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=cudaq.NoiseModel(),
                                shots_count=1000)
    _assert_noise_free_bell(result, 1000)


def test_ptsbe_sample_noise_model_matches_no_gate(bell_kernel):
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("z", cudaq.BitFlipChannel(0.5))
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=noise,
                                shots_count=1000)
    _assert_noise_free_bell(result, 1000)


def test_ptsbe_sample_no_noise_execution_data(bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel,
                                shots_count=100,
                                return_execution_data=True)
    trajectories = result.ptsbe_execution_data.trajectories
    assert len(trajectories) == 1
    assert len(trajectories[0].kraus_selections) == 0
    assert trajectories[0].num_shots == 100
    assert trajectories[0].probability == 1.0


def test_ptsbe_sample_implicit_measurement_keeps_idle_qubits():

    @cudaq.kernel
    def kernel():
        q = cudaq.qvector(3)
        x(q[0])

    noise = cudaq.NoiseModel()
    result = cudaq.ptsbe.sample(kernel, noise_model=noise, shots_count=50)
    assert result.count("100") == 50

    noise.add_all_qubit_channel("x", cudaq.BitFlipChannel(0.1))
    result = cudaq.ptsbe.sample(kernel, noise_model=noise, shots_count=50)
    assert result.count("100") + result.count("000") == 50


def test_explicit_measurements_match_sample():

    @cudaq.kernel
    def kernel():
        q = cudaq.qvector(3)
        x(q[0])
        mz(q[2])
        mz(q[0])
        mz(q[1])

    expected = cudaq.sample(kernel, shots_count=20, explicit_measurements=True)
    result = cudaq.ptsbe.sample(kernel,
                                shots_count=20,
                                explicit_measurements=True)
    assert dict(result.items()) == dict(expected.items()) == {"010": 20}
    assert result.get_sequential_data() == expected.get_sequential_data()

    # Without the option the bits are by qubit index.
    result = cudaq.ptsbe.sample(kernel, shots_count=20)
    expected = cudaq.sample(kernel, shots_count=20)
    assert dict(result.items()) == dict(expected.items()) == {"100": 20}


def test_explicit_measurements_need_measurement():

    @cudaq.kernel
    def kernel():
        q = cudaq.qvector(2)
        h(q[0])

    with pytest.raises(RuntimeError,
                       match="kernel without any measurement operation"):
        cudaq.ptsbe.sample(kernel, shots_count=10, explicit_measurements=True)
