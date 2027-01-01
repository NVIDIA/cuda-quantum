# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
import pytest
import cudaq


def test_ptsbe_zero_shots_raises_no_results(depol_noise, bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=depol_noise,
                                shots_count=0)
    with pytest.raises(RuntimeError, match="no results"):
        sum(result.count(bs) for bs in result)


def test_ptsbe_wrong_kernel_args_raises(depol_noise, bell_kernel):
    with pytest.raises(RuntimeError, match="Invalid number of arguments"):
        cudaq.ptsbe.sample(bell_kernel, 1.0, 2.0, noise_model=depol_noise)


def test_ptsbe_broadcast_empty_args_returns_empty_list(rotation_kernel):
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("ry", cudaq.DepolarizationChannel(0.01))
    results = cudaq.ptsbe.sample(
        rotation_kernel,
        [],
        noise_model=noise,
        shots_count=10,
    )
    assert results == []


def test_ptsbe_sample_non_integer_shots_raises(depol_noise, bell_kernel):
    with pytest.raises((RuntimeError, TypeError)):
        cudaq.ptsbe.sample(
            bell_kernel,
            noise_model=depol_noise,
            shots_count=10.5,
        )


def test_ptsbe_sample_rejects_negative_shots(depol_noise, bell_kernel):
    with pytest.raises(RuntimeError, match="shots_count"):
        cudaq.ptsbe.sample(bell_kernel, noise_model=depol_noise, shots_count=-1)


def test_ptsbe_sample_rejects_too_large_integers(depol_noise, bell_kernel):
    # Does not fit the C++ integer type.
    with pytest.raises(RuntimeError, match="shots_count"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           shots_count=2**64)
    with pytest.raises(RuntimeError, match="max_trajectories"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           max_trajectories=2**64)


def test_ptsbe_sample_rejects_zero_max_trajectories(depol_noise, bell_kernel):
    with pytest.raises(RuntimeError, match="max_trajectories"):
        cudaq.ptsbe.sample(
            bell_kernel,
            noise_model=depol_noise,
            max_trajectories=0,
        )


def test_ptsbe_sample_rejects_negative_max_trajectories(depol_noise,
                                                        bell_kernel):
    with pytest.raises(RuntimeError, match="max_trajectories"):
        cudaq.ptsbe.sample(
            bell_kernel,
            noise_model=depol_noise,
            max_trajectories=-5,
        )


@pytest.mark.parametrize(
    "sizes",
    [-1, 2.5, "4", True, False, [], [4, 0], [0, 0], 31, [4, 31], 2**64])
def test_ptsbe_sample_rejects_invalid_qubit_batch_sizes(depol_noise,
                                                        bell_kernel, sizes):
    with pytest.raises(RuntimeError, match="qubit_batch_sizes"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           qubit_batch_sizes=sizes)
    with pytest.raises(RuntimeError, match="qubit_batch_sizes"):
        cudaq.ptsbe.sample_async(bell_kernel,
                                 noise_model=depol_noise,
                                 qubit_batch_sizes=sizes)


@pytest.mark.parametrize("last", [0, -1, 2.5, 31, 2**64])
def test_ptsbe_sample_rejects_invalid_last_qubit_batch_size(
        depol_noise, bell_kernel, last):
    with pytest.raises(RuntimeError, match="last_qubit_batch_size"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           qubit_batch_sizes=4,
                           last_qubit_batch_size=last)


def test_ptsbe_sample_last_qubit_batch_size_without_batches(
        depol_noise, bell_kernel):
    with pytest.raises(RuntimeError, match="cannot be set"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           qubit_batch_sizes=0,
                           last_qubit_batch_size=4)


def test_ptsbe_sample_last_qubit_batch_size_needs_sizes(depol_noise,
                                                        bell_kernel):
    with pytest.raises(RuntimeError, match="needs `qubit_batch_sizes`"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           last_qubit_batch_size=4)


@pytest.mark.parametrize("proportional", [None, 0, 1, "no"])
def test_ptsbe_sample_rejects_invalid_proportional(depol_noise, bell_kernel,
                                                   proportional):
    with pytest.raises(RuntimeError, match="proportional"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           proportional=proportional)
    with pytest.raises(RuntimeError, match="proportional"):
        cudaq.ptsbe.sample_async(bell_kernel,
                                 noise_model=depol_noise,
                                 proportional=proportional)


@pytest.mark.parametrize("shots", [0, -1, 2.5, True, [2], 2**64])
def test_ptsbe_sample_rejects_invalid_shots_per_qubit_batch(
        depol_noise, bell_kernel, shots):
    with pytest.raises(RuntimeError, match="shots_per_qubit_batch"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           proportional=False,
                           shots_per_qubit_batch=shots)


def test_ptsbe_sample_shots_per_qubit_batch_needs_non_proportional(
        depol_noise, bell_kernel):
    with pytest.raises(RuntimeError, match="needs `proportional=False`"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           shots_per_qubit_batch=2)


@pytest.mark.parametrize("threshold", [-0.1, 1, 1.5, "0.1", True, [0.1]])
def test_ptsbe_sample_rejects_invalid_last_qubit_batch_threshold(
        depol_noise, bell_kernel, threshold):
    with pytest.raises(RuntimeError, match="last_qubit_batch_threshold"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           proportional=False,
                           last_qubit_batch_threshold=threshold)


def test_ptsbe_sample_last_qubit_batch_threshold_needs_non_proportional(
        depol_noise, bell_kernel):
    with pytest.raises(RuntimeError, match="needs `proportional=False`"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           last_qubit_batch_threshold=0.1)


def test_ptsbe_sample_non_proportional_needs_batches(depol_noise, bell_kernel):
    with pytest.raises(RuntimeError, match="needs batches"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           proportional=False,
                           qubit_batch_sizes=0)


def test_ptsbe_sample_rejects_initial_state():

    @cudaq.kernel
    def kernel():
        q = cudaq.qvector([0.0, 1.0])
        mz(q)

    with pytest.raises(RuntimeError, match="initial state"):
        cudaq.ptsbe.sample(kernel, noise_model=cudaq.NoiseModel())


def test_ptsbe_sample_non_proportional_not_supported(depol_noise, bell_kernel):
    # Only the `tensornet` target has the non-proportional mode.
    with pytest.raises(RuntimeError, match="not supported on this target"):
        cudaq.ptsbe.sample(bell_kernel,
                           noise_model=depol_noise,
                           proportional=False)
    with pytest.raises(RuntimeError, match="not supported on this target"):
        cudaq.ptsbe.sample_async(bell_kernel,
                                 noise_model=depol_noise,
                                 proportional=False).get()


def test_ptsbe_sample_qubit_batches_ignored_by_other_targets(
        depol_noise, bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=depol_noise,
                                shots_count=100,
                                qubit_batch_sizes=[1, 2],
                                last_qubit_batch_size=1)
    assert sum(result.count(bits) for bits in result) == 100


def test_ptsbe_sample_wrong_arity_single_argument_raises(
        depol_noise, bell_kernel):
    with pytest.raises(RuntimeError, match="Invalid number of arguments"):
        cudaq.ptsbe.sample(bell_kernel, 42, noise_model=depol_noise)


def test_mcm_kernel_rejected(depol_noise, mcm_kernel):
    message = "PTSBE does not support operations that depend on a measurement"
    with pytest.raises(RuntimeError, match=message):
        cudaq.ptsbe.sample(mcm_kernel, noise_model=depol_noise)
    with pytest.raises(RuntimeError, match=message):
        cudaq.ptsbe.sample_async(mcm_kernel, noise_model=depol_noise)


def test_kernel_with_return_value_rejected(depol_noise):

    @cudaq.kernel
    def returns_bit() -> bool:
        q = cudaq.qubit()
        h(q)
        return mz(q)

    with pytest.raises(RuntimeError, match="PTSBE has no `run`"):
        cudaq.ptsbe.sample(returns_bit, noise_model=depol_noise)


def test_named_measurement_result_rejected(depol_noise):

    @cudaq.kernel
    def named():
        q = cudaq.qvector(2)
        x(q[0])
        r = mz(q[0])
        mz(q[1])

    message = "Kernel 'named' stores a measurement in 'r'"
    with pytest.raises(RuntimeError, match=message):
        cudaq.ptsbe.sample(named, noise_model=depol_noise)
    future = cudaq.ptsbe.sample_async(named, noise_model=depol_noise)
    with pytest.raises(RuntimeError, match=message):
        future.get()


def test_mid_circuit_measurement_requires_explicit_measurements(
        depol_noise, measure_twice_kernel):
    with pytest.raises(RuntimeError, match="explicit_measurements"):
        cudaq.ptsbe.sample(measure_twice_kernel, noise_model=depol_noise)


def test_sample_async_reset_rejected(depol_noise, reset_kernel):
    future = cudaq.ptsbe.sample_async(reset_kernel, noise_model=depol_noise)
    with pytest.raises(RuntimeError,
                       match="`sample_async` does not support `reset`"):
        future.get()


def test_sample_async_mid_circuit_measurement_rejected(depol_noise,
                                                       measure_twice_kernel):
    future = cudaq.ptsbe.sample_async(measure_twice_kernel,
                                      noise_model=depol_noise)
    with pytest.raises(
            RuntimeError,
            match="`sample_async` does not support mid-circuit measurements"):
        future.get()


def test_sample_async_general_noise_rejected(bell_kernel):
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("h", cudaq.AmplitudeDampingChannel(0.1))
    future = cudaq.ptsbe.sample_async(bell_kernel,
                                      noise_model=noise,
                                      shots_count=10)
    with pytest.raises(
            RuntimeError,
            match="`sample_async` does not support noise channels that are not "
            "unitary mixtures"):
        future.get()
