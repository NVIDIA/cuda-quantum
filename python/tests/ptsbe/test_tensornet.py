# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
import os
import subprocess
import sys

import numpy as np
import pytest
import cudaq

pytestmark = pytest.mark.skipif(not cudaq.has_target("tensornet") or
                                cudaq.num_available_gpus() == 0,
                                reason="tensornet target or GPU not available")

SEED = 13


@pytest.fixture(autouse=True)
def tensornet_target(ptsbe_target, monkeypatch):
    # Runs after the package fixture, which selects `density-matrix-cpu` and
    # resets the target on teardown.
    # Each tensornet simulator (fp64 and fp32 are separate) takes half the
    # free GPU memory when created and keeps it until the process exits. Under
    # xdist that starves the other workers, and the child processes started
    # below. These circuits need far less.
    monkeypatch.setenv("CUDAQ_TENSORNET_SCRATCH_SIZE_PERCENTAGE", "5")
    cudaq.set_target("tensornet")
    cudaq.set_random_seed(SEED)
    yield
    cudaq.__clearKernelRegistries()


@pytest.fixture
def noisy_kernel():

    # Kept as written, so that the noise attached to each gate applies.
    @cudaq.kernel(disable_quantum_optimization=True)
    def noisy():
        q = cudaq.qvector(4)
        h(q[0])
        x.ctrl(q[0], q[1])
        # Applied as a controlled tensor operator.
        x.ctrl(q[0], q[1], q[2])
        ry(0.7, q[3])
        x.ctrl(q[2], q[3])
        mz(q)

    return noisy


@pytest.fixture
def gate_noise():
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("h", cudaq.DepolarizationChannel(0.1))
    noise.add_all_qubit_channel("ry", cudaq.DepolarizationChannel(0.1))
    noise.add_all_qubit_channel("x", cudaq.Depolarization2(0.1), num_controls=1)
    return noise


def run_ptsbe(kernel, noise, shots, **kwargs):
    cudaq.set_random_seed(SEED)
    result = cudaq.ptsbe.sample(kernel,
                                noise_model=noise,
                                shots_count=shots,
                                max_trajectories=50,
                                **kwargs)
    return {bits: result.count(bits) for bits in result}


def total_variation_distance(counts, reference):
    shots = sum(reference.values())
    assert sum(counts.values()) == shots
    keys = set(counts) | set(reference)
    return 0.5 * sum(
        abs(counts.get(key, 0) - reference.get(key, 0)) for key in keys) / shots


def test_tensornet_total_shots(depol_noise, bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=depol_noise,
                                shots_count=500)
    assert isinstance(result, cudaq.SampleResult)
    assert sum(result.count(bits) for bits in result) == 500
    # More than the two noiseless outcomes, i.e., the noise has an effect.
    assert len(result) > 2


@pytest.mark.parametrize(
    "op_name,channel,expected",
    [
        ("x", cudaq.BitFlipChannel(0.0), "1"),
        ("x", cudaq.BitFlipChannel(1.0), "0"),
        ("mz", cudaq.BitFlipChannel(1.0), "0"),
    ],
)
def test_tensornet_deterministic_noise(x_op_kernel, op_name, channel, expected):
    noise = cudaq.NoiseModel()
    noise.add_channel(op_name, [0], channel)
    result = cudaq.ptsbe.sample(x_op_kernel, noise_model=noise, shots_count=50)
    assert len(result) == 1
    assert result.count(expected) == 50


def test_tensornet_batch_matches_generic(monkeypatch, noisy_kernel, gate_noise):
    # With the same seed, the counts are the same as the generic path, which
    # builds a new sampler for each trajectory.
    batch = run_ptsbe(noisy_kernel, gate_noise, 2000)
    monkeypatch.setenv("CUDAQ_PTSBE_FORCE_GENERIC", "1")
    generic = run_ptsbe(noisy_kernel, gate_noise, 2000)
    assert sum(batch.values()) == 2000
    assert len(batch) > 2
    assert batch == generic


def test_tensornet_matches_density_matrix(noisy_kernel, gate_noise):
    shots = 20000
    counts = run_ptsbe(noisy_kernel, gate_noise, shots)
    cudaq.set_target("density-matrix-cpu")
    reference = run_ptsbe(noisy_kernel, gate_noise, shots)
    assert total_variation_distance(counts, reference) < 0.05


@pytest.mark.parametrize("batches", [
    {
        "qubit_batch_sizes": 1
    },
    {
        "qubit_batch_sizes": 3
    },
    {
        "qubit_batch_sizes": [4]
    },
    {
        "qubit_batch_sizes": 30
    },
    {
        "qubit_batch_sizes": [1, 2]
    },
    {
        "qubit_batch_sizes": 1,
        "last_qubit_batch_size": 2
    },
    {
        "qubit_batch_sizes": 2,
        "last_qubit_batch_size": 30
    },
])
def test_tensornet_qubit_batches(noisy_kernel, gate_noise, batches):
    # Sampling the qubits batch by batch gives the same distribution.
    shots = 20000
    reference = run_ptsbe(noisy_kernel, gate_noise, shots)
    batched = run_ptsbe(noisy_kernel, gate_noise, shots, **batches)
    assert total_variation_distance(batched, reference) < 0.05


@pytest.mark.parametrize("num_qubits,batched", [(21, False), (22, True)])
def test_tensornet_default_qubit_batches(monkeypatch, num_qubits, batched):
    # From 22 qubits, the trajectories with few shots are sampled in batches
    # by default.
    @cudaq.kernel(disable_quantum_optimization=True)
    def large(n: int):
        q = cudaq.qvector(n)
        h(q[0])
        for i in range(n - 2):
            x.ctrl(q[i], q[i + 1])
        ry(0.7, q[n - 1])
        mz(q)

    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("h", cudaq.DepolarizationChannel(0.1))
    noise.add_all_qubit_channel("ry", cudaq.DepolarizationChannel(0.1))

    def run(**kwargs):
        cudaq.set_random_seed(SEED)
        result = cudaq.ptsbe.sample(large,
                                    num_qubits,
                                    noise_model=noise,
                                    shots_count=300,
                                    max_trajectories=50,
                                    **kwargs)
        return {bits: result.count(bits) for bits in result}

    counts = run()
    off = run(qubit_batch_sizes=0)
    # With the same seed, the counts differ only if the sampler does.
    assert (counts != off) == batched
    # Every trajectory with its own cuTensorNet sampler.
    monkeypatch.setenv("CUDAQ_TENSORNET_PTSBE_OWN_SAMPLER_MIN_SHOTS", "1")
    reference = run()
    assert len(reference) == 4
    assert total_variation_distance(counts, reference) < 0.1
    assert total_variation_distance(off, reference) < 0.1


def test_tensornet_sampler_own_workspace():
    # The scratch memory is allocated once per process, so the test above is
    # run again in a new process, with a scratch memory that is too small for
    # the cuTensorNet sampler on 22 qubits.
    env = dict(os.environ,
               CUDAQ_LOG_LEVEL="info",
               CUDAQ_TENSORNET_SCRATCH_SIZE_MAX_BYTES=str(64 * 1024**2))
    test = f"{__file__}::test_tensornet_default_qubit_batches[22-True]"
    result = subprocess.run([
        sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider",
        "--no-header", test
    ],
                            capture_output=True,
                            text=True,
                            env=env)
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "1 passed" in result.stdout
    # The sampler got its own workspace.
    assert "Sampler workspace of " in result.stdout


def test_tensornet_scratch_too_small_for_qubit_batch():
    # As above, with a scratch memory that is too small for a batch of qubits:
    # an exception, the process is not aborted.
    env = dict(os.environ,
               CUDAQ_TENSORNET_SCRATCH_SIZE_MAX_BYTES=str(8 * 1024**2))
    test = f"{__file__}::test_tensornet_default_qubit_batches[22-True]"
    result = subprocess.run([
        sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "--no-header", test
    ],
                            capture_output=True,
                            text=True,
                            env=env)
    assert result.returncode == 1, f"{result.stdout}\n{result.stderr}"
    assert "RuntimeError" in result.stdout
    assert "Failed to prepare the sampling of a batch of 12 qubits" in result.stdout


@pytest.mark.parametrize("sizes", [0, [0]])
def test_tensornet_no_qubit_batches(noisy_kernel, gate_noise, sizes):
    # Below 22 qubits, the default has no batches either.
    reference = run_ptsbe(noisy_kernel, gate_noise, 2000)
    off = run_ptsbe(noisy_kernel, gate_noise, 2000, qubit_batch_sizes=sizes)
    assert off == reference


def test_tensornet_qubit_batches_async(noisy_kernel, gate_noise):
    shots = 20000
    reference = run_ptsbe(noisy_kernel, gate_noise, shots)
    cudaq.set_random_seed(SEED)
    result = cudaq.ptsbe.sample_async(noisy_kernel,
                                      noise_model=gate_noise,
                                      shots_count=shots,
                                      max_trajectories=50,
                                      qubit_batch_sizes=[1, 2],
                                      last_qubit_batch_size=1).get()
    batched = {bits: result.count(bits) for bits in result}
    assert total_variation_distance(batched, reference) < 0.05


def test_tensornet_qubit_batch_too_large(noisy_kernel, gate_noise):
    with pytest.raises(RuntimeError, match="at most 30"):
        run_ptsbe(noisy_kernel, gate_noise, 100, qubit_batch_sizes=31)
    with pytest.raises(RuntimeError, match="at most 30"):
        run_ptsbe(noisy_kernel,
                  gate_noise,
                  100,
                  qubit_batch_sizes=1,
                  last_qubit_batch_size=31)
    # Rejected by the `sample_async` call itself.
    with pytest.raises(RuntimeError, match="at most 30"):
        cudaq.ptsbe.sample_async(noisy_kernel,
                                 noise_model=gate_noise,
                                 shots_count=100,
                                 qubit_batch_sizes=31)


def run_non_proportional(kernel, noise, **kwargs):
    cudaq.set_random_seed(SEED)
    result = cudaq.ptsbe.sample(kernel,
                                noise_model=noise,
                                shots_count=200,
                                max_trajectories=50,
                                proportional=False,
                                return_execution_data=True,
                                **kwargs)
    trajectories = result.ptsbe_execution_data.trajectories
    counts = [sum(t.measurement_counts.values()) for t in trajectories]
    assert len(counts) > 1
    assert sum(result.count(bits) for bits in result) == sum(counts)
    return {bits: result.count(bits) for bits in result}, counts


def test_tensornet_non_proportional(noisy_kernel, gate_noise):
    # One draw per batch: one outcome for each trajectory.
    outcomes, counts = run_non_proportional(noisy_kernel, gate_noise)
    assert all(count == 1 for count in counts)
    # Only possible outcomes.
    reference = run_ptsbe(noisy_kernel, gate_noise, 20000)
    assert set(outcomes) <= set(reference)
    # Same seed, same outcomes.
    assert run_non_proportional(noisy_kernel, gate_noise)[0] == outcomes


def test_tensornet_non_proportional_shots_per_qubit_batch(
        noisy_kernel, gate_noise):
    # Two batches, three draws each: 3, 6 or 9 outcomes.
    _, counts = run_non_proportional(noisy_kernel,
                                     gate_noise,
                                     qubit_batch_sizes=2,
                                     shots_per_qubit_batch=3)
    assert all(count in (3, 6, 9) for count in counts)
    assert any(count > 3 for count in counts)


@pytest.fixture
def ghz_and_ry_trajectories():
    # Seven qubits in a GHZ state and one rotated qubit: four outcomes, with
    # known probabilities for every trajectory.
    @cudaq.kernel(disable_quantum_optimization=True)
    def ghz_and_ry():
        q = cudaq.qvector(8)
        h(q[0])
        for i in range(6):
            x.ctrl(q[i], q[i + 1])
        ry(0.7, q[7])
        mz(q)

    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("h", cudaq.DepolarizationChannel(0.1))
    noise.add_all_qubit_channel("ry", cudaq.DepolarizationChannel(0.1))

    def trajectories(**kwargs):
        cudaq.set_random_seed(SEED)
        result = cudaq.ptsbe.sample(ghz_and_ry,
                                    noise_model=noise,
                                    shots_count=300,
                                    max_trajectories=50,
                                    return_execution_data=True,
                                    **kwargs)
        return result.ptsbe_execution_data.trajectories

    return trajectories


# Probabilities of the outcomes of `ghz_and_ry`.
GHZ_AND_RY_PROBABILITIES = [0.5 * np.cos(0.35)**2, 0.5 * np.sin(0.35)**2]


def test_tensornet_non_proportional_probabilities(ghz_and_ry_trajectories):
    seen = set()
    for trajectory in ghz_and_ry_trajectories(proportional=False,
                                              qubit_batch_sizes=3,
                                              shots_per_qubit_batch=10):
        probabilities = trajectory.measurement_probabilities
        assert set(probabilities) == set(trajectory.measurement_counts)
        for probability in probabilities.values():
            assert min(
                abs(probability - p) for p in GHZ_AND_RY_PROBABILITIES) < 1e-6
        seen.update(probabilities)
    assert len(seen) == 4
    # Not filled for proportional sampling.
    for trajectory in ghz_and_ry_trajectories(qubit_batch_sizes=3):
        assert not trajectory.measurement_probabilities


def test_tensornet_last_qubit_batch_threshold(ghz_and_ry_trajectories):
    # One batch: all four outcomes, once each.
    for trajectory in ghz_and_ry_trajectories(proportional=False,
                                              qubit_batch_sizes=8,
                                              last_qubit_batch_threshold=1e-9):
        probabilities = trajectory.measurement_probabilities
        assert sorted(probabilities.values()) == pytest.approx(sorted(
            2 * GHZ_AND_RY_PROBABILITIES),
                                                               abs=1e-6)
        assert set(trajectory.measurement_counts.values()) == {1}
    # The last batch holds the rotated qubit, whose less likely value has a
    # probability of about 0.12 within the batch.
    for trajectory in ghz_and_ry_trajectories(proportional=False,
                                              qubit_batch_sizes=3,
                                              shots_per_qubit_batch=10,
                                              last_qubit_batch_threshold=0.2):
        probabilities = trajectory.measurement_probabilities
        assert len(probabilities) == 2
        assert list(probabilities.values()) == pytest.approx(
            2 * [GHZ_AND_RY_PROBABILITIES[0]], abs=1e-6)


@pytest.mark.parametrize("option", ["fp64", "fp32"])
def test_tensornet_last_qubit_batch_threshold_zero(option):
    # The circuit undoes itself and the errors do nothing, so there is one
    # outcome. Rounding leaves tiny probabilities for some of the others.
    @cudaq.kernel(disable_quantum_optimization=True)
    def identity():
        q = cudaq.qvector(10)
        z(q[0])
        for i in range(10):
            rx(0.37, q[i])
            ry(1.1, q[i])
        for i in range(9):
            x.ctrl(q[i], q[i + 1])
        for i in range(8, -1, -1):
            x.ctrl(q[i], q[i + 1])
        for i in range(10):
            ry(-1.1, q[i])
            rx(-0.37, q[i])
        mz(q)

    cudaq.set_target("tensornet", option=option)
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("z", cudaq.PhaseFlipChannel(0.3))
    result = cudaq.ptsbe.sample(identity,
                                noise_model=noise,
                                shots_count=100,
                                proportional=False,
                                qubit_batch_sizes=10,
                                last_qubit_batch_threshold=0,
                                return_execution_data=True)
    trajectories = result.ptsbe_execution_data.trajectories
    assert len(trajectories) == 2
    for trajectory in trajectories:
        assert list(trajectory.measurement_probabilities) == ["0" * 10]


def test_tensornet_last_qubit_batch_threshold_drops_all(gate_noise):

    @cudaq.kernel
    def uniform():
        q = cudaq.qvector(2)
        h(q)
        mz(q)

    # Both values of the last qubit have probability 0.5, below the threshold,
    # so nothing is returned.
    result = cudaq.ptsbe.sample(uniform,
                                noise_model=gate_noise,
                                shots_count=100,
                                proportional=False,
                                qubit_batch_sizes=1,
                                last_qubit_batch_threshold=0.6,
                                return_execution_data=True)
    assert len(result) == 0
    for trajectory in result.ptsbe_execution_data.trajectories:
        assert not trajectory.measurement_counts
        assert not trajectory.measurement_probabilities
    with pytest.raises(RuntimeError, match="No results"):
        result.most_probable()


def test_tensornet_non_proportional_async(noisy_kernel, gate_noise):
    result = cudaq.ptsbe.sample_async(noisy_kernel,
                                      noise_model=gate_noise,
                                      shots_count=200,
                                      max_trajectories=50,
                                      proportional=False,
                                      return_execution_data=True).get()
    # One outcome for each trajectory.
    trajectories = result.ptsbe_execution_data.trajectories
    assert len(trajectories) > 1
    assert sum(result.count(bits) for bits in result) == len(trajectories)


def test_tensornet_non_proportional_needs_batch_sampler(monkeypatch,
                                                        noisy_kernel,
                                                        gate_noise):
    monkeypatch.setenv("CUDAQ_PTSBE_FORCE_GENERIC", "1")
    with pytest.raises(RuntimeError, match="not supported on this target"):
        run_non_proportional(noisy_kernel, gate_noise)


@pytest.mark.skipif(not cudaq.has_target("tensornet-mps"),
                    reason="tensornet-mps target not available")
def test_tensornet_mps_non_proportional_not_supported(noisy_kernel, gate_noise):
    cudaq.set_target("tensornet-mps")
    with pytest.raises(RuntimeError, match="not supported on this target"):
        run_non_proportional(noisy_kernel, gate_noise)


@pytest.mark.parametrize("batch_size", [None, 3])
@pytest.mark.parametrize("min_shots", ["1", "1000000"])
def test_tensornet_own_sampler_min_shots(monkeypatch, noisy_kernel, gate_noise,
                                         batch_size, min_shots):
    # All trajectories with their own sampler, or all sharing one.
    shots = 20000
    reference = run_ptsbe(noisy_kernel, gate_noise, shots)
    monkeypatch.setenv("CUDAQ_TENSORNET_PTSBE_OWN_SAMPLER_MIN_SHOTS", min_shots)
    counts = run_ptsbe(noisy_kernel,
                       gate_noise,
                       shots,
                       qubit_batch_sizes=batch_size)
    assert total_variation_distance(counts, reference) < 0.05


@pytest.fixture
def merge_cases_kernel():

    # Kept as written, so that each error follows the gate before it.
    @cudaq.kernel(disable_quantum_optimization=True)
    def merge_cases():
        q = cudaq.qvector(4)
        # No gate before the error: a separate tensor.
        cudaq.apply_noise(cudaq.XError, 0.2, q[0])
        ry(0.4, q[0])
        ry(0.9, q[1])
        ry(1.3, q[2])
        ry(0.6, q[3])
        # On two different gates: a separate tensor.
        cudaq.apply_noise(cudaq.Depolarization2, 0.3, q[0], q[1])
        ry.ctrl(0.8, q[1], q[2])
        # Two one-qubit errors merged into the same two-qubit gate.
        cudaq.apply_noise(cudaq.YError, 0.3, q[2])
        cudaq.apply_noise(cudaq.XError, 0.3, q[1])
        ry.ctrl(1.1, q[2], q[3])
        # Merged, with the qubits in the other order than the gate.
        cudaq.apply_noise(cudaq.Depolarization2, 0.3, q[3], q[2])
        # A gate with two controls is not merged into: a separate tensor.
        x.ctrl(q[0], q[1], q[2])
        cudaq.apply_noise(cudaq.ZError, 0.3, q[2])
        ry(0.5, q[2])
        mz(q)

    return merge_cases


def run_merge_cases(kernel, shots, **kwargs):
    cudaq.set_random_seed(SEED)
    result = cudaq.ptsbe.sample(kernel,
                                shots_count=shots,
                                max_trajectories=100,
                                **kwargs)
    return {bits: result.count(bits) for bits in result}


@pytest.mark.parametrize("option", ["fp64", "fp32"])
def test_tensornet_merged_errors_match_generic(monkeypatch, merge_cases_kernel,
                                               option):
    # With the same seed, the shared sampler (errors merged into gates) gives
    # the same counts as the generic path (each error applied as a gate).
    cudaq.set_target("tensornet", option=option)
    monkeypatch.setenv("CUDAQ_TENSORNET_PTSBE_OWN_SAMPLER_MIN_SHOTS", "1000000")
    merged = run_merge_cases(merge_cases_kernel, 2000)
    monkeypatch.setenv("CUDAQ_PTSBE_FORCE_GENERIC", "1")
    generic = run_merge_cases(merge_cases_kernel, 2000)
    assert sum(merged.values()) == 2000
    assert len(merged) > 2
    assert merged == generic


@pytest.mark.parametrize(
    "controlled_rank,tensors",
    [
        # The 8 gates, and the 3 errors that are not merged.
        ("1", "11 tensors, 5 updatable"),
        # The error after the gate with two controls is merged too.
        ("2", "10 tensors, 5 updatable"),
    ])
def test_tensornet_merged_errors_tensors(controlled_rank, tensors):
    # The shared sampler logs its tensors. The log level is read once per
    # process, so the test above is run again in a new process.
    env = dict(os.environ,
               CUDAQ_LOG_LEVEL="info",
               CUDAQ_TENSORNET_CONTROLLED_RANK=controlled_rank)
    test = f"{__file__}::test_tensornet_merged_errors_match_generic[fp64]"
    result = subprocess.run([
        sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider",
        "--no-header", test
    ],
                            capture_output=True,
                            text=True,
                            env=env)
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    # One sampler for all the trajectories.
    assert result.stdout.count("PTSBE shared sampler: ") == 1
    assert f"PTSBE shared sampler: {tensors}." in result.stdout


def test_tensornet_merged_errors_match_own_sampler(monkeypatch,
                                                   merge_cases_kernel):
    # Same check with qubit batches. A trajectory with its own sampler has
    # each error applied as a gate.
    monkeypatch.setenv("CUDAQ_TENSORNET_PTSBE_OWN_SAMPLER_MIN_SHOTS", "1000000")
    merged = run_merge_cases(merge_cases_kernel, 2000, qubit_batch_sizes=2)
    monkeypatch.setenv("CUDAQ_TENSORNET_PTSBE_OWN_SAMPLER_MIN_SHOTS", "1")
    own = run_merge_cases(merge_cases_kernel, 2000, qubit_batch_sizes=2)
    assert sum(merged.values()) == 2000
    assert merged == own


def test_tensornet_merged_errors_match_density_matrix(monkeypatch,
                                                      merge_cases_kernel):
    shots = 20000
    monkeypatch.setenv("CUDAQ_TENSORNET_PTSBE_OWN_SAMPLER_MIN_SHOTS", "1000000")
    counts = run_merge_cases(merge_cases_kernel, shots)
    cudaq.set_target("density-matrix-cpu")
    reference = run_merge_cases(merge_cases_kernel, shots)
    assert total_variation_distance(counts, reference) < 0.05


@pytest.mark.parametrize("min_shots", ["0", "-1", "abc"])
def test_tensornet_own_sampler_min_shots_invalid(monkeypatch, noisy_kernel,
                                                 gate_noise, min_shots):
    monkeypatch.setenv("CUDAQ_TENSORNET_PTSBE_OWN_SAMPLER_MIN_SHOTS", min_shots)
    with pytest.raises(RuntimeError,
                       match="CUDAQ_TENSORNET_PTSBE_OWN_SAMPLER_MIN_SHOTS"):
        run_ptsbe(noisy_kernel, gate_noise, 100)


def test_tensornet_execution_data(noisy_kernel, gate_noise):
    result = cudaq.ptsbe.sample(noisy_kernel,
                                noise_model=gate_noise,
                                shots_count=1000,
                                max_trajectories=50,
                                return_execution_data=True)
    assert result.has_execution_data()
    trajectories = result.ptsbe_execution_data.trajectories
    assert 1 < len(trajectories) <= 50
    assert sum(trajectory.num_shots for trajectory in trajectories) == 1000


def test_tensornet_sequential_data(depol_noise, bell_kernel):
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=depol_noise,
                                shots_count=20,
                                include_sequential_data=True)
    sequential = result.get_sequential_data()
    assert len(sequential) == 20
    assert all(len(bits) == 2 for bits in sequential)


def test_tensornet_sequential_data_non_proportional(depol_noise, bell_kernel):
    # As many entries as counts, not as shots.
    result = cudaq.ptsbe.sample(bell_kernel,
                                noise_model=depol_noise,
                                shots_count=1000,
                                include_sequential_data=True,
                                proportional=False)
    sequential = result.get_sequential_data()
    total = sum(result.count(bits) for bits in result)
    assert 0 < total < 1000
    assert len(sequential) == total
    assert all(sequential.count(bits) == result.count(bits) for bits in result)


def test_tensornet_mid_circuit_measurement_rejected(depol_noise, mcm_kernel):
    with pytest.raises(RuntimeError):
        cudaq.ptsbe.sample(mcm_kernel, noise_model=depol_noise, shots_count=10)
