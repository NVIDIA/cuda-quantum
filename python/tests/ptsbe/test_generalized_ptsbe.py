# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import numpy as np
import pytest
import cudaq


def _distribution(result):
    total = sum(result.count(bs) for bs in result)
    return {bs: result.count(bs) / total for bs in result}


def _tvd(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def _available_walker_targets():
    targets = ["qpp-cpu"]
    if cudaq.num_available_gpus() > 0:
        targets.append("nvidia")
    return targets


WALKER_TARGETS = _available_walker_targets()


@pytest.fixture(autouse=True)
def _restore_target():
    yield
    cudaq.reset_target()


@pytest.mark.parametrize("target", WALKER_TARGETS)
def test_amplitude_and_phase_damping_match_density_matrix(target):

    @cudaq.kernel
    def circuit():
        q = cudaq.qvector(2)
        h(q[0])
        x.ctrl(q[0], q[1])
        ry(0.7, q[0])
        rz(0.5, q[1])
        x.ctrl(q[1], q[0])
        mz(q)

    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("ry", cudaq.AmplitudeDampingChannel(0.25))
    noise.add_all_qubit_channel("rz", cudaq.PhaseDamping(0.3))
    noise.add_all_qubit_channel("h", cudaq.AmplitudeDampingChannel(0.15))

    shots = 8000
    cudaq.set_random_seed(2026)
    cudaq.set_target("density-matrix-cpu")
    ref = _distribution(
        cudaq.sample(circuit, noise_model=noise, shots_count=shots))

    cudaq.set_target(target)
    cudaq.set_random_seed(2026)
    res = cudaq.ptsbe.sample(circuit,
                             noise_model=noise,
                             shots_count=shots,
                             return_execution_data=True)
    assert sum(res.count(bs) for bs in res) == shots
    assert _tvd(_distribution(res), ref) < 0.035

    for traj in res.ptsbe_execution_data.trajectories:
        for sel in traj.kraus_selections:
            assert not sel.is_residual


@pytest.mark.parametrize("target", WALKER_TARGETS)
def test_asymmetric_two_qubit_general_kraus_matches_density_matrix(target):
    # Amplitude damping on MSB (first qubit) x Identity on LSB (second qubit).
    gamma = 0.45
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]],
                  dtype=np.complex128)
    k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
    eye = np.eye(2, dtype=np.complex128)
    op0 = np.kron(k0, eye)
    op1 = np.kron(k1, eye)

    class AsymAD2(cudaq.KrausChannel):
        num_parameters = 0
        num_targets = 2

        def __init__(self, params=None):
            super().__init__(
                [cudaq.KrausOperator(op0),
                 cudaq.KrausOperator(op1)])

    # 1. Inline apply_noise on non-adjacent descending wires (q[2], q[0]).
    @cudaq.kernel
    def apply_noise_kernel():
        q = cudaq.qvector(3)
        x(q[0])
        x(q[1])
        x(q[2])
        cudaq.apply_noise(AsymAD2, q[2], q[0])
        mz(q)

    # 2. Gate-attached noise on controlled gate x.ctrl(q[2], q[0]).
    @cudaq.kernel
    def controlled_gate_kernel():
        q = cudaq.qvector(3)
        x(q[2])
        x.ctrl(q[2], q[0])
        mz(q)

    shots = 5000
    noise_apply = cudaq.NoiseModel()
    noise_apply.register_channel(AsymAD2)

    noise_ctrl = cudaq.NoiseModel()
    noise_ctrl.add_all_qubit_channel(
        "x",
        cudaq.KrausChannel([cudaq.KrausOperator(op0),
                            cudaq.KrausOperator(op1)]),
        num_controls=1)

    for kernel, nm in [(apply_noise_kernel, noise_apply),
                       (controlled_gate_kernel, noise_ctrl)]:
        cudaq.set_target("density-matrix-cpu")
        cudaq.set_random_seed(42)
        ref = _distribution(
            cudaq.sample(kernel, noise_model=nm, shots_count=shots))

        cudaq.set_target(target)
        cudaq.set_random_seed(42)
        res = cudaq.ptsbe.sample(kernel, noise_model=nm, shots_count=shots)
        assert _tvd(_distribution(res), ref) < 0.035


@pytest.mark.parametrize("target", WALKER_TARGETS)
def test_terminal_mz_general_noise_matches_density_matrix(target):

    @cudaq.kernel
    def kernel():
        q = cudaq.qvector(2)
        x(q[0])
        h(q[1])
        mz(q)

    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("mz", cudaq.AmplitudeDampingChannel(0.35))

    shots = 5000
    cudaq.set_target("density-matrix-cpu")
    cudaq.set_random_seed(17)
    ref = _distribution(
        cudaq.sample(kernel, noise_model=noise, shots_count=shots))

    cudaq.set_target(target)
    cudaq.set_random_seed(17)
    res = cudaq.ptsbe.sample(kernel, noise_model=noise, shots_count=shots)
    assert _tvd(_distribution(res), ref) < 0.035


@pytest.mark.parametrize("target", WALKER_TARGETS)
def test_syndrome_loop_with_mcm_reset_and_noise_matches_run(target):

    @cudaq.kernel
    def syndrome_sample():
        data = cudaq.qvector(2)
        anc = cudaq.qubit()
        x(data[0])
        for _ in range(2):
            x.ctrl(data[0], anc)
            x.ctrl(data[1], anc)
            mz(anc)
            reset(anc)
        mz(data)

    @cudaq.kernel
    def syndrome_run() -> list[bool]:
        data = cudaq.qvector(2)
        anc = cudaq.qubit()
        x(data[0])
        out = [False, False, False, False]
        for r in range(2):
            x.ctrl(data[0], anc)
            x.ctrl(data[1], anc)
            out[r] = mz(anc)
            reset(anc)
        out[2] = mz(data[0])
        out[3] = mz(data[1])
        return out

    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("x", cudaq.AmplitudeDampingChannel(0.1))
    noise.add_all_qubit_channel("mz", cudaq.BitFlipChannel(0.05))

    shots = 4000
    # `qpp-cpu` ignores `noise_model` in `cudaq.run`, so compute the noisy
    # `cudaq.run` reference on `density-matrix-cpu` (portable across CPU/GPU).
    cudaq.set_target("density-matrix-cpu")
    cudaq.set_random_seed(321)
    run_results = cudaq.run(syndrome_run, noise_model=noise, shots_count=shots)
    cudaq.set_target(target)
    ref_counts = {}
    for bits in run_results:
        bs = "".join("1" if b else "0" for b in bits)
        ref_counts[bs] = ref_counts.get(bs, 0) + 1
    ref = {bs: c / shots for bs, c in ref_counts.items()}

    cudaq.set_random_seed(321)
    ptsbe_res = cudaq.ptsbe.sample(syndrome_sample,
                                   noise_model=noise,
                                   shots_count=shots,
                                   explicit_measurements=True,
                                   return_execution_data=True)
    assert sum(ptsbe_res.count(bs) for bs in ptsbe_res) == shots
    assert len(ptsbe_res.get_sequential_data()) == shots
    assert _tvd(_distribution(ptsbe_res), ref) < 0.045

    for traj in ptsbe_res.ptsbe_execution_data.trajectories:
        assert len(traj.measurement_outcomes) == 2
        assert len(traj.branch_probabilities) == 2
        assert all(0.0 < p <= 1.0 + 1e-6 for p in traj.branch_probabilities)


@pytest.mark.parametrize("target", WALKER_TARGETS)
def test_uniform_shot_allocation_reweighting_recovers_distribution(target):

    @cudaq.kernel
    def kernel():
        q = cudaq.qvector(2)
        h(q[0])
        x.ctrl(q[0], q[1])
        ry(0.8, q[0])
        mz(q)

    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("ry", cudaq.AmplitudeDampingChannel(0.3))
    noise.add_all_qubit_channel("h", cudaq.PhaseDamping(0.2))

    shots = 4000
    cudaq.set_target("density-matrix-cpu")
    cudaq.set_random_seed(11)
    ref = _distribution(
        cudaq.sample(kernel, noise_model=noise, shots_count=shots))

    cudaq.set_target(target)
    cudaq.set_random_seed(11)
    alloc = cudaq.ptsbe.ShotAllocationStrategy(
        cudaq.ptsbe.ShotAllocationType.UNIFORM)
    res = cudaq.ptsbe.sample(kernel,
                             noise_model=noise,
                             shots_count=shots,
                             shot_allocation=alloc,
                             return_execution_data=True)
    trajs = res.ptsbe_execution_data.trajectories
    assert len(trajs) >= 2
    assert pytest.approx(sum(t.estimated_probability for t in trajs),
                         abs=1e-9) == 1.0

    # Reweight each trajectory's empirical counts by estimated_probability.
    reweighted = {}
    for t in trajs:
        if t.num_shots == 0:
            continue
        for bs, cnt in t.measurement_counts.items():
            reweighted[bs] = reweighted.get(
                bs, 0.0) + t.estimated_probability * (cnt / t.num_shots)
    assert _tvd(reweighted, ref) < 0.04


@pytest.mark.parametrize("target", ["density-matrix-cpu", "stim", "tensornet"])
def test_unsupported_targets_raise_clear_error(target):

    @cudaq.kernel
    def reset_kernel():
        q = cudaq.qubit()
        x(q)
        reset(q)
        mz(q)

    @cudaq.kernel
    def mcm_kernel():
        q = cudaq.qubit()
        h(q)
        mz(q)
        h(q)
        mz(q)

    @cudaq.kernel
    def ad_kernel():
        q = cudaq.qubit()
        x(q)
        mz(q)

    try:
        cudaq.set_target(target)
    except RuntimeError:
        pytest.skip(f"Target {target} not available")

    msg = "PTSBE does not support mid-circuit measurement, reset or general noise"
    with pytest.raises(RuntimeError, match=msg):
        cudaq.ptsbe.sample(reset_kernel, shots_count=10)
    with pytest.raises(RuntimeError, match=msg):
        cudaq.ptsbe.sample(mcm_kernel,
                           shots_count=10,
                           explicit_measurements=True)
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("x", cudaq.AmplitudeDampingChannel(0.1))
    with pytest.raises(RuntimeError, match=msg):
        cudaq.ptsbe.sample(ad_kernel, noise_model=noise, shots_count=10)


def test_asymmetric_two_qubit_controlled_unitary_cross_path_matches_dm():
    """Asymmetric 2Q unitary noise on x.ctrl matches density-matrix-cpu on the
    walker path across all walker targets (and on the nvidia fast path)."""
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    asym_unitary = cudaq.KrausChannel(
        [np.sqrt(0.5) * np.kron(I, I),
         np.sqrt(0.5) * np.kron(X, I)])

    @cudaq.kernel
    def fast_kernel():
        q = cudaq.qvector(2)
        x.ctrl(q[0], q[1])
        mz(q)

    @cudaq.kernel
    def walker_kernel():
        q = cudaq.qvector(2)
        x.ctrl(q[0], q[1])
        a = cudaq.qubit()
        h(a)
        reset(a)
        mz(q)
        mz(a)

    noise = cudaq.NoiseModel()
    noise.add_channel("x", [0, 1], asym_unitary)

    shots = 4000
    cudaq.set_target("density-matrix-cpu")
    cudaq.set_random_seed(42)
    dm_dist = _distribution(
        cudaq.sample(fast_kernel, noise_model=noise, shots_count=shots))
    # X⊗I flips control qubit q[0] (MSB) -> {'00': 0.5, '10': 0.5}.
    assert dm_dist.get("01", 0.0) == 0.0
    assert dm_dist.get("11", 0.0) == 0.0

    for target in WALKER_TARGETS:
        cudaq.set_target(target)
        cudaq.set_random_seed(42)
        w_res = cudaq.ptsbe.sample(walker_kernel,
                                   noise_model=noise,
                                   shots_count=shots)
        w_marginal = {}
        for bs, cnt in w_res.items():
            assert bs[2] == "0"
            w_marginal[bs[:2]] = w_marginal.get(bs[:2], 0.0) + cnt / shots
        assert _tvd(w_marginal, dm_dist) < 0.04

        # Note: The untouched fast path stores controlled-gate noise qubits as
        # [targets..., controls...] for cuStateVec's LSB custom-op convention,
        # which has a pre-existing swap on qpp-cpu; the walker rotates back to
        # MSB order so both nvidia and qpp-cpu match density-matrix-cpu.
        if target == "nvidia":
            cudaq.set_random_seed(42)
            f_res = cudaq.ptsbe.sample(fast_kernel,
                                       noise_model=noise,
                                       shots_count=shots)
            assert _tvd(_distribution(f_res), dm_dist) < 0.04


@pytest.mark.parametrize("target", WALKER_TARGETS)
def test_asymmetric_two_qubit_apply_noise_unitary_matches_dm(target):
    """Explicit 2Q unitary apply_noise matches density-matrix-cpu on the walker
    path across all walker targets."""
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)

    class AsymTwoQubitUnitary(cudaq.KrausChannel):
        num_parameters = 0
        num_targets = 2

        def __init__(self, params=None):
            super().__init__([
                cudaq.KrausOperator(np.sqrt(0.5) * np.kron(I, I)),
                cudaq.KrausOperator(np.sqrt(0.5) * np.kron(X, I)),
            ])

    @cudaq.kernel
    def dm_kernel():
        q = cudaq.qvector(2)
        cudaq.apply_noise(AsymTwoQubitUnitary, q[0], q[1])
        mz(q)

    @cudaq.kernel
    def walker_kernel():
        q = cudaq.qvector(2)
        cudaq.apply_noise(AsymTwoQubitUnitary, q[0], q[1])
        a = cudaq.qubit()
        h(a)
        reset(a)
        mz(q)
        mz(a)

    noise = cudaq.NoiseModel()
    noise.register_channel(AsymTwoQubitUnitary)
    shots = 4000
    cudaq.set_target("density-matrix-cpu")
    cudaq.set_random_seed(42)
    dm_dist = _distribution(
        cudaq.sample(dm_kernel, noise_model=noise, shots_count=shots))
    assert dm_dist.get("01", 0.0) == 0.0

    cudaq.set_target(target)
    cudaq.set_random_seed(42)
    w_res = cudaq.ptsbe.sample(walker_kernel,
                               noise_model=noise,
                               shots_count=shots)
    w_marginal = {}
    for bs, cnt in w_res.items():
        assert bs[2] == "0"
        w_marginal[bs[:2]] = w_marginal.get(bs[:2], 0.0) + cnt / shots
    assert _tvd(w_marginal, dm_dist) < 0.04
