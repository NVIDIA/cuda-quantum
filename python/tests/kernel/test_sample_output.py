# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import pytest

import cudaq

# `cudaq.sample` of a kernel that declares its output as `list[bool]`. The
# kernel measures and logs the bits it wants counted. The bits are in the order
# of the `log_output` calls, and nothing is implicit: no register, no added
# measurement.


def test_bits_are_in_log_order():

    @cudaq.kernel(output=list[bool])
    def reversed_bits():
        q = cudaq.qvector(3)
        x(q[0])
        b0 = mz(q[0])
        b1 = mz(q[1])
        b2 = mz(q[2])
        cudaq.log_output([bool(b2), bool(b1), bool(b0)])

    result = cudaq.sample(reversed_bits, shots_count=50)
    assert result.get_total_shots() == 50
    assert dict(result.items()) == {"001": 50}


def test_arguments_and_unlogged_qubits():

    @cudaq.kernel(output=list[bool])
    def chosen(flip: bool):
        q = cudaq.qvector(2)
        if flip:
            x(q[1])
        b = mz(q[1])
        a = mz(q[0])
        cudaq.log_output([bool(b)])

    assert dict(cudaq.sample(chosen, True, shots_count=20).items()) == {"1": 20}
    assert dict(cudaq.sample(chosen, False, shots_count=20).items()) == {
        "0": 20
    }


def test_superposition_counts():

    @cudaq.kernel(output=list[bool])
    def bell():
        q = cudaq.qvector(2)
        h(q[0])
        x.ctrl(q[0], q[1])
        a = mz(q[0])
        b = mz(q[1])
        cudaq.log_output([bool(a), bool(b)])

    result = cudaq.sample(bell, shots_count=400)
    counts = dict(result.items())
    assert set(counts) <= {"00", "11"}
    assert sum(counts.values()) == 400


def test_broadcast():

    @cudaq.kernel(output=list[bool])
    def chosen(flip: bool):
        q = cudaq.qubit()
        if flip:
            x(q)
        cudaq.log_output([bool(mz(q))])

    results = cudaq.sample(chosen, [True, False], shots_count=10)
    assert [dict(r.items()) for r in results] == [{"1": 10}, {"0": 10}]


def test_explicit_measurements_rejected():

    @cudaq.kernel(output=list[bool])
    def k():
        q = cudaq.qubit()
        cudaq.log_output([bool(mz(q))])

    with pytest.raises(RuntimeError, match="explicit_measurements"):
        cudaq.sample(k, explicit_measurements=True)


def test_output_must_be_bits():

    @cudaq.kernel(output=int)
    def k():
        q = cudaq.qubit()
        cudaq.log_output(int(mz(q)))

    with pytest.raises(RuntimeError, match="list\\[bool\\]"):
        cudaq.sample(k)


def test_wrong_argument_count():

    @cudaq.kernel(output=list[bool])
    def k(n: int):
        q = cudaq.qubit()
        cudaq.log_output([bool(mz(q))])

    with pytest.raises(RuntimeError, match="Invalid number of arguments"):
        cudaq.sample(k)


def test_sample_async():

    @cudaq.kernel(output=list[bool])
    def reversed_bits(flip: bool):
        q = cudaq.qvector(2)
        if flip:
            x(q[0])
        b0 = mz(q[0])
        b1 = mz(q[1])
        cudaq.log_output([bool(b1), bool(b0)])

    future = cudaq.sample_async(reversed_bits, True, shots_count=30)
    assert dict(future.get().items()) == {"01": 30}
    future = cudaq.sample_async(reversed_bits, False, shots_count=7, qpu_id=0)
    assert dict(future.get().items()) == {"00": 7}


def test_sample_async_errors():

    @cudaq.kernel(output=list[bool])
    def k():
        q = cudaq.qubit()
        cudaq.log_output([bool(mz(q))])

    with pytest.raises(RuntimeError, match="explicit_measurements"):
        cudaq.sample_async(k, explicit_measurements=True)
    with pytest.raises(ValueError, match="qpu_id"):
        cudaq.sample_async(k, qpu_id=99)
    with pytest.raises(RuntimeError, match="Invalid number of arguments"):
        cudaq.sample_async(k, 1)


def test_reused_qubit_is_counted_per_shot():
    """A qubit that is used after the logged measurement cannot have its
    measurement deferred; the shots must be run one by one. A Bell pair whose
    first qubit is measured and then flipped still gives only 00 and 11: the
    flip must not change the logged bit (deferring would give 01 and 10)."""

    @cudaq.kernel(output=list[bool])
    def bell():
        q = cudaq.qvector(2)
        h(q[0])
        x.ctrl(q[0], q[1])
        b0 = mz(q[0])
        x(q[0])  # q[0] changes after its measurement.
        b1 = mz(q[1])
        cudaq.log_output([bool(b0), bool(b1)])

    counts = dict(cudaq.sample(bell, shots_count=400).items())
    assert set(counts) <= {"00", "11"}
    assert sum(counts.values()) == 400


def test_sample_async_reused_qubit_falls_back():

    @cudaq.kernel(output=list[bool])
    def bell():
        q = cudaq.qvector(2)
        h(q[0])
        x.ctrl(q[0], q[1])
        b0 = mz(q[0])
        x(q[0])
        b1 = mz(q[1])
        cudaq.log_output([bool(b0), bool(b1)])

    counts = dict(cudaq.sample_async(bell, shots_count=400).get().items())
    assert set(counts) <= {"00", "11"}
    assert sum(counts.values()) == 400


def _is_deferred(kernel, *args):
    """Whether `sample` can count the kernel in one execution of it, from the
    final state, rather than by running each shot. A kernel that cannot be
    deferred is still counted correctly, only in time proportional to the
    shots, so a regression in provenance would go unnoticed without this."""
    from cudaq.runtime import sample as sample_module
    return sample_module._sample_state(kernel, args, 10, None, None) is not None


def test_bits_are_sampled_from_the_final_state():

    @cudaq.kernel(output=list[bool])
    def one_bit():
        q = cudaq.qubit()
        x(q)
        cudaq.log_output([bool(mz(q))])

    @cudaq.kernel(output=list[bool])
    def register():
        q = cudaq.qvector(3)
        x(q[0])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    @cudaq.kernel(output=list[bool])
    def scalars():
        q = cudaq.qvector(2)
        b0 = mz(q[0])
        b1 = mz(q[1])
        cudaq.log_output([bool(b1), bool(b0)])

    @cudaq.kernel(output=list[bool])
    def with_argument(angle: float):
        q = cudaq.qubit()
        rx(angle, q)
        cudaq.log_output([bool(mz(q))])

    assert _is_deferred(one_bit)
    assert _is_deferred(register)
    assert _is_deferred(scalars)
    assert _is_deferred(with_argument, 3.14159)


def test_a_reused_qubit_is_not_deferred():

    @cudaq.kernel(output=list[bool])
    def reused():
        q = cudaq.qvector(2)
        b0 = mz(q[0])
        x(q[0])
        b1 = mz(q[1])
        cudaq.log_output([bool(b0), bool(b1)])

    assert not _is_deferred(reused)


def test_noise_is_applied_once_when_deferred():
    """On the density matrix simulator the noise callback runs when a gate is
    applied: once if the kernel is executed once, and once per shot if it is
    run shot by shot."""
    cudaq.set_target("density-matrix-cpu")
    try:
        calls = []

        def rx_noise(qubits, params):
            calls.append(params[0])
            return cudaq.AmplitudeDampingChannel(0.2)

        noise = cudaq.NoiseModel()
        noise.add_channel("rx", rx_noise)

        @cudaq.kernel(output=list[bool])
        def k(angle: float):
            q = cudaq.qubit()
            rx(angle, q)
            cudaq.log_output([bool(mz(q))])

        result = cudaq.sample(k, 3.14159, noise_model=noise, shots_count=200)
        assert result.get_total_shots() == 200
        assert len(calls) == 1
    finally:
        cudaq.reset_target()
