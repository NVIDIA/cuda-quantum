# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

from dataclasses import dataclass

import cudaq
import pytest


@pytest.fixture(autouse=True)
def run_and_clear_registries():
    yield
    cudaq.__clearKernelRegistries()


@cudaq.kernel
def record_from_helper():
    cudaq.record(1, "h")


@cudaq.kernel
def records():
    q = cudaq.qubit()
    h(q)
    record_from_helper()


@cudaq.kernel
def single(n: int):
    cudaq.record(n, "n")


def test_other_apis_reject_record():
    # `record` only has a meaning under `launch`; the other APIs reject a
    # kernel that records, also through a helper.

    @cudaq.kernel
    def plain():
        q = cudaq.qubit()
        h(q)

    @cudaq.kernel
    def records_and_returns() -> int:
        q = cudaq.qubit()
        x(q)
        record_from_helper()
        return 3

    assert len(cudaq.sample(plain, shots_count=10)) > 0
    with pytest.raises(RuntimeError, match="cudaq::launch"):
        cudaq.sample(records, shots_count=10)
    with pytest.raises(RuntimeError, match="cudaq::launch"):
        cudaq.run(records_and_returns, shots_count=2)
    # The local simulator is still usable after rejecting them.
    assert len(cudaq.launch(records).get().records) == 1


def test_launch():

    @cudaq.kernel
    def helper(u: int):
        cudaq.record(u, "helper")

    @cudaq.kernel
    def experiment(theta: float, values: list[float]):
        q = cudaq.qubit()
        x(q)
        bit = mz(q)
        cudaq.record(bit, "readout")
        cudaq.record(theta, "theta")
        cudaq.record(values)
        for i in range(3):
            cudaq.record(i)
        if bit:
            helper(200)
        else:
            cudaq.record(-1, "not taken")

    values = [1.0, 2.0, 3.0]
    handle = cudaq.launch(experiment, 0.5, values)
    # The arguments were copied by `launch`.
    values[0] = 9.0
    result = handle.get()
    result.throw_if_failed()
    assert result.succeeded()
    assert result.status == cudaq.LaunchStatus.succeeded
    assert result.error is None

    # One record per execution of a `record` call, in program order; a branch
    # that does not execute a record produces none.
    records = result.records
    assert len(records) == 7
    assert [r.ordinal for r in records] == list(range(7))
    assert [r.label for r in records
           ] == ["readout", "theta", None, None, None, None, "helper"]
    assert records[0].value is True
    assert records[1].value == 0.5
    assert records[2].value == [1.0, 2.0, 3.0]
    assert [r.value for r in records[3:6]] == [0, 1, 2]
    assert records[6].value == 200

    # `get()` can be called again and returns the same result.
    again = handle.get()
    assert [r.value for r in again.records] == [r.value for r in records]

    # Success with no records.
    @cudaq.kernel
    def nothing(n: int):
        q = cudaq.qubit()

    empty = cudaq.launch(nothing, 1).get()
    assert empty.succeeded() and empty.records == []

    # Launches in flight keep their records separate, in submission order.
    first = cudaq.launch(single, 3)
    second = cudaq.launch(single, 4)
    assert first.get().records[0].value == 3
    assert second.get().records[0].value == 4

    # A dropped handle leaves no state behind.
    cudaq.launch(single, 1)
    assert cudaq.launch(single, 2).get().records[0].value == 2


def test_launch_errors():

    @cudaq.kernel
    def returns() -> int:
        return 1

    with pytest.raises(RuntimeError, match="only supports kernels that return"):
        cudaq.launch(returns)
    with pytest.raises(RuntimeError, match="Invalid number of arguments"):
        cudaq.launch(single)
    # `record` only has a meaning inside a kernel.
    with pytest.raises(RuntimeError, match="cudaq.record"):
        cudaq.record(1)


def test_values():

    @dataclass(slots=True)
    class Pair:
        a: int
        b: float

    @dataclass(slots=True)
    class Flags:
        n: int
        flags: list[bool]

    @cudaq.kernel
    def values(theta: float):
        q = cudaq.qubit()
        x(q)
        bit = mz(q)
        cudaq.record((bit, theta), "summary")
        cudaq.record(((1, 2.5), False), "nested")
        cudaq.record(Pair(7, -0.25), "pair")
        cudaq.record(Flags(2, [True, False]), "flags")
        cudaq.record(0.1, "exact")
        cudaq.record(-9223372036854775807 - 1, "min")

    result = cudaq.launch(values, 0.5).get()
    result.throw_if_failed()
    assert [r.value for r in result.records] == [
        (True, 0.5),
        ((1, 2.5), False),
        # A dataclass is a tuple of its fields.
        (7, -0.25),
        (2, [True, False]),
        0.1,
        -9223372036854775808,
    ]


def test_sequences():

    @cudaq.kernel
    def dynamic(n: int, flags: list[bool], fs: list[float]):
        ints = [i * i for i in range(n)]
        cudaq.record(ints, "ints")
        # The recorded values are copied at the call: later changes do not
        # alter them.
        if n > 0:
            ints[0] = 100
        cudaq.record(ints, "mutated")
        cudaq.record(flags, "flags")
        cudaq.record(fs, "floats")

    flags = [True, False, True]
    fs = [0.1, 0.25]
    handle = cudaq.launch(dynamic, 4, flags, fs)
    flags.clear()
    fs.clear()
    result = handle.get()
    result.throw_if_failed()
    assert [r.value for r in result.records] == [
        [0, 1, 4, 9],
        [100, 1, 4, 9],
        [True, False, True],
        [0.1, 0.25],
    ]

    # Empty sequences.
    result = cudaq.launch(dynamic, 0, [], []).get()
    result.throw_if_failed()
    assert [r.value for r in result.records] == [[], [], [], []]

    # Measurements recorded as a sequence of Booleans.
    @cudaq.kernel
    def measured():
        q = cudaq.qvector(2)
        x(q)
        cudaq.record(mz(q))

    # The result owns its values after the handle is gone.
    handle = cudaq.launch(measured)
    kept = handle.get()
    del handle
    assert kept.records[0].value == [True, True]


def test_execution_failure():

    # The first two records are complete before the failure, which is the
    # simulator running out of memory.
    @cudaq.kernel
    def fails_after_records(n: int):
        a = cudaq.qvector(2)
        h(a)
        first = mz(a[0])
        cudaq.record(first, "first")
        cudaq.record(1, "second")
        for i in range(n):
            b = cudaq.qvector(70)
            h(b)
            m = mz(b)
        cudaq.record(2, "third")

    failed = cudaq.launch(fails_after_records, 1).get()
    assert failed.status == cudaq.LaunchStatus.failed
    assert not failed.succeeded()
    assert failed.error
    # The complete records before the failure are kept, and the failure is
    # not mistaken for success.
    assert [r.label for r in failed.records] == ["first", "second"]
    with pytest.raises(RuntimeError):
        failed.throw_if_failed()

    # The next launch is independent of the failure.
    assert cudaq.launch(single, 7).get().records[0].value == 7


def test_positions():

    # A record copies its value at the call, so later changes do not alter it.
    @cudaq.kernel
    def mutation(n: int):
        x = n
        cudaq.record(x, "before")
        x = x + 1
        cudaq.record(x, "after")
        x *= 10
        cudaq.record(x, "last")
        v = [1.0, 2.0, 3.0]
        cudaq.record(v, "v0")
        v[0] = -1.0
        cudaq.record(v, "v1")
        for i in range(3):
            v[i] = 0.0
        cudaq.record(v, "v2")

    result = cudaq.launch(mutation, 5).get()
    result.throw_if_failed()
    assert [r.value for r in result.records
           ] == [5, 6, 60, [1.0, 2.0, 3.0], [-1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]

    @cudaq.kernel
    def record_iteration(i: int, flag: bool):
        if flag:
            cudaq.record(i, "flagged")
        cudaq.record(i * i, "square")

    # A helper called from loops and branches records once per call.
    @cudaq.kernel
    def callers(n: int):
        q = cudaq.qubit()
        for i in range(n):
            x(q)
            m = mz(q)
            record_iteration(i, m)
        record_iteration(100, True)

    result = cudaq.launch(callers, 4).get()
    result.throw_if_failed()
    # The qubit alternates 1, 0, 1, ... between the measurements.
    assert [(r.label, r.value) for r in result.records] == [
        ("flagged", 0),
        ("square", 0),
        ("square", 1),
        ("flagged", 2),
        ("square", 4),
        ("square", 9),
        ("flagged", 100),
        ("square", 10000),
    ]

    # A record under a condition that depends on a measurement.
    @cudaq.kernel
    def conditional():
        q = cudaq.qubit()
        x(q)
        if mz(q):
            cudaq.record(1, "taken")
            x(q)
        else:
            cudaq.record(0, "not taken")
        cudaq.record(mz(q), "final")

    result = cudaq.launch(conditional).get()
    result.throw_if_failed()
    # The branch flipped the qubit back.
    assert [(r.label, r.value) for r in result.records] == [("taken", 1),
                                                            ("final", False)]


def test_bell():

    # Records between measurements and gates preserve the correlation.
    @cudaq.kernel
    def bell(shots: int):
        q = cudaq.qvector(2)
        for shot in range(shots):
            h(q[0])
            x.ctrl(q[0], q[1])
            a = mz(q[0])
            cudaq.record(a, "a")
            x(q[1])
            b = mz(q[1])
            cudaq.record(b, "b")
            cudaq.record(mz(q[0]), "a again")
            reset(q[0])
            reset(q[1])

    shots = 40
    result = cudaq.launch(bell, shots).get()
    result.throw_if_failed()
    assert len(result.records) == 3 * shots
    ones = 0
    for shot in range(shots):
        a, b, again = result.records[3 * shot:3 * shot + 3]
        assert (a.label, b.label, again.label) == ("a", "b", "a again")
        # The partner was flipped between the first two measurements.
        assert a.value != b.value
        assert again.value == a.value
        ones += a.value
    assert 0 < ones < shots


def test_record_errors():
    with pytest.raises(RuntimeError, match="cannot record a qubit"):

        @cudaq.kernel
        def record_qubit():
            q = cudaq.qubit()
            cudaq.record(q)

        cudaq.launch(record_qubit)

    with pytest.raises(RuntimeError, match="cannot record a qubit"):

        @cudaq.kernel
        def record_qvector():
            q = cudaq.qvector(2)
            cudaq.record(q)

        cudaq.launch(record_qvector)

    with pytest.raises(RuntimeError, match="this type cannot be recorded"):

        @cudaq.kernel
        def record_list_of_lists():
            cudaq.record([[1, 2], [3]])

        cudaq.launch(record_list_of_lists)

    with pytest.raises(RuntimeError, match="this type cannot be recorded"):

        @cudaq.kernel
        def record_complex():
            cudaq.record(1j)

        cudaq.launch(record_complex)

    with pytest.raises(RuntimeError, match="must be a string literal"):

        @cudaq.kernel
        def label_not_literal(c: bool):
            cudaq.record(1, "a" if c else "b")

        cudaq.launch(label_not_literal, True)

    with pytest.raises(RuntimeError, match="a value and an optional label"):

        @cudaq.kernel
        def label_keyword():
            cudaq.record(1, label="a")

        cudaq.launch(label_keyword)


def test_launch_needs_local_simulator():
    cudaq.set_target("quantinuum", emulate=True)
    try:
        with pytest.raises(RuntimeError,
                           match="only supported on local simulators"):
            cudaq.launch(single, 1)
    finally:
        cudaq.reset_target()
