# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import os
import time
from dataclasses import dataclass
from typing import Callable

import cudaq
import numpy as np
import pytest


def is_close(actual, expected):
    return np.isclose(actual, expected, atol=1e-6)


def is_close_array(actual, expected):
    assert len(actual) == len(expected)
    res = True
    for a, e in zip(actual, expected):
        res = res and np.isclose(e, a, atol=1e-6)
    return res


@pytest.fixture(autouse=True)
def run_and_clear_registries():
    yield
    cudaq.__clearKernelRegistries()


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


def test_run_async():
    shots = 100
    qubitCounts = [4, 5, 6, 7, 8]
    resultHandles = []
    for qubitCount in qubitCounts:
        resultHandles.append(
            cudaq.run_async(simple, qubitCount, shots_count=shots))
        print(f"({time.time()}) Launch async run for {qubitCount} qubits")

    for i in range(len(qubitCounts)):
        results = resultHandles[i].get()
        assert resultHandles[i].get() == results
        qubitCount = qubitCounts[i]
        print(f"({time.time()}) Result for {qubitCount} qubits: {results}")
        assert len(results) == shots
        non_zero_count = 0
        for result in results:
            assert result == 0 or result == qubitCount  # 00..0 or 1...11
            if result == qubitCount:
                non_zero_count += 1

        assert non_zero_count > 0


def test_run_async_shots_zero():
    # `shots_count=0` is a valid input (docs require non-negative). The async
    # path must match the sync path and return an empty list rather than
    # crashing on `.get()`.
    handle = cudaq.run_async(simple, 2, shots_count=0)
    results = handle.get()
    assert results == []
    # Sync `cudaq.run` already returns []; asserting the contract is identical.
    assert cudaq.run(simple, 2, shots_count=0) == results


@pytest.mark.skip(reason="Skipping test due to issue #3193")
def test_run_async_with_noise():
    cudaq.set_target("density-matrix-cpu")
    shots = 100
    qubitCount = 3
    depol = cudaq.Depolarization2(.5)
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("cx", depol)
    results = cudaq.run_async(simple,
                              qubitCount,
                              shots_count=shots,
                              noise_model=noise).get()
    print(results)
    assert len(results) == shots
    noisy_count = 0
    for result in results:
        if result != 0 and result != qubitCount:
            noisy_count += 1
    assert noisy_count > 0
    cudaq.reset_target()


def test_return_bool():

    @cudaq.kernel(output=bool)
    def simple_bool_no_args():
        _cudaq_result = True
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_bool_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == True
    assert results[1] == True

    @cudaq.kernel(output=bool)
    def simple_bool(numQubits: int):
        qubits = cudaq.qvector(numQubits)
        _cudaq_result = True
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_bool, 2, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == True
    assert results[1] == True


def test_return_int():

    @cudaq.kernel(output=int)
    def simple_int_no_args():
        _cudaq_result = -43
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_int_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == -43
    assert results[1] == -43

    @cudaq.kernel(output=int)
    def simple_int(numQubits: int):
        qubits = cudaq.qvector(numQubits)
        _cudaq_result = numQubits + 1
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_int, 2, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == 3
    assert results[1] == 3


def test_return_int8():

    @cudaq.kernel(output=np.int8)
    def simple_int8_no_args():
        _cudaq_result = -43
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_int8_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == -43
    assert results[1] == -43

    @cudaq.kernel(output=np.int8)
    def simple_int8(numQubits: int):
        qubits = cudaq.qvector(numQubits)
        _cudaq_result = numQubits + 1
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_int8, 2, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == 3
    assert results[1] == 3


def test_return_int16():

    @cudaq.kernel(output=np.int16)
    def simple_int16_no_args():
        _cudaq_result = -43
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_int16_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == -43
    assert results[1] == -43

    @cudaq.kernel(output=np.int16)
    def simple_int16(numQubits: int):
        qubits = cudaq.qvector(numQubits)
        _cudaq_result = numQubits + 1
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_int16, 2, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == 3
    assert results[1] == 3


def test_return_int32():

    @cudaq.kernel(output=np.int32)
    def simple_int32_no_args():
        _cudaq_result = -43
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_int32_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == -43
    assert results[1] == -43

    @cudaq.kernel(output=np.int32)
    def simple_int32(numQubits: int):
        qubits = cudaq.qvector(numQubits)
        _cudaq_result = numQubits + 1
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_int32, 2, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == 3
    assert results[1] == 3


def test_return_int64():

    @cudaq.kernel(output=np.int64)
    def simple_int64_no_args():
        _cudaq_result = -43
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_int64_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == -43
    assert results[1] == -43

    @cudaq.kernel(output=np.int64)
    def simple_int64(numQubits: int):
        qubits = cudaq.qvector(numQubits)
        _cudaq_result = numQubits + 1
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_int64, 2, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == 3
    assert results[1] == 3


def test_return_float():

    @cudaq.kernel(output=float)
    def simple_float_no_args():
        _cudaq_result = -43.2
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_float_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == -43.2
    assert results[1] == -43.2

    @cudaq.kernel(output=float)
    def simple_float(numQubits: int):
        _cudaq_result = numQubits + 1
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_float, 2, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == 3.0
    assert results[1] == 3.0


def test_return_float32():

    @cudaq.kernel(output=np.float32)
    def simple_float32_no_args():
        _cudaq_result = -43.2
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_float32_no_args, shots_count=2).get()
    assert len(results) == 2
    assert is_close(results[0], -43.2)
    assert is_close(
        results[1],
        -43.2,
    )

    @cudaq.kernel(output=np.float32)
    def simple_float32(numQubits: int):
        _cudaq_result = numQubits + 1
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_float32, 2, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == 3.0
    assert results[1] == 3.0


def test_return_float64():

    @cudaq.kernel(output=np.float64)
    def simple_float64_no_args():
        _cudaq_result = -43.2
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_float64_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == -43.2
    assert results[1] == -43.2

    @cudaq.kernel(output=np.float64)
    def simple_float64(numQubits: int):
        _cudaq_result = numQubits + 1
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_float64, 2, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == 3.0
    assert results[1] == 3.0


def test_return_list_from_device_kernel():

    @cudaq.kernel
    def kernel_that_returns_list() -> list[int]:
        return [1, 2, 3]

    @cudaq.kernel(output=int)
    def entry_point_kernel():
        result = kernel_that_returns_list()
        _cudaq_result = len(result)
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(entry_point_kernel, shots_count=2).get()

    assert len(results) == 2
    assert results[0] == 3
    assert results[1] == 3

    @cudaq.kernel
    def incrementer(i: int) -> int:
        return i + 1

    @cudaq.kernel
    def kernel_with_list_arg(arg: list[int]) -> list[int]:
        result = arg.copy()
        for i in result:
            incrementer(i)
        return result

    @cudaq.kernel(output=int)
    def caller_kernel(arg: list[int]):
        values = kernel_with_list_arg(arg)
        result = 0
        for v in values:
            result += v
        _cudaq_result = result
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(caller_kernel, [4, 5, 6], shots_count=1).get()
    assert len(results) == 1
    assert results[0] == 15  # 4+1 + 5+1 + 6+1 = 15


def test_return_list_bool():

    @cudaq.kernel(output=list[bool])
    def simple_list_bool_no_args():
        _cudaq_result = [True, False, True]
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_bool_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [True, False, True]
    assert results[1] == [True, False, True]

    @cudaq.kernel(output=list[bool])
    def simple_list_bool(n: int):
        qubits = cudaq.qvector(n)
        _cudaq_result = [True, False, True]
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_bool, 2, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [True, False, True]
    assert results[1] == [True, False, True]

    @cudaq.kernel(output=list[bool])
    def simple_list_bool_args(n: int, t: list[bool]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t.copy()
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_bool_args,
                              2, [True, False, True],
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [True, False, True]
    assert results[1] == [True, False, True]

    @cudaq.kernel(output=list[bool])
    def simple_list_bool_args_no_broadcast(t: list[bool]):
        qubits = cudaq.qvector(2)
        _cudaq_result = t.copy()
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_bool_args_no_broadcast,
                              [True, False, True],
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [True, False, True]
    assert results[1] == [True, False, True]


def test_return_list_int():

    @cudaq.kernel(output=list[int])
    def simple_list_int_no_args():
        _cudaq_result = [-13, 5, 42]
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_int_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [-13, 5, 42]
    assert results[1] == [-13, 5, 42]

    @cudaq.kernel(output=list[int])
    def simple_list_int(n: int, t: list[int]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t.copy()
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_int, 2, [-13, 5, 42],
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [-13, 5, 42]
    assert results[1] == [-13, 5, 42]


def test_return_list_int8():

    @cudaq.kernel(output=list[np.int8])
    def simple_list_int8_no_args():
        _cudaq_result = [-13, 5, 42]
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_int8_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [-13, 5, 42]
    assert results[1] == [-13, 5, 42]

    @cudaq.kernel(output=list[np.int8])
    def simple_list_int8(n: int, t: list[np.int8]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t.copy()
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_int8, 2, [-13, 5, 42],
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [-13, 5, 42]
    assert results[1] == [-13, 5, 42]


def test_return_list_int16():

    @cudaq.kernel(output=list[np.int16])
    def simple_list_int16_no_args():
        _cudaq_result = [-13, 5, 42]
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_int16_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [-13, 5, 42]
    assert results[1] == [-13, 5, 42]

    @cudaq.kernel(output=list[np.int16])
    def simple_list_int16(n: int, t: list[np.int16]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t.copy()
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_int16, 2, [-13, 5, 42],
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [-13, 5, 42]
    assert results[1] == [-13, 5, 42]


def test_return_list_int32():

    @cudaq.kernel(output=list[np.int32])
    def simple_list_int32_no_args():
        _cudaq_result = [-13, 5, 42]
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_int32_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [-13, 5, 42]
    assert results[1] == [-13, 5, 42]

    @cudaq.kernel(output=list[np.int32])
    def simple_list_int32(n: int, t: list[np.int32]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t.copy()
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_int32, 2, [-13, 5, 42],
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [-13, 5, 42]
    assert results[1] == [-13, 5, 42]


def test_return_list_int64():

    @cudaq.kernel(output=list[np.int64])
    def simple_list_int64_no_args():
        _cudaq_result = [-13, 5, 42]
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_int64_no_args, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [-13, 5, 42]
    assert results[1] == [-13, 5, 42]

    @cudaq.kernel(output=list[np.int64])
    def simple_list_int64(n: int, t: list[np.int64]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t.copy()
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_int64, 2, [-13, 5, 42],
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == [-13, 5, 42]
    assert results[1] == [-13, 5, 42]


def test_return_list_float():

    @cudaq.kernel(output=list[float])
    def simple_list_float_no_args():
        _cudaq_result = [-13.2, 5., 42.99]
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_float_no_args, shots_count=2).get()
    assert len(results) == 2
    assert np.allclose(results[0], [-13.2, 5., 42.99])
    assert np.allclose(results[1], [-13.2, 5., 42.99])

    @cudaq.kernel(output=list[float])
    def simple_list_float(n: int, t: list[float]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t.copy()
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_float,
                              2, [-13.2, 5.0, 42.99],
                              shots_count=2).get()
    assert len(results) == 2
    assert np.allclose(results[0], [-13.2, 5., 42.99])
    assert np.allclose(results[1], [-13.2, 5., 42.99])


def test_return_list_float32():

    @cudaq.kernel(output=list[np.float32])
    def simple_list_float32_no_args():
        _cudaq_result = [-13.2, 5., 42.99]
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_float32_no_args, shots_count=2).get()
    assert len(results) == 2
    assert np.allclose(results[0], [-13.2, 5., 42.99])
    assert np.allclose(results[1], [-13.2, 5., 42.99])

    @cudaq.kernel(output=list[np.float32])
    def simple_list_float32(n: int, t: list[np.float32]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t.copy()
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_float32,
                              2, [-13.2, 5.0, 42.99],
                              shots_count=2).get()
    assert len(results) == 2
    assert np.allclose(results[0], [-13.2, 5., 42.99])
    assert np.allclose(results[1], [-13.2, 5., 42.99])


def test_return_list_float64():

    @cudaq.kernel(output=list[np.float64])
    def simple_list_float64_no_args():
        _cudaq_result = [-13.2, 5., 42.99]
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_float64_no_args, shots_count=2).get()
    assert len(results) == 2
    assert np.allclose(results[0], [-13.2, 5., 42.99])
    assert np.allclose(results[1], [-13.2, 5., 42.99])

    @cudaq.kernel(output=list[np.float64])
    def simple_list_float64(n: int, t: list[np.float64]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t.copy()
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(simple_list_float64,
                              2, [-13.2, 5.0, 42.99],
                              shots_count=2).get()
    assert len(results) == 2
    assert np.allclose(results[0], [-13.2, 5., 42.99])
    assert np.allclose(results[1], [-13.2, 5., 42.99])


def test_return_tuple_int_float():

    @cudaq.kernel(output=tuple[int, float])
    def simple_tuple_int_float_no_args():
        cudaq.log_output(-13)
        cudaq.log_output(42.3)
        return

    result = cudaq.run_async(simple_tuple_int_float_no_args,
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (-13, 42.3)

    @cudaq.kernel(output=tuple[int, float])
    def simple_tuple_int_float(n: int, t: tuple[int, float]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t
        cudaq.log_output(_cudaq_result[0])
        cudaq.log_output(_cudaq_result[1])
        return

    result = cudaq.run_async(simple_tuple_int_float,
                             2, (-13, 42.3),
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (-13, 42.3)

    with pytest.raises(RuntimeError) as e:

        @cudaq.kernel
        def simple_tuple_int_float_assign(
                n: int, t: tuple[int, float]) -> tuple[int, float]:
            qubits = cudaq.qvector(n)
            t[0] = -14
            t[1] = 11.5
            return t

        cudaq.run_async(simple_tuple_int_float_assign, 2, (-13, 11.5))
    assert 'tuple value cannot be modified' in str(e.value)

    @cudaq.kernel(output=tuple[bool, float])
    def simple_tuple_int_float_conversion(n: int, t: tuple[int, float]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t
        cudaq.log_output(_cudaq_result[0])
        cudaq.log_output(_cudaq_result[1])
        return

    result = cudaq.run_async(simple_tuple_int_float_conversion,
                             2, (-13, 42.3),
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (True, 42.3)


def test_return_tuple_float_int():

    @cudaq.kernel(output=tuple[float, int])
    def simple_tuple_float_int_no_args():
        cudaq.log_output(42.3)
        cudaq.log_output(13)
        return

    result = cudaq.run_async(simple_tuple_float_int_no_args,
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (42.3, 13)

    @cudaq.kernel(output=tuple[float, int])
    def simple_tuple_float_int(n: int, t: tuple[float, int]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t
        cudaq.log_output(_cudaq_result[0])
        cudaq.log_output(_cudaq_result[1])
        return

    result = cudaq.run_async(simple_tuple_float_int,
                             2, (42.3, 13),
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (42.3, 13)


def test_return_tuple_bool_int():

    @cudaq.kernel(output=tuple[bool, int])
    def simple_tuple_bool_int_no_args():
        cudaq.log_output(True)
        cudaq.log_output(13)
        return

    result = cudaq.run_async(simple_tuple_bool_int_no_args, shots_count=1).get()
    assert len(result) == 1 and result[0] == (True, 13)

    @cudaq.kernel(output=tuple[bool, int])
    def simple_tuple_bool_int(n: int, t: tuple[bool, int]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t
        cudaq.log_output(_cudaq_result[0])
        cudaq.log_output(_cudaq_result[1])
        return

    result = cudaq.run_async(simple_tuple_bool_int,
                             2, (True, 13),
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (True, 13)


def test_return_tuple_int_bool():

    @cudaq.kernel(output=tuple[int, bool])
    def simple_tuple_int_bool_no_args():
        cudaq.log_output(-13)
        cudaq.log_output(True)
        return

    result = cudaq.run_async(simple_tuple_int_bool_no_args, shots_count=1).get()
    assert len(result) == 1 and result[0] == (-13, True)

    @cudaq.kernel(output=tuple[int, bool])
    def simple_tuple_int_bool(n: int, t: tuple[int, bool]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t
        cudaq.log_output(_cudaq_result[0])
        cudaq.log_output(_cudaq_result[1])
        return

    result = cudaq.run_async(simple_tuple_int_bool,
                             2, (-13, True),
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (-13, True)


def test_return_tuple_int32_bool():

    @cudaq.kernel(output=tuple[np.int32, bool])
    def simple_tuple_int32_bool_no_args():
        cudaq.log_output(-13)
        cudaq.log_output(True)
        return

    result = cudaq.run_async(simple_tuple_int32_bool_no_args,
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (-13, True)

    @cudaq.kernel(output=tuple[np.int32, bool])
    def simple_tuple_int32_bool_no_args1():
        cudaq.log_output(np.int32(-13))
        cudaq.log_output(True)
        return

    result = cudaq.run_async(simple_tuple_int32_bool_no_args1,
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (-13, True)

    @cudaq.kernel(output=tuple[np.int32, bool])
    def simple_tuple_int32_bool(n: int, t: tuple[np.int32, bool]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t
        cudaq.log_output(_cudaq_result[0])
        cudaq.log_output(_cudaq_result[1])
        return

    result = cudaq.run_async(simple_tuple_int32_bool,
                             2, (np.int32(-13), True),
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (-13, True)


def test_return_tuple_bool_int_float():

    @cudaq.kernel(output=tuple[bool, int, float])
    def simple_tuple_bool_int_float_no_args():
        cudaq.log_output(True)
        cudaq.log_output(13)
        cudaq.log_output(42.3)
        return

    result = cudaq.run_async(simple_tuple_bool_int_float_no_args,
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (True, 13, 42.3)

    @cudaq.kernel(output=tuple[bool, int, float])
    def simple_tuple_bool_int_float(n: int, t: tuple[bool, int, float]):
        qubits = cudaq.qvector(n)
        _cudaq_result = t
        cudaq.log_output(_cudaq_result[0])
        cudaq.log_output(_cudaq_result[1])
        cudaq.log_output(_cudaq_result[2])
        return

    result = cudaq.run_async(simple_tuple_bool_int_float,
                             2, (True, 13, 42.3),
                             shots_count=1).get()
    assert len(result) == 1 and result[0] == (True, 13, 42.3)


def test_return_dataclass_int_bool():

    @dataclass(slots=True)
    class MyClass:
        x: int
        y: bool

    @cudaq.kernel(output=MyClass)
    def simple_dataclass_int_bool_no_args():
        cudaq.log_output(-16)
        cudaq.log_output(True)
        return

    results = cudaq.run_async(simple_dataclass_int_bool_no_args,
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == MyClass(-16, True)
    assert results[1] == MyClass(-16, True)
    assert results[0].x == -16
    assert results[0].y == True

    @cudaq.kernel(output=MyClass)
    def simple_return_dataclass_int_bool(n: int, t: MyClass):
        qubits = cudaq.qvector(n)
        _cudaq_result = t
        cudaq.log_output(_cudaq_result.x)
        cudaq.log_output(_cudaq_result.y)
        return

    results = cudaq.run_async(simple_return_dataclass_int_bool,
                              2,
                              MyClass(-16, True),
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == MyClass(-16, True)
    assert results[1] == MyClass(-16, True)
    assert results[0].x == -16
    assert results[0].y == True

    with pytest.raises(RuntimeError) as e:

        @cudaq.kernel
        def simple_dataclass_int_bool_error() -> MyClass:
            return MyClass(x=-16, y=True)

        cudaq.run_async(simple_dataclass_int_bool_error, shots_count=2).get()
    assert 'keyword arguments for data classes are not yet supported' in repr(e)

    @cudaq.kernel(output=MyClass)
    def simple_dataclass_int_bool():
        cudaq.log_output(2.13)
        cudaq.log_output(True)
        return

    results = cudaq.run_async(simple_dataclass_int_bool, shots_count=2).get()
    assert len(results) == 2
    assert results[0] == MyClass(2, True)
    assert results[1] == MyClass(2, True)


def test_return_dataclass_bool_int():

    @dataclass(slots=True)
    class MyClass:
        x: bool
        y: int

    @cudaq.kernel(output=MyClass)
    def simple_dataclass_bool_int_no_args():
        cudaq.log_output(True)
        cudaq.log_output(17)
        return

    results = cudaq.run_async(simple_dataclass_bool_int_no_args,
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == MyClass(True, 17)
    assert results[1] == MyClass(True, 17)
    assert results[0].x == True
    assert results[0].y == 17

    @cudaq.kernel(output=MyClass)
    def simple_return_dataclass_bool_int(n: int, t: MyClass):
        qubits = cudaq.qvector(n)
        _cudaq_result = t
        cudaq.log_output(_cudaq_result.x)
        cudaq.log_output(_cudaq_result.y)
        return

    results = cudaq.run_async(simple_return_dataclass_bool_int,
                              2,
                              MyClass(True, 17),
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == MyClass(True, 17)
    assert results[1] == MyClass(True, 17)
    assert results[0].x == True
    assert results[0].y == 17


def test_return_dataclass_float_int():

    @dataclass(slots=True)
    class MyClass:
        x: float
        y: int

    @cudaq.kernel(output=MyClass)
    def simple_dataclass_float_int_no_args():
        cudaq.log_output(42.5)
        cudaq.log_output(17)
        return

    results = cudaq.run_async(simple_dataclass_float_int_no_args,
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == MyClass(42.5, 17)
    assert results[1] == MyClass(42.5, 17)
    assert results[0].x == 42.5
    assert results[0].y == 17

    @cudaq.kernel(output=MyClass)
    def simple_dataclass_float_int(n: int, t: MyClass):
        qubits = cudaq.qvector(n)
        _cudaq_result = t
        cudaq.log_output(_cudaq_result.x)
        cudaq.log_output(_cudaq_result.y)
        return

    results = cudaq.run_async(simple_dataclass_float_int,
                              2,
                              MyClass(42.5, 17),
                              shots_count=2).get()
    assert len(results) == 2
    assert results[0] == MyClass(42.5, 17)
    assert results[1] == MyClass(42.5, 17)
    assert results[0].x == 42.5
    assert results[0].y == 17


def test_return_dataclass_list_int_bool():

    @dataclass(slots=True)
    class MyClass:
        x: list[int]
        y: bool

    # TODO: Support recursive aggregate types in kernels.
    # @cudaq.kernel
    # def simple_return_dataclass(n: int, t: MyClass) -> MyClass:
    #     qubits = cudaq.qvector(n)
    #     return t

    # results = cudaq.run_async(simple_return_dataclass, 2, MyClass([0,1], 18), shots_count=2).get()
    # assert len(results) == 2
    # assert results[0] == MyClass([0,1], 18)
    # assert results[1] == MyClass([0,1], 18)


def test_return_dataclass_tuple_bool():

    @dataclass(slots=True)
    class MyClass:
        x: tuple[int, bool]
        y: bool

    @cudaq.kernel
    def simple_return_dataclass(n: int, t: MyClass) -> MyClass:
        qubits = cudaq.qvector(n)
        return t

    # TODO: Support recursive aggregate types in kernels.
    # results = cudaq.run_async(simple_return_dataclass, 2, MyClass((0, True), 19), shots_count=2).get()
    # assert len(results) == 2
    # assert results[0] == MyClass((0, True), 19)
    # assert results[1] == MyClass((0, True), 19)


def test_return_dataclass_dataclass_bool():

    @dataclass(slots=True)
    class MyClass1:
        x: int
        y: bool

    @dataclass(slots=True)
    class MyClass2:
        x: MyClass1
        y: bool

    @cudaq.kernel
    def simple_return_dataclass(n: int, t: MyClass2) -> MyClass2:
        qubits = cudaq.qvector(n)
        return t

    # TODO: Support recursive aggregate types in kernels.
    # results = cudaq.run_async(simple_return_dataclass, 2, MyClass2(MyClass1(0,True), 20), shots_count=2).get()
    # assert len(results) == 2
    # assert results[0] == MyClass2(MyClass1(0,True), 20)
    # assert results[1] == MyClass2(MyClass1(0,True), 20)


def test_run_errors():

    with pytest.raises(RuntimeError) as e:

        @cudaq.kernel
        def simple_no_return(numQubits: int):
            qubits = cudaq.qvector(numQubits)

        cudaq.run_async(simple_no_return, 2)
    assert 'declares the type of its output' in repr(e)

    @cudaq.kernel(output=int)
    def simple(numQubits: int):
        qubits = cudaq.qvector(numQubits)
        _cudaq_result = 1
        cudaq.log_output(_cudaq_result)
        return

    with pytest.raises(RuntimeError) as e:
        cudaq.run_async(simple, 2, shots_count=-1)
    assert 'Invalid `shots_count`' in repr(e)

    with pytest.raises(RuntimeError) as e:
        cudaq.run_async(simple, shots_count=100)
    assert ('Invalid number of arguments passed to run_async. 0 given and 1 '
            'expected.' in repr(e))

    with pytest.raises(RuntimeError) as e:

        @cudaq.kernel
        def simple_no_args() -> int:
            qubits = cudaq.qvector(2)
            return 1

        cudaq.run_async(simple_no_args, 2, shots_count=100)
    assert ('Invalid number of arguments passed to run_async. 1 given and 0 '
            'expected.' in repr(e))

    # A nested `list` is not an output: a list is of scalars.
    with pytest.raises(TypeError, match='unsupported output type'):

        @cudaq.kernel(output=list[list[int]])
        def nested(numQubits: int):
            qubits = cudaq.qvector(numQubits)
            x(qubits)

    # A Python error raised while converting the results is raised again by
    # a second `get()`.
    @dataclass(slots=True)
    class Checked:
        value: int

        def __post_init__(self):
            if self.value < 0:
                raise ValueError('negative')

    @cudaq.kernel(output=Checked)
    def checked():
        qubit = cudaq.qubit()
        x(qubit)
        cudaq.log_output(-1)

    handle = cudaq.run_async(checked, shots_count=1)
    for _ in range(2):
        with pytest.raises(ValueError, match='negative'):
            handle.get()


def test_modify_struct():

    @dataclass(slots=True)
    class MyClass:
        x: int
        y: bool

    @cudaq.kernel(output=MyClass)
    def simple_structA(arg: MyClass):
        q = cudaq.qubit()
        t = arg.copy()
        t.x = 42
        _cudaq_result = t
        cudaq.log_output(_cudaq_result.x)
        cudaq.log_output(_cudaq_result.y)
        return

    results = cudaq.run_async(simple_structA, MyClass(-13, True),
                              shots_count=2).get()
    print(results)
    assert len(results) == 2
    assert results[0] == MyClass(42, True)
    assert results[1] == MyClass(42, True)

    @dataclass(slots=True)
    class Foo:
        x: bool
        y: float
        z: int

    @cudaq.kernel(output=Foo)
    def kernelB(arg: Foo):
        q = cudaq.qubit()
        t = arg.copy()
        t.z = 100
        t.y = 3.14
        t.x = True
        _cudaq_result = t
        cudaq.log_output(_cudaq_result.x)
        cudaq.log_output(_cudaq_result.y)
        cudaq.log_output(_cudaq_result.z)
        return

    results = cudaq.run_async(kernelB, Foo(False, 6.28, 17),
                              shots_count=2).get()
    print(results)
    assert len(results) == 2
    assert results[0] == Foo(True, 3.14, 100)
    assert results[1] == Foo(True, 3.14, 100)


def test_create_and_modify_struct():

    @dataclass(slots=True)
    class MyClass:
        x: int
        y: bool

    @cudaq.kernel(output=MyClass)
    def simple_strucC():
        q = cudaq.qubit()
        t = MyClass(-13, True)
        t.x = 42
        _cudaq_result = t
        cudaq.log_output(_cudaq_result.x)
        cudaq.log_output(_cudaq_result.y)
        return

    results = cudaq.run_async(simple_strucC, shots_count=2).get()
    print(results)
    assert len(results) == 2
    assert results[0] == MyClass(42, True)
    assert results[1] == MyClass(42, True)

    @dataclass(slots=True)
    class Bar:
        x: bool
        y: bool
        z: float

    @cudaq.kernel(output=Bar)
    def kerneD(n: int):
        q = cudaq.qvector(n)
        t = Bar(False, False, 4.14)
        t.x = True
        t.y = True
        _cudaq_result = t
        cudaq.log_output(_cudaq_result.x)
        cudaq.log_output(_cudaq_result.y)
        cudaq.log_output(_cudaq_result.z)
        return

    results = cudaq.run_async(kerneD, 2, shots_count=1).get()
    assert len(results) == 1
    assert results[0] == Bar(True, True, 4.14)


def test_shots_count():

    @cudaq.kernel(output=bool)
    def kernel():
        q = cudaq.qubit()
        h(q)
        _cudaq_result = bool(mz(q))
        cudaq.log_output(_cudaq_result)
        return

    results = cudaq.run_async(kernel).get()
    assert len(results) == 100  # default shots count
    results = cudaq.run_async(kernel, shots_count=37).get()
    assert len(results) == 37


def test_issue_2798():

    @cudaq.kernel(output=list[bool])
    def verification(n_qubits: int):
        qvector = cudaq.qvector(n_qubits)
        h(qvector[0])
        for i in range(n_qubits - 1):
            cx(qvector[i], qvector[i + 1])
        if mz(qvector[0]):
            x(qvector[0])
        _cudaq_result = cudaq.to_bools(mz(qvector))
        cudaq.log_output(_cudaq_result)
        return

    results_1 = cudaq.run_async(verification, 4, shots_count=10).get()
    for result in results_1:
        assert len(result) == 4
        assert not result[0]  # first qubit should be 0
        assert all(result[i] == result[1]
                   for i in range(1, 4))  # rest should be the same

    results_2 = cudaq.run_async(verification, 5, shots_count=10).get()
    for result in results_2:
        assert len(result) == 5
        assert not result[0]  # first qubit should be 0
        assert all(result[i] == result[1]
                   for i in range(1, 5))  # rest should be the same


# leave for gdb debugging
if __name__ == "__main__":
    loc = os.path.abspath(__file__)
    pytest.main([loc, "-srP"])
