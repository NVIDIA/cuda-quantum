# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import operator
import os
import platform

import pytest
import numpy as np
from typing import Callable, List
import sys

import cudaq
from cudaq import spin

skip_arm64_nested_list = pytest.mark.skipif(
    platform.machine() in ('arm64', 'aarch64'),
    reason="nested list argument synthesis fails on ARM64: disabled pending fix"
)


@pytest.fixture(autouse=True)
def run_and_clear_registries():
    yield
    cudaq.__clearKernelRegistries()


@pytest.fixture
def rotation_kernel():

    @cudaq.kernel
    def rotate(theta: float):
        q = cudaq.qubit()
        rx(theta, q)

    return rotate


@pytest.mark.parametrize("args", [(), (0.1, 0.2)])
@pytest.mark.parametrize("launch", [
    operator.call, cudaq.sample, cudaq.get_state, cudaq.get_state_async,
    cudaq.get_unitary, cudaq.estimate
])
def test_kernel_argument_count(rotation_kernel, launch, args):
    # A previous valid launch can leave a compiled entry point in the cache.
    result = launch(rotation_kernel, np.pi)
    if launch is cudaq.get_state_async:
        result.get()
    message = f"Invalid number of arguments.*{len(args)} given and 1 expected"
    with pytest.raises(RuntimeError, match=message):
        launch(rotation_kernel, *args)


def test_sample_argument_count_without_launch(rotation_kernel):
    builder, theta = cudaq.make_kernel(float)
    q = builder.qalloc(1)
    builder.rx(theta, q[0])
    for kernel in (rotation_kernel, builder):
        assert cudaq.sample(kernel, []) == []
        with pytest.raises(RuntimeError, match="0 given and 1 expected"):
            cudaq.sample(kernel, shots_count=0)
        with pytest.raises(RuntimeError, match="2 given and 1 expected"):
            cudaq.sample(kernel, [], [])


@pytest.mark.parametrize("get_state", [cudaq.get_state, cudaq.get_state_async])
def test_builder_state_argument_count(get_state):
    kernel, theta = cudaq.make_kernel(float)
    q = kernel.qalloc(1)
    kernel.rx(theta, q[0])
    with pytest.raises(RuntimeError, match="0 given and 1 expected"):
        get_state(kernel)
    with pytest.raises(RuntimeError, match="2 given and 1 expected"):
        get_state(kernel, 0.1, 0.2)


def test_synthesized_kernel_argument_count(rotation_kernel):
    specialized = cudaq.synthesize(rotation_kernel, np.pi)
    assert cudaq.sample(specialized, shots_count=10)["1"] == 10
    assert np.isclose(abs(cudaq.get_state(specialized)[1]), 1.0)
    with pytest.raises(RuntimeError, match="2 given and 1 expected"):
        cudaq.get_state(specialized, 0.1, 0.2)


@pytest.mark.parametrize("args", [(), (np.pi,)])
def test_kernel_argument_count_includes_unused_parameters(args):

    @cudaq.kernel
    def rotate(unused: float, theta: float):
        q = cudaq.qubit()
        rx(theta, q)

    with pytest.raises(RuntimeError, match=f"{len(args)} given and 2 expected"):
        cudaq.get_state(rotate, *args)
    assert np.isclose(abs(cudaq.get_state(rotate, 0.0, np.pi)[1]), 1.0)


def test_kernel_argument_count_all_parameters_unused():

    @cudaq.kernel
    def flip(unused: float):
        q = cudaq.qubit()
        x(q)

    flip()
    assert cudaq.sample(flip, shots_count=10)["1"] == 10
    assert np.isclose(abs(cudaq.get_state(flip)[1]), 1.0)
    with pytest.raises(RuntimeError, match="2 given and 1 expected"):
        cudaq.get_state(flip, 0.1, 0.2)


def test_list_bool():

    @cudaq.kernel(output=list[bool])
    def kernel5(myList: list[bool]):
        q = cudaq.qvector(len(myList))
        for i, b in enumerate(myList):
            if b:
                x(q[i])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(kernel5, [True, False, True, False])
    assert len(counts) == 1
    assert '1010' in counts


def test_numpy_bool():

    @cudaq.kernel(output=list[bool])
    def kernel(flip: bool, myList: list[bool]):
        q = cudaq.qvector(len(myList) + 1)
        if flip:
            x(q[0])
        for i, b in enumerate(myList):
            if b:
                x(q[i + 1])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(kernel, np.bool_(True),
                          np.array([1.0, -1.0, 2.0]) > 0)
    assert len(counts) == 1
    assert '1101' in counts


def test_list_pauli():

    @cudaq.kernel(output=list[bool])
    def kernel(n: int, words: list[cudaq.pauli_word], theta: float):
        qubits = cudaq.qvector(n)
        for term in words:
            exp_pauli(theta, qubits, term)
        cudaq.log_output(cudaq.to_bools(mz(qubits)))

    words = [cudaq.pauli_word('YZXI'), cudaq.pauli_word('XZYI')]
    counts = cudaq.sample(kernel, 4, words, 0.5)
    assert len(counts) == 2
    assert '0000' in counts
    assert '1010' in counts


def test_list_pauli_str():

    @cudaq.kernel(output=list[bool])
    def kernel(n: int, words: list[cudaq.pauli_word], theta: float):

        qubits = cudaq.qvector(n)
        for term in words:
            exp_pauli(theta, qubits, term)
        cudaq.log_output(cudaq.to_bools(mz(qubits)))

    words = ['YZXI', 'XZYI']
    counts = cudaq.sample(kernel, 4, words, 0.5)
    assert len(counts) == 2
    assert '0000' in counts
    assert '1010' in counts


def test_list_subclass():
    # A `list` subclass is accepted wherever a `list` is, on both the path that
    # converts pauli strings and the path that skips the conversion.

    class MyList(list):
        pass

    @cudaq.kernel(output=list[bool])
    def kernel8(myList: list[float]):
        q = cudaq.qvector(len(myList))
        for i in myList:
            j = int(i)
            x(q[j])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(kernel8, MyList([0., 1., 2., 3.]))
    assert len(counts) == 1
    assert '1111' in counts

    @cudaq.kernel(output=list[bool])
    def kernel9(n: int, words: list[cudaq.pauli_word], theta: float):
        qubits = cudaq.qvector(n)
        for term in words:
            exp_pauli(theta, qubits, term)
        cudaq.log_output(cudaq.to_bools(mz(qubits)))

    counts = cudaq.sample(kernel9, 4, MyList(['YZXI', 'XZYI']), 0.5)
    assert len(counts) == 2
    assert '0000' in counts
    assert '1010' in counts


def test_nested_list_bool():

    @cudaq.kernel
    def kernel5(n: int, myList: list[list[bool]]):
        q = cudaq.qvector(n)
        for i, inner in enumerate(myList):
            for j, e in enumerate(inner):
                m = i * len(inner) + j
                cudaq.dbg.ast.print_i64(m)
                if e:
                    x(q[m])
                    cudaq.dbg.ast.print_i64(1)
                else:
                    cudaq.dbg.ast.print_i64(0)

    counts = cudaq.sample(
        kernel5, 8, [[True, False, True, False], [False, True, False, True]])
    print(counts)
    assert len(counts) == 1
    assert '10100101' in counts


def test_nested_list_int():

    @cudaq.kernel(output=list[bool])
    def kernel6(n: int, myList: list[list[int]]):
        q = cudaq.qvector(n)
        for inner in myList:
            for i in inner:
                x(q[i])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(kernel6, 8, [[0, 1, 2, 3], [4, 5, 6, 7]])
    assert len(counts) == 1
    assert '11111111' in counts


def test_nested_list_float():

    @cudaq.kernel(output=list[bool])
    def kernel7(n: int, myList: list[list[float]]):
        q = cudaq.qvector(n)
        for inner in myList:
            for i in inner:
                j = int(i)
                x(q[j])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(kernel7, 8, [[0., 1., 2., 3.], [4., 5., 6., 7.]])
    assert len(counts) == 1
    assert '11111111' in counts


def test_nested_list_pauli():

    @cudaq.kernel(output=list[bool])
    def kernel(qubit_num: int, words: list[list[cudaq.pauli_word]],
               theta: list[float]):

        qubits = cudaq.qvector(qubit_num)
        for i in range(len(words)):
            for term in words[i]:
                exp_pauli(theta[i], qubits, term)
        cudaq.log_output(cudaq.to_bools(mz(qubits)))

    words = [[cudaq.pauli_word('YZXI'),
              cudaq.pauli_word('XZYI')],
             [cudaq.pauli_word('IYZX'),
              cudaq.pauli_word('IXZY')]]
    counts = cudaq.sample(kernel, 4, words, [0.5, 0.5])
    assert len(counts) == 4
    assert '0000' in counts
    assert '0101' in counts
    assert '1010' in counts
    assert '1111' in counts


def test_nested_list_pauli_str():

    @cudaq.kernel(output=list[bool])
    def kernel(qubit_num: int, words: list[list[cudaq.pauli_word]],
               theta: list[float]):

        qubits = cudaq.qvector(qubit_num)
        for i in range(len(words)):
            for term in words[i]:
                exp_pauli(theta[i], qubits, term)
        cudaq.log_output(cudaq.to_bools(mz(qubits)))

    words = [['YZXI', 'XZYI'], ['IYZX', 'IXZY']]
    counts = cudaq.sample(kernel, 4, words, [0.5, 0.5])
    assert len(counts) == 4
    assert '0000' in counts
    assert '0101' in counts
    assert '1010' in counts
    assert '1111' in counts


def test_nested_list_subclass():
    # The subclass may be the outer list or an inner one.

    class MyList(list):
        pass

    @cudaq.kernel(output=list[bool])
    def kernel10(n: int, myList: list[list[float]]):
        q = cudaq.qvector(n)
        for inner in myList:
            for i in inner:
                j = int(i)
                x(q[j])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(kernel10, 8,
                          MyList([[0., 1., 2., 3.], [4., 5., 6., 7.]]))
    assert len(counts) == 1
    assert '11111111' in counts

    counts = cudaq.sample(kernel10, 8,
                          [MyList([0., 1., 2., 3.]),
                           MyList([4., 5., 6., 7.])])
    assert len(counts) == 1
    assert '11111111' in counts


def test_list_subclass_iteration_order():
    # A subclass that redefines iteration is read in iteration order, at any
    # level, because argument processing rebuilds the list by iterating it.

    class ReverseList(list):

        def __iter__(self):
            return reversed(self)

    @cudaq.kernel(output=list[bool])
    def kernel11(myList: list[float]):
        q = cudaq.qubit()
        if myList[0] > 0.5:
            x(q)
        cudaq.log_output([bool(mz(q))])

    counts = cudaq.sample(kernel11, ReverseList([0., 1.]))
    assert len(counts) == 1
    assert '1' in counts

    @cudaq.kernel(output=list[bool])
    def kernel12(myList: list[list[float]]):
        q = cudaq.qubit()
        if myList[0][0] > 0.5:
            x(q)
        cudaq.log_output([bool(mz(q))])

    counts = cudaq.sample(kernel12, [ReverseList([0., 1.])])
    assert len(counts) == 1
    assert '1' in counts

    counts = cudaq.sample(kernel12, ReverseList([[0., 1.], [1., 0.]]))
    assert len(counts) == 1
    assert '1' in counts


@skip_arm64_nested_list
def test_nested_list3_bool():

    @cudaq.kernel
    def kernel5(n: int, myList: list[list[list[bool]]]):
        q = cudaq.qvector(n)
        for k, inner in enumerate(myList):
            for i, inner2 in enumerate(inner):
                for j, e in enumerate(inner2):
                    m = k * len(inner) * len(inner2) + i * len(inner2) + j
                    cudaq.dbg.ast.print_i64(m)
                    if e:
                        x(q[m])
                        cudaq.dbg.ast.print_i64(1)
                    else:
                        cudaq.dbg.ast.print_i64(0)

    counts = cudaq.sample(
        kernel5, 16, [[[True, False, True, False], [False, True, False, True]],
                      [[True, False, True, False], [False, True, False, True]]])
    print(counts)
    assert len(counts) == 1
    assert '1010010110100101' in counts


@skip_arm64_nested_list
def test_nested_list3_int():

    @cudaq.kernel(output=list[bool])
    def kernel6(n: int, myList: list[list[list[int]]]):
        q = cudaq.qvector(n)
        for inner in myList:
            for inner2 in inner:
                for i in inner2:
                    x(q[i])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(
        kernel6, 16,
        [[[0, 1, 2, 3], [4, 5, 6, 7]], [[8, 9, 10, 11], [12, 13, 14, 15]]])
    assert len(counts) == 1
    assert '1111111111111111' in counts


@skip_arm64_nested_list
def test_nested_list4_int():

    @cudaq.kernel
    def kernel6(n: int, myList: list[list[list[list[int]]]]):
        q = cudaq.qvector(n)
        for inner in myList:
            for inner2 in inner:
                for inner3 in inner2:
                    for i in inner3:
                        cudaq.dbg.ast.print_i64(i)
                        x(q[i])

    counts = cudaq.sample(kernel6, 16,
                          [[[[0, 1], [2, 3]], [[4, 5], [6, 7]]],
                           [[[8, 9], [10, 11]], [[12, 13], [14, 15]]]])
    assert len(counts) == 1
    print(counts)
    assert '1111111111111111' in counts


def test_pauli_word_dunder_methods():
    w = cudaq.pauli_word('XIZ')
    assert str(w) == 'XIZ'
    assert repr(w) == "pauli_word('XIZ')"
    assert w == cudaq.pauli_word('XIZ')
    assert w != 'XIZ'
    assert w != cudaq.pauli_word('IZX')
    assert hash(w) == hash(cudaq.pauli_word('XIZ'))
    assert hash(w) != hash(cudaq.pauli_word('IZX'))
    assert str(cudaq.pauli_word('xiz')) == 'XIZ'
    assert cudaq.pauli_word('xiz') == cudaq.pauli_word('XIZ')


def test_struct_list_int_negative():
    # Regression test for issue 4846
    from dataclasses import dataclass

    @dataclass(slots=True)
    class Args:
        values: list[int]

    @cudaq.kernel(output=list[bool])
    def kernel(args: Args):
        q = cudaq.qvector(2)
        if args.values[0] < 0:
            x(q[0])
        if args.values[1] > 5:
            x(q[1])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(kernel, Args([-3, 10]))
    assert len(counts) == 1
    assert '11' in counts


def test_struct_list_bool():
    # A `list[bool]` struct member is bit-packed (std::vector<bool>), whose host
    # header is larger than other vectors. Regression test that its full header
    # is marshaled on the local-simulator (argsCreator) path.
    from dataclasses import dataclass

    @dataclass(slots=True)
    class Args:
        flags: list[bool]

    @cudaq.kernel(output=list[bool])
    def kernel(args: Args):
        q = cudaq.qvector(2)
        if args.flags[0]:
            x(q[0])
        if args.flags[4]:
            x(q[1])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(kernel, Args([True, False, False, False, True]))
    assert len(counts) == 1
    assert '11' in counts


# leave for gdb debugging
if __name__ == "__main__":
    loc = os.path.abspath(__file__)
    pytest.main([loc, "-rP"])
