# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import pytest

import cudaq

# `cudaq.run` on a kernel that declares an output type launches the kernel as
# it is written and returns the output of each shot. The output is constructed
# from the calls of `cudaq.log_output`, in order, as the arguments of a
# constructor of the declared type.


def test_scalar_output():

    @cudaq.kernel(output=bool)
    def heads():
        q = cudaq.qubit()
        x(q)
        cudaq.log_output(bool(mz(q)))

    assert cudaq.run(heads, shots_count=4) == [True, True, True, True]


def test_a_list_of_ten_is_logged_in_one_call():

    @cudaq.kernel(output=list[bool])
    def ten():
        q = cudaq.qvector(10)
        for i in range(0, 10, 2):
            x(q[i])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    expected = [True, False] * 5
    assert cudaq.run(ten, shots_count=3) == [expected, expected, expected]


def test_a_list_may_be_logged_whole():

    @cudaq.kernel(output=list[bool])
    def whole():
        q = cudaq.qvector(3)
        x(q[0])
        x(q[2])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    assert cudaq.run(whole, shots_count=2) == [[True, False, True]] * 2


def test_the_size_of_a_list_may_depend_on_an_argument():
    """The size of a list is not in its type, and is logged with the list."""

    @cudaq.kernel(output=list[int])
    def squares(n: int):
        q = cudaq.qubit()
        mz(q)
        values = [i * i for i in range(n)]
        cudaq.log_output(values)

    assert cudaq.run(squares, 4, shots_count=2) == [[0, 1, 4, 9]] * 2
    assert cudaq.run(squares, 0, shots_count=2) == [[], []]


def test_the_return_value_is_not_the_output():

    @cudaq.kernel(output=float)
    def both(n: int) -> int:
        q = cudaq.qubit()
        mz(q)
        cudaq.log_output(2.5)
        return n + 1

    assert cudaq.run(both, 7, shots_count=2) == [2.5, 2.5]


def test_a_value_converts_to_the_declared_type():

    @cudaq.kernel(output=float)
    def widen(n: int):
        q = cudaq.qubit()
        mz(q)
        cudaq.log_output(n)

    assert cudaq.run(widen, 3, shots_count=2) == [3.0, 3.0]


def test_a_kernel_without_an_output_keeps_its_return_value():

    @cudaq.kernel(output=int)
    def plain():
        q = cudaq.qubit()
        x(q)
        mz(q)
        _cudaq_result = 5
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(plain, shots_count=2) == [5, 5]


def test_a_value_converts_as_a_call_argument_does():
    """A value is converted to the output type like the argument of a call,
    which may narrow it, as in C++."""

    @cudaq.kernel(output=bool)
    def number_to_bool() -> bool:
        cudaq.log_output(3.5)
        return True

    @cudaq.kernel(output=int)
    def float_to_int() -> int:
        f = 2.75
        cudaq.log_output(f)
        return 1

    @cudaq.kernel(output=float)
    def int_to_float() -> float:
        cudaq.log_output(4)
        return 1.0

    assert cudaq.run(number_to_bool, shots_count=2) == [True, True]
    assert cudaq.run(float_to_int, shots_count=2) == [2, 2]
    assert cudaq.run(int_to_float, shots_count=2) == [4.0, 4.0]


def test_a_kernel_may_call_another_kernel():
    """A kernel that has a return value and calls a kernel is launched once for
    each shot, and the launches do not add up to arguments it does not take."""

    @cudaq.kernel
    def flip(q: cudaq.qubit):
        x(q)

    @cudaq.kernel(output=bool)
    def with_helper(c: bool) -> bool:
        q = cudaq.qubit()
        if c:
            flip(q)
        b = bool(mz(q))
        cudaq.log_output(b)
        return b

    assert cudaq.run(with_helper, True, shots_count=5) == [True] * 5
    assert cudaq.run(with_helper, False, shots_count=5) == [False] * 5


def test_run_of_a_kernel_that_returns_from_a_branch():

    @cudaq.kernel(output=int)
    def branches(cond: bool):
        q = cudaq.qubit()
        mz(q)
        if cond:
            cudaq.log_output(1)
            return
        cudaq.log_output(0)

    assert cudaq.run(branches, True, shots_count=3) == [1, 1, 1]
    assert cudaq.run(branches, False, shots_count=3) == [0, 0, 0]


def test_run_of_a_tuple_output():

    @cudaq.kernel(output=tuple[int, bool, float])
    def triple():
        q = cudaq.qubit()
        x(q)
        b = bool(mz(q))
        cudaq.log_output(7)
        cudaq.log_output(b)
        cudaq.log_output(2.5)

    assert cudaq.run(triple, shots_count=3) == [(7, True, 2.5)] * 3


def test_run_of_a_dataclass_output():
    import dataclasses

    @dataclasses.dataclass(slots=True)
    class Reading:
        count: int
        flag: bool

    @cudaq.kernel(output=Reading)
    def reading():
        q = cudaq.qubit()
        mz(q)
        cudaq.log_output(4)
        cudaq.log_output(False)

    assert cudaq.run(reading, shots_count=2) == [Reading(4, False)] * 2


def test_run_of_a_tuple_with_branches_and_conversions():

    @cudaq.kernel(output=tuple[float, bool])
    def arms(c: bool):
        q = cudaq.qubit()
        mz(q)
        if c:
            cudaq.log_output(1)
            cudaq.log_output(1)
            return
        cudaq.log_output(2)
        cudaq.log_output(0)

    assert cudaq.run(arms, True, shots_count=2) == [(1.0, True)] * 2
    assert cudaq.run(arms, False, shots_count=2) == [(2.0, False)] * 2


def test_run_async_of_a_scalar_output():

    @cudaq.kernel(output=int)
    def counted(n: int):
        q = cudaq.qubit()
        mz(q)
        cudaq.log_output(n * 2)

    handle = cudaq.run_async(counted, 4, shots_count=3)
    assert handle.get() == [8, 8, 8]


def test_run_async_of_a_list_and_a_struct_output():

    @cudaq.kernel(output=list[bool])
    def bits():
        q = cudaq.qvector(2)
        x(q[1])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    @cudaq.kernel(output=tuple[int, bool])
    def pair():
        q = cudaq.qubit()
        x(q)
        b = bool(mz(q))
        cudaq.log_output(5)
        cudaq.log_output(b)

    first = cudaq.run_async(bits, shots_count=2)
    second = cudaq.run_async(pair, shots_count=2)
    assert first.get() == [[False, True]] * 2
    assert second.get() == [(5, True)] * 2


def test_run_async_with_no_shots_is_empty():

    @cudaq.kernel(output=bool)
    def one():
        q = cudaq.qubit()
        cudaq.log_output(bool(mz(q)))

    assert cudaq.run_async(one, shots_count=0).get() == []


def test_run_needs_a_declared_output():
    """The return value of a kernel is its own. A kernel that is run declares
    the type of its output, whether or not it returns a value."""

    @cudaq.kernel
    def returns_a_value() -> bool:
        q = cudaq.qubit()
        return mz(q)

    @cudaq.kernel
    def returns_nothing():
        q = cudaq.qubit()
        mz(q)

    for kernel in (returns_a_value, returns_nothing):
        with pytest.raises(RuntimeError, match="declares the type of its"):
            cudaq.run(kernel, shots_count=2)
        with pytest.raises(RuntimeError, match="declares the type of its"):
            cudaq.run_async(kernel, shots_count=2)
