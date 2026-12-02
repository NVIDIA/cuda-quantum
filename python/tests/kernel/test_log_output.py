# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import pytest

import cudaq

# A kernel that has an output declares its type with the `output` argument of
# `cudaq.kernel`. The calls of `cudaq.log_output` in one execution construct a
# value of that type. The output is orthogonal to measurement: a measurement is
# output only if its bit is logged.


def _ir(kernel):
    return str(kernel.qkeModule)


def _evinces(kernel):
    """The outputs the programmer wrote."""
    return [
        l.strip()
        for l in _ir(kernel).splitlines()
        if "quake.evince" in l
    ]


def test_output_type_is_recorded():

    @cudaq.kernel(output=bool)
    def coin():
        q = cudaq.qubit()
        h(q)
        cudaq.log_output(bool(mz(q)))

    ir = _ir(coin)
    assert '"cudaq-output-type" = i1' in ir
    assert len(_evinces(coin)) == 1
    assert "(i1) -> ()" in _evinces(coin)[0]


def test_vector_of_bits():

    @cudaq.kernel(output=list[bool])
    def bits():
        q = cudaq.qvector(2)
        x(q[0])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    assert '"cudaq-output-type" = !cc.sequence<i1>' in _ir(bits)
    assert "(!cc.sequence<i1>) -> ()" in _evinces(bits)[0]


def test_value_converts_to_the_output_type():

    @cudaq.kernel(output=float)
    def widen(n: int):
        q = cudaq.qubit()
        mz(q)
        cudaq.log_output(n)

    assert '"cudaq-output-type" = f64' in _ir(widen)
    assert "(f64) -> ()" in _evinces(widen)[0]


def test_order_of_the_elements_is_the_order_of_the_output():

    @cudaq.kernel(output=list[bool])
    def ordered():
        q = cudaq.qvector(3)
        b0 = bool(mz(q[0]))
        b2 = bool(mz(q[2]))
        cudaq.log_output([b2, b0])

    assert len(_evinces(ordered)) == 1


def test_a_list_is_logged_whole_not_one_element_at_a_time():
    """The size of a list is not in its type, so a list has no end if it is
    logged piece by piece."""

    @cudaq.kernel(output=list[bool])
    def by_element():
        q = cudaq.qubit()
        cudaq.log_output(bool(mz(q)))

    with pytest.raises(RuntimeError, match="cannot convert value of type"):
        by_element.qkeModule


def test_a_measurement_is_not_an_output():
    """A kernel that measures, and logs nothing, has no output."""

    @cudaq.kernel
    def unlogged():
        q = cudaq.qubit()
        h(q)
        mz(q)

    assert "quake.mz" in _ir(unlogged)
    assert _evinces(unlogged) == []


def test_a_declared_list_must_be_logged():
    """The output is a list even if it is empty, and a list is one call."""

    @cudaq.kernel(output=list[bool])
    def silent():
        q = cudaq.qubit()
        mz(q)

    with pytest.raises(RuntimeError, match=r"logs 0 value\(s\) instead of 1"):
        silent.qkeModule


def test_a_scalar_output_takes_exactly_one_call():

    @cudaq.kernel(output=bool)
    def twice():
        q = cudaq.qubit()
        b = bool(mz(q))
        cudaq.log_output(b)
        cudaq.log_output(b)

    with pytest.raises(RuntimeError, match=r"logs 2 value\(s\) instead of 1"):
        twice.qkeModule


def test_a_scalar_output_must_be_logged():

    @cudaq.kernel(output=bool)
    def silent():
        q = cudaq.qubit()
        mz(q)

    with pytest.raises(RuntimeError, match=r"logs 0 value\(s\) instead of 1"):
        silent.qkeModule


def test_return_value_is_orthogonal_to_the_output():

    @cudaq.kernel(output=float)
    def both(n: int) -> int:
        q = cudaq.qubit()
        mz(q)
        cudaq.log_output(1.5)
        return n + 1

    assert '"cudaq-output-type" = f64' in _ir(both)
    assert "return" in _ir(both)
    assert len(_evinces(both)) == 1


def test_kernel_without_output_is_unchanged():

    @cudaq.kernel
    def plain():
        q = cudaq.qubit()
        h(q)

    assert "cudaq-output-type" not in _ir(plain)
    assert _evinces(plain) == []


def test_log_output_needs_a_declared_output():

    @cudaq.kernel
    def undeclared():
        q = cudaq.qubit()
        cudaq.log_output(True)

    with pytest.raises(RuntimeError, match="declares the type of its output"):
        undeclared.qkeModule


def test_a_qubit_is_not_an_output():

    @cudaq.kernel(output=bool)
    def log_qubit():
        q = cudaq.qubit()
        cudaq.log_output(q)

    with pytest.raises(RuntimeError, match="takes a classical value"):
        log_qubit.qkeModule


def test_a_measure_handle_is_not_an_output():

    @cudaq.kernel(output=bool)
    def log_handle():
        q = cudaq.qubit()
        cudaq.log_output(mz(q))

    with pytest.raises(RuntimeError, match="measure with `mz`"):
        log_handle.qkeModule


def test_a_register_of_handles_is_not_an_output():

    @cudaq.kernel(output=list[bool])
    def log_handles():
        q = cudaq.qvector(2)
        cudaq.log_output(mz(q))

    with pytest.raises(RuntimeError, match="measure with `mz`"):
        log_handles.qkeModule


def test_value_of_another_type_is_an_error():
    """A number converts to the output type, as the argument of a call does. A
    list is not a number."""

    @cudaq.kernel(output=float)
    def wrong_type():
        cudaq.log_output([1.0, 2.0])

    with pytest.raises(RuntimeError, match="cannot convert value of type"):
        wrong_type.qkeModule


def test_output_must_be_a_type():
    with pytest.raises(TypeError, match="type of the record"):

        @cudaq.kernel(output="nonsense")
        def bad():
            pass


def test_only_an_entry_point_has_an_output():

    @cudaq.kernel(output=bool)
    def helper(q: cudaq.qubit):
        cudaq.log_output(True)

    with pytest.raises(RuntimeError, match="entry-point kernel"):
        helper.qkeModule


def test_the_count_is_per_path():
    """Each branch logs the one value a scalar takes, so every path logs one."""

    @cudaq.kernel(output=int)
    def branches(cond: bool):
        q = cudaq.qubit()
        mz(q)
        if cond:
            cudaq.log_output(1)
            return
        cudaq.log_output(0)

    branches.qkeModule
    assert len(_evinces(branches)) >= 1


def test_a_count_no_path_can_have_is_an_error():

    @cudaq.kernel(output=int)
    def twice_on_every_path(cond: bool):
        q = cudaq.qubit()
        mz(q)
        if cond:
            cudaq.log_output(1)
            cudaq.log_output(1)
        else:
            cudaq.log_output(0)
            cudaq.log_output(0)

    with pytest.raises(RuntimeError, match=r"logs 2 value\(s\) instead of 1"):
        twice_on_every_path.qkeModule


def test_a_struct_output_is_logged_member_by_member():
    """The members of a tuple are logged by one call each, in the order of the
    members, and the IR has a struct, whatever the layout of a tuple is."""

    @cudaq.kernel(output=tuple[int, bool, float])
    def triple():
        q = cudaq.qubit()
        mz(q)
        cudaq.log_output(3)
        cudaq.log_output(True)
        cudaq.log_output(1.5)

    ir = _ir(triple)
    assert '"cudaq-output-type" = !cc.struct<"tuple" {i64, i1, f64}' in ir
    evinces = _evinces(triple)
    assert [("(i64) -> ()" in e, "(i1) -> ()" in e, "(f64) -> ()" in e)
            for e in evinces] == [(True, False, False), (False, True, False),
                                  (False, False, True)]


def test_a_member_converts_to_the_type_at_its_position():
    """The value of a call is converted to the member it logs, as an argument
    of a call is."""

    @cudaq.kernel(output=tuple[float, bool])
    def converted():
        q = cudaq.qubit()
        mz(q)
        cudaq.log_output(3)
        cudaq.log_output(1)

    ir = _ir(converted)
    assert '"cudaq-output-type" = !cc.struct<"tuple" {f64, i1}' in ir
    assert [
        "(f64) -> ()" in e or "(i1) -> ()" in e for e in _evinces(converted)
    ] == [True, True]


def test_a_struct_takes_a_call_for_each_member_and_no_more():

    @cudaq.kernel(output=tuple[int, bool])
    def too_many():
        q = cudaq.qubit()
        mz(q)
        cudaq.log_output(3)
        cudaq.log_output(True)
        cudaq.log_output(4)

    with pytest.raises(RuntimeError, match="more than 2 times"):
        too_many.qkeModule


def test_the_arms_of_a_branch_each_log_the_members_in_order():

    @cudaq.kernel(output=tuple[int, float])
    def arms(c: bool):
        q = cudaq.qubit()
        mz(q)
        if c:
            cudaq.log_output(1)
            cudaq.log_output(2.5)
            return
        cudaq.log_output(3)
        cudaq.log_output(4.5)

    arms.qkeModule


def test_every_member_of_a_struct_must_be_logged():

    @cudaq.kernel(output=tuple[int, bool])
    def short():
        q = cudaq.qubit()
        mz(q)
        cudaq.log_output(3)

    with pytest.raises(RuntimeError, match=r"logs 1 value\(s\) instead of 2"):
        short.qkeModule
