# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import pytest
import cudaq
import re

import numpy as np


@cudaq.kernel
def bell_pair():
    q = cudaq.qvector(2)
    h(q[0])
    cx(q[0], q[1])
    mz(q)


@cudaq.kernel
def kernel_loop_params(numQubits: int):
    q = cudaq.qvector(numQubits)
    h(q)
    for i in range(numQubits - 1):
        cx(q[i], q[i + 1])
    for i in range(numQubits):
        mz(q[i])


@cudaq.kernel
def kernel_loop():
    numQubits = 5
    q = cudaq.qvector(numQubits)
    h(q)
    for i in range(4):
        cx(q[i], q[i + 1])
    for i in range(numQubits):
        mz(q[i])


@cudaq.kernel
def kernel_vector():
    c = [1. / np.sqrt(2.), 1. / np.sqrt(2.), 0., 0.]
    q = cudaq.qvector(c)
    mz(q)


@cudaq.kernel
def kernel_with_call():

    def inner():
        q = cudaq.qvector(2)
        x(q[0])
        mz(q)

    inner()


@cudaq.kernel
def kernel_returns_bool() -> bool:
    return False


@cudaq.kernel
def kernel_measures_and_returns() -> bool:
    q = cudaq.qubit()
    x(q)
    return mz(q)


def test_translate_openqasm():
    asm = cudaq.translate(bell_pair, format="openqasm2")
    assert "qreg var0[2];" in asm


def test_translate_openqasm_negated_custom_control():
    cudaq.register_operation("custom_x", np.array([[0, 1], [1, 0]]))

    @cudaq.kernel
    def kernel():
        q = cudaq.qvector(2)
        h(q[0])
        x(q[1])
        custom_x.ctrl(~q[0], q[1])

    @cudaq.kernel
    def reference():
        q = cudaq.qvector(2)
        h(q[0])
        x(q[1])
        x(q[0])
        custom_x.ctrl(q[0], q[1])
        x(q[0])

    assert cudaq.translate(kernel, format="openqasm2") == cudaq.translate(
        reference, format="openqasm2")


def test_translate_openqasm_with_ignored_args():
    with pytest.raises(RuntimeError) as e:
        asm = cudaq.translate(bell_pair, 5, format="openqasm2")
    assert 'Invalid number of argu' in repr(e)


def test_translate_openqasm_loop():
    asm = cudaq.translate(kernel_loop, format="openqasm2")
    assert "qreg var0[5];" in asm


def test_translate_openqasm_vector():
    asm = cudaq.translate(kernel_vector, format="openqasm2")
    assert 'translation failed' in asm


def test_translate_openqasm_with_args():
    with pytest.raises(RuntimeError) as e:
        print(cudaq.translate(kernel_loop_params, 5, format="openqasm2"))
    assert 'Use synthesize before translate' in repr(e)


def test_translate_openqasm_synth():
    synth = cudaq.synthesize(kernel_loop_params, 4)
    asm = cudaq.translate(synth, format="openqasm2")
    assert "measure var0[3] -> var8[0]" in asm


def test_translate_openqasm_call():
    # Optimization removes idle qubits, so the callee applies a gate.
    asm = cudaq.translate(kernel_with_call, format="openqasm2")
    assert 'qreg var0[2];' in asm
    assert 'x var0[0];' in asm


def test_translate_openqasm_return_typed_kernel():
    asm = cudaq.translate(kernel_returns_bool, format="openqasm2")
    assert "OPENQASM 2.0;" in asm


def test_translate_qir():
    qir = cudaq.translate(bell_pair, format="qir")
    pattern = r"call .* @__quantum__rt__qubit_allocate.*call .* @__quantum__rt__qubit_allocate"
    assert re.search(pattern, qir, re.DOTALL), f"{qir} content mismatch"


def test_translate_qir_ignored_args():
    with pytest.raises(RuntimeError) as e:
        qir = cudaq.translate(bell_pair, 5, format="qir")
    assert 'Invalid number of argu' in repr(e)


def test_translate_qir_with_args():
    qir = cudaq.translate(kernel_loop_params, 5, format="qir")
    pattern = r"call .* @__quantum__rt__qubit_allocate.*call .* @__quantum__rt__qubit_allocate.*call .* @__quantum__rt__qubit_allocate.*call .* @__quantum__rt__qubit_allocate.*call .* @__quantum__rt__qubit_allocate"
    assert re.search(pattern, qir, re.DOTALL), f"{qir} content mismatch"


def test_translate_qir_bool_list_args():
    # Translation substitutes the arguments, so a `list[bool]` must be packed
    # for argument synthesis rather than in the run-time layout.

    @cudaq.kernel
    def flip(bits: list[bool]):
        qubits = cudaq.qvector(len(bits))
        for i in range(len(bits)):
            if bits[i]:
                x(qubits[i])

    qir = cudaq.translate(flip, [True, False, True], format="qir")
    qubits = re.findall(r"(%\d+) = call ptr @__quantum__rt__qubit_allocate\(\)",
                        qir)
    flipped = re.findall(r"call void @__quantum__qis__x\(ptr (%\d+)\)", qir)
    assert flipped == [qubits[0], qubits[2]], qir


def test_translate_qir_call():
    qir = cudaq.translate(kernel_with_call, format="qir")
    # The callee is inlined, so the kernel is the only function defined and it
    # applies the callee's gate.
    assert len(re.findall(r"^define ", qir, re.MULTILINE)) == 1, qir
    assert qir.count("call void @__quantum__qis__x(") == 1, qir
    assert "@__quantum__qis__mz" in qir, qir


def test_translate_qir_base():
    qir = cudaq.translate(bell_pair, format="qir-base")
    assert '"qir_profiles"="base_profile"' in qir


def test_translate_qir_base_ignored_args():
    with pytest.raises(RuntimeError) as e:
        qir = cudaq.translate(bell_pair, 5, format="qir-base")
    assert 'Invalid number of argu' in repr(e)


def test_translate_qir_base_args():
    # The arguments of a synthesized kernel are baked in, so giving values for
    # them is harmless. They are dropped.
    synth = cudaq.synthesize(kernel_loop_params, 5)
    with_args = cudaq.translate(synth, 5, format="qir-base")
    assert with_args == cudaq.translate(synth, format="qir-base")
    assert '"qir_profiles"="base_profile"' in with_args


def test_translate_qir_adaptive():
    qir = cudaq.translate(bell_pair, format="qir-adaptive")
    assert '"qir_profiles"="adaptive_profile"' in qir


def test_translate_qir_adaptive_ignored_args():
    with pytest.raises(RuntimeError) as e:
        qir = cudaq.translate(bell_pair, 5, format="qir-adaptive")
    assert 'Invalid number of argu' in repr(e)


def test_translate_qir_adaptive_args():
    # The arguments of a synthesized kernel are baked in, so giving values for
    # them is harmless. They are dropped.
    synth = cudaq.synthesize(kernel_loop_params, 5)
    with_args = cudaq.translate(synth, 5, format="qir-adaptive")
    assert with_args == cudaq.translate(synth, format="qir-adaptive")
    assert '"qir_profiles"="adaptive_profile"' in with_args


def test_translate_qir_return_typed_kernel():
    qir = cudaq.translate(kernel_returns_bool, format="qir")
    assert "define i1 @__nvqpp__mlirgen__" in qir
    assert "ret i1 false" in qir


@pytest.mark.parametrize("fmt,expected", [
    ("qir", "define i1 @__nvqpp__mlirgen__"),
    ("qir-base", '"qir_profiles"="base_profile"'),
    ("qir-adaptive", '"qir_profiles"="adaptive_profile"'),
])
def test_translate_return_typed_kernel_qir_profiles(fmt, expected):
    qir = cudaq.translate(kernel_measures_and_returns, format=fmt)
    assert expected in qir


def test_translate_qir_return_typed_kernel_with_emulated_target():
    cudaq.set_target("ionq", emulate=True)
    try:
        qir = cudaq.translate(kernel_returns_bool, format="qir")
        assert "ret i1 false" in qir
    finally:
        cudaq.reset_target()


# A launch passes the arguments followed by storage for the result. Translation
# also hands the arguments to the compiler, which checks their count against
# the kernel's signature, so a kernel that both takes arguments and returns a
# value used to be rejected with an arity error.
@cudaq.kernel
def kernel_args_return_bool(num_rounds: int, decoder_id: int) -> bool:
    # Gates on distinct qubits, so the optimizer cannot cancel them.
    qubits = cudaq.qvector(num_rounds)
    for round_idx in range(num_rounds):
        x(qubits[round_idx])
        if decoder_id == 1:
            h(qubits[round_idx])
    return mz(qubits[0])


@cudaq.kernel
def kernel_args_return_int(n: int) -> int:
    q = cudaq.qubit()
    for _ in range(n):
        x(q)
    return n


@cudaq.kernel
def kernel_args_return_float(angle: float) -> float:
    q = cudaq.qubit()
    rx(angle, q)
    return angle


@cudaq.kernel
def kernel_args_return_list(n: int) -> list[bool]:
    q = cudaq.qvector(n)
    return mz(q)


@pytest.mark.parametrize("fmt", ["qir", "qir-base", "qir-adaptive"])
@pytest.mark.parametrize("kernel,args", [
    (kernel_args_return_bool, (3, 0)),
    (kernel_args_return_int, (3,)),
    (kernel_args_return_float, (0.5,)),
    (kernel_args_return_list, (2,)),
])
def test_translate_kernel_with_args_and_return_value(kernel, args, fmt):
    if kernel is kernel_args_return_list and fmt == "qir-base":
        pytest.skip("the base profile cannot return an array, with or "
                    "without arguments")
    qir = cudaq.translate(kernel, *args, format=fmt)
    assert "define" in qir
    assert "__quantum__" in qir


def test_translate_specializes_args_of_kernel_returning_a_value():
    """The argument values must still reach the translated program."""

    def count_x(rounds):
        qir = cudaq.translate(kernel_args_return_bool,
                              rounds,
                              0,
                              format="qir-base")
        return len(re.findall(r"call void @__quantum__qis__x__body", qir))

    assert count_x(2) == 2
    assert count_x(5) == 5


def test_translate_kernel_with_args_and_return_value_rejects_extra_arg():
    # Appending the result buffer must not hide a wrong argument count.
    with pytest.raises(RuntimeError, match="Invalid number of arguments"):
        cudaq.translate(kernel_args_return_int, 3, 4, format="qir-base")


# With no arguments to pass, the compiler has no arity to check. The result
# storage must not be passed alone, or the compiler expects the formal
# arguments that were not given. These kernels return a value, but no argument
# reaches the launch: a synthesized kernel has its arguments baked in, and the
# other ignores its argument.
@cudaq.kernel
def kernel_ignoring_arg_returns_bool(unused: int) -> bool:
    q = cudaq.qubit()
    x(q)
    return mz(q)


@pytest.mark.parametrize("fmt", ["qir", "qir-base", "qir-adaptive"])
def test_translate_synthesized_kernel_returning_a_value(fmt):
    synth = cudaq.synthesize(kernel_args_return_bool, 2, 0)
    qir = cudaq.translate(synth, format=fmt)
    assert "define" in qir
    assert len(re.findall(r"call void @__quantum__qis__x(?:__body)?\(",
                          qir)) == 2


@pytest.mark.parametrize("fmt", ["qir", "qir-base", "qir-adaptive"])
def test_translate_kernel_ignoring_arg_returns_a_value(fmt):
    qir = cudaq.translate(kernel_ignoring_arg_returns_bool, format=fmt)
    assert "define" in qir
    assert len(re.findall(r"call void @__quantum__qis__x(?:__body)?\(",
                          qir)) == 1


# `launch_args_required` counts only the arguments that the kernel body uses.
# An argument that is ignored still occupies a position, so translation used to
# reject every way of calling it: all the arguments, because the count did not
# match, and fewer arguments, because the kernel needs them all.
@cudaq.kernel
def kernel_with_ignored_arg(num_qubits: int, ignored: int):
    qubits = cudaq.qvector(num_qubits)
    for i in range(num_qubits):
        x(qubits[i])


@cudaq.kernel
def kernel_with_leading_ignored_arg(ignored: int, num_qubits: int) -> bool:
    qubits = cudaq.qvector(num_qubits)
    for i in range(num_qubits):
        x(qubits[i])
    return mz(qubits[0])


@pytest.mark.parametrize("fmt", ["qir", "qir-base", "qir-adaptive"])
def test_translate_kernel_with_ignored_arg(fmt):
    qir = cudaq.translate(kernel_with_ignored_arg, 3, 99, format=fmt)
    assert "define" in qir


@pytest.mark.parametrize("fmt", ["qir-base", "qir-adaptive"])
def test_translate_ignored_arg_does_not_change_the_program(fmt):
    """The value given for an ignored argument has no effect."""
    first = cudaq.translate(kernel_with_ignored_arg, 3, 0, format=fmt)
    second = cudaq.translate(kernel_with_ignored_arg, 3, 7, format=fmt)
    assert first == second


def test_translate_ignored_arg_uses_the_other_args():
    """The argument that is used is still substituted."""

    def count_x(n):
        qir = cudaq.translate(kernel_with_ignored_arg, n, 0, format="qir-base")
        return len(re.findall(r"call void @__quantum__qis__x__body", qir))

    assert count_x(2) == 2
    assert count_x(4) == 4


def test_translate_ignored_leading_arg_with_return_value():
    qir = cudaq.translate(kernel_with_leading_ignored_arg,
                          99,
                          3,
                          format="qir-base")
    assert len(re.findall(r"call void @__quantum__qis__x__body", qir)) == 3


def test_translate_ignored_arg_still_requires_all_args():
    # The ignored argument cannot be left out, and nothing hides that.
    with pytest.raises(RuntimeError, match="Invalid number of arguments"):
        cudaq.translate(kernel_with_ignored_arg, 3, format="qir-base")
    with pytest.raises(RuntimeError, match="Invalid number of arguments"):
        cudaq.translate(kernel_with_ignored_arg, format="qir-base")
    with pytest.raises(RuntimeError, match="Invalid number of arguments"):
        cudaq.translate(kernel_with_ignored_arg, 3, 4, 5, format="qir-base")


@pytest.mark.parametrize("fmt",
                         ["qir", "qir-base", "qir-adaptive", "openqasm2"])
def test_translate_synthesized_kernel_with_or_without_args(fmt):
    """Arguments of a synthesized kernel may be given or left out."""
    synth = cudaq.synthesize(kernel_loop_params, 5)
    without_args = cudaq.translate(synth, format=fmt)
    with_args = cudaq.translate(synth, 5, format=fmt)
    assert with_args == without_args
    # The given value is not what the program is built from.
    assert cudaq.translate(synth, 99, format=fmt) == without_args


def test_translate_synthesized_kernel_rejects_wrong_arg_count():
    synth = cudaq.synthesize(kernel_loop_params, 5)
    with pytest.raises(RuntimeError, match="Invalid number of arguments"):
        cudaq.translate(synth, 5, 6, format="qir")


@cudaq.kernel
def kernel_ignoring_all_args(unused_a: int, unused_b: float):
    q = cudaq.qvector(2)
    h(q[0])
    cx(q[0], q[1])
    mz(q)


@pytest.mark.parametrize("fmt", ["qir", "qir-base", "qir-adaptive"])
def test_translate_kernel_ignoring_all_args(fmt):
    """Like a synthesized kernel, it takes its arguments or none."""
    without_args = cudaq.translate(kernel_ignoring_all_args, format=fmt)
    with_args = cudaq.translate(kernel_ignoring_all_args, 1, 2.0, format=fmt)
    assert with_args == without_args
