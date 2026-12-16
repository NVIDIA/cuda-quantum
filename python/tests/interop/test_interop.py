# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import os
import subprocess
import sys

import cudaq, pytest


@pytest.fixture(autouse=True)
def run_and_clear_registries():
    yield
    cudaq.__clearKernelRegistries()


def test_registered_cpp_caller_requires_declared_output():
    native = pytest.importorskip('cudaq_test_cpp_dem',
                                 exc_type=ModuleNotFoundError)
    from cudaq._experimental import CompileTarget, CustomTarget, RuntimeEndpoint

    class Endpoint(RuntimeEndpoint):
        supports_jit = False

        def run(self, module, args, **kwargs):
            pytest.fail(
                'native caller reached Python endpoint without an output schema'
            )

    cudaq.set_target('qpp-cpu')
    try:
        assert native.run_native_bit() is True
        cudaq.set_target(
            CustomTarget(runtime_endpoint=Endpoint(),
                         compile_target=CompileTarget(fully_specialize=False)))
        with pytest.raises(RuntimeError,
                           match=r'declares the type of its output'):
            native.run_native_bit()
    finally:
        cudaq.reset_target()


def test_mergeExternal():

    @cudaq.kernel
    def kernel(i: int):
        q = cudaq.qvector(i)
        h(q[0])

    kernel(10)

    otherMod = '''module attributes {quake.mangled_name_map = {__nvqpp__mlirgen__test = "__nvqpp__mlirgen__test_PyKernelEntryPointRewrite"}} {
  func.func @__nvqpp__mlirgen__test() attributes {"cudaq-entrypoint", "cudaq-kernel"} {
    %0 = quake.alloca !quake.veq<2>
    %1 = quake.extract_ref %0[0] : (!quake.veq<2>) -> !quake.ref
    quake.h %1 : (!quake.ref) -> ()
    return
  }
}'''
    newMod = kernel.merge_quake_source(otherMod)
    s = str(newMod)
    assert '__nvqpp__mlirgen__test' in s and '__nvqpp__mlirgen__kernel' in s


def testSynthTwoArgs():

    from typing import Callable

    @cudaq.kernel(disable_quantum_optimization=True)
    def kernel22(k: Callable[[cudaq.qview], None], j: Callable[[cudaq.qview],
                                                               None]):
        q = cudaq.qvector(2)
        k(q)
        j(q)

    @cudaq.kernel
    def callee0(q: cudaq.qview):
        x(q)

    @cudaq.kernel
    def callee1(q: cudaq.qview):
        x(q)

    # Merge callee1 into kernel22 and then kernel22 into that result. The second
    # merge must be a NOP.
    ka = kernel22.merge_kernel(callee1)
    kb = ka.merge_kernel(kernel22)

    counts = cudaq.sample(kb, callee0, callee1)
    print(counts)
    assert '00' in counts and len(counts) == 1


def test_cpp_kernel_from_python_0():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    from cudaq_test_cpp_algo import qstd

    @cudaq.kernel(disable_quantum_optimization=True)
    def callQftAndAnother():
        q = cudaq.qvector(4)
        qstd.qft(q)
        h(q)
        qstd.another(q, 2)

    callQftAndAnother()

    counts = cudaq.sample(callQftAndAnother)
    print(counts)
    assert len(counts) == 1 and '0010' in counts

    # TODO: currently not supported;
    # support and test this instead
    with pytest.raises(RuntimeError) as e:

        @cudaq.kernel(disable_quantum_optimization=True)
        def callQftAndAnother(withAdj: bool):
            q = cudaq.qvector(4)
            qstd.qft(q)
            h(q)
            qstd.another(q, 2)
            if withAdj:
                cudaq.adjoint(qstd.another, q, 2)
                h(q)
                cudaq.adjoint(qstd.qft, q)

        counts = cudaq.sample(callQftAndAnother, True)
        assert len(counts) == 1 and '0000' in counts

    assert "calling cudaq.control or cudaq.adjoint on a kernel defined in C++ is not currently supported" in str(
        e.value)


def test_cpp_kernel_from_python_1():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel(disable_quantum_optimization=True)
    def callQftAndAnother():
        q = cudaq.qvector(4)
        cudaq_test_cpp_algo.qstd.qft(q)
        h(q)
        cudaq_test_cpp_algo.qstd.another(q, 2)

    callQftAndAnother()

    counts = cudaq.sample(callQftAndAnother)
    print(counts)
    assert len(counts) == 1 and '0010' in counts

    # TODO: currently not supported;
    # support and test this instead
    with pytest.raises(RuntimeError) as e:

        @cudaq.kernel(disable_quantum_optimization=True)
        def callQftAndAnother(withAdj: bool):
            q = cudaq.qvector(4)
            cudaq_test_cpp_algo.qstd.qft(q)
            h(q)
            cudaq_test_cpp_algo.qstd.another(q, 2)
            if withAdj:
                cudaq.adjoint(cudaq_test_cpp_algo.qstd.another, q, 2)
                h(q)
                cudaq.adjoint(cudaq_test_cpp_algo.qstd.qft, q)

        counts = cudaq.sample(callQftAndAnother, True)
        assert len(counts) == 1 and '0000' in counts

    assert "calling cudaq.control or cudaq.adjoint on a kernel defined in C++ is not currently supported" in str(
        e.value)


def test_cpp_kernel_from_python_2():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel
    def callUCCSD():
        q = cudaq.qvector(4)
        cudaq_test_cpp_algo.qstd.uccsd(q, 2)

    callUCCSD()

    # TODO: currently not supported;
    # support and enable test
    with pytest.raises(RuntimeError) as e:

        @cudaq.kernel
        def callUCCSD(setControl: bool):
            c, q = cudaq.qubit(), cudaq.qvector(4)
            if setControl:
                x(c)
            cudaq.control(cudaq_test_cpp_algo.qstd.uccsd, c, q, 2)

        counts = cudaq.sample(callUCCSD, False)
        assert len(counts) == 1 and '0000' in counts
        counts = cudaq.sample(callUCCSD, True)
        assert len(counts) > 1

    assert "calling cudaq.control or cudaq.adjoint on a kernel defined in C++ is not currently supported" in str(
        e.value)


def test_cpp_kernel_from_python_3():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel
    def call_c_twice():
        q = cudaq.qvector(4)
        cudaq_test_cpp_algo.qstd.uccsd(q, 2)
        cudaq_test_cpp_algo.qstd.uccsd(q, 2)

    @cudaq.kernel
    def call_call_c_twice():
        call_c_twice()

    call_call_c_twice()


def test_cpp_kernel_from_python_4():
    """Regression test for issue #2348."""
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import qlib

    # Sanity checks
    print(qlib.qstd.qft)
    print(qlib.qstd.another)

    @cudaq.kernel(disable_quantum_optimization=True)
    def callQftAndAnother():
        q = cudaq.qvector(4)
        qlib.qstd.qft(q)
        h(q)
        qlib.qstd.another(q, 2)

    callQftAndAnother()

    counts = cudaq.sample(callQftAndAnother)
    print(counts)
    assert len(counts) == 1 and '0010' in counts


def test_cpp_kernel_calling_cpp_kernel_from_another_file():
    """The captured C++ kernel only declares its callee, whose definition the
    compiler must fetch from the registry."""
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    from cudaq_test_cpp_algo import qstd

    @cudaq.kernel
    def callCallFlip() -> bool:
        q = cudaq.qvector(4)
        qstd.call_flip(q, 2)
        return mz(q[2])

    # The program cannot be cached, so every call compiles it.
    assert callCallFlip()
    assert callCallFlip()


@pytest.mark.parametrize("structural", [False, True])
def test_cpp_kernel_calling_cpp_kernel_from_another_file_in_both_fingerprint_modes(
        structural):
    """The fingerprint mode is read once per process, so re-run the test above
    in a fresh process for each mode."""
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    env = dict(os.environ)
    if structural:
        env["CUDAQ_FINGERPRINT_STRUCTURE"] = "1"
    else:
        env.pop("CUDAQ_FINGERPRINT_STRUCTURE", None)

    test = (f"{__file__}::"
            "test_cpp_kernel_calling_cpp_kernel_from_another_file")
    result = subprocess.run([
        sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "--no-header", test
    ],
                            capture_output=True,
                            text=True,
                            env=env)

    # The child skips rather than fails if it cannot import the module, so
    # require that the test actually passed.
    assert result.returncode == 0 and "1 passed" in result.stdout, (
        "failed with CUDAQ_FINGERPRINT_STRUCTURE="
        f"{env.get('CUDAQ_FINGERPRINT_STRUCTURE', '<unset>')}\n"
        f"{result.stdout}\n{result.stderr}")


def test_callbacks():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel
    def entry(qnum: int):
        qs = cudaq.qvector(qnum)
        h(qs)
        x(qs)

    cudaq_test_cpp_algo.run0(entry, 4)


@pytest.mark.skip(reason="temporarily disabled")
def test_callbacks_b():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel
    def entry(qnum: int):
        qs = cudaq.qvector(qnum)
        h(qs)
        z(qs)

    cudaq_test_cpp_algo.run0b(entry, 4)


def test_callback_with_capture():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel
    def captured_qernel(s: int):
        qs = cudaq.qvector(s)
        h(qs)
        y(qs)
        h(qs)

    egb_spin = 6

    @cudaq.kernel
    def entry():
        captured_qernel(egb_spin)

    cudaq_test_cpp_algo.run1(entry)


def test_callback_with_capture_quantum():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel
    def entry(qs: cudaq.qview):
        h(qs)
        y(qs)
        h(qs)

    cudaq_test_cpp_algo.run2(entry)


def test_callback_with_capture_quantum_and_classical():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel
    def entry(qs: cudaq.qview, i: int):
        h(qs)
        x(qs[i])
        y(qs)
        h(qs)

    cudaq_test_cpp_algo.run3(entry)


def test_callback_with_return():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel
    def entry(qs: cudaq.qview, i: int) -> int:
        h(qs)
        x(qs[i])
        y(qs)
        h(qs)
        return i

    cudaq_test_cpp_algo.run4(entry)


def test_callback_with_callable():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel
    def foo(qs: cudaq.qview):
        x(qs)

    @cudaq.kernel
    def entry(qs: cudaq.qview, i: int) -> int:
        h(qs)
        x(qs[i])
        foo(qs)
        h(qs)
        return i

    cudaq_test_cpp_algo.run4(entry)


def test_py_kernel_from_cpp_with_returns():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel
    def foo() -> list[float]:
        return [1.0, 2.0, 3.0]

    cudaq_test_cpp_algo.run5(foo)

    @cudaq.kernel
    def foo(i: int) -> list[float]:
        if i % 2 == 1:
            f = 1.0
        else:
            f = 0.5
        return [f, 2.0, 3.0]

    cudaq_test_cpp_algo.run6(foo)


def test_measure_handles_survive_python_callback():
    pytest.importorskip('cudaq_test_cpp_dem', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_dem

    @cudaq.kernel
    def measure(qs: cudaq.qview) -> list[cudaq.measure_handle]:
        return mz(qs)

    dem, m2d_rows, num_measurements = \
        cudaq_test_cpp_dem.run_measure_handle_callback(measure)
    assert dem.strip() == 'detector D0'
    assert m2d_rows == [[0]]
    assert num_measurements == 2


def test_measure_handle_created_before_python_callback_survives():
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    import cudaq_test_cpp_algo

    @cudaq.kernel(disable_quantum_optimization=True)
    def callback(qs: cudaq.qview):
        x(qs)

    assert cudaq_test_cpp_algo.run_measure_handle_lifetime(callback)


def test_cpp_kernel_from_builder_apply_call():
    """Test that a kernel builder can call a decorator that itself calls C++ kernels."""
    pytest.importorskip('cudaq_test_cpp_algo', exc_type=ModuleNotFoundError)

    from cudaq_test_cpp_algo import qstd

    @cudaq.kernel(defer_compilation=False, disable_quantum_optimization=True)
    def cppCaller(q: cudaq.qview):
        qstd.qft(q)
        h(q)
        qstd.another(q, 2)

    kernel = cudaq.make_kernel(output=list[bool])
    qubits = kernel.qalloc(4)
    kernel.apply_call(cppCaller, qubits)
    kernel.log_output(kernel.mz(qubits))

    counts = cudaq.sample(kernel)
    print(counts)
    assert len(counts) == 1 and '0010' in counts
