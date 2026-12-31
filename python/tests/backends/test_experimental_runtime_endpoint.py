# ============================================================================ #

# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# Tests for defining a CUDA-Q runtime endpoint in Python.
#
# An endpoint is a plain object implementing one or more of the protocols in
# `cudaq._experimental`. Installing it as part of a `CustomTarget` redirects
# the *launch* step of `cudaq.sample` / `observe` / `run` into that object,
# while compilation uses the paired compile target.

import cudaq
import cudaq.mlir.ir as mlir
import pytest

from cudaq._experimental import CompileTarget, CustomTarget
from cudaq._experimental.runtime_endpoint import (
    RuntimeEndpoint,
    SupportsRun,
    SupportsSample,
    SupportsObserve,
    SupportsDem,
    SupportsEstimate,
)
from cudaq.mlir._mlir_libs._quakeDialects import cudaq_runtime


@pytest.fixture(scope="function", autouse=True)
def reset():
    cudaq.reset_target()
    yield
    cudaq.reset_target()


@cudaq.kernel
def kernel(n_qubits: int, array: list[int]):
    qbs = cudaq.qvector(n_qubits)
    h(qbs[0])


@cudaq.kernel
def returning_kernel() -> int:
    q = cudaq.qubit()
    return 1


@cudaq.kernel
def return_bit() -> bool:
    q = cudaq.qubit()
    h(q)
    return mz(q)


@cudaq.kernel
def return_bits() -> list[bool]:
    q = cudaq.qvector(2)
    h(q[0])
    return mz(q)


def set_custom_target(endpoint, compile_target=None):
    if compile_target is None:
        compile_target = CompileTarget(fully_specialize=False,
                                       argument_synth_change_semantics=False)
    cudaq.set_target(
        CustomTarget(runtime_endpoint=endpoint, compile_target=compile_target))


class DemoEndpoint(RuntimeEndpoint):
    """Records every launch and returns a canned result."""

    def __init__(self):
        self.calls = []
        self.mlir_module = None

    def sample(self, module, args, **kwargs):
        self.calls.append(("sample", repr(args), kwargs))
        self.mlir_module = module.mlir_module
        return cudaq.SampleResult({"00": kwargs["shots_count"]})

    def observe(self, module, args, **kwargs):
        self.calls.append(("observe", repr(args), kwargs))
        self.mlir_module = module.mlir_module
        return cudaq.ObserveResult(0.25, kwargs["spin_operator"],
                                   cudaq.SampleResult())

    def dem_from_kernel(self, module, args, **kwargs):
        self.calls.append(("dem_from_kernel", repr(args), kwargs))
        self.mlir_module = module.mlir_module
        return cudaq.DEMResult(dem="error(0.125) D0 L0",
                               m2d=[[0]],
                               m2o=[[0]],
                               num_detectors=1,
                               num_observables=1,
                               num_measurements=1)

    def estimate(self, module, args, **kwargs):
        self.calls.append(("estimate", repr(args), kwargs))
        self.mlir_module = module.mlir_module
        self.resource_counts = module.resource_counts
        return cudaq.EstimateResult(annotations={"estimated_by": "demo"})


def test_protocol_conformance():
    endpoint = DemoEndpoint()
    assert isinstance(BooleanRunEndpoint([]), SupportsRun)
    assert isinstance(endpoint, SupportsSample)
    assert isinstance(endpoint, SupportsObserve)
    assert isinstance(endpoint, SupportsDem)
    assert isinstance(endpoint, SupportsEstimate)


def test_rejects_non_endpoint():

    class NotAnEndpoint:
        pass

    with pytest.raises(TypeError, match="not a valid runtime endpoint"):
        set_custom_target(NotAnEndpoint())


def test_remove_function():

    class DummyEndpoint:

        def sample(self, module, args, **kwargs):
            pass

    endpoint = DummyEndpoint()
    set_custom_target(endpoint)
    del DummyEndpoint.sample
    with pytest.raises(
            RuntimeError,
            match=
            "Expected runtime endpoint of type 'DummyEndpoint' to implement 'sample'"
    ):
        cudaq.sample(kernel, 1, [1, 2, 3], shots_count=1)


def test_direct_kernel_launch_is_not_supported():
    endpoint = DemoEndpoint()
    set_custom_target(endpoint)

    with pytest.raises(
            RuntimeError,
            match="This runtime endpoint does not support launching a kernel "
            "without a launch policy"):
        kernel(1, [1, 2, 3])

    assert endpoint.calls == []


def test_sample_launch():
    endpoint = DemoEndpoint()
    set_custom_target(endpoint)

    assert endpoint.calls == []
    result = cudaq.sample(kernel, 1, [1, 2, 3], shots_count=12)

    assert len(endpoint.calls) == 1
    name, args, kwargs = endpoint.calls[0]
    assert name == "sample"
    # The first argument is a scalar and decodes; the vector does not.
    assert args == "KernelArgs([1, <instance of !cc.sequence<i64>>])"
    assert kwargs["shots_count"] == 12
    assert kwargs["explicit_measurements"] is False

    # The counts produced by the endpoint reach the caller.
    assert result["00"] == 12
    assert isinstance(endpoint.mlir_module, mlir.Module)


class BooleanRunEndpoint(RuntimeEndpoint):

    def __init__(self, batches, *, batched=False, jit=True):
        self.batches = iter(batches)
        self.calls = []
        self.is_emulated = batched
        self.supports_jit = jit

    def run(self, module, args, *, shots_count, noise_model):
        assert noise_model is None
        self.calls.append(shots_count)
        return next(self.batches)


@pytest.mark.parametrize("kernel,results", [
    (return_bit, [True, False, True]),
    (return_bits, [[], [True], [False, True, False]]),
])
@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("jit", [True, False])
def test_run_returns_typed_shots(kernel, results, batched, jit):
    batches = [results] if batched else [[shot] for shot in results]
    endpoint = BooleanRunEndpoint(batches, batched=batched, jit=jit)
    set_custom_target(endpoint)
    assert cudaq.run(kernel, shots_count=3) == results
    assert endpoint.calls == ([3] if batched else [1, 1, 1])


@pytest.mark.parametrize("kernel,results", [
    (return_bit, [True, False, True]),
    (return_bits, [[], [True], [False, True, False]]),
])
@pytest.mark.parametrize("jit", [True, False])
def test_run_batches_shots_from_supports_batched_run(kernel, results, jit):

    class BatchedRunEndpoint(BooleanRunEndpoint):
        supports_batched_run = True

    endpoint = BatchedRunEndpoint([results], jit=jit)
    set_custom_target(endpoint)
    # The capability batches the shots without declaring an emulator.
    assert cudaq.get_target().is_emulated() is False
    assert cudaq.run(kernel, shots_count=3) == results
    assert endpoint.calls == [3]


@pytest.mark.parametrize("kernel,results", [
    (return_bit, [True]),
    (return_bits, [[True, False]]),
])
def test_run_reads_return_type_after_qir_lowering(kernel, results):
    endpoint = BooleanRunEndpoint([results], jit=False)
    set_custom_target(
        endpoint,
        CompileTarget(custom_pipeline="codegen-for-qir",
                      fully_specialize=False))
    assert cudaq.run(kernel, shots_count=1) == results
    assert endpoint.calls == [1]


def test_run_reads_scalar_argument_after_qir_lowering():

    @cudaq.kernel
    def measured_bit(count: int) -> bool:
        q = cudaq.qubit()
        if count > 7:
            x(q)
        return mz(q)

    class ArgumentEndpoint(RuntimeEndpoint):
        supports_jit = False

        def __init__(self):
            self.counts = []

        def run(self, module, args, **kwargs):
            self.counts.append(args[0])
            return [args[0] > 7] * kwargs["shots_count"]

    endpoint = ArgumentEndpoint()
    set_custom_target(
        endpoint,
        CompileTarget(custom_pipeline="codegen-for-qir",
                      fully_specialize=False))
    assert cudaq.run(measured_bit, 7, shots_count=1) == [False]
    assert cudaq.run(measured_bit, 8, shots_count=1) == [True]
    assert endpoint.counts == [7, 8]


class ListSubclass(list):
    pass


@pytest.mark.parametrize("kernel,batch,error,message", [
    (return_bit, (True,), TypeError, "list of shots, got 'tuple'"),
    (return_bit, ListSubclass(
        [True]), TypeError, "list of shots, got 'ListSubclass'"),
    (return_bit, [], ValueError, "batch length 0 does not match shot count 1"),
    (return_bits, [[], []
                  ], ValueError, "batch length 2 does not match shot count 1"),
    (return_bit, [1], TypeError, "Expected a bool for shot 0, got 'int'"),
    (return_bits, [True], TypeError, "list of bools for shot 0, got 'bool'"),
    (return_bits, [ListSubclass([True])
                  ], TypeError, "list of bools for shot 0, got 'ListSubclass'"),
    (return_bits, [[True, 1]], TypeError,
     "Expected a bool for shot 0, element 1, got 'int'"),
])
def test_run_rejects_invalid_results(kernel, batch, error, message):
    set_custom_target(BooleanRunEndpoint([batch], batched=True))
    with pytest.raises(error, match=message):
        cudaq.run(kernel, shots_count=1)


def test_run_checks_kernel_type_before_calling_endpoint():
    endpoint = BooleanRunEndpoint([[True]])
    set_custom_target(endpoint)
    with pytest.raises(TypeError,
                       match="kernel 'returning_kernel' has return type 'i64'"):
        cudaq.run(returning_kernel, shots_count=1)
    assert endpoint.calls == []


def test_remote_endpoint_does_not_dispatch_synchronous_run():
    endpoint = BooleanRunEndpoint([])
    endpoint.is_remote = True
    set_custom_target(endpoint)
    with pytest.raises(RuntimeError, match="run.*not yet supported"):
        cudaq.run(return_bit, shots_count=1)
    assert endpoint.calls == []


def test_run_async_does_not_dispatch_synchronous_run():
    endpoint = BooleanRunEndpoint([])
    set_custom_target(endpoint)
    with pytest.raises(RuntimeError, match="does not support enqueueAsyncTask"):
        cudaq.run_async(return_bit, shots_count=1).get()
    assert endpoint.calls == []


def test_run_rejects_noise_before_calling_endpoint():
    endpoint = BooleanRunEndpoint([])
    set_custom_target(endpoint)
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("h", cudaq.BitFlipChannel(0.01))
    with pytest.raises(RuntimeError, match="does not support set_noise"):
        cudaq.run(return_bit, shots_count=1, noise_model=noise)
    assert endpoint.calls == []


def test_run_rejects_invalid_element_in_a_later_shot():
    set_custom_target(BooleanRunEndpoint([[True, False, 1]], batched=True))
    with pytest.raises(TypeError,
                       match="Expected a bool for shot 2, got 'int'"):
        cudaq.run(return_bit, shots_count=3)


@pytest.mark.parametrize("fail", [False, True])
def test_run_arguments_are_valid_only_during_callback(fail):

    @cudaq.kernel
    def with_argument(count: int) -> bool:
        q = cudaq.qubit()
        if count > 2:
            x(q)
        return mz(q)

    class RetainingEndpoint(RuntimeEndpoint):
        supports_jit = False

        def run(self, module, args, **kwargs):
            self.args = args
            self.value = args[0]
            if fail:
                raise ValueError("endpoint failed")
            return [True]

    endpoint = RetainingEndpoint()
    set_custom_target(endpoint)
    if fail:
        with pytest.raises(ValueError, match="endpoint failed"):
            cudaq.run(with_argument, 5, shots_count=1)
    else:
        assert cudaq.run(with_argument, 5, shots_count=1) == [True]
    assert endpoint.value == 5
    with pytest.raises(RuntimeError, match="unknown number of arguments"):
        len(endpoint.args)
    with pytest.raises(RuntimeError, match="unknown argument type"):
        endpoint.args[0]


def test_sample_arguments_are_valid_only_during_callback():

    @cudaq.kernel
    def with_argument(count: int):
        q = cudaq.qubit()
        if count > 2:
            x(q)

    class RetainingEndpoint(RuntimeEndpoint):
        supports_jit = False

        def sample(self, module, args, *, shots_count, **kwargs):
            self.args = args
            self.value = args[0]
            return cudaq.SampleResult({"1": shots_count})

    endpoint = RetainingEndpoint()
    set_custom_target(endpoint)
    assert cudaq.sample(with_argument, 5, shots_count=10).count("1") == 10
    assert endpoint.value == 5
    with pytest.raises(RuntimeError, match="unknown number of arguments"):
        len(endpoint.args)


def test_observe_launch():
    endpoint = DemoEndpoint()
    set_custom_target(endpoint)

    result = cudaq.observe(kernel, cudaq.spin.x(0), 2, [])

    assert len(endpoint.calls) == 1
    name, args, kwargs = endpoint.calls[0]
    assert name == "observe"
    assert args == "KernelArgs([2, <instance of !cc.sequence<i64>>])"
    assert str(kwargs["spin_operator"]) == str(cudaq.spin.x(0))

    assert result.expectation() == pytest.approx(0.25)
    assert isinstance(endpoint.mlir_module, mlir.Module)


def test_dem_launch():
    endpoint = DemoEndpoint()
    set_custom_target(endpoint)

    noise = cudaq.NoiseModel()
    result = cudaq.dem_from_kernel(kernel,
                                   1, [1, 2, 3],
                                   noise_model=noise,
                                   decompose_errors=True)

    assert len(endpoint.calls) == 1
    name, args, kwargs = endpoint.calls[0]
    assert name == "dem_from_kernel"
    assert args == "KernelArgs([1, <instance of !cc.sequence<i64>>])"
    # The noise model arrives as the very object that was passed in.
    assert kwargs["noise_model"] is noise
    assert kwargs["decompose_errors"] is True
    assert kwargs["fold_loops"] is False
    # `dem_from_kernel` defaults this one on.
    assert kwargs["return_measurement_matrices"] is True
    assert kwargs["approximate_disjoint_errors_threshold"] == 0.0

    # The DEM produced by the endpoint reaches the caller.
    assert result.dem == "error(0.125) D0 L0"
    assert result.num_detectors == 1
    assert isinstance(endpoint.mlir_module, mlir.Module)


def test_dem_launch_without_noise_model():
    endpoint = DemoEndpoint()
    set_custom_target(endpoint)

    cudaq.dem_from_kernel(kernel, 1, [1, 2, 3])

    _, _, kwargs = endpoint.calls[0]
    assert kwargs["noise_model"] is None


def test_estimate_launch():

    # producing resource counts fails in the presence of `qvector`s
    @cudaq.kernel
    def kernel_no_vec(n_qubits: int, array: list[int]):
        q = cudaq.qubit()
        h(q)

    endpoint = DemoEndpoint()
    set_custom_target(endpoint)

    result = cudaq.estimate(kernel_no_vec, 1, [1, 2, 3])

    assert len(endpoint.calls) == 1
    name, args, kwargs = endpoint.calls[0]
    assert name == "estimate"
    assert args == "KernelArgs([1, <instance of !cc.sequence<i64>>])"
    # A default choice function is supplied even when the caller omits one.
    assert isinstance(kwargs["choice"](), bool)

    assert isinstance(result, cudaq.EstimateResult)
    assert result.resources.count() == 0
    assert result.annotations == {"estimated_by": "demo"}
    assert isinstance(endpoint.mlir_module, mlir.Module)
    assert isinstance(endpoint.resource_counts, cudaq.Resources)

    # Don't produce resource counts if target does not support it.
    ct = CompileTarget(fully_specialize=False,
                       argument_synth_change_semantics=False)
    ct.support_resource_counts = False
    set_custom_target(endpoint, compile_target=ct)
    result = cudaq.estimate(kernel_no_vec, 1, [1, 2, 3])
    assert endpoint.resource_counts is None


def test_estimate_forwards_the_choice_function():
    endpoint = DemoEndpoint()
    set_custom_target(endpoint)

    cudaq.estimate(kernel, 1, [1, 2, 3], choice=lambda: True)

    _, _, kwargs = endpoint.calls[0]
    assert kwargs["choice"]() is True


def test_estimate_resources_launch():
    endpoint = DemoEndpoint()
    set_custom_target(endpoint)

    result = cudaq.estimate_resources(kernel, 1, [1, 2, 3])

    assert len(endpoint.calls) == 1
    name, args, kwargs = endpoint.calls[0]
    assert name == "estimate"
    assert args == "KernelArgs([1, <instance of !cc.sequence<i64>>])"
    # A default choice function is supplied even when the caller omits one.
    assert isinstance(kwargs["choice"](), bool)

    # `estimate_resources` unwraps the endpoint's EstimateResult, so the caller
    # sees the Resources it carried and not the annotations.
    assert isinstance(result, cudaq.Resources)
    assert result.count() == 0
    assert isinstance(endpoint.mlir_module, mlir.Module)


def test_estimate_resources_forwards_the_choice_function():
    endpoint = DemoEndpoint()
    set_custom_target(endpoint)

    cudaq.estimate_resources(kernel, 1, [1, 2, 3], choice=lambda: True)

    _, _, kwargs = endpoint.calls[0]
    assert kwargs["choice"]() is True


def test_sample_twice_reuses_the_endpoint():
    endpoint = DemoEndpoint()
    set_custom_target(endpoint)

    cudaq.sample(kernel, 1, [1, 2, 3], shots_count=10)
    cudaq.sample(kernel, 2, [1, 2, 3], shots_count=10)

    assert [args for _, args, _ in endpoint.calls] == [
        "KernelArgs([1, <instance of !cc.sequence<i64>>])",
        "KernelArgs([2, <instance of !cc.sequence<i64>>])",
    ]


def test_unimplemented_policy_raises():

    class SampleOnly:

        def sample(self, module, args, **kwargs):
            return cudaq.SampleResult()

    set_custom_target(SampleOnly())
    with pytest.raises(RuntimeError, match="Unsupported policy: 'observe'"):
        cudaq.observe(kernel, cudaq.spin.x(0), 2, [])


def test_endpoint_errors_propagate():

    class Failing:

        def sample(self, module, args, **kwargs):
            raise ValueError("backend is down")

    set_custom_target(Failing())
    # The kernel invocation crosses several language boundaries on its way back
    # out, so only the message is guaranteed to survive verbatim.
    with pytest.raises((ValueError, RuntimeError), match="backend is down"):
        cudaq.sample(kernel, 1, [1, 2, 3])


def test_endpoint_wrong_sample_return_type():

    class BadSampleEndpoint:

        def sample(self, module, args, **kwargs):
            return 42

    set_custom_target(BadSampleEndpoint())
    with pytest.raises(
            TypeError,
            match=
            "Expected runtime endpoint method 'sample' to return a SampleResult, but got 'int'"
    ):
        cudaq.sample(kernel, 1, [1, 2, 3], shots_count=1)


def test_endpoint_wrong_observe_return_type():

    class BadObserveEndpoint:

        def observe(self, module, args, **kwargs):
            return cudaq.SampleResult()

    set_custom_target(BadObserveEndpoint())
    with pytest.raises(
            TypeError,
            match=
            "Expected runtime endpoint method 'observe' to return a ObserveResult, but got 'SampleResult'"
    ):
        cudaq.observe(kernel, cudaq.spin.x(0), 2, [])


@cudaq.kernel
def _state_kernel():
    q = cudaq.qubit()
    h(q)


def test_endpoint_capability_defaults():

    class SampleEndpointNoDefaults:
        """Minimal endpoint that does not explicit inherit from RuntimeEndpoint."""

        def sample(self, module, args, **kwargs):
            ...

    set_custom_target(SampleEndpointNoDefaults())

    target = cudaq.get_target()
    # default values were still set despite not existing on the endpoint
    assert target.is_remote() is False
    assert target.is_emulated() is False
    assert cudaq_runtime.isQuantumDevice() is False


def test_endpoint_capability_overrides():

    class RemoteEndpoint(RuntimeEndpoint):
        is_simulator = False
        is_remote = True
        is_emulated = True

        def sample(self, module, args, **kwargs):
            ...

    set_custom_target(RemoteEndpoint())

    target = cudaq.get_target()
    assert target.is_remote() is True
    assert target.is_emulated() is True
    assert cudaq_runtime.isQuantumDevice() is True


def test_endpoint_inherits_runtime_endpoint_defaults():

    class DefaultEndpoint(RuntimeEndpoint):

        def sample(self, module, args, **kwargs):
            return cudaq.SampleResult()

    endpoint = DefaultEndpoint()
    assert endpoint.is_simulator is True
    assert endpoint.is_remote is False
    assert endpoint.is_emulated is False
    assert endpoint.supports_batched_run is None

    set_custom_target(endpoint)
    target = cudaq.get_target()
    assert target.is_remote() is False
    assert target.is_emulated() is False


def test_endpoint_is_simulator_flag():

    class PhysicalEndpoint:
        is_simulator = False

        def sample(self, module, args, **kwargs):
            ...

    set_custom_target(PhysicalEndpoint())
    with pytest.raises(RuntimeError, match="physical QPU"):
        cudaq.get_state(_state_kernel)


def test_reset_target_restores_the_simulator():
    endpoint = DemoEndpoint()
    set_custom_target(endpoint)
    cudaq.sample(kernel, 1, [1, 2, 3], shots_count=10)
    assert len(endpoint.calls) == 1

    cudaq.reset_target()

    # Back on the simulator: real counts, and the endpoint is not consulted.
    result = cudaq.sample(kernel, 1, [1, 2, 3], shots_count=100)
    assert result.get_total_shots() == 100
    assert len(endpoint.calls) == 1


if __name__ == "__main__":
    import sys
    pytest.main([__file__, "-v"] + sys.argv[1:])
