# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

from cudaq.mlir._mlir_libs._quakeDialects import cudaq_runtime
from cudaq.kernel.kernel_decorator import (mk_decorator, isa_kernel_decorator)
from cudaq.kernel.kernel_builder import isa_dynamic_kernel
from cudaq.kernel.utils import mlirTypeToPyType
from cudaq.util import trace
from .utils import (__isBroadcast, __createArgumentSet,
                    _kernel_has_conditionals_on_measure)
from .run import _run_output, run_async
from typing import get_args, get_origin

# Maintain a dictionary of queued `async` sample kernels.This dictionary is used
# to keep the `mlir::ModuleOp` alive so the interpreter doesn't garbage collect
# them before they can be launched properly.
cudaq_async_sample_module_cache = {}
cudaq_async_sample_cache_counter = 0


class AsyncSampleResult:

    def __init__(self, impl, mod=None):
        global cudaq_async_sample_module_cache
        global cudaq_async_sample_cache_counter
        if isinstance(impl, str):
            impl = cudaq_runtime.AsyncSampleResultImpl(impl)
        if not hasattr(impl, 'get'):
            raise RuntimeError(
                "Invalid arguments passed to AsyncSampleResult constructor.")
        self.impl = impl
        self.getCalled = False
        if mod is not None:
            self.counter = cudaq_async_sample_cache_counter
            cudaq_async_sample_cache_counter += 1
            cudaq_async_sample_module_cache[self.counter] = mod
        else:
            self.counter = None

    def get(self):
        try:
            return self.impl.get()
        finally:
            self.getCalled = True

    def __del__(self):
        # FIXME : This potentially leaks memory intentionally. It is possible
        # that the `AsyncSampleResult` object gets deleted *before* the `async`
        # sample call occurs or finishes. In that case, we leave the module in
        # the dictionary to prevent the interpreter from crashing. We ought to
        # have a way to inform the C++ code that the result is no longer being
        # sought and the module and `py::handle` should be freed.
        if self.getCalled and self.counter is not None:
            del (cudaq_async_sample_module_cache[self.counter])

    def __str__(self):
        # Serialize to JSON string
        return str(self.impl)


def __broadcastSample(kernel,
                      *args,
                      shots_count=0,
                      explicit_measurements=False,
                      optimization_level=None):
    """Implement broadcasting of a single sample call over an argument set."""
    argSet = __createArgumentSet(*args)
    N = len(argSet)
    results = []
    for i, a in enumerate(argSet):
        kernel_name = kernel.name if hasattr(kernel, 'name') else ''
        ctx = cudaq_runtime.ExecutionContext('sample', shots_count)
        ctx.kernelName = kernel_name
        ctx.totalIterations = N
        ctx.batchIteration = i
        ctx.explicitMeasurements = explicit_measurements
        policy = cudaq_runtime.SamplePolicy(ctx, kernel_name,
                                            explicit_measurements)
        res = cudaq_runtime.launch_sample(
            policy, ctx,
            lambda: kernel(*a, optimization_level=optimization_level))
        results.append(res)

    return results


def _detail_check_conditionals_on_measure(kernel):
    if isa_kernel_decorator(kernel) and kernel.return_type is not None:
        raise RuntimeError(
            f"The `sample` API only supports kernels that return None "
            f"(void). Kernel '{kernel.name}' has return type "
            f"'{mlirTypeToPyType(kernel.return_type)}'. Consider using `run` for kernels "
            f"that return values.")

    if _kernel_has_conditionals_on_measure(kernel):
        raise RuntimeError(
            f"`cudaq.sample` and `cudaq.sample_async` no longer support "
            f"kernels that branch on measurement results. Kernel "
            f"'{kernel.name}' uses conditional feedback. Use `cudaq.run` "
            f"or `cudaq.run_async` instead. See CUDA-Q docs for migration guide."
        )


def _detail_check_explicit_measurements(explicit_measurements):
    if explicit_measurements and not cudaq_runtime.supportsExplicitMeasurements(
    ):
        raise RuntimeError(
            "The sampling option `explicit_measurements` is not supported "
            "on this target.")


def _declares_bit_output(kernel):
    """Whether the kernel declares its output, which `sample` then counts."""
    output = getattr(kernel, "output", None)
    if output is None:
        return False
    if get_origin(output) is not list or get_args(output) != (bool,):
        raise RuntimeError(
            "`cudaq.sample` counts bit strings: a kernel that declares an "
            f"output declares `list[bool]`, and this one declares {output}. "
            "Measure first, with `b = mz(q)`, and log the bits with "
            "`cudaq.log_output`.")
    return True


def _count_bits(shots):
    """The sample of the bits that each shot logged."""
    counts = {}
    for shot in shots:
        bits = "".join("1" if b else "0" for b in shot)
        counts[bits] = counts.get(bits, 0) + 1
    return cudaq_runtime.SampleResult(counts)


class AsyncBitSampleResult:
    """A handle to a launch of a kernel that declares its output as bits.
    `get` waits for the launch and returns the sample."""

    def __init__(self, impl, counted=False, fallback=None):
        # `counted`: `impl` gives the sample of a `sample` launch. Otherwise it
        # gives the bits of each shot, to be counted. `fallback` starts the
        # shots one by one, for a launch whose logged measurements could not be
        # deferred to the end of the kernel.
        self.impl = impl
        self.counted = counted
        self.fallback = fallback

    def get(self):
        if not self.counted:
            return _count_bits(self.impl.get())
        try:
            return self.impl.get()
        except RuntimeError as e:
            if self.fallback is None or "cannot be deferred" not in str(e):
                raise
            return _count_bits(self.fallback().get())

    def __str__(self):
        # A launch of a remote target is persisted as the job it submitted, as
        # for any other `sample_async`: read it again with `AsyncSampleResult`.
        if not self.counted:
            raise RuntimeError(
                "Cannot persist a launch that runs each shot in this process.")
        return str(self.impl)


def _samples_state():
    """Whether the target samples the final state of a kernel, as `sample`
    always has. The kernel that logs its output is then launched in a `sample`
    context, whose output channel discards what it logs: the simulator defers
    the measurements, runs the kernel once, and samples. Otherwise the shots
    are run one by one and the bits they log are counted."""
    # A hardware target, or the emulator of one, runs the kernel as `sample`
    # always has: it measures the qubits the compiler arranged for the kernel to
    # log, in the order it logs them. A local simulator must be able to defer
    # the measurements.
    return (cudaq_runtime.isQuantumDevice() or
            cudaq_runtime.supportsExplicitMeasurements())


def _sample_state(kernel, args, shots_count, noise_model, optimization_level):
    """Sample a kernel that declares its output in a `sample` context: the
    simulator defers the measurements, runs the kernel once, and counts the
    qubits the kernel logged, in the order it logged them. Return None if a
    logged measurement cannot be deferred (a qubit used after it was measured,
    a bit that is not a measurement), and the caller runs each shot."""
    set_noise_for_call = noise_model is not None
    previous_noise = cudaq_runtime.get_noise() if set_noise_for_call else None
    if set_noise_for_call:
        cudaq_runtime.set_noise(noise_model)
    try:
        kernel_name = kernel.name
        ctx = cudaq_runtime.ExecutionContext("sample", shots_count)
        ctx.kernelName = kernel_name
        policy = cudaq_runtime.SamplePolicy(ctx, kernel_name, False)
        counts = cudaq_runtime.SampleResult()
        while counts.get_total_shots() < shots_count:
            result = cudaq_runtime.launch_sample(
                policy, ctx,
                lambda: kernel(*args, optimization_level=optimization_level))
            if not ctx.outputSampleable():
                return None  # Run each shot.
            if result.get_total_shots() == 0:
                raise RuntimeError("the kernel produced no shots")
            counts += result
        return counts
    finally:
        if set_noise_for_call:
            if previous_noise is not None:
                cudaq_runtime.set_noise(previous_noise)
            else:
                cudaq_runtime.unset_noise()


def _sample_output(kernel, args, shots_count, noise_model,
                   explicit_measurements, optimization_level):
    """Sample a kernel that declares its output as bits. The kernel measures
    and logs the bits it wants counted; the sample counts the bit strings, with
    the bits in the order of the `log_output` calls. There is no implicit
    register and the compiler adds no measurement."""
    if explicit_measurements:
        raise RuntimeError(
            "`explicit_measurements` does not apply to a kernel that declares "
            "its output: the bits it logs are the sample, in the order it "
            "logs them.")
    if isa_kernel_decorator(kernel):
        kernel.qkeModule  # Report an error in the kernel first.
    arity = (kernel.argument_count
             if isa_dynamic_kernel(kernel) else kernel.formal_arity())
    if arity != len(args):
        raise RuntimeError("Invalid number of arguments passed to sample. " +
                           str(len(args)) + " given and " + str(arity) +
                           " expected.")
    if (not isinstance(shots_count, int)) or (shots_count < 0):
        raise RuntimeError(
            "Invalid `shots_count`. Must be a non-negative number.")

    def one(a):
        if _samples_state() and not _kernel_has_conditionals_on_measure(kernel):
            counted = _sample_state(kernel, a, shots_count, noise_model,
                                    optimization_level)
            if counted is not None:
                return counted
        return _count_bits(
            _run_output(kernel, a, shots_count, noise_model, 0,
                        optimization_level))

    if __isBroadcast(kernel, *args):
        return [one(a) for a in __createArgumentSet(*args)]
    return one(args)


@trace.traced
def sample(kernel,
           *args,
           shots_count=1000,
           noise_model=None,
           explicit_measurements=False,
           optimization_level=None):
    """
    Sample the state generated by the provided `kernel` at the given kernel
    `arguments` over the specified number of circuit executions (`shots_count`).
    Each argument in `arguments` provided can be a list or `ndarray` of
    arguments of the specified kernel argument type, and in this case, the
    `sample` functionality will be broadcasted over all argument sets and a list
    of `sample_result` instances will be returned.

    Args:
      kernel (:class:`Kernel`): The :class:`Kernel` to execute `shots_count`
          times on the QPU.
      *arguments (Optional[Any]): The concrete values to evaluate the kernel
          function at. Leave empty if the kernel doesn't accept any arguments.
          For example, if the kernel takes two `float` values as input, the
          `sample` call should be structured as
          `cudaq.sample(kernel, firstFloat, secondFloat)`. For broadcasting of
          the `sample` function, the arguments should be structured as a `list`
          or `ndarray` of argument values of the specified kernel argument type.
      shots_count (Optional[int]): The number of kernel executions on the QPU.
          Defaults to 1000. Key-word only.
      noise_model (Optional[`NoiseModel`]): The optional :class:`NoiseModel`
          to add noise to the kernel execution on the simulator. Defaults to
          an empty noise model.
      explicit_measurements (Optional[bool]): Whether or not to concatenate
          measurements in execution order for the returned sample result.
      optimization_level (Optional[int]): The quantum optimization level to
          compile the kernel with, an integer between 0 and 3.

    Returns:
      :class:`SampleResult` or `list[SampleResult]`: A dictionary containing
          the measurement count results for the :class:`Kernel`, or a list of
          such results in the case of `sample` function broadcasting.
    """

    if _declares_bit_output(kernel):
        return _sample_output(kernel, args, shots_count, noise_model,
                              explicit_measurements, optimization_level)

    _detail_check_conditionals_on_measure(kernel)

    _detail_check_explicit_measurements(explicit_measurements)

    # Zero shots and empty broadcasts can return without invoking the kernel.
    if isa_kernel_decorator(kernel) and kernel.supports_compilation():
        kernel._validate_argument_count(len(args), "sample")
    elif isa_dynamic_kernel(kernel) and len(args) != len(kernel.mlirArgTypes):
        raise RuntimeError(
            f"Invalid number of arguments passed to sample. "
            f"{len(args)} given and {len(kernel.mlirArgTypes)} expected.")

    set_noise_for_call = noise_model is not None
    previous_noise = cudaq_runtime.get_noise() if set_noise_for_call else None
    if set_noise_for_call:
        cudaq_runtime.set_noise(noise_model)

    try:
        if __isBroadcast(kernel, *args):
            return __broadcastSample(
                kernel,
                *args,
                shots_count=shots_count,
                explicit_measurements=explicit_measurements,
                optimization_level=optimization_level)

        kernel_name = kernel.name if hasattr(kernel, 'name') else ''
        ctx = cudaq_runtime.ExecutionContext("sample", shots_count)
        ctx.kernelName = kernel_name
        ctx.explicitMeasurements = explicit_measurements
        policy = cudaq_runtime.SamplePolicy(ctx, kernel_name,
                                            explicit_measurements)

        counts = cudaq_runtime.SampleResult()
        while counts.get_total_shots() < shots_count:
            result = cudaq_runtime.launch_sample(
                policy, ctx,
                lambda: kernel(*args, optimization_level=optimization_level))
            # If the platform is a hardware QPU, launch only once
            countsTotalIsZero = counts.get_total_shots() == 0
            resultTotalWasReached = result.get_total_shots() == shots_count
            if (countsTotalIsZero and
                    resultTotalWasReached) or cudaq_runtime.isQuantumDevice():
                # Early return for case where all shots were gathered the first time
                # through this loop.This avoids an additional copy.
                return result
            counts += result
            if counts.get_total_shots() == 0:
                if explicit_measurements:
                    raise RuntimeError(
                        "The sampling option `explicit_measurements` is not "
                        "supported on a kernel without any measurement operation."
                    )
                print(
                    "WARNING: this kernel invocation produced 0 shots worth of "
                    "results when executed. Exiting shot loop to avoid infinite "
                    "loop.")
                break
        return counts
    except RuntimeError as e:
        msg = str(e)
        if "kernel must have qubits" in msg:
            return {}
        raise e
    finally:
        if set_noise_for_call:
            if previous_noise is not None:
                cudaq_runtime.set_noise(previous_noise)
            else:
                cudaq_runtime.unset_noise()


@trace.traced
def sample_async(decorator,
                 *args,
                 shots_count=1000,
                 explicit_measurements=False,
                 noise_model=None,
                 qpu_id=0,
                 optimization_level=None):
    """
    Asynchronously sample the state of the provided kernel `decorator` at the
    specified number of circuit executions (`shots_count`). When targeting a
    quantum platform with more than one QPU, the optional `qpu_id` allows for
    control over which QPU to enable. Will return a future whose results can be
    retrieved via `future.get()`.

    Args:
      kernel (:class:`Kernel`): The :class:`Kernel` to execute `shots_count`
          times on the QPU.
      *arguments (Optional[Any]): The concrete values to evaluate the kernel
          function at. Leave empty if the kernel doesn't accept any arguments.
      shots_count (Optional[int]): The number of kernel executions on the
          QPU. Defaults to 1000. Key-word only.
      explicit_measurements (Optional[bool]): A flag to indicate whether or not
          to concatenate measurements in execution order for the returned
          sample result.
      noise_model (Optional[`NoiseModel`]): The optional :class:`NoiseModel`
          to add noise to the kernel execution on the simulator. Defaults to
          an empty noise model.
      `qpu_id` (Optional[int]): The optional identification for which QPU
          on the platform to target. Defaults to zero. Key-word only.
      optimization_level (Optional[int]): The quantum optimization level to
          compile the kernel with, an integer between 0 and 3.

    Returns:
      :class:`AsyncSampleResult`: A dictionary containing the measurement count
          results for the :class:`Kernel`.
    """
    if _declares_bit_output(decorator):
        if explicit_measurements:
            raise RuntimeError(
                "`explicit_measurements` does not apply to a kernel that "
                "declares its output: the bits it logs are the sample, in the "
                "order it logs them.")

        def per_shot():
            return run_async(decorator,
                             *args,
                             shots_count=shots_count,
                             noise_model=noise_model,
                             qpu_id=qpu_id,
                             optimization_level=optimization_level)

        target = cudaq_runtime.get_target()
        if (_samples_state() and
                not _kernel_has_conditionals_on_measure(decorator)):
            if decorator.formal_arity() != len(args):
                raise RuntimeError(
                    "Invalid number of arguments passed to sample_async. " +
                    str(len(args)) + " given and " +
                    str(decorator.formal_arity()) + " expected.")
            if (not isinstance(shots_count, int)) or (shots_count < 0):
                raise RuntimeError(
                    "Invalid `shots_count`. Must be a non-negative number.")
            if qpu_id >= target.num_qpus():
                raise ValueError(
                    f"qpu_id ({qpu_id}) exceeds the number of available "
                    f"QPUs ({target.num_qpus()}).")
            # The simulator defers the measurements and samples once, as
            # `sample` does; the shots are run one by one if it cannot.
            processedArgs, module = decorator.prepare_call(
                *args, optimization_level=optimization_level)
            sample_results = cudaq_runtime.sample_async_impl(
                decorator.uniqName, module, decorator.compiledModuleCache(),
                shots_count, noise_model, False, qpu_id, *processedArgs)
            return AsyncBitSampleResult(AsyncSampleResult(
                sample_results, module),
                                        counted=True,
                                        fallback=per_shot)
        return AsyncBitSampleResult(per_shot())

    kernel = decorator
    if not isa_kernel_decorator(decorator):
        decorator = mk_decorator(decorator)
    if decorator.formal_arity() != len(args):
        raise RuntimeError(
            "Invalid number of arguments passed to sample_async. " +
            str(len(args)) + " given and " + str(decorator.formal_arity()) +
            " expected.")
    if (not isinstance(shots_count, int)) or (shots_count < 0):
        raise RuntimeError(
            "Invalid `shots_count`. Must be a non-negative number.")
    if (decorator.return_type and
            decorator.return_type != decorator.get_none_type()):
        raise RuntimeError("The `sample_async` API only supports kernels that "
                           "return None (void). Consider using `run_async` for "
                           "kernels that return values.")
    target = cudaq_runtime.get_target()
    num_qpus = target.num_qpus()
    if qpu_id >= num_qpus:
        raise ValueError(f"qpu_id ({qpu_id}) exceeds the number of available "
                         f"QPUs ({num_qpus}).")

    if noise_model:
        if target.is_remote():
            raise ValueError("Noise model is not supported on hardware QPU.")

    processedArgs, module = decorator.prepare_call(
        *args, optimization_level=optimization_level)

    _detail_check_conditionals_on_measure(kernel)

    _detail_check_explicit_measurements(explicit_measurements)

    sample_results = cudaq_runtime.sample_async_impl(
        decorator.uniqName, module, decorator.compiledModuleCache(),
        shots_count, noise_model, explicit_measurements, qpu_id, *processedArgs)
    return AsyncSampleResult(sample_results, module)
