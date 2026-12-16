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
