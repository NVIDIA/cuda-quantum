# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

from cudaq.mlir._mlir_libs._quakeDialects import cudaq_runtime
from cudaq.kernel.kernel_decorator import (mk_decorator, isa_kernel_decorator)
from cudaq.kernel.utils import mlirTypeToPyType
from cudaq.runtime.sample import AsyncSampleResult
from cudaq.util import trace
from .utils import (__isBroadcast, __createArgumentSet,
                    _kernel_has_conditionals_on_measure)

from cudaq.mlir._mlir_libs._quakeDialects.cudaq_runtime.ptsbe import *

# A batch can hold at most this many qubits (`maxQubitBatchSize` in C++).
_MAX_QUBIT_BATCH_SIZE = 30

# Largest value of a C++ `size_t`. A larger integer cannot be passed on.
_SIZE_MAX = 2**64 - 1


def _is_positive_int(value):
    return isinstance(
        value, int) and not isinstance(value, bool) and 0 < value <= _SIZE_MAX


def _is_batch_size(value):
    return _is_positive_int(value) and value <= _MAX_QUBIT_BATCH_SIZE


def _validate_qubit_batches(qubit_batch_sizes, last_qubit_batch_size):
    """Return the batch sizes as a list (empty if not set)."""
    if qubit_batch_sizes is None:
        sizes = []
    elif isinstance(qubit_batch_sizes, (list, tuple)) and qubit_batch_sizes:
        sizes = list(qubit_batch_sizes)
    else:
        sizes = [qubit_batch_sizes]
    # A single 0 turns the batches off.
    no_batches = len(sizes) == 1 and sizes[0] == 0 and not isinstance(
        sizes[0], bool)
    if not no_batches and not all(_is_batch_size(size) for size in sizes):
        raise RuntimeError(
            "Invalid `qubit_batch_sizes`. Must be a positive integer of at "
            f"most {_MAX_QUBIT_BATCH_SIZE}, a list of such integers, or 0.")
    if last_qubit_batch_size is not None:
        if no_batches:
            raise RuntimeError("`last_qubit_batch_size` cannot be set when "
                               "`qubit_batch_sizes` is 0.")
        if not _is_batch_size(last_qubit_batch_size):
            raise RuntimeError(
                "Invalid `last_qubit_batch_size`. Must be a positive integer "
                f"of at most {_MAX_QUBIT_BATCH_SIZE}.")
        if not sizes:
            raise RuntimeError(
                "`last_qubit_batch_size` needs `qubit_batch_sizes`.")
    return sizes


def _validate_non_proportional(proportional, shots_per_qubit_batch,
                               last_qubit_batch_threshold, qubit_batch_sizes):
    if not isinstance(proportional, bool):
        raise RuntimeError("Invalid `proportional`. Must be a `bool`.")
    if shots_per_qubit_batch is not None:
        if not _is_positive_int(shots_per_qubit_batch):
            raise RuntimeError(
                "Invalid `shots_per_qubit_batch`. Must be a positive integer.")
        if proportional:
            raise RuntimeError(
                "`shots_per_qubit_batch` needs `proportional=False`.")
    if last_qubit_batch_threshold is not None:
        threshold = last_qubit_batch_threshold
        if isinstance(
                threshold,
                bool) or not isinstance(threshold,
                                        (int, float)) or not 0 <= threshold < 1:
            raise RuntimeError("Invalid `last_qubit_batch_threshold`. Must be "
                               "a number in [0, 1).")
        if proportional:
            raise RuntimeError(
                "`last_qubit_batch_threshold` needs `proportional=False`.")
    if not proportional and qubit_batch_sizes == [0]:
        raise RuntimeError("Non-proportional sampling needs batches of "
                           "qubits, `qubit_batch_sizes` cannot be 0.")


def _validate_ptsbe_args(kernel, args, shots_count, noise_model,
                         max_trajectories):
    """Validate arguments common to `sample` and `sample_async`."""
    decorator = kernel
    if not isa_kernel_decorator(decorator):
        decorator = mk_decorator(decorator)

    if decorator.qkeModule is None:
        raise RuntimeError(
            "Unsupported target / Invalid kernel for `ptsbe.sample`: "
            "missing module")

    if decorator.formal_arity() != len(args):
        raise RuntimeError(
            "Invalid number of arguments passed to ptsbe.sample. " +
            str(len(args)) + " given and " + str(decorator.formal_arity()) +
            " expected.")

    if (not isinstance(shots_count, int)) or not 0 <= shots_count <= _SIZE_MAX:
        raise RuntimeError(
            "Invalid `shots_count`. Must be a non-negative integer.")

    if max_trajectories is not None:
        if (not isinstance(max_trajectories,
                           int)) or not 1 <= max_trajectories <= _SIZE_MAX:
            raise RuntimeError(
                "Invalid `max_trajectories`. Must be a positive integer.")

    _check_unsupported_kernel(decorator)

    return decorator


def _check_unsupported_kernel(kernel):
    """Reject a kernel that returns a value or branches on a measurement."""
    if kernel.return_type is not None:
        raise RuntimeError(
            f"`cudaq.ptsbe.sample` only supports kernels that return None. "
            f"Kernel '{kernel.name}' has return type "
            f"'{mlirTypeToPyType(kernel.return_type)}'. PTSBE has no `run`; "
            f"use `cudaq.run` or `cudaq.run_async` for kernels that return "
            f"values.")

    if _kernel_has_conditionals_on_measure(kernel):
        raise RuntimeError(
            f"PTSBE does not support operations that depend on a measurement "
            f"result. Kernel '{kernel.name}' uses conditional feedback. Use "
            f"`cudaq.run` or `cudaq.run_async` instead.")


@trace.traced
def sample(kernel,
           *args,
           shots_count=1000,
           noise_model=None,
           max_trajectories=None,
           sampling_strategy=None,
           shot_allocation=None,
           return_execution_data=False,
           include_sequential_data=False,
           explicit_measurements=False,
           qubit_batch_sizes=None,
           last_qubit_batch_size=None,
           proportional=True,
           shots_per_qubit_batch=None,
           last_qubit_batch_threshold=None):
    """
    Sample using Pre-Trajectory Sampling with Batch Execution (`PTSBE`).

    Pre-samples noise realizations (trajectories) and batches circuit
    executions by unique noise configuration, enabling efficient noisy
    sampling of many shots.

    ``reset``, mid-circuit measurements (with ``explicit_measurements``) and
    noise channels that are not unitary mixtures are supported on the
    ``nvidia`` and ``qpp-cpu`` targets.

    When called with list arguments (broadcast mode), executes the kernel
    for each set of arguments and returns a list of results.

    Args:
      kernel: The quantum kernel to execute.
      shots_count (int): Number of measurement shots. Defaults to 1000.
      noise_model: Optional noise model for gate-based noise. Noise can also
          be specified inside the kernel via ``cudaq.apply_noise()``; both
          can be used together.
      max_trajectories (int or ``None``): Maximum unique trajectories to
          generate. ``None`` means use the number of shots. Note for large
          shot counts setting a maximum is recommended to get the benefits
          of PTS.
      sampling_strategy (``PTSSamplingStrategy`` or ``None``): Strategy for
          trajectory generation. ``None`` uses the default probabilistic
          sampling strategy, the only one that supports a noise channel
          that is not a unitary mixture.
      shot_allocation (``ShotAllocationStrategy`` or ``None``): Strategy for
          allocating shots across trajectories. ``None`` uses the default
          proportional (weight-based) allocation.
      return_execution_data (bool): Include circuit structure, trajectory
          specifications, and per-trajectory measurement outcomes in the
          returned result. Defaults to ``False``.
      include_sequential_data (bool): Populate per-shot sequential bitstring
          data on the result. Defaults to ``False``.
      explicit_measurements (bool): List every measurement in the order it
          happened, as in ``cudaq.sample``, instead of one bit per measured
          qubit by qubit index. Also populates the sequential data. Required
          for a mid-circuit measurement. Defaults to ``False``.
      qubit_batch_sizes (int, list of int or ``None``): Number of qubits
          sampled at a time on the ``tensornet`` target. In a list, the last
          entry repeats. With ``None``, only trajectories with few shots are
          sampled in batches (of 12), from 22 measured qubits. With 0, none
          are. Other targets ignore it.
      last_qubit_batch_size (int or ``None``): Size of the last batch of
          qubits. Needs ``qubit_batch_sizes``.
      proportional (bool): When ``False`` (``tensornet`` only), sample
          outcomes for data generation instead of counts that follow the
          circuit's statistics. Defaults to ``True``.
      shots_per_qubit_batch (int or ``None``): Draws per batch of qubits,
          for each distinct outcome of the batches before it, when
          ``proportional=False``. Above 1, the run time can grow by up to
          this factor with every batch. Defaults to 1.
      last_qubit_batch_threshold (float or ``None``): When set, the last
          batch gives every outcome whose probability within the batch is
          above it, instead of draws. Needs ``proportional=False``.

    Returns:
      ``SampleResult``: Measurement results. Returns a list of results
          in broadcast mode.

    Raises:
      RuntimeError: If the kernel is invalid or arguments are invalid.
    """
    decorator = _validate_ptsbe_args(kernel, args, shots_count, noise_model,
                                     max_trajectories)
    qubit_batch_sizes = _validate_qubit_batches(qubit_batch_sizes,
                                                last_qubit_batch_size)
    _validate_non_proportional(proportional, shots_per_qubit_batch,
                               last_qubit_batch_threshold, qubit_batch_sizes)
    qubit_batch_options = cudaq_runtime.ptsbe._QubitBatchOptions(
        qubit_batch_sizes, last_qubit_batch_size, proportional,
        shots_per_qubit_batch, last_qubit_batch_threshold)

    if noise_model is None:
        noise_model = cudaq_runtime.NoiseModel()

    if __isBroadcast(decorator, *args):
        argSets = __createArgumentSet(*args)
        results = []
        for argSet in argSets:
            processedArgs, module = decorator.prepare_call(*argSet)
            cache = decorator.compiledModuleCache()
            result = cudaq_runtime.ptsbe.sample_impl(
                decorator.uniqName, module, cache, shots_count, noise_model,
                max_trajectories, sampling_strategy, shot_allocation,
                return_execution_data, include_sequential_data,
                explicit_measurements, qubit_batch_options, *processedArgs)
            results.append(result)
        return results

    processedArgs, module = decorator.prepare_call(*args)
    cache = decorator.compiledModuleCache()
    return cudaq_runtime.ptsbe.sample_impl(
        decorator.uniqName, module, cache, shots_count, noise_model,
        max_trajectories, sampling_strategy, shot_allocation,
        return_execution_data, include_sequential_data, explicit_measurements,
        qubit_batch_options, *processedArgs)


@trace.traced
def sample_async(kernel,
                 *args,
                 shots_count=1000,
                 noise_model=None,
                 max_trajectories=None,
                 sampling_strategy=None,
                 shot_allocation=None,
                 return_execution_data=False,
                 include_sequential_data=False,
                 explicit_measurements=False,
                 qubit_batch_sizes=None,
                 last_qubit_batch_size=None,
                 proportional=True,
                 shots_per_qubit_batch=None,
                 last_qubit_batch_threshold=None):
    """
    Asynchronously sample using PTSBE. Returns a future whose result
    can be retrieved via ``.get()``.

    ``reset``, mid-circuit measurements and noise channels that are not
    unitary mixtures are not supported, see ``Raises``.

    Args:
      kernel: The quantum kernel to execute.
      shots_count (int): Number of measurement shots. Defaults to 1000.
      noise_model: Optional noise model for gate-based noise; noise can also
          be specified in the kernel via ``cudaq.apply_noise()``.
      max_trajectories (int or ``None``): Maximum unique trajectories.
      sampling_strategy (``PTSSamplingStrategy`` or ``None``): Strategy for
          trajectory generation.
      shot_allocation (``ShotAllocationStrategy`` or ``None``): Strategy for
          allocating shots across trajectories.
      return_execution_data (bool): Include execution data in the result.
      include_sequential_data (bool): Populate per-shot sequential data.
      explicit_measurements (bool): Same as in ``sample``.
      qubit_batch_sizes (int, list of int or ``None``): Number of qubits
          sampled at a time on the ``tensornet`` target. Same values as in
          ``sample``: ``None`` for the default, 0 for no batches.
      last_qubit_batch_size (int or ``None``): Size of the last batch of
          qubits. Needs ``qubit_batch_sizes``.
      proportional (bool): Same as in ``sample``.
      shots_per_qubit_batch (int or ``None``): Same as in ``sample``.
      last_qubit_batch_threshold (float or ``None``): Same as in ``sample``.

    Returns:
      ``AsyncPTSBESampleResult``: A future whose ``.get()`` returns the
          ``SampleResult``.

    Raises:
      RuntimeError: If the kernel is invalid or arguments are invalid. From
          ``.get()``: if the kernel has a ``reset``, a mid-circuit
          measurement or a noise channel that is not a unitary mixture.
    """
    decorator = _validate_ptsbe_args(kernel, args, shots_count, noise_model,
                                     max_trajectories)
    qubit_batch_sizes = _validate_qubit_batches(qubit_batch_sizes,
                                                last_qubit_batch_size)
    _validate_non_proportional(proportional, shots_per_qubit_batch,
                               last_qubit_batch_threshold, qubit_batch_sizes)
    qubit_batch_options = cudaq_runtime.ptsbe._QubitBatchOptions(
        qubit_batch_sizes, last_qubit_batch_size, proportional,
        shots_per_qubit_batch, last_qubit_batch_threshold)

    if noise_model is None:
        noise_model = cudaq_runtime.NoiseModel()

    processedArgs, module = decorator.prepare_call(*args)

    impl = cudaq_runtime.ptsbe.sample_async_impl(
        decorator.uniqName, module, decorator.compiledModuleCache(),
        shots_count, noise_model, max_trajectories, sampling_strategy,
        shot_allocation, return_execution_data, include_sequential_data,
        explicit_measurements, qubit_batch_options, *processedArgs)

    return AsyncSampleResult(impl, module)
