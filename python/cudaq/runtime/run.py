# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

from cudaq.mlir._mlir_libs._quakeDialects import cudaq_runtime
from cudaq.mlir.ir import UnitAttr
from cudaq.kernel.kernel_decorator import (mk_decorator, isa_kernel_decorator,
                                           _kernel_from_quake)
from cudaq.util import trace
import dataclasses
import typing
from typing import get_args, get_origin
import numpy as np


class AsyncOutputResult:
    """A handle to a launch of a kernel that declares an output type. `get`
    waits for the launch and returns the output of each shot."""

    def __init__(self, impl, output):
        self.impl = impl
        self.output = output

    def get(self):
        return [
            _construct_output(self.output, shot) for shot in self.impl.get()
        ]


def _scalar_value(pytype, record):
    """One value of an output, read from a record of the log: a `(type, text)`
    pair, where the type is `BOOL`, `INT` or `DOUBLE`."""
    kind, text = record
    if kind == "BOOL":
        value = text in ("true", "1")
    elif kind == "INT":
        value = int(text)
    elif kind == "DOUBLE":
        value = float(text)
    else:
        raise RuntimeError(f"unexpected record of type {kind} in the output")
    if pytype is bool:
        return bool(value)
    if pytype is int:
        return int(value)
    if pytype is float:
        return float(value)
    # A NumPy scalar type declares the width of the value, which comes back as
    # the Python value, as the result of a kernel always has.
    if isinstance(pytype, type) and issubclass(pytype, np.bool_):
        return bool(value)
    if isinstance(pytype, type) and issubclass(pytype, np.integer):
        return int(value)
    if isinstance(pytype, type) and issubclass(pytype, np.floating):
        return float(value)
    raise RuntimeError(f"unsupported output type {pytype!r}")


def _struct_members(output):
    """The types of the members of a struct output, in the order of the
    constructor, or `None` if the output is not a struct: a `tuple[...]`, a
    dataclass, or a `NamedTuple`."""
    if get_origin(output) is tuple:
        return list(get_args(output))
    if dataclasses.is_dataclass(output):
        hints = typing.get_type_hints(output)
        return [hints[f.name] for f in dataclasses.fields(output)]
    if isinstance(output, type) and issubclass(output, tuple) and hasattr(
            output, "_fields"):
        hints = typing.get_type_hints(output)
        return [hints[name] for name in output._fields]
    return None


def _construct_output(output, records):
    """Construct the output of one shot from the values it logged, in order, as
    the arguments of a constructor of the declared `output` type: one value for
    a scalar, one value for each member of a struct, and every value for a
    list."""
    if get_origin(output) is list:
        (element,) = get_args(output)
        return [_scalar_value(element, r) for r in records]
    members = _struct_members(output)
    if members is not None:
        if len(records) != len(members):
            raise RuntimeError(f"a shot logged {len(records)} values, and "
                               f"its output takes {len(members)}")
        values = [_scalar_value(t, r) for t, r in zip(members, records)]
        if get_origin(output) is tuple:
            return tuple(values)
        return output(*values)
    if len(records) != 1:
        raise RuntimeError(f"a shot logged {len(records)} values, and its "
                           "output takes one")
    return _scalar_value(output, records[0])


def _require_output(decorator, launcher):
    """A kernel that is run declares the type of its output. Its return value is
    its own, and is never what a run collects. The kernel is compiled first, so
    that an error in it is reported before a missing output."""
    if isa_kernel_decorator(decorator):
        decorator.qkeModule
    if getattr(decorator, "output", None) is None:
        raise RuntimeError(
            f"`cudaq.{launcher}` needs a kernel that declares the type of its "
            "output: `@cudaq.kernel(output=T)`, with the output logged by "
            "`cudaq.log_output`. The return value of a kernel is not its "
            "output.")


def _run_output(decorator, args, shots_count, noise_model, qpu_id,
                optimization_level):
    """Run a kernel that declares an output type as it is written, and return
    the output of each shot. The return value of the kernel, if it has one, is
    a functional result, not output, and is not collected."""
    processedArgs, module = decorator.prepare_call(
        *args, optimization_level=optimization_level)
    # What a shot logs: one scalar, one whole vector, or one scalar for each
    # member of a struct.
    members = _struct_members(decorator.output)
    if members is not None:
        output_shape, output_records = 3, len(members)
    elif get_origin(decorator.output) is list:
        output_shape, output_records = 2, 0
    else:
        output_shape, output_records = 1, 0
    shots = cudaq_runtime.run_output_impl(decorator.uniqName, module,
                                          decorator.compiledModuleCache(),
                                          shots_count, noise_model, qpu_id,
                                          output_shape, output_records,
                                          *processedArgs)
    return [_construct_output(decorator.output, shot) for shot in shots]


@trace.traced
def run(decorator,
        *args,
        shots_count=100,
        noise_model=None,
        qpu_id=0,
        optimization_level=None):
    to_quake = getattr(decorator, "to_quake", None)
    if to_quake is not None and not isa_kernel_decorator(decorator):
        decorator = _kernel_from_quake(to_quake())

    if isa_kernel_decorator(decorator):
        if not decorator.supports_compilation():
            raise RuntimeError(
                "Unsupported target / Invalid kernel for `run`: cannot compile")

    if decorator.formal_arity() != len(args):
        raise RuntimeError("Invalid number of arguments passed to run. " +
                           str(len(args)) + " given and " +
                           str(decorator.formal_arity()) + " expected.")
    if (not isinstance(shots_count, int)) or (shots_count < 0):
        raise RuntimeError(
            "Invalid `shots_count`. Must be a non-negative number.")

    _require_output(decorator, "run")
    return _run_output(decorator, args, shots_count, noise_model, qpu_id,
                       optimization_level)


@trace.traced
def run_async(decorator,
              *args,
              shots_count=100,
              noise_model=None,
              qpu_id=0,
              optimization_level=None):
    """
Run the provided `kernel` with the given kernel `arguments` over the specified
number of circuit executions (`shots_count`) asynchronously on the specified
`qpu_id`.

Args:
  kernel (:class:`Kernel`): The :class:`Kernel` to execute `shots_count` times
    on the QPU.
  *arguments (Optional[Any]): The concrete values to evaluate the kernel
    function at. Leave empty if the kernel doesn't accept any arguments. For
    example, if the kernel takes two `float` values as input, the `run` call
    should be structured as `cudaq.run(kernel, firstFloat, secondFloat)`.
  shots_count (Optional[int]): The number of kernel executions on the QPU.
    Defaults to 100. Key-word only.
  noise_model (Optional[`NoiseModel`]): The optional :class:`NoiseModel` to add
    noise to the kernel execution on the simulator. Defaults to an empty noise
    model.
  `qpu_id` (Optional[int]): The id of the QPU. Defaults to 0. Key-word only.
  optimization_level (Optional[int]): The quantum optimization level to compile
    the kernel with, an integer between 0 and 3.

Returns:
  `AsyncOutputResult`:
  A handle, which can be waited on via a `get()` method, which returns the output
  of each shot. The length of the list is equal to `shots_count`.
  """

    if isa_kernel_decorator(decorator):
        if decorator.qkeModule is None:
            raise RuntimeError(
                "Unsupported target / Invalid kernel for `run`: missing module")

    if decorator.formal_arity() != len(args):
        raise RuntimeError("Invalid number of arguments passed to run_async. " +
                           str(len(args)) + " given and " +
                           str(decorator.formal_arity()) + " expected.")
    if (not isinstance(shots_count, int)) or (shots_count < 0):
        raise RuntimeError(
            "Invalid `shots_count`. Must be a non-negative number.")

    target = cudaq_runtime.get_target()
    num_qpus = target.num_qpus()
    if qpu_id >= num_qpus:
        raise ValueError(f"qpu_id ({qpu_id}) exceeds the number of available "
                         f"QPUs ({num_qpus}).")

    if noise_model != None:
        if target.is_remote():
            raise ValueError("Noise model is not supported on hardware QPU.")

    _require_output(decorator, "run_async")
    processedArgs, module = decorator.prepare_call(
        *args, optimization_level=optimization_level)
    # Launch the kernel as it is written.
    members = _struct_members(decorator.output)
    if members is not None:
        output_shape, output_records = 3, len(members)
    elif get_origin(decorator.output) is list:
        output_shape, output_records = 2, 0
    else:
        output_shape, output_records = 1, 0
    impl = cudaq_runtime.run_output_async_impl(decorator.uniqName, module,
                                               decorator.compiledModuleCache(),
                                               shots_count, noise_model, qpu_id,
                                               output_shape, output_records,
                                               *processedArgs)
    return AsyncOutputResult(impl, decorator.output)
