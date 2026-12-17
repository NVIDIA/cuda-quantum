# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

from cudaq.mlir._mlir_libs._quakeDialects import cudaq_runtime
from cudaq.kernel.kernel_decorator import mk_decorator, isa_kernel_decorator
from cudaq.util import trace


@trace.traced
def launch(kernel, *args):
    """
Run a kernel that returns `None` exactly once and return a handle to the
classical values it publishes with `cudaq.record`.

`launch` compiles the kernel with the argument values built in before it
returns, so compilation and argument errors are raised here, and the arguments
can change while the kernel runs. It does not wait for the kernel to run. Only
local simulators are supported.

Args:
  kernel (:class:`Kernel`): The kernel to run.
  *arguments (Optional[Any]): The concrete values to evaluate the kernel
    function at. Leave empty if the kernel doesn't accept any arguments.

Returns:
  `LaunchHandle`:
  A handle whose `get()` waits for the execution to finish and returns a
  `LaunchResult` with the execution's `status`, its `error` if it failed, and
  its `records` in program order. An execution failure does not raise: it is
  reported in the result, together with the records produced before it, and
  `LaunchResult.throw_if_failed()` raises it.
  """
    if not isa_kernel_decorator(kernel):
        kernel = mk_decorator(kernel)
    if kernel.formal_arity() != len(args):
        raise RuntimeError("Invalid number of arguments passed to launch. " +
                           str(len(args)) + " given and " +
                           str(kernel.formal_arity()) + " expected.")
    processedArgs, module = kernel.prepare_call(*args)
    return cudaq_runtime.launch_impl(kernel.uniqName, module, *processedArgs)
