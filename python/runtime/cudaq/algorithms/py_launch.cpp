/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "py_launch.h"
#include "cudaq_internal/compiler/Compiler.h"
#include "runtime/cudaq/platform/py_alt_launch_kernel.h"
#include "utils/OpaqueArguments.h"
#include "cudaq/Optimizer/Builder/Runtime.h"
#include "cudaq/algorithms/launch_local.h"
#include "cudaq/platform.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include <future>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <stdexcept>

using namespace cudaq;

namespace {
// A launch in flight. Unlike the C++ handle, `get()` can be called more than
// once: each call returns the same result.
struct PyLaunchHandle {
  std::shared_future<launch_result> result;
};
} // namespace

/// Convert a recorded value to `bool`, `int`, `float`, `tuple` or `list`.
static nanobind::object toPython(const records::Value &value) {
  using Kind = records::Value::Kind;
  switch (value.kind) {
  case Kind::Bool:
    return nanobind::cast(value.b);
  case Kind::Int:
    return nanobind::cast(value.i);
  case Kind::Float:
    return nanobind::cast(value.d);
  case Kind::Tuple:
  case Kind::Array: {
    nanobind::list items;
    for (const auto &item : value.items)
      items.append(toPython(item));
    if (value.kind == Kind::Tuple)
      return nanobind::tuple(items);
    return std::move(items);
  }
  }
  throw std::logic_error("unknown kind of recorded value");
}

/// Compile the kernel with its argument values built in, and submit it to run
/// once on the local simulator.
static PyLaunchHandle launch_impl(const std::string &name, MlirModule module,
                                  nanobind::args runtimeArgs) {
  auto &platform = get_platform();
  constexpr std::size_t qpu_id = 0;
  detail::checkLaunchSupported(platform, qpu_id);
  auto mod = unwrap(module);
  auto kernelFunc = getKernelFuncOp(mod, name);
  if (runtime::getReturnType(kernelFunc))
    throw std::runtime_error(
        "cudaq.launch only supports kernels that return None.");
  auto args = marshal_arguments_for_module_launch(mod, runtimeArgs, kernelFunc,
                                                  /*specializeArguments=*/true);
  auto [target, options] = detail::getLaunchCompileConfig(platform, qpu_id);
  // Release the GIL for MLIR compilation and JIT, as `clean_launch_module`
  // does. The module is the caller's clone, so compilation may modify it.
  nanobind::gil_scoped_release release;
  SourceModule src{name, mod.getAsOpaquePointer()};
  auto compiled = cudaq_internal::compiler::compileModule(
      std::move(target), std::move(options), src, {args.getArgs()},
      /*isEntryPoint=*/true);
  return {detail::submitLaunch(std::move(compiled), qpu_id,
                               records::defaultAllocationBudget)
              .share()};
}

void cudaq::bindPyLaunch(nanobind::module_ &mod) {
  nanobind::enum_<launch_status>(mod, "LaunchStatus",
                                 "How a kernel started with `launch` ended.")
      .value("succeeded", launch_status::succeeded)
      .value("failed", launch_status::failed)
      .value("indeterminate", launch_status::indeterminate);

  nanobind::class_<launch_record>(
      mod, "LaunchRecord",
      "One classical value published by a kernel with `cudaq.record`.")
      .def_ro("ordinal", &launch_record::ordinal,
              "Index in the execution's records.")
      .def_ro("label", &launch_record::label,
              "The label given to `cudaq.record`, or None.")
      .def_prop_ro(
          "value",
          [](const launch_record &self) { return toPython(self.value); },
          "The recorded value, as a `bool`, `int`, `float`, `tuple` or "
          "`list`. A recorded dataclass is a tuple of its fields.");

  nanobind::class_<launch_result>(
      mod, "LaunchResult",
      "The records of one kernel execution and how it ended.")
      .def_ro("status", &launch_result::status)
      .def_ro("error", &launch_result::error,
              "Why the execution failed, or None.")
      .def_ro("records", &launch_result::records,
              "The complete records the execution produced, in order. After "
              "a failure, these are the records produced before it.")
      .def("succeeded", &launch_result::succeeded)
      .def("throw_if_failed", &launch_result::throw_if_failed,
           "Raise `RuntimeError` unless the execution succeeded.");

  nanobind::class_<PyLaunchHandle>(mod, "LaunchHandle",
                                   "A kernel execution started with `launch`.")
      .def(
          "get",
          [](PyLaunchHandle &self) {
            {
              nanobind::gil_scoped_release release;
              self.result.wait();
            }
            return self.result.get();
          },
          "Wait for the execution to finish and return its `LaunchResult`.");

  mod.def("launch_impl", launch_impl,
          "Run a kernel that returns None once on the local simulator, and "
          "return a `LaunchHandle` to its records.");
}
