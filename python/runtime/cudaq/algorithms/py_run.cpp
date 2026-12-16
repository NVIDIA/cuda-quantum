/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "py_run.h"
#include "runtime/cudaq/platform/py_alt_launch_kernel.h"
#include "utils/OpaqueArguments.h"
#include "cudaq/algorithms/run.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include <exception>
#include <future>
#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

using namespace cudaq;

/// @brief Launch a kernel that declares an output type, as it is written, and
/// return the scalar records that each shot logged, in the order they were
/// logged. The launch has no clone of the kernel: the return value, if any, is
/// not output and is not collected.
static std::vector<std::vector<detail::LogScalar>>
run_output_impl(const std::string &shortName, MlirModule module,
                std::shared_ptr<detail::CompiledModuleCache> cache,
                std::size_t shots_count, std::optional<noise_model> noise_model,
                std::size_t qpu_id, int output_shape,
                std::size_t output_records, nanobind::args runtimeArgs) {
  if (shots_count == 0)
    return {};

  auto mod = unwrap(module);
  auto &platform = get_platform();
  if (noise_model.has_value() && platform.is_remote())
    throw std::runtime_error(
        "Noise model is not supported on remote platforms.");
  auto fnOp = getKernelFuncOp</*noThrow=*/true>(mod, shortName);
  if (!fnOp)
    throw std::runtime_error("kernel '" + shortName + "' was not found.");
  auto opaques = marshal_arguments_for_module_launch(
      mod, runtimeArgs, fnOp, launchSpecializesArguments(qpu_id));

  run_result log;
  {
    nanobind::gil_scoped_release release;
    if (noise_model.has_value())
      platform.set_noise(&noise_model.value(), qpu_id);
    log = detail::try_finally(
        [&] {
          return detail::launchRun(
              [&]() mutable {
                // A launch of a kernel that has a return value appends a slot
                // for the result to the arguments. Each shot has arguments of
                // its own, so that the slots do not add up. They borrow the
                // marshaled arguments, which `opaques` owns and frees.
                cudaq::OpaqueArguments shotArgs;
                for (void *arg : opaques.getArgs())
                  shotArgs.emplace_back(static_cast<void *>(arg),
                                        [](void *) {});
                [[maybe_unused]] auto result =
                    clean_launch_module(shortName, mod, shotArgs, cache);
              },
              platform, shortName, shots_count, qpu_id);
        },
        [&] {
          if (noise_model.has_value())
            platform.reset_noise(qpu_id);
        });
  }
  return detail::shotRecords(
      log, static_cast<detail::OutputShape>(output_shape), output_records);
}

namespace {
// The records of a queued launch of a kernel that declares an output.
struct PyAsyncOutputResult {
  std::shared_future<std::vector<std::vector<detail::LogScalar>>> records;
};
} // namespace

/// @brief Queue a launch of a kernel that declares an output type on QPU
/// \p qpu_id, and return a handle to the records each shot logs.
static PyAsyncOutputResult run_output_async_impl(
    const std::string &shortName, MlirModule module,
    std::shared_ptr<detail::CompiledModuleCache> cache, std::size_t shots_count,
    std::optional<noise_model> noise_model, std::size_t qpu_id,
    int output_shape, std::size_t output_records, nanobind::args runtimeArgs) {
  auto &platform = get_platform();
  auto numQPUs = platform.num_qpus();
  if (qpu_id >= numQPUs)
    throw std::runtime_error("qpu_id (" + std::to_string(qpu_id) +
                             ") exceeds the number of available QPUs (" +
                             std::to_string(numQPUs) + ")");
  if (noise_model.has_value() && platform.is_remote())
    throw std::runtime_error(
        "Noise model is not supported on remote platforms.");

  std::promise<std::vector<std::vector<detail::LogScalar>>> promise;
  PyAsyncOutputResult result{promise.get_future().share()};
  if (shots_count == 0) {
    promise.set_value({});
    return result;
  }

  auto mod = unwrap(module);
  auto fnOp = getKernelFuncOp</*noThrow=*/true>(mod, shortName);
  if (!fnOp)
    throw std::runtime_error("kernel '" + shortName + "' was not found.");
  auto opaques = marshal_arguments_for_module_launch(
      mod, runtimeArgs, fnOp, launchSpecializesArguments(qpu_id));
  {
    // Release the GIL: the task is all C++ and runs on the thread of the QPU.
    nanobind::gil_scoped_release release;
    QuantumTask task = detail::make_copyable_function(
        [pp = std::move(promise), noise_model = std::move(noise_model), qpu_id,
         name = shortName, opaques = std::move(opaques), shots_count, cache,
         output_shape, output_records,
         clonedMod = std::shared_ptr<mlir::ModuleOp>(
             new mlir::ModuleOp(mod.clone()), [](mlir::ModuleOp *p) {
               p->erase();
               delete p;
             })]() mutable {
          auto &platform = get_platform();
          try {
            if (noise_model.has_value())
              platform.set_noise(&noise_model.value(), qpu_id);
            run_result log = detail::try_finally(
                [&] {
                  return detail::launchRun(
                      [&]() mutable {
                        // Each shot has arguments of its own, which borrow the
                        // marshaled ones, as in a synchronous launch.
                        cudaq::OpaqueArguments shotArgs;
                        for (void *arg : opaques.getArgs())
                          shotArgs.emplace_back(static_cast<void *>(arg),
                                                [](void *) {});
                        [[maybe_unused]] auto result = clean_launch_module(
                            name, *clonedMod, shotArgs, cache);
                      },
                      platform, name, shots_count, qpu_id);
                },
                [&] {
                  if (noise_model.has_value())
                    platform.reset_noise(qpu_id);
                });
            // Erase the clone before signaling, as `run_async` does.
            clonedMod.reset();
            pp.set_value(detail::shotRecords(
                log, static_cast<detail::OutputShape>(output_shape),
                output_records));
          } catch (...) {
            clonedMod.reset();
            pp.set_exception(std::current_exception());
          }
        });
    platform.enqueueAsyncTask(qpu_id, task);
  }
  return result;
}

/// @brief Bind the run function.
void cudaq::bindPyRun(nanobind::module_ &mod) {
  mod.def("run_output_impl", run_output_impl, nanobind::arg(), nanobind::arg(),
          nanobind::arg(), nanobind::arg(), nanobind::arg().none(),
          nanobind::arg(), nanobind::arg(), nanobind::arg(), nanobind::arg(),
          R"#(
Launch a kernel that declares an output type, as it is written, and return the
records each shot logged. Each shot is a list of `(type, value)` pairs, where
the type is `BOOL`, `INT` or `DOUBLE` and the value is text, in the order the
calls of `log_output` logged them. `output_shape` says what a shot logs, 1 for
a scalar, 2 for a whole vector, and 3 for a struct, which is `output_records`
scalar records, one for each member. It finds the shots in a log that does not
mark them.
)#");
}

/// @brief Bind the run_async function.
void cudaq::bindPyRunAsync(nanobind::module_ &mod) {
  nanobind::class_<PyAsyncOutputResult>(mod, "AsyncOutputResultImpl", "")
      .def(
          "get",
          [](PyAsyncOutputResult &self) {
            {
              nanobind::gil_scoped_release release;
              self.records.wait();
            }
            return self.records.get();
          },
          "Wait for the launch and return the records each shot logged.");
  mod.def("run_output_async_impl", run_output_async_impl, nanobind::arg(),
          nanobind::arg(), nanobind::arg(), nanobind::arg(),
          nanobind::arg().none(), nanobind::arg(), nanobind::arg(),
          nanobind::arg(), nanobind::arg(),
          "Queue a launch of a kernel that declares an output type, and return "
          "a handle to the records of its shots.");
}
