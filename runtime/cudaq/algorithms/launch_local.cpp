/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/algorithms/launch_local.h"
#include "common/AnalysisScope.h"
#include "common/ExecutionContext.h"
#include "cudaq/platform.h"
#include "cudaq/simulators.h"
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>

using namespace cudaq;

void detail::checkLaunchSupported(quantum_platform &platform,
                                  std::size_t qpu_id) {
  if (platform.is_remote(qpu_id) || platform.is_emulated(qpu_id))
    throw std::runtime_error(
        "cudaq::launch is only supported on local simulators.");
  if (AnalysisScope::is_active())
    throw std::runtime_error(
        "Invalid kernel launch within an active AnalysisScope");
}

std::pair<CompileTarget, CompileOptions>
detail::getLaunchCompileConfig(quantum_platform &platform, std::size_t qpu_id) {
  auto target = platform.getCompileTarget(qpu_id);
  // Compile the kernel's Quake from source, even if `nvq++` also produced
  // native code for it: the native code has the implicit outputs of the other
  // APIs.
  // TEMPORARY(implicit-output): remove `explicitOutput` and this override when
  // `sample`, `observe` and `run` move onto `launch`; see
  // docs/design/record-and-launch.md.
  target.overrideAOTCompilation = true;
  // Build the argument values into the module, so the execution does not
  // depend on the caller's argument storage.
  target.fullySpecialize = true;
  auto options = platform.getCompileOptions(other_policies{},
                                            cudaq::get_random_seed(), qpu_id);
  options.explicitOutput = true;
  options.emitJit = true;
  options.emitTargetCode = false;
  return {std::move(target), std::move(options)};
}

launch_result detail::launchLocal(const CompiledModule &module,
                                  std::size_t qpu_id,
                                  std::size_t decodedRecordBudgetBytes) {
  launch_result result;
  auto &platform = get_platform();
  platform.prepareExecution(qpu_id);

  auto *sim = get_simulator();
  sim->outputLog.clear();

  // The context only carries the kernel frame state that lets the simulator
  // defer an error out of the JIT frame; it names no policy.
  ExecutionContext ctx("launch");
  ctx.qpuId = qpu_id;
  std::optional<std::string> failure;
  detail::setExecutionContext(&ctx);
  try {
    // The arguments are built into the module.
    [[maybe_unused]] auto r = executeCompiledModule(module, KernelArgs{});
  } catch (const std::exception &e) {
    failure = e.what();
  } catch (...) {
    failure = "the kernel failed with an unknown error";
  }
  detail::resetExecutionContext();

  std::string log = std::move(sim->outputLog);
  sim->outputLog.clear();
  // Leave the simulator ready for the next launch. A kernel that failed can
  // leave qubits allocated.
  sim->endExecution();

  try {
    auto decoded = records::decode(log, decodedRecordBudgetBytes);
    for (auto &rec : decoded.records)
      result.records.push_back(
          {rec.ordinal, std::move(rec.label), std::move(rec.value)});
    if (!failure && decoded.error)
      failure = "could not decode the kernel's output: " + *decoded.error;
    if (!failure && decoded.truncated)
      failure = "the kernel's output ends inside a record";
  } catch (const std::exception &e) {
    if (!failure)
      failure =
          std::string("could not decode the kernel's output: ") + e.what();
  }

  if (failure) {
    result.status = launch_status::failed;
    result.error = std::move(failure);
  } else {
    result.status = launch_status::succeeded;
  }
  return result;
}

std::future<launch_result>
detail::submitLaunch(CompiledModule module, std::size_t qpu_id,
                     std::size_t decodedRecordBudgetBytes) {
  auto promise = std::make_shared<std::promise<launch_result>>();
  auto future = promise->get_future();
  auto owned = std::make_shared<std::unique_ptr<CompiledModule>>(
      std::make_unique<CompiledModule>(std::move(module)));
  std::function<void()> task = [owned, promise, qpu_id,
                                decodedRecordBudgetBytes]() {
    std::optional<launch_result> result;
    std::exception_ptr error;
    try {
      result = launchLocal(**owned, qpu_id, decodedRecordBudgetBytes);
    } catch (...) {
      error = std::current_exception();
    }
    owned->reset();
    if (error)
      promise->set_exception(error);
    else
      promise->set_value(std::move(*result));
  };
  get_platform().enqueueAsyncTask(qpu_id, task);
  return future;
}
