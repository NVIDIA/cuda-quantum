
/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/AnalysisScope.h"
#include "common/BaseRemoteRESTQPU.h"
#include "common/CompileOptions.h"
#include "common/CompiledModule.h"
#include "common/ExecutionContext.h"
#include "common/KernelArgs.h"
#include "cudaq/algorithms/launch_local.h"
#include "cudaq/algorithms/launch_result.h"
#include "cudaq/algorithms/msm/policy.h"
#include "cudaq/algorithms/policy_cpos.h"
#include "cudaq/platform.h"
#include "cudaq/platform/qpu.h"
#include "cudaq/qis/execution_manager.h"
#include "cudaq/runtime/logger/logger.h"
#include "cudaq/utils/cudaq_utils.h"
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

#ifndef CUDAQ_DISABLE_JIT_COMPILER
namespace cudaq_internal::compiler {
cudaq::CompiledModule compileModule(cudaq::CompileTarget target,
                                    cudaq::CompileOptions options,
                                    const cudaq::SourceModule &src,
                                    cudaq::KernelArgs args, bool isEntryPoint);
} // namespace cudaq_internal::compiler
#endif

namespace cudaq {
namespace detail {

/// @brief Execute the given function within the given execution context.
template <typename Policy, typename Callable, typename... Args>
auto launch(const Policy &policy, std::size_t qpu_id, ExecutionContext &ctx,
            quantum_platform &platform, Callable &&f, Args &&...args)
    -> Policy::result_type {

  // Bind the worker's device before the simulator is initialized.
  platform.prepareExecution(qpu_id);

  // Python builds without CUDAQ_LIBRARY_MODE defined, so we need to check for
  // it at runtime
  bool library_mode = platform.is_library_mode();
#ifdef CUDAQ_LIBRARY_MODE
  library_mode = true;
#endif
  if (library_mode) {
    // async_policy (async_policy_wrapper) + library mode is unreachable:
    if constexpr (requires { policy.inner; })
      throw std::logic_error("async policy must not reach library-mode path");
    else {
      CUDAQ_INFO("Launching kernel in library mode with policy {}",
                 policy.name);
      return detail::with_policy_and_ctx(policy, ctx, [&]() {
        return cudaq::ExecutionManager::with_default_em(
            policy, [&]() { f(std::forward<Args>(args)...); });
      });
    }
  }

  typename Policy::result_type result;
  auto &qpu = platform.getRuntimeEndpoint(qpu_id);
  ctx.executeKernelApi = [&qpu, &result, &policy, &platform, qpu_id](
                             const AnyModule &module, const KernelArgs &args) {
    CompiledModule compiled;
    if (const auto *source = std::get_if<SourceModule>(&module)) {
#ifdef CUDAQ_DISABLE_JIT_COMPILER
      // If JIT compilation is disabled, compilation is a no-op. QPUs may throw
      // an error if they expect a JIT-compiled module.
      CUDAQ_INFO("JIT compilation is disabled. Compilation is a no-op.");
      compiled = CompiledModule{*source};
#else
      CUDAQ_INFO("No compiled module found. Compiling.");
      auto options =
          platform.getCompileOptions(policy, cudaq::get_random_seed(), qpu_id);
      auto target = platform.getCompileTarget(qpu_id);
      compiled = cudaq_internal::compiler::compileModule(target, options,
                                                         *source, args,
                                                         /*isEntryPoint=*/true);
#endif
    } else {
      CUDAQ_INFO("Found compiled module. Skipping compilation.");
      compiled = std::get<CompiledModule>(module);
    }
    CUDAQ_INFO("Launching kernel.");
    result = qpu.launchKernel(policy, compiled, args);
  };

  if constexpr (requires { policy.inner; })
    CUDAQ_INFO("Launching kernel in async mode with policy {}",
               policy.inner.name);
  else
    CUDAQ_INFO("Launching kernel in sync mode with policy {}", policy.name);

  if constexpr (!std::is_same_v<Policy, dem_policy>) {
    if (cudaq::detail::AnalysisScope::is_active()) {
      throw std::runtime_error(
          "Invalid kernel launch within an active AnalysisScope");
    }
  }
  detail::try_finally(
      [&] {
        detail::with_policy_and_ctx(policy, ctx, std::forward<Callable>(f),
                                    std::forward<Args>(args)...);
      },
      [&] { ctx.executeKernelApi = nullptr; });
  return result;
}
} // namespace detail

/// @brief Execute the given function with an MSM size policy.
template <typename Callable, typename... Args>
msm_dimensions launch(msm_size_policy policy, Callable &&f, Args &&...args) {
  auto &platform = get_platform();
  ExecutionContext ctx(msm_size_policy::name);
  const size_t qpu_id = 0;
  ctx.qpuId = qpu_id;
  policy.kernelName = cudaq::getKernelName(f);
  ctx.kernelName = policy.kernelName;
  policy.noiseModel = platform.get_noise(qpu_id);
  ctx.noiseModel = policy.noiseModel;
  return detail::launch(policy, qpu_id, ctx, platform,
                        std::forward<Callable>(f), std::forward<Args>(args)...);
}

/// @brief Execute the given function with an MSM policy.
template <typename Callable, typename... Args>
msm_result launch(msm_policy policy, Callable &&f, Args &&...args) {
  auto &platform = get_platform();
  ExecutionContext ctx(msm_policy::name);
  const size_t qpu_id = 0;
  ctx.qpuId = qpu_id;
  policy.kernelName = cudaq::getKernelName(f);
  ctx.kernelName = policy.kernelName;
  policy.noiseModel = platform.get_noise(qpu_id);
  ctx.noiseModel = policy.noiseModel;
  return detail::launch(policy, qpu_id, ctx, platform,
                        std::forward<Callable>(f), std::forward<Args>(args)...);
}

struct launch_options {
  /// Maximum decoder-owned storage in bytes for this launch. The simulator's
  /// buffered output log requires additional memory.
  std::size_t decoded_record_budget_bytes = records::defaultAllocationBudget;
};

/// @brief Run a kernel that returns `void` exactly once and return a handle to
/// the classical records it publishes with `cudaq::record`.
///
/// Before returning, `launch` compiles the kernel with the argument values
/// built in, so compilation and argument errors are raised here and the
/// arguments can change while the kernel runs. The handle's `get()` waits for
/// the execution to finish. An execution failure is reported in the result,
/// together with the complete records produced before it. Only local simulators
/// are supported.
template <typename QuantumKernel, typename... Args>
  requires(std::is_void_v<std::invoke_result_t<QuantumKernel, Args...>> &&
           !std::is_same_v<std::remove_cvref_t<QuantumKernel>, msm_policy> &&
           !std::is_same_v<std::remove_cvref_t<QuantumKernel>, msm_size_policy>)
launch_handle launch(launch_options options, QuantumKernel &&kernel,
                     Args &&...args) {
#ifdef CUDAQ_DISABLE_JIT_COMPILER
  throw std::runtime_error("cudaq::launch requires the JIT compiler.");
#else
  auto &platform = get_platform();
  const std::size_t qpu_id = 0;
  bool library_mode = platform.is_library_mode();
#ifdef CUDAQ_LIBRARY_MODE
  library_mode = true;
#endif
  if (library_mode)
    throw std::runtime_error("cudaq::launch is not supported in library mode.");
  detail::checkLaunchSupported(platform, qpu_id);

  // Calling the kernel hands its module and arguments to the context. Compile
  // here, so that compilation errors are raised by `launch`. The compiled
  // module has the argument values built in, so the caller can change or
  // destroy the arguments while the kernel runs.
  ExecutionContext ctx("launch");
  ctx.qpuId = qpu_id;
  std::optional<CompiledModule> compiled;
  ctx.executeKernelApi = [&](const AnyModule &module, const KernelArgs &kargs) {
    const auto *source = std::get_if<SourceModule>(&module);
    if (!source)
      throw std::runtime_error(
          "cudaq::launch does not support precompiled kernels.");
    auto [target, compileOptions] =
        detail::getLaunchCompileConfig(platform, qpu_id);
    compiled = cudaq_internal::compiler::compileModule(
        target, compileOptions, *source, kargs, /*isEntryPoint=*/true);
  };
  detail::try_finally(
      [&] {
        detail::with_policy_and_ctx(other_policies{}, ctx,
                                    std::forward<QuantumKernel>(kernel),
                                    std::forward<Args>(args)...);
      },
      [&] { ctx.executeKernelApi = nullptr; });
  if (!compiled)
    throw std::runtime_error("cudaq::launch: the argument is not a kernel.");

  return launch_handle(detail::submitLaunch(
      std::move(*compiled), qpu_id, options.decoded_record_budget_bytes));
#endif
}

/// @brief Run a kernel once with the default decoded record budget.
template <typename QuantumKernel, typename... Args>
  requires requires(QuantumKernel &&kernel, Args &&...args) {
    cudaq::launch(launch_options{}, std::forward<QuantumKernel>(kernel),
                  std::forward<Args>(args)...);
  }
launch_handle launch(QuantumKernel &&kernel, Args &&...args) {
  return cudaq::launch(launch_options{}, std::forward<QuantumKernel>(kernel),
                       std::forward<Args>(args)...);
}

} // namespace cudaq
