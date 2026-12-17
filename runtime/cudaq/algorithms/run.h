/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/ExecutionContext.h"
#include "common/SampleResult.h"
#include "common/Timing.h"
#include "cudaq/algorithms/broadcast.h"
#include "cudaq/algorithms/launch.h"
#include "cudaq/algorithms/run/policy.h"
#include "cudaq/concepts.h"
#include "cudaq/host_config.h"
#include "cudaq/log_output.h"
#include "cudaq/platform.h"
#include "cudaq/platform/QuantumExecutionQueue.h"
#include "cudaq/qis/kernel_utils.h"
#include "cudaq/utils/cudaq_utils.h"
#include <cstdint>
#include <stdexcept>

// `cudaq::run` has two implementations. A target that emits a QIR profile has
// no way to return a value, so `run` launches an adaptor that logs the result
// and parses the output log (`CUDAQ_RUN_VIA_OUTPUT_LOG`, defined by nvq++ for
// such targets). Otherwise, `run` is a loop that calls the kernel `shots` times
// and collects the returned values.
#if defined(CUDAQ_LIBRARY_MODE) || !defined(CUDAQ_RUN_VIA_OUTPUT_LOG)
#define CUDAQ_RUN_SIMPLE_LOOP 1
#endif

namespace cudaq_internal::compiler {

using LayoutInfoType = std::pair<std::size_t, std::vector<std::size_t>>;

LayoutInfoType getLayoutInfo(const std::string &name, void *opt_module);
} // namespace cudaq_internal::compiler

namespace cudaq {

namespace detail {
/// Adaptor that gives a value-returning kernel the shape `run` needs on the
/// QPU side. QIR has no notion of a returned value, so the adaptor calls the
/// original kernel for a single shot and hands the result to `log_output`,
/// which the compiler lowers to `quake.evince`. The runtime then decodes the
/// resulting output log (see `convertToRunResultSpan`). The adaptor has no
/// shot loop: `launchRun` repeats the launch, or posts it once with the shot
/// count when the target runs shots natively.
#if defined(__clang__)
// `__qpu__` is not visible in the runtime's translation units, so spell out the
// attribute. Only the clang inside `cudaq-quake` reads it; GCC rejects an
// `annotate` attribute on a function template (`-Wattributes`, an error under
// `-Werror`), and a GCC-built runtime never lowers the adaptor anyway.
#define CUDAQ_RUN_ADAPTOR_ATTR __attribute__((annotate("quantum")))
#else
#define CUDAQ_RUN_ADAPTOR_ATTR
#endif
template <typename Kernel, typename... Args>
CUDAQ_RUN_ADAPTOR_ATTR void run_adaptor(Kernel kernel, Args... args) {
  auto result = kernel(args...);
  cudaq::detail::log_output(result);
}

/// A kernel class with data members can't be run: the adaptor is launched
/// without the object, so the members would have no values.
///
/// A lambda with captures also has data members, but its captures are passed as
/// arguments instead, so it must be told apart from a class. The standard has
/// no trait for lambdas. A closure type with captures can be neither default
/// constructed nor assigned, whereas a class with data members is, in general,
/// at least one of the two. (A class with no default constructor that also
/// has `const` or reference members looks like a lambda, and is not caught.)
template <typename Kernel>
void checkKernelCanBeRun(const Kernel &) {
  if constexpr (std::is_class_v<Kernel> && !std::is_empty_v<Kernel> &&
                (std::is_default_constructible_v<Kernel> ||
                 std::is_copy_assignable_v<Kernel>))
    throw std::runtime_error("kernel class with data members cannot be "
                             "called by cudaq::run");
}

// The span-like structure for the results of a `cudaq::run` kernel run. The
// span is a variable number of typed result values. These values will be stored
// in a contiguous buffer, the start of which is `data`. The size of the buffer
// must be exactly `lengthInBytes` bytes. `lengthInBytes` is an integer multiple
// of the size of the result type of the kernel launched.
// NB: for a vector of bool, each bool value is stored in a byte.
struct RunResultSpan {
  char *data;
  std::uint64_t lengthInBytes;
  std::uint64_t resultCount = 0;
};

// Parse a `cudaq::run` output log into a RunResultSpan. The parsing step is
// kept out of line (in libcudaq) so the RecordLogParser is not instantiated at
// every call site. The kernel launch that produces \p outputLog happens in the
// caller's scope (see `launchRun`) so that the JIT compiler dependency is only
// linked when the user compiles with nvq++. \p resultSize is the size of the
// kernel's result type. A shot with a nonzero END status yields no result, so
// the span may hold fewer results than there were shots.
// The returned span owns its buffer, an `::operator new` block, and the
// storage of each array in it. `resultSpanToVectorViaOwnership` passes both to
// a `std::vector`, or, for `bool` and empty result types, fills one and frees
// the buffer.
RunResultSpan convertToRunResultSpan(
    const std::string &outputLog,
    const cudaq_internal::compiler::LayoutInfoType &layoutInfo,
    std::size_t resultSize);

// Launch a runnable \p kernel \p shots times and return the raw output log.
//
// This is deliberately defined in the header so that the `detail::launch`
// machinery (which references the JIT `compileModule`) is instantiated in the
// caller's translation unit rather than in libcudaq, which does not link the
// JIT compiler runtime.
inline run_result launchRun(std::function<void()> kernel,
                            quantum_platform &platform,
                            const std::string &kernel_name, std::size_t shots,
                            std::size_t qpu_id) {
  ScopedTraceWithContext(cudaq::TIMING_RUN, "launchRun");

  // Some platforms do not support run yet, emit error.
  if (!platform.get_codegen_config().outputLog)
    throw std::runtime_error("`run` is not yet supported on this target.");

  run_result result;
  run_policy policy;
  policy.kernelName = kernel_name;
  policy.noiseModel = platform.get_noise(qpu_id);
  if (platform.is_remote()) {
    cudaq::ExecutionContext ctx("run", shots, qpu_id);
    ctx.kernelName = kernel_name;
    ctx.noiseModel = policy.noiseModel;
    policy.shots = shots;
    async_run_policy asyncPolicy;
    asyncPolicy.inner = policy;
    result =
        detail::launch(asyncPolicy, qpu_id, ctx, platform, std::move(kernel))
            .get();
  } else if (platform.is_emulated()) {
    // In a remote simulator execution or hardware emulation environment, set
    // the `run` context name and number of iterations (shots)
    cudaq::ExecutionContext ctx("run", shots, qpu_id);
    ctx.kernelName = kernel_name;
    ctx.noiseModel = policy.noiseModel;
    policy.shots = shots;
    // Launch the kernel a single time to post the 'run' request to the remote
    // server or emulation executor.
    result = detail::launch(policy, qpu_id, ctx, platform, std::move(kernel));
  } else {
    cudaq::ExecutionContext ctx("run", 1, qpu_id);
    ctx.kernelName = kernel_name;
    ctx.noiseModel = policy.noiseModel;
    for (std::size_t i = 0; i < shots; ++i) {
      auto shotResult = detail::launch(policy, qpu_id, ctx, platform, kernel);
      result.outputLog += shotResult.outputLog;
    }
  }
  return result;
}

// Template to transfer the ownership of the buffer in a RunResultSpan to a
// `std::vector<T>` object. This special code is required because a
// `std::vector<T>` will always construct its own data, and own it, using its
// standard constructors. In this case, we are transferring ownership of a
// buffer to the vector, `result`, and do not want to make a copy.
template <typename T>
void resultSpanToVectorViaOwnership(std::vector<T> &result,
                                    RunResultSpan &spanIn) {
  // Swap vec into a local variable. vec's original content, if any will be
  // reclaimed at the end of this function.
  std::vector<T> deadEnder;
  std::swap(deadEnder, result);

  // Initialize the vector `result` in place and, except for `bool`, without
  // any data copies.
  if constexpr (std::is_empty_v<T>) {
    // An empty result type decodes to no bytes: make one result per decoded
    // result, and free the buffer.
    try_finally([&] { result.resize(spanIn.resultCount); },
                [&] { ::operator delete(spanIn.data); });
  } else if constexpr (std::is_same_v<T, bool>) {
    // std::vector<bool> is a specialization, so we have to pack the bools, one
    // per byte, and then free the buffer.
    try_finally(
        [&] { result.assign(spanIn.data, spanIn.data + spanIn.lengthInBytes); },
        [&] { ::operator delete(spanIn.data); });
  } else {
    using raw_vector = struct {
      T *start;
      T *end0;
      T *end1;
    };
    static_assert(sizeof(std::vector<T>) == sizeof(raw_vector) &&
                  "std::vector must use the nominal 3 pointer implementation");
    // `std::allocator<T>` pairs `::operator new(std::size_t)` with its
    // `::operator delete` only for default-aligned types.
    static_assert(alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                  "over-aligned result types are not supported");
    raw_vector *rawVec = reinterpret_cast<raw_vector *>(&result);
    rawVec->start = reinterpret_cast<T *>(spanIn.data);
    rawVec->end0 = rawVec->end1 =
        reinterpret_cast<T *>(spanIn.data + spanIn.lengthInBytes);
  }

  // Destroy the contents of the span. The caller no longer owns the `data`
  // buffer, the vector `result` does, or, for `bool` and empty result types,
  // the buffer was freed.
  spanIn.data = nullptr;
  spanIn.lengthInBytes = 0;
}

} // namespace detail

/// @brief Run a kernel \p shots number of times and return a `std::vector` of
/// results.
/// @tparam QuantumKernel Quantum kernel type (must return a non-void result)
/// @tparam ...ARGS Quantum kernel argument types
/// @param shots Number of shots to run
/// @param kernel Quantum kernel
/// @param ...args Kernel arguments
/// @return A vector of results
template <typename QuantumKernel, typename... ARGS>
  requires(!std::is_void_v<std::invoke_result_t<std::decay_t<QuantumKernel>,
                                                std::decay_t<ARGS>...>>)
std::vector<
    std::invoke_result_t<std::decay_t<QuantumKernel>, std::decay_t<ARGS>...>>
run(std::size_t shots, QuantumKernel &&kernel, ARGS &&...args) {
  if (shots == 0)
    return {};
  using ResultTy =
      std::invoke_result_t<std::decay_t<QuantumKernel>, std::decay_t<ARGS>...>;
  std::vector<ResultTy> results;
  auto &platform = get_platform();
#ifdef CUDAQ_RUN_SIMPLE_LOOP
  cudaq::ExecutionContext ctx("run", 1);
  run_policy policy;
  policy.kernelName = detail::getKernelName(kernel);
  policy.noiseModel = platform.get_noise();
  // Direct kernel invocation loop for library mode
  results.reserve(shots);
  for (std::size_t i = 0; i < shots; ++i) {
    std::optional<ResultTy> result;
    detail::launch(policy, 0, ctx, platform, [&] {
      result.emplace(std::invoke(std::forward<QuantumKernel>(kernel),
                                 std::forward<ARGS>(args)...));
    });
    results.emplace_back(std::move(*result));
  }
#else
  detail::checkKernelCanBeRun(kernel);
  // Launch the kernel in the appropriate context.
  std::string kernelName{detail::getKernelName(kernel)};
  cudaq_internal::compiler::LayoutInfoType layoutInfo =
      cudaq_internal::compiler::getLayoutInfo(kernelName, nullptr);
  cudaq::run_result runResult = detail::launchRun(
      [&]() mutable {
        detail::run_adaptor(qkernel{kernel}, std::forward<ARGS>(args)...);
      },
      platform, kernelName, shots, /*qpu_id=*/0);
  detail::RunResultSpan span = detail::convertToRunResultSpan(
      runResult.outputLog, layoutInfo, sizeof(ResultTy));
  detail::resultSpanToVectorViaOwnership<ResultTy>(results, span);
#endif
  return results;
}

/// @brief Run a kernel \p shots number of times with noise and return a
/// `std::vector` of results.
/// @tparam QuantumKernel Quantum kernel type (must return a non-void result)
/// @tparam ...ARGS Quantum kernel argument types
/// @param shots Number of shots to run
/// @param noise_model Noise model to use for noisy simulation
/// @param kernel Quantum kernel
/// @param ...args Kernel arguments
/// @return A vector of results
template <typename QuantumKernel, typename... ARGS>
  requires(!std::is_void_v<std::invoke_result_t<std::decay_t<QuantumKernel>,
                                                std::decay_t<ARGS>...>>)
std::vector<
    std::invoke_result_t<std::decay_t<QuantumKernel>, std::decay_t<ARGS>...>>
run(std::size_t shots, cudaq::noise_model &noise_model, QuantumKernel &&kernel,
    ARGS &&...args) {
  auto &platform = cudaq::get_platform();
  if (platform.is_remote())
    throw std::runtime_error(
        "Noise model is not supported on remote platforms.");
  if (shots == 0)
    return {};
  using ResultTy =
      std::invoke_result_t<std::decay_t<QuantumKernel>, std::decay_t<ARGS>...>;
  std::vector<ResultTy> results;
#ifdef CUDAQ_RUN_SIMPLE_LOOP
  // Direct kernel invocation loop for library mode
  platform.set_noise(&noise_model);
  cudaq::ExecutionContext ctx("run", 1);
  run_policy policy;
  policy.kernelName = detail::getKernelName(kernel);
  policy.noiseModel = &noise_model;
  results.reserve(shots);
  // The noise model must not stay installed if a launch throws.
  detail::try_finally(
      [&] {
        for (std::size_t i = 0; i < shots; ++i) {
          std::optional<ResultTy> result;
          detail::launch(policy, 0, ctx, platform, [&] {
            result.emplace(std::invoke(std::forward<QuantumKernel>(kernel),
                                       std::forward<ARGS>(args)...));
          });
          results.emplace_back(std::move(*result));
        }
      },
      [&] { platform.reset_noise(); });
#else
  detail::checkKernelCanBeRun(kernel);
  std::string kernelName{detail::getKernelName(kernel)};
  cudaq_internal::compiler::LayoutInfoType layoutInfo =
      cudaq_internal::compiler::getLayoutInfo(kernelName, nullptr);
  // Launch the kernel in the appropriate context.
  platform.set_noise(&noise_model);
  cudaq::run_result runResult = detail::try_finally(
      [&] {
        return detail::launchRun(
            [&]() mutable {
              detail::run_adaptor(qkernel{kernel}, std::forward<ARGS>(args)...);
            },
            platform, kernelName, shots, /*qpu_id=*/0);
      },
      [&] { platform.reset_noise(); });
  detail::RunResultSpan span = detail::convertToRunResultSpan(
      runResult.outputLog, layoutInfo, sizeof(ResultTy));
  detail::resultSpanToVectorViaOwnership<ResultTy>(results, span);
#endif
  return results;
}

/// @brief Launch a run of a kernel for \p shots number of times on a specific
/// QPU
/// @tparam QuantumKernel Quantum kernel type (must return a non-void result)
/// @tparam ...ARGS Quantum kernel argument types
/// @param qpu_id QPU to launch
/// @param shots Number of shots to run
/// @param kernel Quantum kernel
/// @param ...args Kernel arguments
/// @return A handle (`std::future`) to a vector of results
template <typename QuantumKernel, typename... ARGS>
  requires(!std::is_void_v<std::invoke_result_t<std::decay_t<QuantumKernel>,
                                                std::decay_t<ARGS>...>>)
std::future<std::vector<
    std::invoke_result_t<std::decay_t<QuantumKernel>, std::decay_t<ARGS>...>>>
run_async(std::size_t qpu_id, std::size_t shots, QuantumKernel &&kernel,
          ARGS &&...args) {
  auto &platform = cudaq::get_platform();

  if (qpu_id >= platform.num_qpus())
    throw std::invalid_argument(
        "Provided qpu_id is invalid (must be <= to platform.num_qpus()).");

  // Launch the kernel in the appropriate context.
  using ResultTy =
      std::invoke_result_t<std::decay_t<QuantumKernel>, std::decay_t<ARGS>...>;
  std::promise<std::vector<ResultTy>> promise;
  auto fut = promise.get_future();
  QuantumTask wrapped = detail::make_copyable_function(
      [p = std::move(promise), qpu_id, shots, &platform, &kernel,
       ... args = std::forward<ARGS>(args)]() mutable {
        if (shots == 0) {
          p.set_value({});
          return;
        }
#ifdef CUDAQ_RUN_SIMPLE_LOOP
        // Direct kernel invocation loop for library mode
        std::vector<ResultTy> res;
        cudaq::ExecutionContext ctx("run", 1, qpu_id);
        run_policy policy;
        policy.kernelName = detail::getKernelName(kernel);
        policy.noiseModel = platform.get_noise(qpu_id);
        res.reserve(shots);
        for (std::size_t i = 0; i < shots; ++i) {
          std::optional<ResultTy> result;
          detail::launch(policy, qpu_id, ctx, platform, [&] {
            result.emplace(std::invoke(std::forward<QuantumKernel>(kernel),
                                       std::forward<ARGS>(args)...));
          });
          res.emplace_back(std::move(*result));
        }
        p.set_value(std::move(res));
#else
        detail::checkKernelCanBeRun(kernel);
        const std::string kernelName{detail::getKernelName(kernel)};
        cudaq_internal::compiler::LayoutInfoType layoutInfo =
            cudaq_internal::compiler::getLayoutInfo(kernelName, nullptr);
        cudaq::run_result runResult = detail::launchRun(
            [&]() mutable {
              detail::run_adaptor(qkernel{kernel}, std::forward<ARGS>(args)...);
            },
            platform, kernelName, shots, qpu_id);
        detail::RunResultSpan span = detail::convertToRunResultSpan(
            runResult.outputLog, layoutInfo, sizeof(ResultTy));
        std::vector<ResultTy> results;
        detail::resultSpanToVectorViaOwnership<ResultTy>(results, span);
        p.set_value(std::move(results));
#endif
      });
  platform.enqueueAsyncTask(qpu_id, wrapped);
  return fut;
}

/// @brief Launch a run of a kernel for \p shots number of times with noise on a
/// specific QPU
/// @tparam QuantumKernel Quantum kernel type (must return a non-void result)
/// @tparam ...ARGS Quantum kernel argument types
/// @param qpu_id QPU to launch
/// @param shots Number of shots to run
/// @param noise_model Noise model to use for noisy simulation
/// @param kernel Quantum kernel
/// @param ...args Kernel arguments
/// @return A handle (`std::future`) to a vector of results
template <typename QuantumKernel, typename... ARGS>
  requires(!std::is_void_v<std::invoke_result_t<std::decay_t<QuantumKernel>,
                                                std::decay_t<ARGS>...>>)
std::future<std::vector<
    std::invoke_result_t<std::decay_t<QuantumKernel>, std::decay_t<ARGS>...>>>
run_async(std::size_t qpu_id, std::size_t shots,
          cudaq::noise_model &noise_model, QuantumKernel &&kernel,
          ARGS &&...args) {
  auto &platform = cudaq::get_platform();

  if (qpu_id >= platform.num_qpus())
    throw std::invalid_argument(
        "Provided qpu_id is invalid (must be <= to platform.num_qpus()).");
  if (platform.is_remote())
    throw std::runtime_error(
        "Noise model is not supported on remote platforms.");
  // Launch the kernel in the appropriate context.
  using ResultTy =
      std::invoke_result_t<std::decay_t<QuantumKernel>, std::decay_t<ARGS>...>;
  std::promise<std::vector<ResultTy>> promise;
  auto fut = promise.get_future();
  QuantumTask wrapped = detail::make_copyable_function(
      [p = std::move(promise), qpu_id, shots, &noise_model, &platform, &kernel,
       ... args = std::forward<ARGS>(args)]() mutable {
        if (shots == 0) {
          p.set_value({});
          return;
        }
#ifdef CUDAQ_RUN_SIMPLE_LOOP
        // Direct kernel invocation loop for library mode
        platform.set_noise(&noise_model, qpu_id);
        cudaq::ExecutionContext ctx("run", 1, qpu_id);
        run_policy policy;
        policy.kernelName = detail::getKernelName(kernel);
        policy.noiseModel = &noise_model;
        std::vector<ResultTy> res;
        res.reserve(shots);
        for (std::size_t i = 0; i < shots; ++i) {
          std::optional<ResultTy> result;
          detail::launch(policy, qpu_id, ctx, platform, [&] {
            result.emplace(std::invoke(std::forward<QuantumKernel>(kernel),
                                       std::forward<ARGS>(args)...));
          });
          res.emplace_back(std::move(*result));
        }
        platform.reset_noise(qpu_id);
        p.set_value(std::move(res));
#else
        detail::checkKernelCanBeRun(kernel);
        platform.set_noise(&noise_model, qpu_id);
        const std::string kernelName{detail::getKernelName(kernel)};
        cudaq_internal::compiler::LayoutInfoType layoutInfo =
            cudaq_internal::compiler::getLayoutInfo(kernelName, nullptr);
        cudaq::run_result runResult = detail::launchRun(
            [&]() mutable {
              detail::run_adaptor(qkernel{kernel}, std::forward<ARGS>(args)...);
            },
            platform, kernelName, shots, qpu_id);
        platform.reset_noise(qpu_id);
        detail::RunResultSpan span = detail::convertToRunResultSpan(
            runResult.outputLog, layoutInfo, sizeof(ResultTy));
        std::vector<ResultTy> results;
        detail::resultSpanToVectorViaOwnership<ResultTy>(results, span);
        p.set_value(std::move(results));
#endif
      });
  platform.enqueueAsyncTask(qpu_id, wrapped);
  return fut;
}
} // namespace cudaq
