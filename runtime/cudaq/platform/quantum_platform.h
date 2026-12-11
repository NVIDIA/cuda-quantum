/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/CodeGenConfig.h"
#include "common/CompileOptions.h"
#include "common/CompiledModule.h"
#include "common/ExecutionContext.h"
#include "common/KernelArgs.h"
#include "common/NoiseModel.h"
#include "common/ObserveResult.h"
#include "common/RuntimeTarget.h"
#include "common/SampleResult.h"
#include "common/ThunkInterface.h"
#include "cudaq/Target/CompileTarget.h"
#include "cudaq/algorithms/policy_cpos.h"
#include "cudaq/platform/RuntimeEndpoint.h"
#include "cudaq/platform/qpu.h"
#include "cudaq/utils/cudaq_utils.h"
#include <cstring>
#include <cxxabi.h>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cudaq {

class QPU;
class gradient;
class optimizer;
struct RuntimeTarget;
class LinkedLibraryHolder;

namespace detail {
class TargetSetter;
class PlatformTestAccess;
class PlatformRegistry;
class with_platform_in_library_mode;
} // namespace detail

/// A sampling tasks takes no input arguments and returns
/// a sample_result instance.
using KernelExecutionTask = std::function<sample_result()>;

/// An observation tasks takes no input arguments and returns
/// a double expectation value.
using ObserveTask = std::function<observe_result()>;

/// The quantum_platform corresponds to a specific quantum architecture.
/// The quantum_platform exposes a public API for programmers to
/// query specific information about the targeted QPU(s). This type is meant to
/// be subclassed for concrete realizations of quantum platforms, which
/// are intended to populate the QPUs of this base class via `addQPU` and
/// `clearQPUs`.
class quantum_platform {
public:
  quantum_platform();
  virtual ~quantum_platform();

  /// @brief Return true if this platform exposes multiple QPUs and
  /// supports parallel distribution of quantum tasks.
  virtual bool supports_task_distribution() const { return false; }

  /// Specify the execution context for the current thread.
  // [remove at]: runtime refactor release
  [[deprecated("set_exec_ctx is deprecated - please use with_execution_context "
               "instead.")]] void
  set_exec_ctx(ExecutionContext *ctx);

  /// Return the current execution context
  // [remove at]: runtime refactor release
  [[deprecated("get_exec_ctx is deprecated - please use "
               "cudaq::getExecutionContext() instead.")]] ExecutionContext *
  get_exec_ctx() const {
    return getExecutionContext();
  }

  /// Reset the execution context for the current thread.
  // [remove at]: runtime refactor release
  [[deprecated("reset_exec_ctx is deprecated - please use "
               "with_execution_context instead.")]] void
  reset_exec_ctx();

  /// @brief Execute the given function within the given execution context.
  template <typename Callable, typename... Args>
  auto with_execution_context(ExecutionContext &ctx, Callable &&f,
                              Args &&...args) {
    // Save the outer execution context (if any) so we can restore it after.
    auto *outerContext = getExecutionContext();

    configureExecutionContext(ctx);
    detail::setExecutionContext(&ctx);
    beginExecution();

    // Cleanup runs after the kernel returns or throws. It finalizes results
    // and tears down, then resets the execution context.
    // The context reset always runs even if finalization throws.
    auto cleanup = [this, &ctx, &outerContext]() {
      detail::try_finally(
          [this, &ctx] {
            finalizeExecutionContext(ctx);
            endExecution();
          },
          [&outerContext] {
            detail::resetExecutionContext();
            if (outerContext)
              detail::setExecutionContext(outerContext);
          });
    };

    if constexpr (std::is_void_v<std::invoke_result_t<Callable, Args...>>) {
      detail::try_finally([&] { f(std::forward<Args>(args)...); }, cleanup);
    } else {
      return detail::try_finally([&] { return f(std::forward<Args>(args)...); },
                                 cleanup);
    }
  }

  ///  Get the number of QPUs available with this platform.
  std::size_t num_qpus() const { return compileTargets.size(); }

  /// \cond
  /// Get the RuntimeEndpoint for the QPU with ID @p qpuId.
  RuntimeEndpoint &getRuntimeEndpoint(std::size_t qpuId = 0);
  /// \endcond

  /// Return whether this platform is a simulator.
  bool is_simulator(std::size_t qpu_id = 0) const;

  /// @brief Return whether the QPU supports explicit measurements.
  bool supports_explicit_measurements(std::size_t qpu_id = 0) const;

  /// The name of the platform, which also corresponds to the name of the
  /// platform file.
  std::string name() const { return platformName; }

  /// @brief Return true if the QPU is remote.
  bool is_remote(std::size_t qpu_id = 0) const;

  /// @brief Return true if QPU is locally emulating a remote QPU
  bool is_emulated(std::size_t qpu_id = 0) const;

  /// @brief Return true if a single `run` launch executes every requested
  /// shot.
  bool runs_all_shots(std::size_t qpu_id = 0) const;

  /// @brief Return true if the QPU consumes JIT-compiled artifacts.
  bool supports_jit(std::size_t qpu_id = 0) const;

  /// @brief Set the noise model for @p qpu_id on this platform.
  void set_noise(const noise_model *model, std::size_t qpu_id = 0);

  /// @brief Return the noise model for @p qpu_id on this platform.
  const noise_model *get_noise(std::size_t qpu_id = 0);

  /// Get code generation configuration values
  CodeGenConfig get_codegen_config();

  /// Get runtime target information
  // This includes information about the target configuration (config file) and
  // any other user-defined settings (nvq++ target option compile flags or
  // `set_target` arguments).
  const RuntimeTarget *get_runtime_target() const;

  /// True if the active target runs without the MLIR/QIR kernel launch path.
  bool is_library_mode() const;

  /// @brief Turn off any noise models.
  void reset_noise(std::size_t qpu_id = 0);

  /// Specify the execution context for this platform.
  void configureExecutionContext(ExecutionContext &ctx) const;

  /// Bind the calling thread to QPU @p qpu_id (e.g. its CUDA device) before
  /// its simulator is initialized.
  virtual void prepareExecution(std::size_t qpu_id) const {}

  /// @brief Post-process the results stored in @p ctx after execution on this
  /// platform.
  void finalizeExecutionContext(cudaq::ExecutionContext &ctx) const;

  /// @brief Begin a new execution on this platform.
  virtual void beginExecution();

  /// @brief End the current execution on this platform.
  virtual void endExecution();

  /// Enqueue an asynchronous sampling task.
  std::future<sample_result> enqueueAsyncTask(const std::size_t qpu_id,
                                              KernelExecutionTask &t);

  /// @brief Enqueue a general task that runs on the specified QPU
  void enqueueAsyncTask(const std::size_t qpu_id, std::function<void()> &f);

  /// \cond
  /// Launch \p module outside of a launch policy.
  ///
  /// If a `SourceModule` is passed, it is compiled against \p target and
  /// \p options before being launched.
  [[nodiscard]] KernelThunkResultType
  compileAndLaunchKernel(const AnyModule &module, KernelArgs args,
                         std::size_t qpu_id = 0);

  [[nodiscard]] cudaq::CompileTarget
  getCompileTarget(std::size_t qpu_id = 0) const;

  /// Get the compile options for launching under \p policy on QPU \p qpu_id
  ///
  /// This is obtained from a combination of the execution policy and the
  /// current runtime endpoint.
  template <typename Policy>
  [[nodiscard]] cudaq::CompileOptions
  getCompileOptions(const Policy &policy, std::uint64_t randomSeed = 0,
                    std::size_t qpuId = 0) const {
    validateQpuId(qpuId);
    return getCompileOptions(policy, randomSeed, runtimeEndpoints[qpuId]);
  }

  /// Get the compile options for launching under \p policy on \p endpoint.
  /// The endpoint need not belong to a platform.
  template <typename Policy>
  [[nodiscard]] static cudaq::CompileOptions
  getCompileOptions(const Policy &policy, std::uint64_t randomSeed,
                    const RuntimeEndpoint &endpoint) {
    cudaq::CompileOptions options;
    if constexpr (requires { policy.inner; }) {
      options = cudaq::get_compile_options(policy.inner, randomSeed);
    } else {
      options = cudaq::get_compile_options(policy, randomSeed);
    }
    resolveCompileOptions(options, endpoint);
    return options;
  }
  /// \endcond

  /// List all available platforms
  static std::vector<std::string> list_platforms();

  static std::string demangle(char const *mangled) {
    auto ptr = std::unique_ptr<char, decltype(&std::free)>{
        abi::__cxa_demangle(mangled, nullptr, nullptr, nullptr), std::free};
    return {ptr.get()};
  }

  /// @brief Called by the runtime to notify that a new random seed value is
  /// set.
  virtual void onRandomSeedSet(std::size_t seed);

protected:
  friend class cudaq::LinkedLibraryHolder;
  friend class cudaq::detail::TargetSetter;
  friend class cudaq::detail::PlatformTestAccess;
  friend class cudaq::detail::PlatformRegistry;
  /// @brief Set the target backend, by default do nothing, let subclasses
  /// override
  /// @param name
  virtual void setTargetBackend(const std::string &name) {}

  /// Append @p qpu to the platform's QPUs.
  ///
  /// Note that any reference to `QPU`s, `CompileTarget`s or `RuntimeEndpoint`s
  /// may get invalidated by this operation (`std::vector` reallocation).
  QPU &addQPU(std::unique_ptr<QPU> qpu);

  /// Append a new QPU to the platform, as defined by @p target and @p endpoint.
  void addQPU(const CompileTarget &target, const RuntimeEndpoint &endpoint);

  /// Destroy all of the platform's QPUs and runtime endpoints.
  void clearQPUs();

  /// Clear endpoints while keeping queues alive for QPUs that will be reused.
  void clearQPUs(const std::vector<RuntimeEndpoint> &retainedEndpoints);

  /// The runtime target settings
  std::unique_ptr<RuntimeTarget> runtimeTarget;

  /// Code generation configuration
  std::optional<CodeGenConfig> codeGenConfig;

  /// Name of the platform.
  std::string platformName;

private:
  friend class detail::with_platform_in_library_mode;
  friend void set_random_seed(std::size_t seed);

  std::optional<std::size_t> getQpuIdForExecutionThread() const;
  static void prepareCurrentWorkerForSeed();

  // Helper to validate QPU Id
  void validateQpuId(std::size_t qpuId) const;

  /// Amend \p options based on the properties of \p endpoint.
  static void resolveCompileOptions(cudaq::CompileOptions &options,
                                    const RuntimeEndpoint &endpoint);

  /// The compilation targets for each QPU on the platform.
  std::vector<CompileTarget> compileTargets;
  /// The runtime endpoints to launch kernels for each QPU on the platform.
  std::vector<RuntimeEndpoint> runtimeEndpoints;

  int libraryModeOverride = 0;
};

namespace detail {

/// @brief RAII guard that temporarily forces
/// `quantum_platform::is_library_mode()` to return true for non-QIR algorithm
/// functors (e.g. evolve observe lambdas).
class with_platform_in_library_mode {
  quantum_platform &platform_;

public:
  explicit with_platform_in_library_mode(quantum_platform &platform)
      : platform_(platform) {
    ++platform_.libraryModeOverride;
  }
  ~with_platform_in_library_mode() { --platform_.libraryModeOverride; }
  with_platform_in_library_mode(const with_platform_in_library_mode &) = delete;
  with_platform_in_library_mode &
  operator=(const with_platform_in_library_mode &) = delete;
};

} // namespace detail

/// Entry point for the auto-generated kernel execution path. TODO: Needs to be
/// tied to the quantum platform instance somehow. Note that the compiler cannot
/// provide that information.
// Client-server (legacy) interface.
[[nodiscard]] KernelThunkResultType
altLaunchKernel(const char *kernelName, KernelThunkType kernel, void *args,
                std::uint64_t argsSize, std::uint64_t resultOffset);

// Streamlined interface for launching kernels. Argument synthesis and JIT
// compilation *must* happen on the local machine.
[[nodiscard]] KernelThunkResultType
streamlinedLaunchKernel(const char *kernelName,
                        const std::vector<void *> &rawArgs);

// Launch a kernel from an already compiled module. In some environments (e.g.,
// Python), the ModuleOp of the source can be provided immediately to be
// launched, unlike with statically compiled systems (C++).
[[nodiscard]] KernelThunkResultType
streamlinedLaunchModule(const CompiledModule &compiled,
                        const std::vector<void *> &rawArgs);

// Hybrid of the client-server and streamlined approaches. Letting JIT
// compilation happen either early or late and can handle return values from
// each kernel launch.
[[nodiscard]] KernelThunkResultType
hybridLaunchKernel(const char *kernelName, KernelThunkType kernel, void *args,
                   std::uint64_t argsSize, std::uint64_t resultOffset,
                   const std::vector<void *> &rawArgs);
} // namespace cudaq

#define CONCAT(a, b) CONCAT_INNER(a, b)
#define CONCAT_INNER(a, b) a##b
// Not thread_local. The platform is process-wide and must outlive the thread
// that created it.
#define CUDAQ_REGISTER_PLATFORM(NAME, PRINTED_NAME)                            \
  extern "C" {                                                                 \
  cudaq::quantum_platform *getQuantumPlatform() {                              \
    static std::unique_ptr<cudaq::quantum_platform> m_platform =               \
        std::make_unique<NAME>();                                              \
    return m_platform.get();                                                   \
  }                                                                            \
  cudaq::quantum_platform *CONCAT(getQuantumPlatform_, PRINTED_NAME)() {       \
    static std::unique_ptr<cudaq::quantum_platform> m_platform =               \
        std::make_unique<NAME>();                                              \
    return m_platform.get();                                                   \
  }                                                                            \
  }
