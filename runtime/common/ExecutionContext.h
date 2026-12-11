/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "CompiledModule.h"
#include "Future.h"
#include "NoiseModel.h"
#include "SampleResult.h"
#include "Trace.h"
#include "cudaq/algorithms/optimizer.h"
#include "cudaq/operators.h"
#include <exception>
#include <memory>
#include <optional>
#include <set>
#include <string_view>
#include <variant>
#include <vector>

namespace cudaq {

class SimulationState;
class ExecutionManager;
class KernelArgs;

/// Where the output that a kernel logs goes. A kernel logs its output the same
/// way whoever launches it, and the launch decides what that means: `run`
/// collects the values of each shot in a log, while `sample` reads its result
/// off the state of the simulator and has no use for the values. The runtime
/// functions that a logged value reaches (`__quantum__rt__*_record_output`)
/// call the channel of the current execution context.
class OutputChannel {
public:
  virtual ~OutputChannel() = default;

  /// One logged value: the kind of record (`BOOL`, `INT`, `DOUBLE`, `TUPLE` or
  /// `ARRAY`), its text, and its label.
  virtual void record(std::string_view type, const std::string &value,
                      const char *label) = 0;

  /// One logged bit that is the outcome of a measurement, with the qubit that
  /// was measured (negative if the compiler could not say which). The kernel
  /// makes this call for every bit it logs, whoever launched it: a launch that
  /// collects values logs \p value, and a launch that counts measured qubits
  /// reads \p qubit.
  virtual void recordBit(bool value, std::int64_t qubit, const char *label) {
    record("BOOL", value ? "true" : "false", label);
  }
};

/// The channel of a `sample` launch. A kernel that declares its output logs the
/// bits that `sample` counts, and `sample` does not run the kernel once per
/// shot: it defers the measurements to the end of the kernel, and counts the
/// qubits that were logged, in the order they were logged. This channel
/// collects that order. It also notes whether the deferral was sound: a bit
/// whose qubit is unknown, a classical value that is not a measurement, or a
/// qubit that is used after its measurement is logged make the shots depend on
/// each other's order, and the launch has to run the kernel once per shot.
class SampleOutputChannel final : public OutputChannel {
public:
  void record(std::string_view type, const std::string &,
              const char *) override {
    // The structure records (array, tuple) carry no value. A bit that arrives
    // without its qubit cannot be counted by deferring.
    if (type == "BOOL" || type == "INT" || type == "DOUBLE")
      logs = true, sampleable = false;
  }
  void recordBit(bool, std::int64_t qubit, const char *) override {
    logs = true;
    if (qubit < 0)
      sampleable = false;
    else
      logged.push_back(static_cast<std::size_t>(qubit));
  }

  /// A gate, a reset or another measurement acts on \p qubits.
  void touch(const std::vector<std::size_t> &qubits) {
    for (auto q : qubits)
      if (measured.count(q))
        sampleable = false;
  }

  /// The qubits that were logged, in the order they were logged.
  std::vector<std::size_t> logged;
  /// The qubits whose measurement the simulator deferred.
  std::set<std::size_t> measured;
  /// The kernel logged a bit. A kernel that did not leaves the counting to the
  /// simulator, which counts what the kernel measured.
  bool logs = false;
  /// The deferral gave the same result as running every shot.
  bool sampleable = true;
};

/// The observable of an `observe` of a kernel that logs its output: the index of
/// a term of the observable is the position of a logged measurement, in the order
/// the kernel logged them. Return the observable over the qubits that were
/// measured, or the reason there is none.
inline std::variant<cudaq::spin_op, std::string>
remapToLoggedQubits(const cudaq::spin_op &H,
                    const std::vector<std::size_t> &logged) {
  {
    std::set<std::size_t> seen;
    for (auto q : logged)
      if (!seen.insert(q).second)
        return std::string("a qubit is logged more than once");
  }
  cudaq::spin_op out = cudaq::spin_op::empty();
  for (const auto &term : H) {
    cudaq::spin_op mapped = cudaq::spin_op::identity();
    for (const auto &p : term) {
      auto position = p.target();
      if (position >= logged.size())
        return "the observable acts on position " + std::to_string(position) +
               ", and the kernel logs " + std::to_string(logged.size()) +
               " measurement(s)";
      auto q = logged[position];
      switch (p.as_pauli()) {
      case cudaq::pauli::X:
        mapped *= cudaq::spin_op::x(q);
        break;
      case cudaq::pauli::Y:
        mapped *= cudaq::spin_op::y(q);
        break;
      case cudaq::pauli::Z:
        mapped *= cudaq::spin_op::z(q);
        break;
      case cudaq::pauli::I:
        break;
      }
    }
    mapped *= term.evaluate_coefficient();
    out += mapped;
  }
  return out;
}

/// The ExecutionContext is an abstraction to indicate how a CUDA-Q kernel
/// should be executed.
class ExecutionContext {
public:
  /// @brief The Constructor, takes the name of the context
  /// @param n The name of the context
  ExecutionContext(const std::string &n) : name(n) { chooseOutputChannel(); }

  /// @brief The constructor, takes the name and the number of shots.
  /// @param n The name of the context
  /// @param shots_ The number of shots
  /// @param qpu_id The ID of the QPU that this execution context is running on.
  ExecutionContext(const std::string &n, std::size_t shots_,
                   std::size_t qpu_id = 0)
      : name(n), shots(shots_), qpuId(qpu_id) {
    chooseOutputChannel();
  }

  ~ExecutionContext() = default;

  /// @brief The name of the context ({basic, sampling, observe})
  const std::string name;

  /// @brief Where the output that the kernel logs goes. Empty means the log of
  /// the simulator, which is what a `run` collects. A `sample` context has a
  /// channel that discards the output, because what it counts is measured.
  std::shared_ptr<OutputChannel> output;

  /// @brief The number of execution shots
  std::size_t shots = 0;

  /// @brief An optional spin operator
  std::optional<cudaq::spin_op> spin;

  /// @brief An optimization result
  std::optional<cudaq::optimization_result> optResult = std::nullopt;

  /// @brief The kernel being executed in this context has conditional
  /// statements on measure results.
  bool hasConditionalsOnMeasureResults = false;

  /// @brief Noise model to apply to the current execution.
  const noise_model *noiseModel = nullptr;

  /// @brief Flag to indicate if backend can handle spin_op observe task under
  /// this ExecutionContext.
  bool canHandleObserve = false;

  /// @brief Flag indicating that the current execution should occur
  /// asynchronously
  bool asyncExec = false;

  /// @brief When execution asynchronously, store the expected results as a
  /// cudaq::future here.
  detail::future futureResult;

  /// @brief Construct a `async_sample_result` so as to pass across Python
  /// boundary
  async_result<sample_result> asyncResult;

  /// @brief Pointer to simulation-specific simulation data.
  std::unique_ptr<SimulationState> simulationState;

  /// @brief When run under the tracer context, persist the traced quantum
  /// resources here.
  Trace kernelTrace;

  /// @brief The name of the kernel being executed.
  std::string kernelName;

  /// @brief The current iteration for a batch execution, used by `observe_n`
  /// and `sample_n`.
  std::size_t batchIteration = 0;

  /// @brief For batch execution, the total number of batch iterations.
  std::size_t totalIterations = 0;

  /// @brief For mid-circuit measurements in library mode keep track of the
  /// register names.
  std::vector<std::string> registerNames;

  /// @brief A vector containing information about how to reorder the global
  /// register after execution. Empty means no reordering.
  std::vector<std::size_t> reorderIdx;

  /// @brief The ID of the QPU that this execution context is running on.
  std::size_t qpuId = 0;

  /// @brief The number of trajectories to be used for an expectation
  /// calculation on simulation backends that support trajectory simulation.
  std::optional<std::size_t> numberTrajectories = std::nullopt;

  /// @brief Whether or not to simply concatenate measurements in execution
  /// order.
  bool explicitMeasurements = false;

  /// @cond HIDDEN_MEMBERS
  /// Pick the output channel that the launch the name stands for needs.
  void chooseOutputChannel() {
    // `sample` counts the qubits a kernel logs, and `observe` measures the
    // observable on them: both need the qubits, in the order they are logged.
    if (name == "sample" || name == "observe")
      output = std::make_shared<SampleOutputChannel>();
  }

  /// @brief Pointer to the execution manager for the current execution context,
  /// if it exists.
  ExecutionManager *executionManager = nullptr;

  /// @brief Dispatcher towards the policy specific launch.
  std::function<void(const AnyModule &module, const KernelArgs &args)>
      executeKernelApi;

  /// @endcond

  /// @brief Captures an exception raised by the kernel while it runs on a
  /// backend that cannot unwind C++ exceptions through JIT-compiled kernel
  /// frames (notably macOS arm64, where the ORC-JIT'd kernel frame carries no
  /// unwind info the system unwinder can use, so a throw escaping into it calls
  /// `std::terminate`). The simulator stores the error here instead of throwing
  /// across the JIT boundary, and the launcher re-throws it from a C++ frame
  /// above that boundary once the kernel returns. Callers therefore observe the
  /// same exception they would on platforms where direct unwinding works.
  std::exception_ptr deferredKernelException;

  /// @brief True while a JIT/AOT-compiled kernel frame is executing on this
  /// thread. The simulator only defers exceptions into
  /// `deferredKernelException` while this is set. Outside the kernel frame (for
  /// example, gate application during sample/observe finalization) there is no
  /// JIT frame for an exception to unwind through, so it is thrown directly,
  /// preserving the behavior callers see on all platforms.
  bool inKernelLaunch = false;
};

//===----------------------------------------------------------------------===//
// Access to the thread-local ExecutionContext
//===----------------------------------------------------------------------===//

/// @brief Get the current thread-local execution context.
///
/// This is used by the NVQIR bridge to forward calls from QPU kernels to the
/// appropriate QPU backend. It is also currently used in QPUs and simulators
/// to adjust behavior based on the execution context.
ExecutionContext *getExecutionContext();

/// @brief Return true if the simulator is in the tracer mode.
bool isInTracerMode();

/// @brief Return true if the current execution is in batch mode.
bool isInBatchMode();

/// @brief Return true if the current execution is the last execution of batch
/// mode.
bool isLastBatch();

/// @brief Get the ID of the current QPU.
std::size_t getCurrentQpuId();

/// @brief Re-throw an exception the kernel deferred during execution, if any.
/// Call immediately after invoking a compiled kernel, from the C++ frame above
/// the JIT/AOT boundary. No-op when nothing was deferred.
void rethrowDeferredKernelException();

namespace detail {
/// Set the execution context for the current thread.
///
/// Use `quantum_platform::with_execution_context` instead of setting/resetting
/// the execution context manually.
void setExecutionContext(ExecutionContext *ctx);

/// Reset the execution context for the current thread.
///
/// Use `quantum_platform::with_execution_context` instead of setting/resetting
/// the execution context manually.
void resetExecutionContext();

/// @brief Execute the given function within the given policy and execution
/// context.
template <typename Policy, typename Callable, typename... Args>
auto with_policy_and_ctx(const Policy &policy, ExecutionContext &ctx,
                         Callable &&f, Args &&...args)
    -> std::invoke_result_t<Callable, Args...> {

  // Save the outer execution context (if any) so we can restore it after.
  auto *outerContext = getExecutionContext();
  detail::setExecutionContext(&ctx);

  // Cleanup runs after the kernel returns or throws.
  auto cleanup = [&outerContext]() {
    detail::resetExecutionContext();
    if (outerContext)
      detail::setExecutionContext(outerContext);
  };

  if constexpr (std::is_void_v<std::invoke_result_t<Callable, Args...>>) {
    try_finally([&] { f(std::forward<Args>(args)...); }, cleanup);
    return;
  }

  return try_finally([&] { return f(std::forward<Args>(args)...); }, cleanup);
}

} // namespace detail
} // namespace cudaq
