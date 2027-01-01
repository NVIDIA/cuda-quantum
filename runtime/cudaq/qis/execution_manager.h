/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/CustomOp.h"
#include "common/NoiseModel.h"
#include "common/QuditIdTracker.h"
#include "common/QuditInfo.h"
#include "common/SampleResult.h"
#include "cudaq/algorithms/policies.h"
#include "cudaq/host_config.h"
#include "cudaq/operators.h"
#include "cudaq/qis/measure_handle.h"
#include "cudaq/utils/cudaq_utils.h"
#include <deque>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace cudaq {
class ExecutionContext;
class SimulationState;
using SpinMeasureResult = std::pair<double, sample_result>;

namespace detail {
/// Move the trace recorded by the kernel launch running on this thread out of
/// its execution context.
tracer_result takeTracerResult();
} // namespace detail

extern "C" {
bool __nvqpp__MeasureResultBoolConversion(int);
}

#ifdef CUDAQ_LIBRARY_MODE

/// In library mode, we model the return type of a qubit measurement result via
/// the measure_result type. This allows us to keep track of when the result is
/// implicitly cast to a boolean (likely in the case of conditional feedback),
/// and affect the simulation accordingly.
class measure_result {
private:
  /// The intrinsic measurement result
  int result = 0;

  /// Unique integer for measure result identification
  [[maybe_unused]] std::size_t uniqueId = 0;

public:
  measure_result(int res, std::size_t id) : result(res), uniqueId(id) {}
  measure_result(int res) : result(res) {}

  operator int() const { return result; }
  operator bool() const { return __nvqpp__MeasureResultBoolConversion(result); }

  static std::vector<bool>
  to_bool_vector(const std::vector<measure_result> &results) {
    std::vector<bool> boolResults;
    boolResults.reserve(results.size());
    for (const auto &res : results)
      boolResults.push_back(static_cast<bool>(res));
    return boolResults;
  }
};
#else
// In MLIR mode, keep the existing `measure_result` API name as a compatibility
// alias for `measure_handle`.
using measure_result = measure_handle;
#endif

class ExecutionManager;
inline ExecutionManager *getDefaultExecutionManager();

/// The ExecutionManager provides a base class describing a concrete sub-system
/// for allocating qudits and executing quantum instructions on those qudits.
/// This type is templated on the concrete qudit type (`qubit`, `qmode`, etc).
/// It exposes an API for getting an available qudit id, returning that id,
/// setting and resetting the current execution context, and applying specific
/// quantum instructions.
class ExecutionManager {
protected:
  /// Available qudit indices
  std::deque<std::size_t> availableIndices;

  /// Total qudits available
  std::size_t totalQudits;

  /// Utility type tracking qudit unique identifiers as they are allocated and
  /// deallocated.
  QuditIdTracker tracker;

  /// Internal - return the next qudit index
  std::size_t getNextIndex() { return tracker.getNextIndex(); }

  /// Internal - At qudit deallocation, return the qudit index
  void returnIndex(std::size_t idx) { tracker.returnIndex(idx); }

public:
  ExecutionManager() = default;

  /// Allocates a qudit and returns its identifier (index).
  virtual std::size_t allocateQudit(std::size_t quditLevels = 2) = 0;

  /// QuditInfo has been deallocated, return the qudit / id to the pool of
  /// qudits.
  virtual void returnQudit(const QuditInfo &q) = 0;

  /// Checker for qudits that were not deallocated
  bool memoryLeaked() { return !tracker.allDeallocated(); }

  /// Configure the execution context before an execution.
  void configureExecutionContext(const sample_policy &policy);
  void configureExecutionContext(const observe_policy &policy);
  void configureExecutionContext(const run_policy &policy);
  void configureExecutionContext(const msm_size_policy &policy);
  void configureExecutionContext(const msm_policy &policy);
  void configureExecutionContext(const dem_policy &policy);
  void configureExecutionContext(const ptsbe::sample_policy &policy);
  void configureExecutionContext(const estimate_policy &policy);
  void configureExecutionContext(const tracer_policy &policy);
  void configureExecutionContext(const extract_state_policy &policy);
  void configureExecutionContext(const orca::sample_policy &policy);
  void configureExecutionContext(ExecutionContext &ctx);

  /// Finalize the execution context after an execution.
  void finalizeExecutionContext(ExecutionContext &ctx);

  virtual void finalizeExecutionContext(const other_policies &policy,
                                        ExecutionContext &ctx) {}
  virtual sample_result
  finalizeExecutionContext(const sample_policy &policy) = 0;

  virtual observe_result
  finalizeExecutionContext(const observe_policy &policy) = 0;

  virtual run_result finalizeExecutionContext(const run_policy &policy) {
    throw std::runtime_error(
        "This execution manager does not support run execution.");
  }

  virtual msm_dimensions
  finalizeExecutionContext(const msm_size_policy &policy) = 0;

  virtual msm_result finalizeExecutionContext(const msm_policy &policy) = 0;

  virtual dem_result finalizeExecutionContext(const dem_policy &) {
    throw std::runtime_error(
        "This execution manager does not support detector error model "
        "generation.");
  }

  virtual ptsbe::sample_policy::result_type
  finalizeExecutionContext(const ptsbe::sample_policy &policy) {
    throw std::runtime_error(
        "PTSBE sampling is not supported by this execution manager.");
  }

  virtual orca::sample_policy::result_type
  finalizeExecutionContext(const orca::sample_policy &policy) {
    throw std::runtime_error(
        "Orca sampling is not supported by this execution manager.");
  }

  estimate_result finalizeExecutionContext(const estimate_policy &);

  /// Return the trace recorded during the execution. Execution managers that
  /// hold back instructions should flush them before calling
  /// `detail::takeTracerResult`.
  virtual tracer_result finalizeExecutionContext(const tracer_policy &policy) {
    return detail::takeTracerResult();
  }

  virtual extract_state_policy::result_type
  finalizeExecutionContext(const extract_state_policy &policy) {
    throw std::runtime_error(
        "State extraction is not supported by this execution manager.");
  }

  /// Set up the execution manager for a new execution.
  virtual void beginExecution() {}

  /// Clean up the execution manager after an execution.
  virtual void endExecution() {}

  /// @brief Initialize the state of the given qudits to the provided
  /// state vector.
  virtual void initializeState(const std::vector<QuditInfo> &targets,
                               const void *state,
                               simulation_precision precision) = 0;
  /// @brief Initialize the state of the given qudits to the provided
  /// simulation state.
  virtual void initializeState(const std::vector<QuditInfo> &targets,
                               const SimulationState *state) = 0;

  /// @brief Initialize the state of the given qudits to the provided
  /// simulation state.
  virtual void initializeState(const std::vector<QuditInfo> &targets,
                               const SimulationState &state) {
    initializeState(targets, &state);
  }

  /// Apply the quantum instruction with the given name, on the provided target
  /// qudits. Supports input of control qudits and rotational parameters. Can
  /// also optionally take a spin_op as input to affect a general Pauli
  /// rotation.
  virtual void apply(const std::string_view gateName,
                     const std::vector<double> &params,
                     const std::vector<QuditInfo> &controls,
                     const std::vector<QuditInfo> &targets,
                     bool isAdjoint = false,
                     const spin_op_term op = cudaq::spin_op::identity()) = 0;

  /// @brief Apply a fine-grain noise operation within a kernel.
  virtual void applyNoise(const kraus_channel &channelName,
                          const std::vector<QuditInfo> &targets) = 0;

  /// Reset the qubit to the |0> state
  virtual void reset(const QuditInfo &target) = 0;

  /// Begin an region of code where all operations will be adjoint-ed
  virtual void startAdjointRegion() = 0;
  /// End the adjoint region
  virtual void endAdjointRegion() = 0;

  /// Start a region of code where all operations will be controlled on the
  /// given qudits.
  virtual void
  startCtrlRegion(const std::vector<std::size_t> &control_qubits) = 0;
  /// End the control region
  virtual void endCtrlRegion(std::size_t n_controls) = 0;

  // Measure the qudit and return the observed state \f$(0,1,2,3,...)\f$; e.g.,
  // for qubits this can return 0 or 1.
  virtual int measure(const QuditInfo &target,
                      const std::string registerName = "") = 0;

  /// Measure the current state in the respective basis given by each term in
  /// the spin op, return the expectation value <term>.
  virtual SpinMeasureResult measure(const cudaq::spin_op &op) = 0;

  /// Synchronize - run all queue-ed instructions
  virtual void synchronize() = 0;

  /// Flush the gate queue (needed for accurate timing information)
  virtual void flushGateQueue() {};

  /// @brief Register a new custom unitary operation under the
  /// provided operation name.
  template <typename T>
  void registerOperation(const std::string &name) {
    customOpRegistry::getInstance().registerOperation<T>(name);
  }

  /// Clear the registered operations
  virtual void clearRegisteredOperations() {
    customOpRegistry::getInstance().clearRegisteredOperations();
  }

  virtual ~ExecutionManager() = default;

  /// @brief Execute the given function within the given execution context.
  template <typename Policy>
  static auto with_default_em(Policy &policy, std::function<void()> f)
      -> Policy::result_type {
    auto em = getDefaultExecutionManager();
    em->configureExecutionContext(policy);
    em->beginExecution();
    typename Policy::result_type result;
    detail::try_finally(
        [&] { f(); },
        [&] {
          // `endExecution` must run even when `finalizeExecutionContext`
          // throws, otherwise a reused simulator keeps stale state for the next
          // run. Nesting keeps the guarantee in the wrapper so every policy is
          // exception-safe without a per-simulator catch.
          detail::try_finally(
              [&] { result = em->finalizeExecutionContext(policy); },
              [&] { em->endExecution(); });
        });
    return result;
  }
};

inline sample_result finalize_execution_manager_impl(
    ExecutionManager &mgr, const sample_policy &policy, ExecutionContext &ctx) {
  return mgr.finalizeExecutionContext(policy);
}

inline observe_result
finalize_execution_manager_impl(ExecutionManager &mgr,
                                const observe_policy &policy,
                                ExecutionContext &ctx) {
  return mgr.finalizeExecutionContext(policy);
}

inline run_result finalize_execution_manager_impl(ExecutionManager &mgr,
                                                  const run_policy &policy,
                                                  ExecutionContext &ctx) {
  return mgr.finalizeExecutionContext(policy);
}

inline msm_dimensions
finalize_execution_manager_impl(ExecutionManager &mgr,
                                const msm_size_policy &policy,
                                ExecutionContext &ctx) {
  return mgr.finalizeExecutionContext(policy);
}

inline msm_result finalize_execution_manager_impl(ExecutionManager &mgr,
                                                  const msm_policy &policy,
                                                  ExecutionContext &ctx) {
  return mgr.finalizeExecutionContext(policy);
}

inline ptsbe::sample_policy::result_type
finalize_execution_manager_impl(ExecutionManager &mgr,
                                const ptsbe::sample_policy &policy,
                                ExecutionContext &ctx) {
  return mgr.finalizeExecutionContext(policy);
}

inline void finalize_execution_manager_impl(ExecutionManager &mgr,
                                            ExecutionContext &ctx) {
  mgr.finalizeExecutionContext(other_policies{}, ctx);
}

// Function declaration, implemented by the macro expansion below
ExecutionManager *getRegisteredExecutionManager();

// Function declarations for explicit execution manager override
// (implemented in execution_manager.cpp)
ExecutionManager *getExecutionManagerInternal();
void setExecutionManagerInternal(ExecutionManager *em);
void resetExecutionManagerInternal();

/// @brief Get an instance of the default execution manager.
///
/// Returns the explicitly set manager if one was set via
/// setExecutionManagerInternal(), otherwise returns the default registered
/// manager via getRegisteredExecutionManager().
inline ExecutionManager *getDefaultExecutionManager() {
  ExecutionManager *em = getExecutionManagerInternal();
  if (em)
    return em;
  return getRegisteredExecutionManager();
}

namespace detail {
ExecutionManager *getExecutionManagerFromContext();
}

/// Get the current execution manager.
///
/// This may only be called within a CUDA-Q kernel execution.
inline ExecutionManager *getExecutionManager() {
  ExecutionManager *em = detail::getExecutionManagerFromContext();
  if (em) {
    return em;
  }
  // if not execution context is set, use the default execution manager
  return getDefaultExecutionManager();
}

} // namespace cudaq

// The following macro is to be used by ExecutionManager subclass developers. It
// will define the global thread_local execution manager pointer instance, and
// define the factory function for clients to get reference to the execution
// manager.
#define CONCAT(a, b) CONCAT_INNER(a, b)
#define CONCAT_INNER(a, b) a##b
#define CUDAQ_REGISTER_EXECUTION_MANAGER(Manager, Name)                        \
  namespace cudaq {                                                            \
  ExecutionManager *getRegisteredExecutionManager() {                          \
    thread_local static std::unique_ptr<ExecutionManager> qis_manager =        \
        std::make_unique<Manager>();                                           \
    return qis_manager.get();                                                  \
  }                                                                            \
  }                                                                            \
  extern "C" {                                                                 \
  cudaq::ExecutionManager *CONCAT(getRegisteredExecutionManager_, Name)() {    \
    thread_local static std::unique_ptr<cudaq::ExecutionManager> qis_manager = \
        std::make_unique<cudaq::Manager>();                                    \
    return qis_manager.get();                                                  \
  }                                                                            \
  }
