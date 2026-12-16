/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "Gates.h"
#include "common/Environment.h"
#include "common/ExecutionContext.h"
#include "common/NoiseModel.h"
#include "common/QuditIdTracker.h"
#include "common/SampleResult.h"
#include "common/Timing.h"
#include "cudaq/algorithms/policies.h"
#include "cudaq/algorithms/policy_cpos.h"
#include "cudaq/algorithms/policy_dispatch.h"
#include "cudaq/host_config.h"
#include "cudaq/runtime/logger/logger.h"
#include <algorithm>
#include <concepts>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace nvqir {

enum class QubitOrdering { lsb, msb };

// @brief Collect summary data and print upon simulator termination
struct SummaryData {
  std::size_t gateCount = 0;
  std::size_t controlCount = 0;
  std::size_t targetCount = 0;
  std::size_t svIO = 0;
  std::size_t svFLOPs = 0;
  bool enabled = false;
  std::string name;
  SummaryData() {
    if (cudaq::isTimingTagEnabled(cudaq::TIMING_GATE_COUNT))
      enabled = true;
  }

  /// @brief Update state-vector-based statistics for a logic gate
  void svGateUpdate(const std::size_t nControls, const std::size_t nTargets,
                    const std::size_t stateDimension,
                    const std::size_t stateVectorSizeBytes) {
    assert(nControls <= 63);
    if (enabled) {
      gateCount++;
      controlCount += nControls;
      targetCount += nTargets;
      // Times 2 because operating on the state vector requires both reading
      // and writing.
      svIO += (2 * stateVectorSizeBytes) / (1 << nControls);
      // For each element of the state vector, 2 complex multiplies and 1
      // complex accumulate is needed. This is reduced if there if this is a
      // controlled operation.
      // Each complex multiply is 6 real ops.
      // So 2 complex multiplies and 1 complex addition is 2*6+2 = 14 ops.
      svFLOPs += stateDimension * (14 * nTargets) / (1 << nControls);
    }
  }

  ~SummaryData() {
    if (enabled) {
      cudaq::log("CircuitSimulator '{}' Total Program Metrics [tag={}]:", name,
                 cudaq::TIMING_GATE_COUNT);
      cudaq::log("Gate Count = {}", gateCount);
      cudaq::log("Control Count = {}", controlCount);
      cudaq::log("Target Count = {}", targetCount);
      cudaq::log("State Vector I/O (GB) = {:.6f}",
                 static_cast<double>(svIO) / 1e9);
      cudaq::log("State Vector GFLOPs = {:.6f}",
                 static_cast<double>(svFLOPs) / 1e9);
    }
  }
};

/// @brief The CircuitSimulator defines a base class for all
/// simulators that are available to CUDA-Q via the NVQIR library.
/// This base class handles Qubit allocation and deallocation,
/// execution context handling, and defines all quantum operations pure
/// virtual methods that subtypes must implement. Subtypes should be responsible
/// for evolution of the concrete wave function representation (e.g.,
/// state vector), sampling, and measurements.
class CircuitSimulator {
protected:
  /// @brief Flush the current queue of gates, i.e.
  /// apply them to the state. Internal and meant for
  /// subclasses to implement
  virtual void flushGateQueueImpl() = 0;

  /// @brief Statistics collected over the life of the simulator.
  SummaryData summaryData;

  /// @brief An "opt-in" way for simulators to tell the base class that they are
  /// capable of buffering sample results across multiple invocations of the
  /// sample() function.
  bool supportsBufferedSample = false;

  /// @brief Internal result
  cudaq::sample_result internalResult = {};

  /// @brief Reference to the current circuit name.
  std::string currentCircuitName = "";

  /// @brief Get the name of the current circuit being executed.
  std::string getCircuitName() const { return currentCircuitName; }

  /// @brief Noise model to apply to the current execution.
  const cudaq::noise_model *noiseModel = nullptr;

  /// @brief Flag to indicate that a warning about named measurement registers
  /// should be emitted.
  bool warnAboutNamedMeasurements = false;

  /// @brief Record a fatal kernel error. Inside a kernel frame
  /// (`ExecutionContext::inKernelLaunch`) the exception is stashed for the
  /// launcher to re-throw above the JIT boundary, since exceptions cannot
  /// unwind through JIT frames on macOS arm64; otherwise throw directly.
  static void deferOrThrowKernelException(const std::string &msg) {
    auto *ctx = cudaq::getExecutionContext();
    if (!ctx || !ctx->inKernelLaunch)
      throw std::runtime_error(msg);
    if (!ctx->deferredKernelException)
      ctx->deferredKernelException =
          std::make_exception_ptr(std::runtime_error(msg));
  }

  /// @brief True once the current kernel run has recorded a deferred error;
  /// gate enqueue and queue flushing become no-ops in this state.
  static bool kernelExecutionDeferred() {
    auto *ctx = cudaq::getExecutionContext();
    return ctx && ctx->deferredKernelException;
  }

  template <typename Policy>
  void configureExecutionContextImpl(Policy policy) {
    noiseModel = policy.noiseModel;
    currentCircuitName = policy.kernelName;
    CUDAQ_INFO("Setting current circuit name to {}", currentCircuitName);
  }

public:
  /// @brief The constructor
  CircuitSimulator() = default;
  /// @brief The destructor
  virtual ~CircuitSimulator() = default;

  /// @brief Flush the current queue of gates, i.e.
  /// apply them to the state.
  void flushGateQueue() { flushGateQueueImpl(); }

  /// @brief Provide an opportunity for any tear-down
  /// tasks before MPI Finalize is invoked. Here we leave
  /// this unimplemented, it is meant for subclasses.
  virtual void tearDownBeforeMPIFinalize() {
    // do nothing
  }

  /// @brief Provide a mechanism for simulators to
  /// create and return a `SimulationState` instance from
  /// a user-specified data set.
  /// Note: this may be called in the middle of a circuit execution
  /// (`CreateStateOp` in the IR), so implementations must not read from or
  /// write to the simulator's own live state.
  virtual std::unique_ptr<cudaq::SimulationState>
  createStateFromData(const cudaq::state_data &) = 0;

  /// @brief Get the current noise model.
  const cudaq::noise_model *getNoiseModel() const { return noiseModel; }

  virtual void setRandomSeed(std::size_t seed) {
    // do nothing
  }

  /// @brief Perform any flushing or synchronization to force that all
  /// previously applied gates have truly been applied by the underlying
  /// simulator.
  virtual void synchronize() {}

  /// Empty values mean the gate acts only when every control qubit is |1>.
  /// Otherwise, each entry selects |0> or |1> for the corresponding control.
  static void
  validateControlValues(std::size_t numControls,
                        const std::vector<std::int32_t> &controlValues) {
    if (!controlValues.empty() && controlValues.size() != numControls)
      throw std::invalid_argument(
          "required control value count does not match control count");
    if (std::any_of(
            controlValues.begin(), controlValues.end(),
            [](std::int32_t value) { return value != 0 && value != 1; }))
      throw std::invalid_argument("required control value must be 0 or 1");
  }

  /// @brief Apply exp(i theta PauliTensorProd) to the underlying state.
  /// This must be provided by subclasses.
  virtual void
  applyExpPauli(double theta, const std::vector<std::size_t> &controls,
                const std::vector<std::size_t> &qubitIds,
                const cudaq::spin_op_term &term,
                const std::vector<std::int32_t> &controlValues = {}) {
    validateControlValues(controls.size(), controlValues);
    if (term.is_identity()) {
      if (controls.empty()) {
        // exp(i*theta*Id) is noop if this is not a controlled gate.
        return;
      } else {
        // Raise an error if this exp_pauli(i*theta*Id) becomes a non-trivial
        // gate due to control qubits.
        // FIXME: revisit this once
        // https://github.com/NVIDIA/cuda-quantum/issues/483 is implemented.
        deferOrThrowKernelException(
            "Applying controlled global phase via exp_pauli "
            "of identity operator is not supported");
        return;
      }
    }
    flushGateQueue();
    if (kernelExecutionDeferred())
      return;
    CUDAQ_INFO(" [CircuitSimulator decomposing] exp_pauli({}, {})", theta,
               term.to_string());
    std::vector<std::size_t> qubitSupport;
    std::vector<std::function<void(bool)>> basisChange;
    if (term.num_ops() != qubitIds.size()) {
      deferOrThrowKernelException(
          "incorrect number of qubits in exp_pauli - expecting " +
          std::to_string(term.num_ops()) + " qubits");
      return;
    }

    std::size_t idx = 0;
    for (const auto &op : term) {
      auto pauli = op.as_pauli();
      // operator targets are relative to the qubit argument vector
      auto qId = qubitIds[idx++];
      if (pauli != cudaq::pauli::I)
        qubitSupport.push_back(qId);

      if (pauli == cudaq::pauli::Y)
        basisChange.emplace_back([this, qId](bool reverse) {
          rx(!reverse ? M_PI_2 : -M_PI_2, qId);
        });
      else if (pauli == cudaq::pauli::X)
        basisChange.emplace_back([this, qId](bool) { h(qId); });
    }

    if (!basisChange.empty())
      for (auto &basis : basisChange)
        basis(false);

    std::vector<std::pair<std::size_t, std::size_t>> toReverse;
    for (std::size_t i = 0; i < qubitSupport.size() - 1; i++) {
      x({qubitSupport[i]}, qubitSupport[i + 1]);
      toReverse.emplace_back(qubitSupport[i], qubitSupport[i + 1]);
    }

    // Since this is a compute-action-uncompute type circuit, we only need to
    // apply control on this rz gate.
    rz(-2.0 * theta, controls, qubitSupport.back(), controlValues);

    std::reverse(toReverse.begin(), toReverse.end());
    for (auto &[i, j] : toReverse)
      x({i}, j);

    if (!basisChange.empty()) {
      std::reverse(basisChange.begin(), basisChange.end());
      for (auto &basis : basisChange)
        basis(true);
    }
  }

  /// @brief Compute the expected value of the given spin op
  /// with respect to the current state, <psi | H | psi>.
  virtual cudaq::observe_result observe(const cudaq::spin_op &term) = 0;

  /// @brief Allocate a single qubit, return the qubit as a logical index
  virtual std::size_t allocateQubit() = 0;

  /// @brief Allocate `count` qubits.
  virtual std::vector<std::size_t>
  allocateQubits(std::size_t count, const void *state = nullptr,
                 cudaq::simulation_precision precision =
                     cudaq::simulation_precision::fp32) = 0;
  virtual std::vector<std::size_t>
  allocateQubits(std::size_t count, const cudaq::SimulationState *state) = 0;

  /// @brief Deallocate the qubit with give unique index
  void deallocate(const std::size_t qubitIdx) { deallocateQubits({qubitIdx}); }

  /// @brief Deallocate all the provided qubits.
  virtual void deallocateQubits(const std::vector<std::size_t> &qubits) = 0;

  /// @brief Process the results stored in the given execution context.
  ///
  /// Only valid for policies that deliver no result. Result-bearing policies
  /// return their result by value from the typed launch path, so a named
  /// result-bearing context arriving here would silently get nothing back;
  /// reject it instead. In-tree this is unreachable — the mirrored guard in
  /// `ExecutionManager::finalizeExecutionContext(ExecutionContext&)` catches it
  /// first — but this entry point is public and callable directly.
  void finalizeExecutionContext(cudaq::ExecutionContext &ctx) {
    cudaq::policies::withPolicy(ctx.name, [&](auto policy) {
      if constexpr (std::is_same_v<decltype(policy), cudaq::other_policies>) {
        finalize_simulation_circuit(*this, policy, ctx);
      } else {
        throw std::runtime_error(
            "Execution context '" + ctx.name +
            "' names a result-bearing policy, which can no longer be finalized "
            "through the execution context. Launch it with cudaq::launch or "
            "cudaq::detail::launch and use the returned result instead.");
      }
    });
  }

  virtual void finalizeExecutionContext(const cudaq::other_policies &policy,
                                        cudaq::ExecutionContext &ctx) {}
  virtual cudaq::observe_result
  finalizeExecutionContext(const cudaq::observe_policy &policy) = 0;
  virtual cudaq::sample_result
  finalizeExecutionContext(const cudaq::sample_policy &policy) = 0;
  virtual cudaq::run_result
  finalizeExecutionContext(const cudaq::run_policy &policy) = 0;
  virtual cudaq::msm_dimensions
  finalizeExecutionContext(const cudaq::msm_size_policy &policy) {
    throw std::runtime_error("This target does not support policy " +
                             std::string(policy.name));
  }
  virtual cudaq::msm_result
  finalizeExecutionContext(const cudaq::msm_policy &policy) {
    throw std::runtime_error("This target does not support policy " +
                             std::string(policy.name));
  }
  virtual cudaq::dem_result
  finalizeExecutionContext(const cudaq::dem_policy &policy) {
    throw std::runtime_error("This target does not support policy " +
                             std::string(policy.name));
  }

  /// @brief Clean up after execution ends.
  virtual void endExecution() {}

  /// @brief Return true if this CircuitSimulator can
  /// handle <psi | H | psi> instead of NVQIR applying measure
  /// basis quantum gates to change to the Z basis and sample.
  virtual bool canHandleObserve() { return false; }

  /// @brief Set the execution context
  virtual void configureExecutionContext(const cudaq::sample_policy &policy) {
    configureExecutionContextImpl(policy);
    executionContextType = cudaq::detail::ExecutionContextType::sample;
    warnAboutNamedMeasurements = true;
  }

  /// @brief Set the execution context
  virtual void configureExecutionContext(const cudaq::observe_policy &policy) {
    configureExecutionContextImpl(policy);
    executionContextType = cudaq::detail::ExecutionContextType::observe;
    policy.canHandleObserve = canHandleObserve();
  }

  /// @brief Set the execution context
  virtual void configureExecutionContext(const cudaq::run_policy &policy) {
    configureExecutionContextImpl(policy);
    executionContextType = cudaq::detail::ExecutionContextType::run;
    // Start each run with a clean output log so results are not accumulated
    // across invocations.
    outputLog.clear();
  }

  /// @brief Set the execution context
  virtual void configureExecutionContext(const cudaq::dem_policy &policy) {
    throw std::runtime_error("This target does not support policy " +
                             std::string(policy.name));
  }

  /// @brief Set the execution context
  void configureExecutionContext(const cudaq::ptsbe::sample_policy &policy) {
    noiseModel = nullptr;
    executionContextType = cudaq::detail::ExecutionContextType::other;
    currentCircuitName = policy.kernelName;
    CUDAQ_INFO("Setting current circuit name to {}", currentCircuitName);
  }

  /// @brief Set the execution context
  virtual void configureExecutionContext(const cudaq::msm_size_policy &policy) {
    throw std::runtime_error("This target does not support policy " +
                             std::string(policy.name));
  }

  /// @brief Set the execution context
  virtual void configureExecutionContext(const cudaq::msm_policy &policy) {
    throw std::runtime_error("This target does not support policy " +
                             std::string(policy.name));
  }

  /// @brief Set the execution context
  virtual void configureExecutionContext(cudaq::ExecutionContext &context) {
    context.canHandleObserve = canHandleObserve();
    noiseModel = context.noiseModel;
    executionContextType = cudaq::detail::ExecutionContextType::other;
    currentCircuitName = context.kernelName;
    CUDAQ_INFO("Setting current circuit name to {}", currentCircuitName);
  }

  /// @brief Whether or not this is a state vector simulator
  virtual bool isStateVectorSimulator() const { return false; }

  /// @brief Subtypes can return true if the given noise_model_type is
  /// supported. By default, return false
  virtual bool isValidNoiseChannel(const cudaq::noise_model_type &type) const {
    return false;
  }

  /// @brief Apply the given kraus_channel on the provided targets.
  /// Only supported for noise backends. By default do nothing
  virtual void applyNoise(const cudaq::kraus_channel &channel,
                          const std::vector<std::size_t> &targets) {
    CUDAQ_WARN("Applying noise is not supported on {} simulator.", name());
  }

  /// @brief Apply a custom operation described by a matrix of data
  /// represented as 1-D vector of elements in row-major order, as well
  /// as the the control qubit and target indices
  virtual void
  applyCustomOperation(const std::vector<std::complex<double>> &matrix,
                       const std::vector<std::size_t> &controls,
                       const std::vector<std::size_t> &targets,
                       const std::string_view customUnitaryName = "",
                       const std::vector<std::int32_t> &controlValues = {}) = 0;

#define CIRCUIT_SIMULATOR_ONE_QUBIT(NAME)                                      \
  void NAME(const std::size_t qubitIdx) {                                      \
    std::vector<std::size_t> tmp;                                              \
    NAME(tmp, qubitIdx);                                                       \
  }                                                                            \
  virtual void NAME(const std::vector<std::size_t> &controls,                  \
                    const std::size_t qubitIdx,                                \
                    const std::vector<std::int32_t> &controlValues = {}) = 0;

#define CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(NAME)                            \
  void NAME(const double angle, const std::size_t qubitIdx) {                  \
    std::vector<std::size_t> tmp;                                              \
    NAME(angle, tmp, qubitIdx);                                                \
  }                                                                            \
  virtual void NAME(const double angle,                                        \
                    const std::vector<std::size_t> &controls,                  \
                    const std::size_t qubitIdx,                                \
                    const std::vector<std::int32_t> &controlValues = {}) = 0;

  /// @brief The X gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(x)
  /// @brief The Y gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(y)
  /// @brief The Z gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(z)
  /// @brief The H gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(h)
  /// @brief The S gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(s)
  /// @brief The T gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(t)
  /// @brief The Sdg gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(sdg)
  /// @brief The Tdg gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(tdg)
  /// @brief The RX gate
  CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(rx)
  /// @brief The RY gate
  CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(ry)
  /// @brief The RZ gate
  CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(rz)
  /// @brief The Phase gate
  CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(r1)
  /// @brief The IBM U1 gate
  CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(u1)

// Undef those preprocessor defines.
#undef CIRCUIT_SIMULATOR_ONE_QUBIT
#undef CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM

  void u2(const double phi, const double lambda, const std::size_t qubitIdx) {
    std::vector<std::size_t> controls;
    u2(phi, lambda, controls, qubitIdx);
  }

  virtual void u2(const double phi, const double lambda,
                  const std::vector<std::size_t> &controls,
                  const std::size_t qubitIdx,
                  const std::vector<std::int32_t> &controlValues = {}) = 0;

  void phased_rx(const double phi, const double lambda,
                 const std::size_t qubitIdx) {
    std::vector<std::size_t> controls;
    phased_rx(phi, lambda, controls, qubitIdx);
  }

  virtual void
  phased_rx(const double phi, const double lambda,
            const std::vector<std::size_t> &controls,
            const std::size_t qubitIdx,
            const std::vector<std::int32_t> &controlValues = {}) = 0;

  void u3(const double theta, const double phi, const double lambda,
          const std::size_t qubitIdx) {
    std::vector<std::size_t> controls;
    u3(theta, phi, lambda, controls, qubitIdx);
  }

  virtual void u3(const double theta, const double phi, const double lambda,
                  const std::vector<std::size_t> &controls,
                  const std::size_t qubitIdx,
                  const std::vector<std::int32_t> &controlValues = {}) = 0;

  /// @brief Invoke the SWAP gate
  void swap(const std::size_t srcIdx, const std::size_t tgtIdx) {
    std::vector<std::size_t> tmp;
    swap(tmp, srcIdx, tgtIdx);
  }

  /// @brief Invoke a general multi-control swap gate
  virtual void swap(const std::vector<std::size_t> &ctrlBits,
                    const std::size_t srcIdx, const std::size_t tgtIdx,
                    const std::vector<std::int32_t> &controlValues = {}) = 0;

  /// @brief Measure the qubit with given index
  virtual bool mz(const std::size_t qubitIdx) = 0;

  /// @brief Measure operation. Here we check what the current execution
  /// context is. If the context is sample, then we do nothing but store the
  /// measure qubit, which we then use to do full state sampling when
  /// flushAnySamplingTask() is called. If the context is sample-conditional,
  /// then we have a circuit that contains if (`mz(q)`) and we measure the
  /// qubit, collapse the state, and then store the sample qubit for final full
  /// state sampling. We also return the bit result. If no execution context,
  /// just measure, collapse, and return the bit.
  virtual bool mz(const std::size_t qubitIdx,
                  const std::string &registerName) = 0;

  virtual cudaq::SpinMeasureResult measureSpinOp(const cudaq::spin_op &op) = 0;

  /// @brief Set the current state to the |0> state,
  /// retaining the current number of qubits.
  virtual void setToZeroState() = 0;

  /// @brief Reset the qubit to the |0> state
  virtual void resetQubit(const std::size_t qubitIdx) = 0;

  /// @brief Sample the current multi-qubit state on the given qubit indices
  /// over a certain number of shots
  virtual cudaq::ExecutionResult
  sample(const std::vector<std::size_t> &qubitIdxs, const int shots,
         bool includeSequentialData = true) = 0;

  /// @brief Return the chronological index of the most-recent `mz` performed
  /// on this simulator. Called from `__quantum__qis__mz_handle__to__register`
  /// to record the index portion of the `measure_handle` it returns so QEC
  /// adapters can resolve handles back to measurement positions.
  virtual std::int64_t getMeasureIndex() const {
    return std::numeric_limits<std::int64_t>::max();
  }

  /// @brief Declare a `qec.detector` over one or more prior measurements,
  /// addressed by measurement indices or identifiers assigned by this
  /// simulator. Default no-op; QEC-capable backends override.
  virtual void detector(const std::int64_t *indices, std::size_t count) {}

  /// @brief Declare a `qec.logical_observable` over one or more prior
  /// measurements, tagged with @p observable_index. Default no-op; QEC-capable
  /// backends override.
  virtual void logical_observable(const std::int64_t *indices,
                                  std::size_t count,
                                  std::size_t observable_index = 0) {}

  /// @brief Declare N detectors element-wise over two parallel index arrays
  /// (cross-round / pair detectors) of the same size. Default no-op;
  /// QEC-capable backends override.
  virtual void pair_detectors(const std::int64_t *prev,
                              const std::int64_t *curr, std::size_t count) {}

  /// @brief Return the name of this CircuitSimulator
  virtual std::string name() const = 0;

  /// @brief Return a thread_local pointer to this CircuitSimulator
  virtual CircuitSimulator *clone() = 0;

  /// Determine the (preferred) precision of the simulator.
  virtual bool isSinglePrecision() const = 0;
  bool isDoublePrecision() const { return !isSinglePrecision(); }

  /// A string containing the output logging of a kernel launched with
  /// `cudaq::run()`.
  std::string outputLog;

  /// @brief The kind of execution the simulator is currently configured for.
  /// Driven by the policy passed to `configureExecutionContext`, this replaces
  /// checks against the execution context name (e.g. name == "run").
  cudaq::detail::ExecutionContextType executionContextType =
      cudaq::detail::ExecutionContextType::other;

  /// @brief Return the kind of execution the simulator is currently configured
  /// for.
  cudaq::detail::ExecutionContextType getExecutionContextType() const {
    return executionContextType;
  }
};

/// @brief The CircuitSimulatorBase is the type that is meant to
/// be subclassed for new simulation strategies. The separation of
/// CircuitSimulator from CircuitSimulatorBase allows simulation sub-types
/// to specify the floating point precision for the simulation
template <typename ScalarType>
class CircuitSimulatorBase : public CircuitSimulator {
public:
  /// @brief A GateApplicationTask consists of a matrix describing the quantum
  /// operation, a set of possible control qubit indices, and a set of target
  /// indices. Operands are copied because the gate can execute after the call
  /// that enqueues the operation returns.
  struct GateApplicationTask {
    std::string operationName;
    std::vector<std::complex<ScalarType>> matrix;
    std::vector<std::size_t> controls;
    std::vector<std::size_t> targets;
    std::vector<ScalarType> parameters;
    std::vector<std::int32_t> controlValues;

    GateApplicationTask() = default;
    GateApplicationTask(const std::string &name,
                        const std::vector<std::complex<ScalarType>> &m,
                        const std::vector<std::size_t> &c,
                        const std::vector<std::size_t> &t,
                        const std::vector<ScalarType> &params,
                        const std::vector<std::int32_t> &values = {})
        : operationName(name), matrix(m), controls(c), targets(t),
          parameters(params), controlValues(values) {
      validateControlValues(controls.size(), controlValues);
    }

    /// Overwrite this task in place, so its buffers are reused instead of being
    /// released and requested again.
    void assign(const std::string &name,
                const std::vector<std::complex<ScalarType>> &m,
                const std::vector<std::size_t> &c,
                const std::vector<std::size_t> &t,
                const std::vector<ScalarType> &params,
                const std::vector<std::int32_t> &values = {}) {
      operationName.assign(name);
      matrix.assign(m.begin(), m.end());
      controls.assign(c.begin(), c.end());
      targets.assign(t.begin(), t.end());
      parameters.assign(params.begin(), params.end());
      // Assigned unconditionally: a reused slot still holds the previous
      // gate's control values, and an empty `values` means "no required
      // values", not "leave whatever was here".
      controlValues.assign(values.begin(), values.end());
      validateControlValues(controls.size(), controlValues);
    }
  };

protected:
  /// @brief A queue of gate application tasks that reuses its slots.
  ///
  /// Popped tasks are kept and overwritten rather than destroyed.
  class GateQueue {
  public:
    bool empty() const { return m_head == m_size; }
    std::size_t size() const { return m_size - m_head; }
    GateApplicationTask &front() { return m_tasks[m_head]; }

    void pop() {
      // Rewind once drained to bound slot index
      if (++m_head == m_size)
        m_head = m_size = 0;
    }

    /// Discard queued tasks while keeping the slots and their buffers.
    void clear() { m_head = m_size = 0; }

    /// Discard queued tasks and free the slots and their buffers.
    void release() {
      std::deque<GateApplicationTask>().swap(m_tasks);
      m_head = m_size = 0;
    }

    template <typename... Args>
    void emplace(Args &&...args) {
      if (m_size == m_tasks.size())
        m_tasks.emplace_back();
      // Counted only once assign() has validated it, so a throw queues nothing.
      m_tasks[m_size].assign(std::forward<Args>(args)...);
      ++m_size;
    }

    void push(const GateApplicationTask &task) {
      emplace(task.operationName, task.matrix, task.controls, task.targets,
              task.parameters, task.controlValues);
    }

  private:
    // A deque rather than a vector because flushGateQueueImpl holds a reference
    // to the front task while applying it, and growth must not invalidate it.
    std::deque<GateApplicationTask> m_tasks;
    // Slots [m_head, m_size) are queued; [0, m_head) and [m_size,
    // m_tasks.size()) are spent or unused but keep their buffers for the next
    // run.
    std::size_t m_head = 0;
    std::size_t m_size = 0;
  };

  /// @brief A tracker for qubit allocation
  cudaq::QuditIdTracker tracker;

  /// @brief The number of qubits that have been allocated on the simulator.
  /// Never decreases (unless reset to 0) and may be more than getNumQubits().
  std::size_t nQubitsAllocated = 0;

  /// @brief Queued allocations deferred to state change
  std::size_t m_pendingQubits = 0;

  /// @brief The dimension of the multi-qubit state.
  std::size_t stateDimension = 0;

  /// @brief Keep track of the previous state dimension
  /// as we grow the state.
  std::size_t previousStateDimension = 0;

  /// @brief Vector containing qubit ids that are to be sampled
  std::vector<std::size_t> sampleQubits;

  /// @brief Map of register name to observed bit results for mid-circuit
  /// sampling
  std::unordered_map<std::string, std::vector<std::string>>
      midCircuitSampleResults;

  /// @brief Store the last observed register name, this will help us
  /// know if we are writing to a classical bit vector
  std::string lastMidCircuitRegisterName;

  /// @brief Vector storing register names that are bit vectors
  std::vector<std::string> vectorRegisters;

  /// @brief Map bit register names to the qubits that make it up
  std::unordered_map<std::string, std::vector<std::size_t>>
      registerNameToMeasuredQubit;

  /// @brief Environment variable name that allows a programmer to
  /// specify how expectation values should be computed. This
  /// defaults to true.
  static constexpr const char observeSamplingEnvVar[] =
      "CUDAQ_OBSERVE_FROM_SAMPLING";

  /// @brief The current queue of operations to execute
  GateQueue gateQueue;

  /// @brief Free the gate queue's slots on deallocation instead of reusing them
  bool releaseGateQueue =
      cudaq::getEnvBool("CUDAQ_FORCE_RELEASE_GATE_QUEUE", false);

  /// @brief Get the number of shots to execute (only valid if executionContext
  /// is set)
  int getNumShotsToExec() const {
    auto executionContext = cudaq::getExecutionContext();

    if (!executionContext)
      return 1;
    if (executionContext->hasConditionalsOnMeasureResults)
      return 1;
    if (executionContext->explicitMeasurements && !supportsBufferedSample)
      return 1;
    return static_cast<int>(executionContext->shots);
  }

  /// @brief The number of qubits being currently simulated. May be less than
  /// the total allocated capacity, as tracked by `nQubitsAllocated`.
  std::size_t getNumQubits() { return tracker.numAllocated(); }

  /// @brief Return the current multi-qubit state dimension
  virtual std::size_t calculateStateDim(const std::size_t numQubits) {
    if (numQubits < 64)
      return 1ULL << numQubits;
    throw std::runtime_error("number of qubits exceeds maximum (63)");
  }

  /// @brief Add a new qubit to the state representation.
  /// This is subclass specific.
  virtual void addQubitToState() = 0;

  /// @brief Take an allocation request. Null allocations are enqueued to be
  /// performed in a batch upon state change.
  void requestQubits(std::size_t count, const void *state) {
    if (count == 0)
      return;
    if (state == nullptr) {
      m_pendingQubits += count;
      return;
    }
    // First, handle queued allocations.
    flushPendingQubits();
    // Next, materialize new allocations with \p state.
    addQubitsToState(count, state);
  }

  /// @brief Materialize deferred allocations. Must precede any state access.
  void flushPendingQubits() {
    if (m_pendingQubits == 0)
      return;
    const std::size_t count = m_pendingQubits;
    m_pendingQubits = 0;
    addQubitsToState(count, nullptr);
  }

  /// @brief Subclass specific part of deallocateState().
  /// It will be invoked by deallocateState()
  virtual void deallocateStateImpl() = 0;

  /// @brief Reset the qubit state back to dim = 0.
  void deallocateState() {
    deallocateStateImpl();
    if (releaseGateQueue)
      gateQueue.release();
    else
      gateQueue.clear();
    tracker.reset();
    nQubitsAllocated = 0;
    stateDimension = 0;
    m_pendingQubits = 0;
  }

  /// @brief Perform the actual mechanics of measuring a qubit,
  /// left as a task for concrete subtypes.
  virtual bool measureQubit(const std::size_t qubitIdx) = 0;

  /// @brief Return the internal state representation. This
  /// is meant for subtypes to override
  virtual std::unique_ptr<cudaq::SimulationState> getSimulationState() {
    throw std::runtime_error(
        "Simulation data not available for this simulator backend.");
  }

  /// @brief Handle basic sampling tasks by storing the qubit index for
  /// processing in finalizeExecutionContext. Return true to indicate this is
  /// sampling and to exit early. False otherwise.
  bool handleBasicSampling(const std::size_t qubitIdx,
                           const std::string &regName) {
    auto executionContext = cudaq::getExecutionContext();
    if (executionContext && executionContext->name == "observe") {
      // The measurements of a kernel that is observed name the qubits the
      // observable is over, in the order they are logged. They do not collapse
      // the state: the observable is measured on it at the end of the kernel.
      if (auto *channel = sampleChannel()) {
        channel->touch({qubitIdx});
        channel->measured.insert(qubitIdx);
      }
      return true;
    }
    if (executionContext && executionContext->name == "sample") {
      // A kernel that logs the bits it wants counted has them counted at the
      // end of the kernel. Note the measurement; a later use of the qubit makes
      // the deferral unsound.
      if (auto *channel = sampleChannel()) {
        channel->touch({qubitIdx});
        channel->measured.insert(qubitIdx);
      }

      // Handle duplicate measurements in explicit measurements mode
      if (executionContext->explicitMeasurements) {
        auto iter =
            std::find(sampleQubits.begin(), sampleQubits.end(), qubitIdx);
        if (iter != sampleQubits.end())
          flushAnySamplingTasks(/*force this*/ true);
      }
      // Add the qubit to the sampling list
      sampleQubits.push_back(qubitIdx);

      // If we're using explicit measurements (an optimized sampling mode), then
      // don't populate registerNameToMeasuredQubit.
      if (executionContext->explicitMeasurements)
        return true;

      auto processForRegName = [&](const std::string &regStr) {
        // Insert the sample qubit into the register name map
        auto iter = registerNameToMeasuredQubit.find(regStr);
        if (iter == registerNameToMeasuredQubit.end())
          registerNameToMeasuredQubit.emplace(
              regStr, std::vector<std::size_t>{qubitIdx});
        else if (std::find(iter->second.begin(), iter->second.end(),
                           qubitIdx) == iter->second.end())
          iter->second.push_back(qubitIdx);
      };

      // Insert into global register and named register (if it exists)
      processForRegName(cudaq::GlobalRegisterName);
      if (!regName.empty())
        processForRegName(regName);

      return true;
    }

    return false;
  }

  /// @brief Utility function that returns a string-view of the current
  /// quantum instruction, intended for logging purposes.
  std::string gateToString(const std::string_view gateName,
                           const std::vector<std::size_t> &controls,
                           const std::vector<ScalarType> &parameters,
                           const std::vector<std::size_t> &targets) {
    std::string angleStr = "";
    if (!parameters.empty()) {
      angleStr = std::to_string(parameters[0]);
      for (std::size_t i = 1; i < parameters.size(); i++)
        angleStr += ", " + std::to_string(parameters[i]);
      angleStr += ", ";
    }

    std::stringstream bits, ret;
    if (!controls.empty()) {
      bits << controls[0];
      for (size_t i = 1; i < controls.size(); i++) {
        bits << ", " << controls[i];
      }
      bits << ", " << targets[0];
      for (size_t i = 1; i < targets.size(); i++) {
        bits << ", " << targets[i];
      }
      ret << "(apply) ctrl-" << gateName << "(" << angleStr << bits.str()
          << ")";
    } else {
      bits << targets[0];
      for (size_t i = 1; i < targets.size(); i++) {
        bits << ", " << targets[i];
      }
      ret << "(apply) " << gateName << "(" << angleStr << bits.str() << ")";
    }
    return ret.str();
  }

  /// @brief Add the given number of qubits to the state.
  virtual void addQubitsToState(std::size_t count,
                                const void *state = nullptr) {
    if (state != nullptr)
      throw std::runtime_error("State initialization must be handled by "
                               "subclasses, override addQubitsToState.");
    for (std::size_t i = 0; i < count; i++)
      addQubitToState();
  }

  /// @brief Add (appending) the given simulation state to the current simulator
  /// state.
  virtual void addQubitsToState(const cudaq::SimulationState &state) {
    throw std::runtime_error("State initialization must be handled by "
                             "subclasses, override addQubitsToState.");
  }

  /// @brief The channel of a `sample` launch, which collects the qubits that
  /// the kernel logs.
  static cudaq::SampleOutputChannel *sampleChannel() {
    auto *ctx = cudaq::getExecutionContext();
    return ctx ? dynamic_cast<cudaq::SampleOutputChannel *>(ctx->output.get())
               : nullptr;
  }

  /// @brief Check if any of the given qubit indices have already been
  /// recorded for sampling. Used to decide whether a gate application
  /// should trigger a sampling flush (only needed when the gate operates
  /// on a qubit that was already measured, i.e. mid-circuit measurement).
  bool operatesOnMeasuredQubit(const std::vector<std::size_t> &qubits) const {
    if (auto *channel = sampleChannel())
      channel->touch(qubits);
    for (auto q : qubits)
      if (std::find(sampleQubits.begin(), sampleQubits.end(), q) !=
          sampleQubits.end())
        return true;
    return false;
  }

  /// @brief Execute a sampling task with the current set of sample qubits.
  void flushAnySamplingTasks(bool force = false) {
    auto executionContext = cudaq::getExecutionContext();

    if (force && supportsBufferedSample &&
        executionContext->explicitMeasurements) {
      int nShots = getNumShotsToExec();
      if (!sampleQubits.empty()) {
        // We have a few more qubits to be sampled. Call sample on the subclass,
        // but there is no need to save the results this time.
        sample(sampleQubits, nShots);
        sampleQubits.clear();
      }
      // OK, now we're ready to grab the buffered sample results for the entire
      // execution context.
      auto execResult = sample(sampleQubits, nShots);
      internalResult.append(std::move(execResult));
      return;
    }

    if (sampleQubits.empty())
      return;

    if (executionContext->hasConditionalsOnMeasureResults && !force)
      return;

    // Sort the qubit indices (unless we're in the optimized sampling mode that
    // simply concatenates sequential measurements)
    if (!executionContext->explicitMeasurements) {
      std::sort(sampleQubits.begin(), sampleQubits.end());
      auto last = std::unique(sampleQubits.begin(), sampleQubits.end());
      sampleQubits.erase(last, sampleQubits.end());
    }

    CUDAQ_INFO("Sampling the current state, with measure qubits = {}",
               sampleQubits);

    // Ask the subtype to sample the current state
    auto execResult = sample(sampleQubits, getNumShotsToExec());

    // Warn if there are named measurement registers beyond `__global__`
    if (warnAboutNamedMeasurements && registerNameToMeasuredQubit.size() > 1) {
      warnAboutNamedMeasurements = false;
      std::cerr
          << "WARNING: Kernel \"" << currentCircuitName
          << "\" uses named measurement results but is "
             "invoked in sampling mode. Support for sub-registers in "
             "`sample_result` is deprecated and will be removed in a future "
             "release. Use `run` to retrieve individual measurement results."
          << std::endl;
    }

    if (registerNameToMeasuredQubit.empty()) {
      // The whole sampled result goes into internalResult and execResult is not
      // read again on this path, so hand over its dictionary and its per-shot
      // bitstrings instead of duplicating both. The else branch below does read
      // execResult, but the two are mutually exclusive.
      internalResult.append(std::move(execResult),
                            executionContext->explicitMeasurements);
    } else {

      for (auto &[regName, qubits] : registerNameToMeasuredQubit) {
        // Measurements are sorted according to qubit allocation order
        std::sort(qubits.begin(), qubits.end());
        auto last = std::unique(qubits.begin(), qubits.end());
        qubits.erase(last, qubits.end());

        // Find the position of the qubits we have in the result bit string
        // Create a map of qubit to bit string location
        std::unordered_map<std::size_t, std::size_t> qubitLocMap;
        for (std::size_t i = 0; i < qubits.size(); i++) {
          auto iter =
              std::find(sampleQubits.begin(), sampleQubits.end(), qubits[i]);
          auto idx = std::distance(sampleQubits.begin(), iter);
          qubitLocMap.insert({qubits[i], idx});
        }

        cudaq::ExecutionResult tmp(regName);
        for (auto &[bits, count] : execResult.counts) {
          std::string b = "";
          b.reserve(qubits.size());
          for (auto &qb : qubits)
            b += bits[qubitLocMap[qb]];
          tmp.appendResult(std::move(b), count);
        }

        internalResult.append(std::move(tmp));
      }
    }

    sampleQubits.clear();
    registerNameToMeasuredQubit.clear();
  }

  /// @brief Add a new gate application task to the queue
  void enqueueGate(const std::string name,
                   const std::vector<std::complex<ScalarType>> &matrix,
                   const std::vector<std::size_t> &controls,
                   const std::vector<std::size_t> &targets,
                   const std::vector<ScalarType> &params,
                   const std::vector<std::int32_t> &controlValues = {}) {
    // Once a kernel run has failed (error deferred for the launcher to
    // re-throw), stop accumulating further gates.
    if (kernelExecutionDeferred())
      return;
    if (cudaq::isInTracerMode()) {
      std::vector<cudaq::QuditInfo> controlsInfo, targetsInfo;
      for (auto &c : controls)
        controlsInfo.emplace_back(2, c);
      for (auto &t : targets)
        targetsInfo.emplace_back(2, t);

      std::vector<double> anglesProcessed;
      if constexpr (std::is_same_v<ScalarType, double>)
        anglesProcessed = params;
      else {
        for (auto &a : params)
          anglesProcessed.push_back(static_cast<ScalarType>(a));
      }

      // Note: Tracing returns before native execution or X conjugation.
      // Trace consumers must interpret the recorded control values themselves.
      cudaq::getExecutionContext()->kernelTrace.appendInstruction(
          name, anglesProcessed, controlsInfo, targetsInfo, controlValues);
      return;
    }

    // Use static variables to reduce the number of calls to cudaq::getEnvBool
    // since this is a frequently called piece of code, and we don't expect it
    // to change in the middle of a run.
    static bool z_env_var_checked = false;
    static bool z_matrix_logging = false;
    if (!z_env_var_checked) {
      z_matrix_logging = cudaq::getEnvBool("CUDAQ_LOG_GATE_MATRIX", false);
      z_env_var_checked = true;
    }
    if (z_matrix_logging)
      cudaq::log("{}: matrix={}, controls={}, targets={}, params={}", name,
                 matrix, controls, targets, params);

    gateQueue.emplace(name, matrix, controls, targets, params, controlValues);
  }

  /// @brief Provide a base-class method that can be invoked
  /// after every gate application and will apply any noise
  /// channels after the gate invocation based on a user-provided noise
  /// model. Unimplemented on the base class, sub-types can implement noise
  /// modeling.
  virtual void applyNoiseChannel(const std::string_view gateName,
                                 const std::vector<std::size_t> &controls,
                                 const std::vector<std::size_t> &targets,
                                 const std::vector<double> &params) {
    // Do nothing if no execution context
    if (!cudaq::getExecutionContext())
      return;

    // Do nothing if no noise model
    auto noiseModel = getNoiseModel();
    if (!noiseModel)
      return;

    // Get the Kraus channels specified for this gate and qubits
    auto krausChannels = noiseModel->get_channels(std::string(gateName),
                                                  targets, controls, params);

    // If none, do nothing
    if (krausChannels.empty())
      return;

    CUDAQ_WARN("Applying noise is not supported on {} simulator.", name());
  }

  /// @brief Flush the gate queue, run all queued gate
  /// application tasks.
  void flushGateQueueImpl() override {
    flushPendingQubits();

    // If an earlier operation in this kernel run already failed, drop any
    // queued gates without applying them. The recorded error is re-thrown by
    // the launcher once the kernel returns (see deferOrThrowKernelException).
    if (kernelExecutionDeferred()) {
      gateQueue.clear();
      return;
    }

    while (!gateQueue.empty()) {
      auto &next = gateQueue.front();
      if (isStateVectorSimulator() && summaryData.enabled)
        summaryData.svGateUpdate(
            next.controls.size(), next.targets.size(), stateDimension,
            stateDimension * sizeof(std::complex<ScalarType>));
      try {
        applyGateWithControlValues(next);
      } catch (std::exception &e) {
        gateQueue.clear();
        deferOrThrowKernelException(std::string("Exception in applyGate: ") +
                                    e.what());
        return;
      } catch (...) {
        gateQueue.clear();
        deferOrThrowKernelException("Unknown exception in applyGate");
        return;
      }
      if (getNoiseModel() && !getNoiseModel()->empty()) {
        std::vector<double> params(next.parameters.begin(),
                                   next.parameters.end());
        applyNoiseChannel(next.operationName, next.controls, next.targets,
                          params);
      }
      gateQueue.pop();
    }
    // For CUDA-based simulators, this calls cudaDeviceSynchronize()
    synchronize();
  }

  /// @brief Return true if expectation values should be computed from
  /// sampling + parity of bit strings.
  /// Default is to enable observe from sampling, i.e., simulating the
  /// change-of-basis circuit for each term.
  ///
  /// The environment variable "CUDAQ_OBSERVE_FROM_SAMPLING" can be used to turn
  /// on or off this setting.
  bool shouldObserveFromSampling(bool defaultConfig = true) {
    return cudaq::getEnvBool(observeSamplingEnvVar, defaultConfig);
  }

  bool isSinglePrecision() const override {
    return std::is_same_v<ScalarType, float>;
  }

  /// @brief Return this simulator's qubit ordering.
  virtual QubitOrdering getQubitOrdering() const { return QubitOrdering::lsb; }

public:
  /// @brief The constructor
  CircuitSimulatorBase() = default;
  /// @brief The destructor
  virtual ~CircuitSimulatorBase() = default;

  /// @brief Compute the expected value of the given spin op
  /// with respect to the current state, <psi | H | psi>.
  cudaq::observe_result observe(const cudaq::spin_op &term) override {
    throw std::runtime_error("This CircuitSimulator does not implement "
                             "observe(const cudaq::spin_op &).");
  }

  /// @brief Allocate a single qubit, return the qubit as a logical index
  std::size_t allocateQubit() override {
    auto qubits = allocateQubitsInternal(1, [this](std::size_t numAllocs) {
      assert(numAllocs == 1);
      requestQubits(numAllocs, nullptr);
    });

    assert(qubits.size() == 1);
    return qubits[0];
  }

  /// @brief Allocate `count` qubits.
  std::vector<std::size_t>
  allocateQubits(std::size_t count, const void *state = nullptr,
                 cudaq::simulation_precision precision =
                     cudaq::simulation_precision::fp32) override {
    // Make sure if someone gives us state data, that the precision
    // is correct for this simulation.
    if (state != nullptr) {
      if constexpr (std::is_same_v<ScalarType, float>) {
        if (precision == cudaq::simulation_precision::fp64)
          throw std::runtime_error(
              "Invalid user-provided state data. Simulator "
              "is FP32 but state data is FP64.");
      } else {
        if (precision == cudaq::simulation_precision::fp32)
          throw std::runtime_error(
              "Invalid user-provided state data. Simulator "
              "is FP64 but state data is FP32.");
      }
    }

    return allocateQubitsInternal(count, [this, state](std::size_t numAllocs) {
      requestQubits(numAllocs, state);
    });
  }

  /// @brief Allocate `count` qubits in a specific state.
  std::vector<std::size_t>
  allocateQubits(std::size_t count,
                 const cudaq::SimulationState *state) override {
    if (!state)
      return allocateQubits(count);

    if (!cudaq::isInTracerMode() && count != state->getNumQubits())
      throw std::invalid_argument("Dimension mismatch: the input state doesn't "
                                  "match the number of qubits");

    return allocateQubitsInternal(count, [this, state](std::size_t numAllocs) {
      if (numAllocs != state->getNumQubits()) {
        throw std::runtime_error(
            "Specifying explicit simulation state with memory re-use is "
            "currently not supported. See "
            "https://github.com/NVIDIA/cuda-quantum/issues/3795.");
      }
      flushPendingQubits();
      addQubitsToState(*state);
    });
  }

  void deallocateQubits(const std::vector<std::size_t> &qubits) override {
    auto *ctx = cudaq::getExecutionContext();
    if (ctx != nullptr &&
        executionContextType != cudaq::detail::ExecutionContextType::run) {
      // Avoid deallocation as we may need to access the state after the
      // execution has completed.
      // TODO: reduce the cases where this is needed.
      CUDAQ_DBG("Execution context is set, skipping qubit deallocation");
      return;
    } else if (getNumQubits() == 0) {
      CUDAQ_DBG("Already all qubits deallocated, skipping qubit deallocation");
      return;
    }

    if (getNumQubits() < qubits.size())
      throw std::runtime_error(
          "Cannot deallocate more qubits than have been allocated.");

    for (auto &q : qubits) {
      CUDAQ_INFO("Deallocating qubit {}", q);
      tracker.returnIndex(q);
    }
    if (cudaq::isInTracerMode()) {
      return;
    }

    if (getNumQubits() == 0) {
      if (cudaq::isInBatchMode() && !cudaq::isLastBatch()) {
        setToZeroState();
        gateQueue.clear();
      } else {
        deallocateState();
      }
    } else {
      for (auto &q : qubits)
        resetQubit(q);
    }
  }

protected:
  /// @brief Reset the current execution context.
  void finalizeExecutionContextImpl() {
    // Flush the queue if there are any gates to apply
    flushGateQueue();
  }

  cudaq::run_result
  finalizeExecutionContext(const cudaq::run_policy &policy) override {
    finalizeExecutionContextImpl();
    // Capture the output log for this run. Do not clear it here: the log is
    // reset at the start of each run in configureExecutionContext(run_policy).
    return cudaq::run_result{this->outputLog};
  }

  cudaq::observe_result
  finalizeExecutionContext(const cudaq::observe_policy &policy) override {
    finalizeExecutionContextImpl();

    std::vector<cudaq::ExecutionResult> results;
    const cudaq::spin_op &H = policy.spin;
    assert(cudaq::spin_op::canonicalize(H) == H);

    // A kernel that logs its output says which qubits are observed: the index
    // of a term is the position of a logged measurement. The result is still
    // reported for the observable as it was given.
    std::optional<std::vector<std::size_t>> logged;
    if (auto *channel = sampleChannel(); channel && channel->logs) {
      const bool terminal = channel->sampleable;
      logged = std::move(channel->logged);
      channel->logged.clear();
      channel->measured.clear();
      if (!terminal)
        throw std::runtime_error(
            "observe needs each logged value to be the result of a "
            "measurement whose qubit is not used again: a logged qubit is "
            "used after its measurement, or a logged value is not a "
            "measurement");
    }
    auto onQubits = [&](const cudaq::spin_op &op) -> cudaq::spin_op {
      if (!logged)
        return op;
      auto mapped = cudaq::remapToLoggedQubits(op, *logged);
      if (auto *why = std::get_if<std::string>(&mapped))
        throw std::runtime_error("cannot observe the kernel: " + *why);
      return std::get<cudaq::spin_op>(std::move(mapped));
    };

    if (policy.canHandleObserve) {
      if (logged)
        if (auto *ctx = cudaq::getExecutionContext())
          ctx->spin = cudaq::spin_op::canonicalize(onQubits(H));
      auto [exp, data] = measureSpinOp(H);
      return cudaq::observe_result(exp, H, data);
    }
    double sum = 0.0;
    for (const auto &term : H) {
      if (term.is_identity())
        sum += term.evaluate_coefficient().real();
      else {
        auto [exp, data] = measureSpinOp(onQubits(cudaq::spin_op(term)));
        results.emplace_back(data.to_map(), term.get_term_id(), exp);
        sum += term.evaluate_coefficient().real() * exp;
      }
    }

    auto data = cudaq::sample_result(sum, results);
    return cudaq::observe_result(sum, H, data);
  }

  cudaq::sample_result
  finalizeExecutionContext(const cudaq::sample_policy &policy) override {
    finalizeExecutionContextImpl();

    // A kernel that logged bits is counted by what it logged, in the order it
    // logged it.
    if (auto *channel = sampleChannel(); channel && channel->logs) {
      if (channel->sampleable && !channel->logged.empty()) {
        std::vector<std::size_t> qubits = channel->logged;
        std::sort(qubits.begin(), qubits.end());
        qubits.erase(std::unique(qubits.begin(), qubits.end()), qubits.end());
        auto execResult = sample(qubits, getNumShotsToExec());
        cudaq::ExecutionResult ordered(cudaq::GlobalRegisterName);
        std::vector<std::size_t> columns;
        for (auto q : channel->logged)
          columns.push_back(std::distance(
              qubits.begin(), std::find(qubits.begin(), qubits.end(), q)));
        for (auto &[bits, count] : execResult.counts) {
          std::string b;
          b.reserve(columns.size());
          for (auto c : columns)
            b += bits[c];
          ordered.appendResult(std::move(b), count);
        }
        internalResult.append(std::move(ordered));
      }
      // Otherwise the launcher sees `sampleable` and runs the kernel per shot.
      channel->logged.clear();
      channel->measured.clear();
      sampleQubits.clear();
      registerNameToMeasuredQubit.clear();
      midCircuitSampleResults.clear();
      lastMidCircuitRegisterName = "";
      currentCircuitName = "";
      auto counted = std::move(internalResult);
      internalResult = {};
      return counted;
    }

    // Sample the state over the specified number of shots
    if (sampleQubits.empty() && !policy.options.explicit_measurements) {
      sampleQubits.resize(getNumQubits());
      if (sampleQubits.empty())
        throw std::runtime_error(
            "Sampling detected on a kernel with no qubits. Your kernel must "
            "have qubits to sample it.");
      std::iota(sampleQubits.begin(), sampleQubits.end(), 0);
    }

    // Flush any queued up sampling tasks
    flushAnySamplingTasks(/*force this*/ true);

    // Handle the processing for any mid circuit measurements
    for (auto &m : midCircuitSampleResults) {
      // Get the register name and the vector of bit results
      auto regName = m.first;
      auto bitResults = m.second;
      cudaq::ExecutionResult counts(regName);

      if (std::find(vectorRegisters.begin(), vectorRegisters.end(), regName) !=
          vectorRegisters.end()) {
        // this is a vector register
        std::string bitStr = "";
        for (std::size_t j = 0; j < bitResults.size(); j++)
          bitStr += bitResults[j];

        counts.appendResult(bitStr, 1);

      } else {
        // Not a vector, collate all bits into a 1 qubit counts dict
        for (std::size_t j = 0; j < bitResults.size(); j++) {
          counts.appendResult(bitResults[j], 1);
        }
      }
      internalResult.append(std::move(counts));
    }

    // Reorder the global register (if necessary). This might be necessary if
    // the mapping pass had run and we want to undo the shuffle that occurred
    // during mapping.
    if (!policy.reorderIdx.empty()) {
      internalResult.reorder(policy.reorderIdx);
      policy.reorderIdx.clear();
    }

    // Clear the sample bits for the next run
    sampleQubits.clear();
    midCircuitSampleResults.clear();
    lastMidCircuitRegisterName = "";
    currentCircuitName = "";

    // internalResult is a member, so returning it is a copy: there is no NRVO
    // for a member, and the counts dictionary and the per-shot bitstrings both
    // get duplicated on the way out. endExecution() assigns a fresh one
    // immediately after this returns, so the storage is handed over instead.
    // Reset here as well rather than relying on that, so totalShots cannot be
    // left describing a dictionary that has been moved away.
    auto result = std::move(internalResult);
    internalResult = {};
    return result;
  }

  void finalizeExecutionContext(const cudaq::other_policies &policy,
                                cudaq::ExecutionContext &context) override {
    if (nQubitsAllocated == 0)
      return;
    finalizeExecutionContextImpl();

    // Set the state data if requested.
    if (context.name == "extract-state") {
      context.simulationState = getSimulationState();
      // State is no longer valid, so clean up
      deallocateState();
    }
  }

public:
  /// @brief Clean up state after execution ends
  void endExecution() override {
    internalResult = {};
    noiseModel = nullptr;
    executionContextType = cudaq::detail::ExecutionContextType::other;

    if (nQubitsAllocated == 0) {
      tracker = {};
      return;
    }

    bool shouldSetToZero = cudaq::isInBatchMode() && !cudaq::isLastBatch();

    // Reset the state if we've deallocated all qubits.
    if (shouldSetToZero) {
      CUDAQ_INFO("In batch mode currently, resetting simulator state to |0>");
      // Do not deallocate the state, but reset it to |0> to be reused
      setToZeroState();
      gateQueue.clear();
    } else {
      CUDAQ_INFO("Deallocating simulator state.");
      // all qubits deallocated,
      deallocateState();
    }

    tracker = {};
  }

  /// @brief Apply a pre-constructed gate task to the simulator state.
  /// Subtypes implement this to apply the gate to their state representation.
  virtual void applyGate(const GateApplicationTask &task) = 0;

  /// Apply the ideal operation before flushGateQueueImpl applies its noise.
  /// Backends can override this method to use native control values.
  virtual void applyGateWithControlValues(const GateApplicationTask &task) {
    if (task.controlValues.empty()) {
      applyGate(task);
      return;
    }

    // Use applyGate rather than queued x() calls so the conjugating X gates
    // do not acquire noise channels of their own.
    const auto xMatrix = nvqir::x<ScalarType>().getGate({});
    for (std::size_t i = 0; i < task.controls.size(); ++i)
      if (task.controlValues[i] == 0)
        applyGate({"x", xMatrix, {}, {task.controls[i]}, {}});

    // After conjugation, the gate acts only when every control qubit is |1>.
    // Empty values encode this condition.
    applyGate({task.operationName, task.matrix, task.controls, task.targets,
               task.parameters});

    for (std::size_t i = task.controls.size(); i > 0; --i)
      if (task.controlValues[i - 1] == 0)
        applyGate({"x", xMatrix, {}, {task.controls[i - 1]}, {}});
  }

  /// @brief Enqueue a pre-constructed gate task for later execution.
  /// The task will be applied when flushGateQueue() is called.
  void enqueueTask(const GateApplicationTask &task) { gateQueue.push(task); }

  /// @brief Apply a custom quantum operation
  void applyCustomOperation(
      const std::vector<std::complex<double>> &matrix,
      const std::vector<std::size_t> &controls,
      const std::vector<std::size_t> &targets,
      const std::string_view customName,
      const std::vector<std::int32_t> &controlValues = {}) override {
    validateControlValues(controls.size(), controlValues);
    if (operatesOnMeasuredQubit(controls) || operatesOnMeasuredQubit(targets))
      flushAnySamplingTasks();
    auto numRows = std::sqrt(matrix.size());
    auto numQubits = std::log2(numRows);
    std::vector<std::complex<ScalarType>> actual;
    if (numQubits > 1 && getQubitOrdering() != QubitOrdering::msb) {
      // Convert the matrix to LSB qubit ordering
      auto convertOrdering = [](std::size_t numQubits, std::size_t idx) {
        std::size_t newIdx = 0;
        for (std::size_t i = 0; i < numQubits; ++i)
          if (idx & (1ULL << i))
            newIdx |= (1ULL << ((numQubits - 1) - i));
        return newIdx;
      };
      actual.resize(matrix.size());
      for (std::size_t i = 0; i < numRows; i++) {
        for (std::size_t j = 0; j < numRows; j++) {
          auto k = convertOrdering(numQubits, i);
          auto l = convertOrdering(numQubits, j);
          if (!std::is_same_v<double, ScalarType>) {
            actual[i * numRows + j] =
                static_cast<std::complex<ScalarType>>(matrix[k * numRows + l]);
          } else {
            auto element = matrix[k * numRows + l];
            actual[i * numRows + j] =
                std::complex<ScalarType>(element.real(), element.imag());
          }
        }
      }
    } else {
      std::transform(matrix.begin(), matrix.end(), std::back_inserter(actual),
                     [](auto &&element) -> std::complex<ScalarType> {
                       if (!std::is_same_v<double, ScalarType>) {
                         return static_cast<std::complex<ScalarType>>(element);
                       } else {
                         return std::complex<ScalarType>(element.real(),
                                                         element.imag());
                       }
                     });
    }
    CUDAQ_INFO(gateToString(customName.empty() ? "unknown op" : customName,
                            controls, {}, targets) +
                   " = {}",
               matrix);
    enqueueGate(customName.empty() ? "unknown op" : customName.data(), actual,
                controls, targets, {}, controlValues);
  }

  template <typename QuantumOperation>
  void
  enqueueQuantumOperation(const std::vector<ScalarType> &angles,
                          const std::vector<std::size_t> &controls,
                          const std::vector<std::size_t> &targets,
                          const std::vector<std::int32_t> &controlValues = {}) {
    // Reject invalid values before a sampling flush can consume measurements.
    validateControlValues(controls.size(), controlValues);
    if (operatesOnMeasuredQubit(controls) || operatesOnMeasuredQubit(targets))
      flushAnySamplingTasks();
    QuantumOperation gate;
    CUDAQ_INFO(gateToString(gate.name(), controls, angles, targets));
    enqueueGate(gate.name(), gate.getGate(angles), controls, targets, angles,
                controlValues);
  }

#define CIRCUIT_SIMULATOR_ONE_QUBIT(NAME)                                      \
  using CircuitSimulator::NAME;                                                \
  void NAME(const std::vector<std::size_t> &controls,                          \
            const std::size_t qubitIdx,                                        \
            const std::vector<std::int32_t> &controlValues = {}) override {    \
    enqueueQuantumOperation<nvqir::NAME<ScalarType>>(                          \
        {}, controls, std::vector<std::size_t>{qubitIdx}, controlValues);      \
  }

#define CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(NAME)                            \
  using CircuitSimulator::NAME;                                                \
  void NAME(const double angle, const std::vector<std::size_t> &controls,      \
            const std::size_t qubitIdx,                                        \
            const std::vector<std::int32_t> &controlValues = {}) override {    \
    enqueueQuantumOperation<nvqir::NAME<ScalarType>>(                          \
        {static_cast<ScalarType>(angle)}, controls,                            \
        std::vector<std::size_t>{qubitIdx}, controlValues);                    \
  }

  /// @brief The X gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(x)
  /// @brief The Y gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(y)
  /// @brief The Z gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(z)
  /// @brief The H gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(h)
  /// @brief The S gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(s)
  /// @brief The T gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(t)
  /// @brief The Sdg gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(sdg)
  /// @brief The Tdg gate
  CIRCUIT_SIMULATOR_ONE_QUBIT(tdg)
  /// @brief The RX gate
  CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(rx)
  /// @brief The RY gate
  CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(ry)
  /// @brief The RZ gate
  CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(rz)
  /// @brief The Phase gate
  CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(r1)
  /// @brief The IBM U1 gate
  CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM(u1)

// Undef those preprocessor defines.
#undef CIRCUIT_SIMULATOR_ONE_QUBIT
#undef CIRCUIT_SIMULATOR_ONE_QUBIT_ONE_PARAM

  using CircuitSimulator::u2;
  void u2(const double phi, const double lambda,
          const std::vector<std::size_t> &controls, const std::size_t qubitIdx,
          const std::vector<std::int32_t> &controlValues = {}) override {
    std::vector<ScalarType> tmp{static_cast<ScalarType>(phi),
                                static_cast<ScalarType>(lambda)};

    enqueueQuantumOperation<nvqir::u2<ScalarType>>(
        tmp, controls, std::vector<std::size_t>{qubitIdx}, controlValues);
  }

  using CircuitSimulator::u3;
  void u3(const double theta, const double phi, const double lambda,
          const std::vector<std::size_t> &controls, const std::size_t qubitIdx,
          const std::vector<std::int32_t> &controlValues = {}) override {
    std::vector<ScalarType> tmp{static_cast<ScalarType>(theta),
                                static_cast<ScalarType>(phi),
                                static_cast<ScalarType>(lambda)};
    enqueueQuantumOperation<nvqir::u3<ScalarType>>(
        tmp, controls, std::vector<std::size_t>{qubitIdx}, controlValues);
  }

  using CircuitSimulator::phased_rx;
  void phased_rx(const double phi, const double lambda,
                 const std::vector<std::size_t> &controls,
                 const std::size_t qubitIdx,
                 const std::vector<std::int32_t> &controlValues = {}) override {
    std::vector<ScalarType> tmp{static_cast<ScalarType>(phi),
                                static_cast<ScalarType>(lambda)};
    enqueueQuantumOperation<nvqir::phased_rx<ScalarType>>(
        tmp, controls, std::vector<std::size_t>{qubitIdx}, controlValues);
  }

  using CircuitSimulator::swap;
  /// @brief Invoke a general multi-control swap gate
  void swap(const std::vector<std::size_t> &ctrlBits, const std::size_t srcIdx,
            const std::size_t tgtIdx,
            const std::vector<std::int32_t> &controlValues = {}) override {
    validateControlValues(ctrlBits.size(), controlValues);
    if (operatesOnMeasuredQubit(ctrlBits) ||
        operatesOnMeasuredQubit({srcIdx, tgtIdx}))
      flushAnySamplingTasks();
    CUDAQ_INFO(gateToString("swap", ctrlBits, {}, {srcIdx, tgtIdx}));
    std::vector<std::complex<ScalarType>> matrix{
        {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
        {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
        {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}};
    enqueueGate("swap", matrix, ctrlBits,
                std::vector<std::size_t>{srcIdx, tgtIdx}, {}, controlValues);
  }

  bool mz(const std::size_t qubitIdx) override { return mz(qubitIdx, ""); }

  /// @brief Measure operation. Here we check what the current execution
  /// context is. If the context is sample, then we do nothing but store the
  /// measure qubit, which we then use to do full state sampling when
  /// flushAnySamplingTask() is called. If the context is sample-conditional,
  /// then we have a circuit that contains if (`mz(q)`) and we measure the
  /// qubit, collapse the state, and then store the sample qubit for final
  /// full state sampling. We also return the bit result. If no execution
  /// context, just measure, collapse, and return the bit.
  bool mz(const std::size_t qubitIdx,
          const std::string &registerName) override {

    // Flush the Gate Queue
    flushGateQueue();

    // In tracer mode there is no simulator state to apply noise to or
    // measure. Record the measurement in the kernel trace and return.
    if (cudaq::isInTracerMode()) {
      auto regName = registerName.empty()
                         ? std::nullopt
                         : std::optional<std::string>(registerName);
      cudaq::getExecutionContext()->kernelTrace.appendMeasurement(
          "mz", {cudaq::QuditInfo(2, qubitIdx)}, std::move(regName));
      return true;
    }

    // Apply measurement noise (if any)
    // Note: gate noises are applied during flushGateQueue
    if (getNoiseModel() && !getNoiseModel()->empty())
      applyNoiseChannel(/*gateName=*/"mz", /*controls=*/{},
                        /*targets=*/{qubitIdx}, /*params=*/{});

    // If sampling, just store the bit, do nothing else.
    if (handleBasicSampling(qubitIdx, registerName))
      return true;

    // Get the actual measurement from the subtype measureQubit implementation.
    bool measureResult = false;
    try {
      measureResult = measureQubit(qubitIdx);
    } catch (std::exception &e) {
      deferOrThrowKernelException(std::string("Exception in measureQubit: ") +
                                  e.what());
      return false;
    } catch (...) {
      deferOrThrowKernelException("Unknown exception in measureQubit");
      return false;
    }

    // Return the result
    return measureResult;
  }

  // FIXME: it would be cleaner and more consistent (with exp_pauli) if
  // this function explicitly received a vector of qubit indices such that
  // only the relative order of the target in the spin op is relevant.
  cudaq::SpinMeasureResult measureSpinOp(const cudaq::spin_op &op) override {
    auto executionContext = cudaq::getExecutionContext();

    if (nQubitsAllocated == 0) {
      return cudaq::SpinMeasureResult(0.0, {});
    }

    flushGateQueue();

    if (executionContext->canHandleObserve) {
      auto result = observe(executionContext->spin.value());
      return cudaq::SpinMeasureResult(result.expectation(), result.raw_data());
    }

    if (op.num_terms() != 1)
      // more than one term needs to be directly supported by the backend
      throw std::runtime_error(
          "measuring a sum of spin operators is not supported");

    CUDAQ_INFO("Measure {}", op.to_string());
    std::vector<std::size_t> qubitsToMeasure;
    std::vector<std::function<void(bool)>> basisChange;

    auto term = *op.begin();
    for (const auto &p : term) {
      auto pauli = p.as_pauli();
      // Note: qubit index is necessarily defined by target here
      // since we don't explicitly pass the qubits the measurement
      // applies to
      auto target = p.target();
      if (pauli != cudaq::pauli::I)
        qubitsToMeasure.push_back(target);

      if (pauli == cudaq::pauli::Y)
        basisChange.emplace_back([&, target](bool reverse) {
          rx(!reverse ? M_PI_2 : -M_PI_2, target);
        });
      else if (pauli == cudaq::pauli::X)
        basisChange.emplace_back([&, target](bool) { h(target); });
    }

    // Change basis, flush the queue
    if (!basisChange.empty()) {
      for (auto &basis : basisChange)
        basis(false);

      flushGateQueue();
    }

    // Get whether this is shots-based
    int shots = 0;
    if (executionContext->shots > 0)
      shots = executionContext->shots;

    // Sample and give the data to the context
    cudaq::ExecutionResult result = sample(qubitsToMeasure, shots);
    cudaq::SpinMeasureResult spinMeasureResult(
        result.expectationValue.value_or(0.0), result);

    // Restore the state.
    if (!basisChange.empty()) {
      std::reverse(basisChange.begin(), basisChange.end());
      for (auto &basis : basisChange)
        basis(true);

      flushGateQueue();
    }

    return spinMeasureResult;
  }

private:
  template <std::invocable<std::size_t> Callable>
  std::vector<std::size_t> allocateQubitsInternal(std::size_t count,
                                                  Callable &&allocateQubits) {
    std::vector<std::size_t> qubits;
    for (std::size_t i = 0; i < count; i++)
      qubits.emplace_back(tracker.getNextIndex());

    // We only need to allocate new qubits if the number of qubits
    // requested is greater than the number of qubits already allocated.
    if (getNumQubits() > nQubitsAllocated) {
      auto numAllocs = getNumQubits() - nQubitsAllocated;

      CUDAQ_INFO("Allocating {} new qubits.", numAllocs);

      previousStateDimension = stateDimension;
      nQubitsAllocated += numAllocs;
      stateDimension = calculateStateDim(nQubitsAllocated);

      if (!cudaq::isInTracerMode()) {
        // Tell the subtype to allocate more qubits
        try {
          allocateQubits(numAllocs);
        } catch (...) {
          nQubitsAllocated -= numAllocs;
          stateDimension = previousStateDimension;
          throw;
        }
      }

      // May be that the state grows enough that we
      // want to handle observation via sampling
      auto executionContext = cudaq::getExecutionContext();
      if (executionContext != nullptr)
        executionContext->canHandleObserve = canHandleObserve();
    }

    return qubits;
  }
};

// A mixin intended to be used for simulators that want to support MPI-based
// distributed simulation.
struct MpiCircuitSimulator {
  // Set the MPI communicator for the simulator
  // Note: we provide the communicator size (as bytes) for validation, e.g.,
  // prevent a mismatch whereby the simulator may have been compiled with a
  // different MPI implementation or different settings than the one used at
  // runtime.
  virtual bool setMpiCommunicator(void *comm, int commSizeBytes) = 0;

  virtual ~MpiCircuitSimulator() = default;
};
} // namespace nvqir

namespace cudaq {

inline sample_result
finalize_simulation_circuit_impl(nvqir::CircuitSimulator &sim,
                                 const sample_policy &policy) {
  return sim.finalizeExecutionContext(policy);
}

inline run_result finalize_simulation_circuit_impl(nvqir::CircuitSimulator &sim,
                                                   const run_policy &policy) {
  return sim.finalizeExecutionContext(policy);
}

inline msm_dimensions
finalize_simulation_circuit_impl(nvqir::CircuitSimulator &sim,
                                 const msm_size_policy &policy) {
  return sim.finalizeExecutionContext(policy);
}

inline msm_result finalize_simulation_circuit_impl(nvqir::CircuitSimulator &sim,
                                                   const msm_policy &policy) {
  return sim.finalizeExecutionContext(policy);
}

} // namespace cudaq

namespace nvqir {

inline void finalize_simulation_circuit_impl(CircuitSimulator &sim,
                                             cudaq::ExecutionContext &ctx) {
  sim.finalizeExecutionContext(cudaq::other_policies{}, ctx);
}

} // namespace nvqir

#define CONCAT(a, b) CONCAT_INNER(a, b)
#define CONCAT_INNER(a, b) a##b
#define NVQIR_PLUGIN_EXPORT __attribute__((visibility("default")))
#define NVQIR_REGISTER_SIMULATOR(CLASSNAME, PRINTED_NAME)                      \
  extern "C" {                                                                 \
  NVQIR_PLUGIN_EXPORT nvqir::CircuitSimulator *getCircuitSimulator() {         \
    thread_local static std::unique_ptr<nvqir::CircuitSimulator> simulator =   \
        std::make_unique<CLASSNAME>();                                         \
    return simulator.get();                                                    \
  }                                                                            \
  NVQIR_PLUGIN_EXPORT nvqir::CircuitSimulator *CONCAT(getCircuitSimulator_,    \
                                                      PRINTED_NAME)() {        \
    thread_local static std::unique_ptr<nvqir::CircuitSimulator> simulator =   \
        std::make_unique<CLASSNAME>();                                         \
    return simulator.get();                                                    \
  }                                                                            \
  }

#define NVQIR_SIMULATOR_CLONE_IMPL(CLASSNAME)                                  \
  nvqir::CircuitSimulator *clone() override {                                  \
    thread_local static std::unique_ptr<nvqir::CircuitSimulator> simulator =   \
        std::make_unique<CLASSNAME>();                                         \
    return simulator.get();                                                    \
  }
