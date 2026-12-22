/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file PTSBESample.h
/// @brief PTSBE sample API and execution internals
///
/// Provides the `cudaq::ptsbe` sample API:
///   ptsbe::sample_options opts;
///   opts.noise = noise_model;
///   auto result = ptsbe::sample(opts, kernel, args...);
///
/// `ptsbe::sample()` returns `ptsbe::sample_result` (subclass of
/// `cudaq::sample_result`) which may optionally carry execution data.
///
/// Limitations:
/// - Operations that depend on a measurement result are rejected
/// - Mid-circuit measurements require `explicit_measurements = true`
/// - `reset`, mid-circuit measurements and noise channels that are not
///   unitary mixtures need the `nvidia` or `qpp-cpu` target, and are not
///   supported by `sample_async`
///

#pragma once

#include "NoiseExtractor.h"
#include "PTSBEExecutionData.h"
#include "PTSBEOptions.h"
#include "PTSBESampleResult.h"
#include "PTSBESampler.h"
#include "ShotAllocationStrategy.h"
#include "common/ExecutionContext.h"
#include "common/Future.h"
#include "common/NoiseModel.h"
#include "cudaq/algorithms/broadcast.h"
#include "cudaq/algorithms/launch.h"
#include "cudaq/concepts.h"
#include "cudaq/platform.h"
#include "cudaq/platform/QuantumExecutionQueue.h"
#include "cudaq/runtime/logger/logger.h"
#include <future>
#include <optional>
#include <span>
#include <stdexcept>

namespace cudaq::ptsbe::detail {

/// @brief Validate kernel eligibility for PTSBE execution
///
/// Rejects operations that depend on a measurement result.
///
/// @param kernelName Name of the kernel being validated
/// @param traced Result of tracing the kernel with the `tracer_policy`
/// @throws std::runtime_error if kernel is not eligible for PTSBE
void validatePTSBEKernel(const std::string &kernelName,
                         const tracer_result &traced);

/// @brief Validate a PTSBE trace against the sampling options.
///
/// Rejects mid-circuit measurements unless `explicitMeasurements` is true.
///
/// @param kernelName Name of the kernel, for the error message
/// @param trace PTSBE trace of the kernel
/// @param explicitMeasurements Whether `explicit_measurements` is enabled
/// @throws std::runtime_error if mid-circuit measurements lack the option
void validatePTSBETrace(const std::string &kernelName,
                        std::span<const TraceInstruction> trace,
                        bool explicitMeasurements = false);

/// @brief Reject `explicit_measurements` for a kernel with no measurement
///
/// @param kernelTrace Trace of the kernel, before implicit measurements
/// @throws std::runtime_error if the trace has no measurement
void validatePTSBEExplicitMeasurements(const Trace &kernelTrace);

/// @brief Reject a reset or a mid-circuit measurement under `sample_async`
///
/// @param kernelName Name of the kernel, for the error message
/// @param trace PTSBE trace of the kernel
/// @throws std::runtime_error if the trace has either
void validatePTSBEAsyncTrace(const std::string &kernelName,
                             std::span<const TraceInstruction> trace);

/// @brief Reject noise that is not a unitary mixture under `sample_async`
///
/// @param kernelName Name of the kernel, for the error message
/// @param trace PTSBE trace of the batch, after channel preprocessing
/// @throws std::runtime_error if a channel is not a unitary mixture
void validatePTSBEAsyncNoise(const std::string &kernelName,
                             std::span<const TraceInstruction> trace);

/// @brief Reject a kernel that uses named measurement registers.
/// @param kernelName Name of the kernel being validated
/// @param trace Trace of the kernel, captured with the `tracer_policy`
/// @throws std::runtime_error if a measurement has a named register
void validateNamedRegisters(const std::string &kernelName, const Trace &trace);

/// @brief Validate platform preconditions for PTSBE execution
void validatePTSBEPreconditions(
    quantum_platform &platform,
    std::optional<std::size_t> qpu_id = std::nullopt);

/// @brief Validate the PTSBE options that do not depend on the kernel
/// @throws std::invalid_argument if the qubit batch sizes are invalid
void validatePTSBEOptions(const PTSBEOptions &options);

/// @brief Build the PTSBE instruction sequence from a raw cudaq::Trace.
///
/// `mz` noise follows a final measurement and precedes a mid-circuit one, as
/// in the simulators, so that it can change the measured bit.
///
/// @param trace Raw circuit trace
/// @param noise_model Noise model used to resolve inline apply_noise channels
/// @return PTSBETrace with resolved channels for Noise entries
[[nodiscard]] PTSBETrace buildPTSBETrace(
    const cudaq::Trace &trace, const cudaq::noise_model &noise_model,
    std::unordered_map<std::size_t, std::size_t> *gateNoiseControlCounts =
        nullptr);

/// @brief Extract measured qubit IDs from the trace's Measurement entries.
///
/// Each measured qubit appears once, sorted by qubit index, as in
/// `cudaq::sample`.
///
/// @param trace PTSBE trace containing Gate, Noise, and Measurement entries
/// @param explicitMeasurements One entry per measurement, in the order they
///        happen
/// @return Measured qubit indices
std::vector<std::size_t>
extractMeasureQubits(std::span<const TraceInstruction> trace,
                     bool explicitMeasurements = false);

/// @brief Find the mid-circuit measurements in a PTSBE trace
///
/// A measurement is mid-circuit when a later gate, reset or measurement acts
/// on one of its qubits. Noise entries are ignored.
///
/// @param trace PTSBE trace
/// @return Trace indices of the mid-circuit measurements, in order
std::vector<std::size_t>
findMidCircuitMeasurements(std::span<const TraceInstruction> trace);

/// @brief Deallocate qubit IDs leaked by the tracer context on the simulator
///
/// In the MLIR/JIT path, qubit allocation
/// (__quantum__rt__qubit_allocate_array in NVQIR.cpp) goes directly to the
/// simulator's allocateQubits, which increments the simulator's
/// QuditIdTracker::currentId. However, CircuitSimulator::deallocateQubits
/// is a no-op when an execution context is set (including tracer), so the
/// kernel's qubit deallocation never returns IDs to the simulator's tracker.
///
/// Without cleanup, each PTSBE tracer pass accumulates qubit IDs on the
/// simulator (first call gets [0,1], next gets [2,3], etc.). This causes
/// noise model key mismatches (noise defined for qubit [0] but the trace
/// now has qubit [2]) and eventual memory exhaustion on density-matrix
/// simulators.
///
/// This function collects all qubit IDs from the kernel trace and
/// deallocates them from the simulator. Must be called AFTER
/// with_execution_context returns (when the execution context is null and
/// deallocateQubits will actually execute).
///
/// @param kernelTrace Captured kernel trace containing qubit IDs
void cleanupTracerQubits(const Trace &kernelTrace);

/// @brief Populate trajectories on an existing PTSBEExecutionData
///
/// Takes ownership of trajectories and results. Remaps each KrausSelection's
/// circuit_location from noise-site index to the corresponding Noise
/// instruction index in PTSBEExecutionData.instructions (derived by scanning
/// the instruction list). Populates measurement_counts from per-trajectory
/// execution results.
///
/// @param executionData PTSBEExecutionData to populate (must have instructions
///        already set)
/// @param trajectories Executed trajectories
/// @param perTrajectoryResults Per-trajectory sample results
/// @param probabilities Per-trajectory outcome probabilities, if any
void populateExecutionDataTrajectories(
    PTSBEExecutionData &executionData,
    std::vector<cudaq::KrausTrajectory> trajectories,
    std::vector<cudaq::sample_result> perTrajectoryResults,
    std::vector<std::unordered_map<std::string, double>> probabilities = {});

/// @brief Set each trajectory's `estimated_probability` from its `weight`.
void setEstimatedProbabilities(std::span<cudaq::KrausTrajectory> trajectories);

/// @brief Build PTSBatch from a pre-built PTSBE trace
///
/// Extracts noise sites from the trace, generates trajectories via the
/// configured strategy (or default probabilistic), and allocates shots.
///
/// @param trace Pre-built PTSBE trace (moved into the batch)
/// @param options PTSBE configuration options
/// @param shots Total number of shots to allocate
/// @param gateNoiseControlCounts Optional map from gate-noise trace index to
///        the number of trailing control qubits in `targets`
/// @return PTSBatch ready for execution
PTSBatch buildPTSBatchFromTrace(
    PTSBETrace &&trace, const PTSBEOptions &options, std::size_t shots,
    std::unordered_map<std::size_t, std::size_t> gateNoiseControlCounts = {});

/// @brief Run PTSBE sampling (internal API matching runSampling pattern)
///
/// Captures the kernel trace, builds PTSBEExecutionData, generates
/// trajectories, executes them, and aggregates results. Optionally attaches
/// the execution data (with trajectories and measurement counts) to the
/// result when return_execution_data is enabled.
///
/// The noise model must be set on the platform before calling this function.
///
/// @tparam KernelFunctor Wrapped kernel functor type
/// @param wrappedKernel Functor that invokes the quantum kernel
/// @param platform Reference to the quantum platform
/// @param kernelName Name of the kernel (for diagnostics and feedback checks)
/// @param shots Number of shots for trajectory allocation
/// @param options PTSBE configuration options
/// @param isAsync True when called from `sample_async`, which has its own
///        limits
/// @return ptsbe::sample_result with optional execution data
/// @throws std::runtime_error if platform is not a simulator, the kernel has
///         an operation that depends on a measurement or a named measurement
///         register, a mid-circuit measurement lacks `explicit_measurements`,
///         or `isAsync` is true with unsupported dynamic/general-noise ops
template <typename KernelFunctor>
sample_result runSamplingPTSBE(KernelFunctor &&wrappedKernel,
                               quantum_platform &platform,
                               const std::string &kernelName, std::size_t shots,
                               const PTSBEOptions &options = PTSBEOptions{},
                               bool isAsync = false) {
  validatePTSBEPreconditions(platform);
  validatePTSBEOptions(options);

  // Use platform noise if set; otherwise empty model
  static const cudaq::noise_model kEmptyNoiseModel;
  const auto *noisePtr = platform.get_noise();
  const auto &noiseModel = noisePtr ? *noisePtr : kEmptyNoiseModel;

  cudaq::ptsbe::sample_policy policy;
  policy.kernelName = kernelName;
  policy.shots = shots;
  policy.options = options;
  policy.noiseModel = &noiseModel;

  // Stage 0: capture the kernel trace under the tracer policy.
  cudaq::tracer_policy tracer{.kernelName = kernelName, .noiseModel = noisePtr};
  auto traced = cudaq::detail::launch(tracer, /*qpu_id=*/0, platform,
                                      [&]() { wrappedKernel(); });

  cleanupTracerQubits(traced.trace);
  cudaq::info("[ptsbe] Trace captured: {} qubits, {} instructions",
              traced.trace.getNumQudits(), traced.trace.getNumInstructions());

  // Stage 1: validate kernel eligibility (no measurement feedback)
  validatePTSBEKernel(kernelName, traced);
  if (options.explicit_measurements)
    validatePTSBEExplicitMeasurements(traced.trace);
  validateNamedRegisters(kernelName, traced.trace);

  // Stage 2: build the PTSBE trace once, shared between execution data + batch
  std::unordered_map<std::size_t, std::size_t> gateNoiseControlCounts;
  auto ptsbeTrace =
      buildPTSBETrace(traced.trace, noiseModel, &gateNoiseControlCounts);
  if (isAsync)
    validatePTSBEAsyncTrace(kernelName, ptsbeTrace);
  validatePTSBETrace(kernelName, ptsbeTrace, options.explicit_measurements);

  // Stage 3: build the PTSBatch (trajectory generation + shot allocation)
  auto batch = buildPTSBatchFromTrace(std::move(ptsbeTrace), options, shots,
                                      std::move(gateNoiseControlCounts));
  if (isAsync)
    validatePTSBEAsyncNoise(kernelName, batch.trace);
  batch.includeSequentialData =
      options.include_sequential_data || options.explicit_measurements;
  std::optional<PTSBEExecutionData> executionData;
  if (options.return_execution_data) {
    executionData = PTSBEExecutionData{};
    executionData->instructions = batch.trace;
  }
  cudaq::info("[ptsbe] Allocated {} shots across {} trajectories",
              batch.totalShots(), batch.trajectories.size());

  // Stages 4+5: execute the batch. Keep the existing fast path unchanged when
  // every channel is a unitary mixture and there is no reset or mid-circuit
  // measurement.
  std::vector<std::unordered_map<std::string, double>> probabilities;
  if (executionData && !options.proportional)
    batch.outcomeProbabilities = &probabilities;
  auto perTrajectoryResults =
      needsTrajectoryWalker(batch.trace)
          ? executeWithPTSBEPolicy(
                policy, shots,
                [&] { return runTrajectoryWalker(batch, shots, options); })
          : executeBatch(policy, batch);
  sample_result result(aggregateResults(perTrajectoryResults));

  // Stage 6: attach trajectories + execution data on the result if requested
  if (executionData) {
    populateExecutionDataTrajectories(
        *executionData, std::move(batch.trajectories),
        std::move(perTrajectoryResults), std::move(probabilities));
    result.set_execution_data(std::move(*executionData));
  }

  cudaq::info("[ptsbe] Complete: {} unique bitstrings from {} shots",
              result.size(), result.get_total_shots());
  return result;
}

/// @brief Capture kernel trace and construct PTSBatch (for testing)
///
/// Helper function that captures trace and builds PTSBatch without dispatching.
/// Used by tests to verify trace capture and batch construction independently
/// of execution. Builds the PTSBE trace with an empty noise model (no Noise
/// entries). To build with a noise model, use buildPTSBETrace and
/// buildPTSBatchFromTrace.
///
/// @tparam QuantumKernel Quantum kernel type
/// @tparam Args Kernel argument types
/// @param kernel Quantum kernel to trace
/// @param args Kernel arguments
/// @return PTSBatch with trace, empty trajectories, and measureQubits
/// @throws std::runtime_error if an operation depends on a measurement result
template <typename QuantumKernel, typename... Args>
PTSBatch tracePTSBatch(QuantumKernel &&kernel, Args &&...args) {
  auto &platform = get_platform();
  auto kernelName = cudaq::getKernelName(kernel);
  cudaq::tracer_policy tracer{.kernelName = kernelName,
                              .noiseModel = platform.get_noise()};
  auto traced = cudaq::detail::launch(tracer, /*qpu_id=*/0, platform, [&]() {
    kernel(std::forward<Args>(args)...);
  });
  cleanupTracerQubits(traced.trace);

  validatePTSBEKernel(kernelName, traced);

  static const cudaq::noise_model kEmptyNoiseModel;
  PTSBatch batch;
  batch.trace = buildPTSBETrace(traced.trace, kEmptyNoiseModel);
  batch.measureQubits = extractMeasureQubits(batch.trace);
  return batch;
}

/// @brief Return type for asynchronous PTSBE sampling
using async_sample_result = std::future<sample_result>;

/// @brief Run PTSBE sampling with asynchronous dispatch
///
/// Uses the get_state_async pattern: enqueues a void QuantumTask on the
/// platform's QPU execution queue with a self-managed promise/future pair.
/// This preserves the full ptsbe::sample_result type (including execution
/// data) without slicing through KernelExecutionTask.
///
/// @tparam KernelFunctor Wrapped kernel functor type
/// @param wrappedKernel Functor that invokes the quantum kernel
/// @param platform Reference to the quantum platform
/// @param kernelName Name of the kernel (for diagnostics and feedback checks)
/// @param shots Number of shots for trajectory allocation
/// @param options PTSBE configuration options
/// @param qpu_id The QPU ID to execute on
/// @param noise Optional noise model. Copied into the asynchronous task to
///        ensure proper lifetime. When absent, executes without noise.
/// @return future resolving to ptsbe::sample_result. Getting it throws
///         std::runtime_error if the kernel has a reset, a mid-circuit
///         measurement or a noise channel that is not a unitary mixture.
/// @throws std::runtime_error if platform is remote (PTSBE is local-only)
template <typename KernelFunctor>
async_sample_result
runSamplingAsyncPTSBE(KernelFunctor &&wrappedKernel, quantum_platform &platform,
                      const std::string &kernelName, std::size_t shots,
                      const PTSBEOptions &options = PTSBEOptions{},
                      std::size_t qpu_id = 0,
                      std::optional<noise_model> noise = std::nullopt) {
  // Validate upfront so exceptions are thrown in calling thread
  validatePTSBEPreconditions(platform, qpu_id);
  validatePTSBEOptions(options);

  std::promise<sample_result> promise;
  auto future = promise.get_future();

  const bool hasNoise = noise.has_value() && !noise->empty();

  QuantumTask task = cudaq::detail::make_copyable_function(
      [p = std::move(promise), shots, kernelName, &platform, options,
       kernel = std::forward<KernelFunctor>(wrappedKernel),
       noise = std::move(noise), hasNoise]() mutable {
        try {
          if (hasNoise)
            platform.set_noise(&noise.value());
          auto result =
              runSamplingPTSBE(kernel, platform, kernelName, shots, options,
                               /*isAsync=*/true);
          if (hasNoise)
            platform.reset_noise();
          p.set_value(std::move(result));
        } catch (...) {
          if (hasNoise)
            platform.reset_noise();
          p.set_exception(std::current_exception());
        }
      });

  platform.enqueueAsyncTask(qpu_id, task);
  return future;
}

/// Sets the platform noise model and resets it on scope exit.
struct ScopedPlatformNoise {
  cudaq::quantum_platform &platform;
  ScopedPlatformNoise(cudaq::quantum_platform &p,
                      const cudaq::noise_model &noise)
      : platform(p) {
    platform.set_noise(&noise);
  }
  ~ScopedPlatformNoise() { platform.reset_noise(); }
  ScopedPlatformNoise(const ScopedPlatformNoise &) = delete;
  ScopedPlatformNoise &operator=(const ScopedPlatformNoise &) = delete;
};

} // namespace cudaq::ptsbe::detail

namespace cudaq::ptsbe {

/// @brief Public return type for asynchronous PTSBE sampling
using async_sample_result = std::future<sample_result>;

/// @brief Sample options for PTSBE execution
///
/// @param shots Number of shots to run for the given kernel
/// @param noise Noise model. May be empty.
/// @param ptsbe PTSBE-specific configuration (execution data, strategy, etc.)
struct sample_options {
  std::size_t shots = 1000;
  cudaq::noise_model noise;
  PTSBEOptions ptsbe;
};

/// @brief Sample the given quantum kernel with PTSBE using a noise model
///
/// `reset` and noise channels that are not unitary mixtures are supported on
/// the `nvidia` and `qpp-cpu` targets. A mid-circuit measurement needs the
/// `sample_options` overload.
///
/// @param noise The noise model. May be empty.
/// @param shots The number of shots to collect
/// @param kernel The kernel to sample
/// @param args The variadic concrete arguments for evaluation of the kernel
/// @return ptsbe::sample_result with optional execution data
template <typename QuantumKernel, typename... Args>
  requires SampleCallValid<QuantumKernel, Args...>
sample_result sample(const cudaq::noise_model &noise, std::size_t shots,
                     QuantumKernel &&kernel, Args &&...args) {
  auto &platform = cudaq::get_platform();
  auto kernelName = cudaq::getKernelName(kernel);
  detail::ScopedPlatformNoise scopedNoise(platform, noise);

  sample_result result = detail::runSamplingPTSBE(
      [&]() mutable { kernel(std::forward<Args>(args)...); }, platform,
      kernelName, shots);

  return result;
}

/// @brief Sample the given quantum kernel with PTSBE using sample_options
///
/// `reset`, mid-circuit measurements (with `explicit_measurements`) and noise
/// channels that are not unitary mixtures are supported on the `nvidia` and
/// `qpp-cpu` targets.
///
/// @param options PTSBE sample options (shots, noise, PTSBE configuration)
/// @param kernel The kernel to sample
/// @param args The variadic concrete arguments for evaluation of the kernel
/// @return ptsbe::sample_result with measurement counts and optional execution
///         data
template <typename QuantumKernel, typename... Args>
  requires SampleCallValid<QuantumKernel, Args...>
sample_result sample(const sample_options &options, QuantumKernel &&kernel,
                     Args &&...args) {
  auto &platform = cudaq::get_platform();
  auto kernelName = cudaq::getKernelName(kernel);
  detail::ScopedPlatformNoise scopedNoise(platform, options.noise);

  sample_result result = detail::runSamplingPTSBE(
      [&]() mutable { kernel(std::forward<Args>(args)...); }, platform,
      kernelName, options.shots, options.ptsbe);

  return result;
}

/// @brief Asynchronously sample with PTSBE using a noise model
///
/// @param noise The noise model. May be empty.
/// @param shots The number of shots to collect
/// @param kernel The kernel to sample
/// @param args The variadic concrete arguments for evaluation of the kernel
/// @return future resolving to ptsbe::sample_result. Getting it throws
///         std::runtime_error if the kernel has a `reset`, a mid-circuit
///         measurement or a noise channel that is not a unitary mixture.
template <typename QuantumKernel, typename... Args>
  requires SampleCallValid<QuantumKernel, Args...>
async_sample_result sample_async(const cudaq::noise_model &noise,
                                 std::size_t shots, QuantumKernel &&kernel,
                                 Args &&...args) {
  auto &platform = cudaq::get_platform();
  auto kernelName = cudaq::getKernelName(kernel);

  return detail::runSamplingAsyncPTSBE(
      [&]() mutable { kernel(std::forward<Args>(args)...); }, platform,
      kernelName, shots, PTSBEOptions{}, /*qpu_id=*/0, noise);
}

/// @brief Asynchronously sample with PTSBE using sample_options
///
/// @param options PTSBE sample options (shots, noise, PTSBE configuration)
/// @param kernel The kernel to sample
/// @param args The variadic concrete arguments for evaluation of the kernel
/// @return future resolving to ptsbe::sample_result. Getting it throws
///         std::runtime_error if the kernel has a `reset`, a mid-circuit
///         measurement or a noise channel that is not a unitary mixture.
template <typename QuantumKernel, typename... Args>
  requires SampleCallValid<QuantumKernel, Args...>
async_sample_result sample_async(const sample_options &options,
                                 QuantumKernel &&kernel, Args &&...args) {
  auto &platform = cudaq::get_platform();
  auto kernelName = cudaq::getKernelName(kernel);

  return detail::runSamplingAsyncPTSBE(
      [&]() mutable { kernel(std::forward<Args>(args)...); }, platform,
      kernelName, options.shots, options.ptsbe, /*qpu_id=*/0, options.noise);
}

/// @brief Sample with PTSBE over a set of argument packs (broadcast)
///
/// For each element in the ArgumentSet, runs ptsbe::sample() and collects
/// the results. PTSBE is simulator-only so no multi-QPU distribution is used.
///
/// @param options PTSBE sample options (shots, noise, PTSBE configuration)
/// @param kernel The kernel to sample
/// @param params ArgumentSet with one vector per kernel parameter
/// @return Vector of ptsbe::sample_result, one per argument set element
template <typename QuantumKernel, typename... Args>
std::vector<sample_result> sample(const sample_options &options,
                                  QuantumKernel &&kernel,
                                  ArgumentSet<Args...> &params) {
  auto N = std::get<0>(params).size();
  std::vector<sample_result> results;
  results.reserve(N);

  for (std::size_t i = 0; i < N; i++) {
    auto result = std::apply(
        [&](auto &...vecs) { return sample(options, kernel, vecs[i]...); },
        params);
    results.push_back(std::move(result));
  }
  return results;
}

} // namespace cudaq::ptsbe
