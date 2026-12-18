/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "KrausTrajectory.h"
#include "PTSBEExecutionData.h"
#include "PTSBEOptions.h"
#include "PTSBESampleResult.h"
#include "common/ExecutionContext.h"
#include "cudaq/ptsbe/policy.h"
#include "cudaq/qis/execution_manager.h"
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace cudaq::ptsbe {

/// @brief Batch specification for PTSBE execution
struct PTSBatch {
  /// @brief PTSBE instruction sequence (Gate, Noise, Measurement interleaved
  /// with resolved channels). Built by buildPTSBETrace from the raw kernel
  /// trace and noise model. All downstream execution code works from this.
  PTSBETrace trace;

  /// @brief Sampled noise trajectories
  std::vector<cudaq::KrausTrajectory> trajectories;

  /// @brief Qubits to measure at circuit end (used directly by the fast path
  /// and by the trajectory walker when there are no mid-circuit measurements).
  std::vector<std::size_t> measureQubits;

  /// @brief Populate per-shot sequential bitstring data on the result. When
  /// false (default), only aggregated counts are produced.
  bool includeSequentialData = false;

  /// @brief Options for sampling the qubits in batches
  QubitBatchOptions qubitBatchOptions;

  /// @brief If set and not `proportional`, the simulator stores the
  /// probability of each outcome here, one map for each trajectory.
  std::vector<std::unordered_map<std::string, double>> *outcomeProbabilities =
      nullptr;

  /// @brief For gate-attached noise on controlled gates, maps the Noise entry's
  /// trace index to the number of trailing control qubits in `targets`.
  /// Used by the trajectory walker to restore `[controls..., targets...]` MSB
  /// order for `WalkerSimulator`.
  std::unordered_map<std::size_t, std::size_t> gateNoiseControlCounts;

  /// @brief Calculate total shots across all trajectories
  std::size_t totalShots() const;
};

} // namespace cudaq::ptsbe

namespace cudaq::ptsbe::detail {

/// @brief Largest number of qubits that one batch can hold.
inline constexpr std::size_t maxQubitBatchSize = 30;

/// @brief Split `numQubits` qubits into batches.
///
/// The last entry of `batchSizes` repeats. If set, `lastBatchSize` is the
/// size of the last batch.
///
/// @throws std::invalid_argument if `batchSizes` is empty or a size is 0
std::vector<std::size_t>
splitQubitBatches(std::size_t numQubits,
                  const std::vector<std::size_t> &batchSizes,
                  std::optional<std::size_t> lastBatchSize = std::nullopt);

/// @brief Aggregate per-trajectory sample results into a single result
cudaq::sample_result
aggregateResults(const std::vector<cudaq::sample_result> &results);

/// @brief Execute PTSBE batch on current simulator
///
/// Handles runtime precision and custom simulator dispatch:
/// 1. Uses isSinglePrecision() to determine float vs double
/// 2. Checks BatchSimulator interface for custom simulator implementations
/// 3. Falls back to samplePTSBEGeneric if no custom implementation
///
/// Caller must have set up ExecutionContext and allocated qubits
/// on the simulator before calling this function.
///
/// @param batch PTSBatch with trace, trajectories, measureQubits, and
///        includeSequentialData flag
/// @return Per-trajectory sample results
/// @throws std::runtime_error if simulator cast fails or contract violated
std::vector<cudaq::sample_result> samplePTSBE(const PTSBatch &batch);

/// @brief Return true if `trace` needs the trajectory walker (`reset`,
/// mid-circuit measurement, or a non-unitary-mixture noise channel).
bool needsTrajectoryWalker(std::span<const TraceInstruction> trace);

/// @brief Run `batch` through the trajectory walker. Replaces
/// `batch.trajectories` with the resolved trajectories and returns one result
/// for each. Needs an active ExecutionContext.
std::vector<cudaq::sample_result>
runTrajectoryWalker(PTSBatch &batch, std::size_t shots,
                    const PTSBEOptions &options);

/// @brief Finalize a PTSBE execution for the given policy
///
/// @param policy Policy for the PTSBE execution
/// @return Aggregated sample result
/// @throws std::runtime_error if the policy has no batch and the active
///         context is not trace-capturing
ptsbe::sample_result finalizePTSBE(const cudaq::ptsbe::sample_policy &policy);

/// @brief Run `fn` inside a PTSBE ExecutionContext under `policy`.
template <typename Fn>
inline std::vector<cudaq::sample_result>
executeWithPTSBEPolicy(const cudaq::ptsbe::sample_policy &policy,
                       std::size_t shots, Fn &&fn) {
  cudaq::ExecutionContext ctx(cudaq::ptsbe::sample_policy::name, shots);
  ctx.kernelName = policy.kernelName;

  std::vector<cudaq::sample_result> perTrajectoryResults;
  cudaq::detail::with_policy_and_ctx(policy, ctx, [&] {
    cudaq::ExecutionManager::with_default_em(
        policy, [&] { perTrajectoryResults = fn(); });
  });
  return perTrajectoryResults;
}

/// @brief Execute a batch through the standard policy machinery
///
/// @param policy Sampling inputs (kernel name, options, noise model)
/// @param batch The pre-built batch to replay (trace + trajectories + measure
///        qubits)
/// @return Per-trajectory sample results
inline std::vector<cudaq::sample_result>
executeBatch(const cudaq::ptsbe::sample_policy &policy, const PTSBatch &batch) {
  return executeWithPTSBEPolicy(policy, batch.totalShots(),
                                [&] { return samplePTSBE(batch); });
}

/// @brief Execute PTSBE with full life-cycle management (registry-based)
///
/// Convenience wrapper over executeBatch for callers that only need the
/// per-trajectory results.
///
/// @param batch PTSBE specification (includes includeSequentialData flag)
/// @return Per-trajectory sample results
/// @throws std::runtime_error if simulator cast fails or gate conversion fails
inline std::vector<cudaq::sample_result>
samplePTSBEWithLifecycle(const PTSBatch &batch) {
  cudaq::ptsbe::sample_policy policy;
  policy.shots = batch.totalShots();
  return executeBatch(policy, batch);
}

} // namespace cudaq::ptsbe::detail
