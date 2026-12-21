/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "ShotAllocationStrategy.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace cudaq::ptsbe {

// Forward declaration
class PTSSamplingStrategy;

/// @brief The qubit batch options of `PTSBEOptions`, as one group.
struct QubitBatchOptions {
  std::vector<std::size_t> qubit_batch_sizes;
  std::optional<std::size_t> last_qubit_batch_size = std::nullopt;
  bool proportional = true;
  std::optional<std::size_t> shots_per_qubit_batch = std::nullopt;
  std::optional<double> last_qubit_batch_threshold = std::nullopt;
};

/// @brief Configuration options for Kraus remixing.
///
/// The search seeks an equivalent representation with a smaller residual
/// probability. The first search starts from the supplied operators.
/// Each subsequent search starts from a random unitary mixing of them.
/// Unset search limits depend on the number of qubits in the channel.
struct KrausRemixingOptions {
  /// Default (num_starts, num_steps) for single-qubit channels.
  static constexpr std::pair<std::size_t, std::size_t> single_qubit_defaults{
      8, 400};

  /// Default (num_starts, num_steps) for multi-qubit channels.
  static constexpr std::pair<std::size_t, std::size_t> multi_qubit_defaults{
      24, 1600};

  /// Maximum number of searches.
  std::optional<std::size_t> num_starts = std::nullopt;

  /// Maximum number of steps per search.
  std::optional<std::size_t> num_steps = std::nullopt;

  /// Seed for the random rotations used by the search.
  std::uint64_t seed = 1;

  /// Rotation step size at the beginning of each search.
  double initial_step = 1.0;

  /// Multiply the step size by this factor in (0, 1] after a rejected proposal.
  double step_decay = 0.99;

  /// Smallest allowed step size. Must be positive and at most initial_step.
  double min_step = 0.02;

  /// Minimum divisor when normalizing the random Hermitian matrix by its
  /// spectral norm. Must be positive.
  double normalization_floor = 1e-12;

  /// @brief Check the step sizes, decay factor, and rotation normalization.
  /// Zero starts or steps are valid because they simply skip the corresponding
  /// search loop.
  [[nodiscard]] bool valid() const noexcept {
    // Keep rotation steps positive and finite. A minimum above the initial
    // step would increase the step after the first rejected proposal.
    const bool validSteps =
        min_step > 0 && min_step <= initial_step && std::isfinite(initial_step);

    // A rejected proposal may shrink the step or leave it unchanged.
    const bool validDecay = step_decay > 0 && step_decay <= 1;

    // A finite, positive floor keeps the divisor nonzero even when the
    // random Hermitian matrix has zero norm.
    const bool validFloor =
        normalization_floor > 0 && std::isfinite(normalization_floor);
    return validSteps && validDecay && validFloor;
  }
};

/// @brief Configuration options for PTSBE execution.
///
/// Controls whether PTSBEExecutionData output is produced and which sampling
/// strategy to use.
///
/// The return_execution_data flag controls production of the full
/// PTSBEExecutionData, which bundles circuit instructions, trajectory
/// specifications, and per-trajectory measurement outcomes as a single unit.
///
struct PTSBEOptions {
  /// Produce PTSBEExecutionData (instructions + trajectories + measurement
  /// counts) in the sample result. Default false to avoid overhead when not
  /// needed.
  bool return_execution_data = false;

  /// Populate per-shot sequential bitstring data on the result. When false
  /// (default), only aggregated counts are produced.
  bool include_sequential_data = false;

  /// List every measurement in the order it happened, as in `cudaq::sample`,
  /// instead of one bit per measured qubit by qubit index. Also populates the
  /// sequential data. Required for a mid-circuit measurement. Default false.
  bool explicit_measurements = false;

  /// Maximum number of unique trajectories to generate. When `nullopt`,
  /// defaults to the number of shots.
  std::optional<std::size_t> max_trajectories = std::nullopt;

  /// Custom sampling strategy. If `nullptr`, uses default strategy. Of the
  /// built-in strategies, only `ProbabilisticSamplingStrategy` (the default)
  /// supports a noise channel that is not a unitary mixture.
  std::shared_ptr<PTSSamplingStrategy> strategy = nullptr;

  /// Strategy for allocating shots across trajectories.
  /// Defaults to PROPORTIONAL.
  ShotAllocationStrategy shot_allocation{};

  /// Number of qubits sampled at a time (`tensornet` only). The last entry
  /// repeats. When empty (default), the backend chooses: `tensornet` uses
  /// batches of 12 for trajectories with few shots, from 22 measured qubits.
  /// A single 0 turns the batches off.
  std::vector<std::size_t> qubit_batch_sizes;

  /// Size of the last batch of qubits. Needs `qubit_batch_sizes`.
  std::optional<std::size_t> last_qubit_batch_size = std::nullopt;

  /// When false (`tensornet` only), sample outcomes for data generation
  /// instead of counts that follow the circuit's statistics.
  bool proportional = true;

  /// Draws per batch of qubits, for each distinct outcome of the batches
  /// before it, when `proportional` is false. Above 1, the run time can grow
  /// by up to this factor with every batch. Default 1.
  std::optional<std::size_t> shots_per_qubit_batch = std::nullopt;

  /// When set, the last batch gives every outcome whose probability within
  /// the batch is above it, instead of draws. Needs `proportional` false.
  std::optional<double> last_qubit_batch_threshold = std::nullopt;

  /// Set to KrausRemixingOptions{} to enable the search with default settings.
  /// Remixing is off by default because it can change trajectory probabilities
  /// and proportional shot allocations even though it preserves the channel.
  std::optional<KrausRemixingOptions> kraus_remixing = std::nullopt;
};

} // namespace cudaq::ptsbe
