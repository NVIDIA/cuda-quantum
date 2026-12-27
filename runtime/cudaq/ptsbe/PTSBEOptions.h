/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "ShotAllocationStrategy.h"
#include <cstddef>
#include <memory>
#include <optional>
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

  /// Maximum number of unique trajectories to generate. When `nullopt`,
  /// defaults to the number of shots.
  std::optional<std::size_t> max_trajectories = std::nullopt;

  /// Custom sampling strategy. If `nullptr`, uses default strategy.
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
};

} // namespace cudaq::ptsbe
