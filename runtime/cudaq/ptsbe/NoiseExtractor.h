/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "PTSBEExecutionData.h"
#include "PTSBEOptions.h"
#include "PTSSamplingStrategy.h"
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cudaq::ptsbe::detail {

/// @brief Result of noise site extraction from a circuit
struct NoiseExtractionResult {
  /// @brief Ordered list of noise sites extracted from the circuit
  /// Each entry corresponds to a gate location where noise can be applied.
  /// Order matches circuit execution order (instruction sequence).
  std::vector<NoisePoint> noise_sites;

  /// @brief Total number of instructions in the circuit
  std::size_t total_instructions;

  /// @brief Number of instructions with noise applied
  std::size_t noisy_instructions;

  /// @brief Whether all extracted sites have zero residual probability
  /// Includes sites whose residual was rounded to zero, even when
  /// channel.unitary_ops is empty.
  bool all_unitary_mixtures;
};

/// @brief Extract noise sites from a PTSBE trace.
///
/// Scans the PTSBE trace (produced by buildPTSBETrace) for Noise-type entries
/// and creates NoisePoints from them. All channels are already resolved in the
/// trace. Records each site's trace index as circuit_location and reuses
/// CUDA-Q's probabilities for unitary mixtures. For general channels, computes
/// lower bounds and residual operators once per distinct ordered list of
/// Kraus matrices in the trace.
///
/// @param ptsbeTrace PTSBE trace from buildPTSBETrace
/// @param remixing Optional search settings for reducing residual probability.
///                 By default, keep the supplied Kraus representation.
/// @return NoiseExtractionResult containing ordered noise sites and statistics
/// @throws std::runtime_error if the Kraus completeness check fails
/// @throws std::invalid_argument for invalid remixing options, malformed Kraus
///         matrices, or residual operators whose sum differs from the identity
///         beyond the allowed tolerance
[[nodiscard]] NoiseExtractionResult extractNoiseSites(
    std::span<const TraceInstruction> ptsbeTrace,
    const std::optional<KrausRemixingOptions> &remixing = std::nullopt);

} // namespace cudaq::ptsbe::detail
