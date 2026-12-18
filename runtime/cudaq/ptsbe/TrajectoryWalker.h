/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file TrajectoryWalker.h
/// @brief Internal trajectory-walking execution engine for generalized PTSBE.
///
/// Resolves residual Kraus tokens, mid-circuit measurements and `reset`
/// instructions on top of `WalkerSimulator` and optional `WalkerSnapshots`.

#pragma once

#include "PTSBESampler.h"
#include <cstddef>
#include <vector>

namespace cudaq::ptsbe::detail {

/// @brief Execute `batch` through the trajectory walker for `runSamplingPTSBE`.
///
/// Replaces `batch.trajectories` with the deduplicated resolved trajectories
/// (populating `measurement_outcomes`, `branch_probabilities`,
/// `estimated_probability`, `multiplicity`, `weight` and `num_shots`) and
/// returns one `sample_result` per resolved trajectory.
///
/// Caller must have an active ExecutionContext.
std::vector<cudaq::sample_result>
runTrajectoryWalker(PTSBatch &batch, std::size_t shots,
                    const PTSBEOptions &options);

/// @brief Execute a pre-built `PTSBatch` through the trajectory walker while
/// preserving the 1-to-1 per-input-trajectory return contract of
/// `samplePTSBE(const PTSBatch &)`.
///
/// Caller must have an active ExecutionContext.
std::vector<cudaq::sample_result> samplePTSBEWithWalker(const PTSBatch &batch);

} // namespace cudaq::ptsbe::detail
