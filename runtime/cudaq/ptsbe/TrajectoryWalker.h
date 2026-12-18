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
#include <vector>

namespace cudaq::ptsbe::detail {

/// @brief Run `batch` through the trajectory walker and return one result for
/// each input trajectory, as `samplePTSBE` does. Needs an active
/// ExecutionContext.
std::vector<cudaq::sample_result> samplePTSBEWithWalker(const PTSBatch &batch);

} // namespace cudaq::ptsbe::detail
