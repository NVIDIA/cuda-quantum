/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

// What a lowering handler needs to know to schedule
// `clifford-t-optimization-pipeline` and `clifford-t-synthesis-pipeline`.

#include <array>
#include <span>
#include <string>

namespace cudaq::opt {

/// The rotations that `clifford-t-optimization-pipeline` synthesizes to
/// Clifford+T gates, when they are uncontrolled and have constant angles.
inline constexpr std::array<std::string, 4> cliffordTRotations = {"r1", "rx",
                                                                  "ry", "rz"};

/// Whether `clifford-t-synthesis-pipeline` approximates rotations for a target
/// with \p basis. It does unless the basis contains `u3` or if an exact
/// decomposition from rotations to the basis is known. An empty basis always
/// synthesizes. A stage that approximates needs constant angles, so it needs
/// the kernel's argument values.
bool needsCliffordTSynthesis(std::span<const std::string> basis);

} // namespace cudaq::opt
