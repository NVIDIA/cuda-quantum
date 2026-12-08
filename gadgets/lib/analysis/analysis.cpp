/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/analysis/analysis.h"

#include <stdexcept>

namespace cudaq::gadgets {
inline namespace v0 {

VerificationReport verify(const Gadget &) {
  // TODO: Implement verification.
  throw std::runtime_error("verify is not implemented");
}

EDEM get_edem(const Gadget &, const GadgetContract &, const NoiseModel &) {
  // TODO: Implement EDEM generation.
  throw std::runtime_error("get_edem is not implemented");
}

} // namespace v0
} // namespace cudaq::gadgets
