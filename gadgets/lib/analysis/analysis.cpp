/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/analysis/analysis.h"
#include <stdexcept>

namespace cudaq::gadgets {
inline namespace v0 {

verification_report verify(const gadget &) {
  // TODO: Implement verification.
  throw std::runtime_error("verify is not implemented");
}

EDEM get_edem(const gadget &, const gadget_contract &,
              const noise_model<instruction_circuit> &) {
  // TODO: Implement EDEM generation.
  throw std::runtime_error("get_edem is not implemented");
}

} // namespace v0
} // namespace cudaq::gadgets
