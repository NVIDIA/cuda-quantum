/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/edem/owned.hpp"
#include "cudaq/gadgets/gadget/gadget.h"
#include "cudaq/gadgets/noise/noise.h"

namespace cudaq::gadgets {
inline namespace v0 {

using EDEM = cudaq::edem::PackedEDEM;

enum class verification_result : std::uint32_t { True, False, Unknown };

/// A verification result, with an optional message explaining a False or
/// Unknown result.
class verification_report {
public:
  explicit verification_report(
      verification_result result,
      std::optional<std::string> message = std::nullopt)
      : result(result), message(std::move(message)) {}

  verification_result get_result() const { return result; }
  const std::optional<std::string> &get_message() const { return message; }

private:
  verification_result result;
  std::optional<std::string> message;
};

/// Checks the fault-free realization against the logical action.
verification_report verify(const gadget &gadget);

/// The gadget's EDEM under noise, with detectors and output syndromes from
/// contract.
EDEM get_edem(const gadget &gadget, const gadget_contract &contract,
              const noise_model<instruction_circuit> &noise);

} // namespace v0
} // namespace cudaq::gadgets
