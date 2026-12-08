/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/gadget/Gadget.h"
#include <stdexcept>
#include <utility>

namespace cudaq::gadgets {
inline namespace v0 {

Gadget::Gadget(std::string name,
               std::vector<std::shared_ptr<SubsystemCode>> in_codes,
               std::vector<std::shared_ptr<SubsystemCode>> out_codes,
               SemanticCircuit logical_action, InstructionCircuit realization,
               OutcomeMap outcome_map)
    : name(std::move(name)), in_codes(std::move(in_codes)),
      out_codes(std::move(out_codes)),
      logical_action(std::move(logical_action)),
      realization(std::move(realization)), outcome_map(std::move(outcome_map)) {
  // Total physical (or logical) qubits of codes.
  auto qubits = [](std::vector<std::shared_ptr<SubsystemCode>> codes,
                   bool logical) {
    std::size_t total = 0;
    for (std::shared_ptr<SubsystemCode> &code : codes)
      total += logical ? code->get_logicals().size() : code->get_num_qubits();
    return total;
  };
  auto check = [this](std::size_t wires, std::size_t qubits, const char *what) {
    if (wires != qubits)
      throw std::invalid_argument("gadget '" + this->name + "': " + what +
                                  " do not match the codes");
  };
  Wires &physical_wires = this->realization.get_wires();
  Wires &logical_wires = this->logical_action.get_wires();
  check(physical_wires.q_in.size(), qubits(this->in_codes, false),
        "realization inputs");
  check(physical_wires.q_out.size(), qubits(this->out_codes, false),
        "realization outputs");
  check(logical_wires.q_in.size(), qubits(this->in_codes, true),
        "logical action inputs");
  check(logical_wires.q_out.size(), qubits(this->out_codes, true),
        "logical action outputs");
}

} // namespace v0
} // namespace cudaq::gadgets
