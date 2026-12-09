/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/gadget/Gadget.h"
#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace cudaq::gadgets {
inline namespace v0 {
/// The block of each physical qubit of codes, in order.
static std::vector<std::size_t>
blocks_of(std::vector<std::shared_ptr<SubsystemCode>> &codes) {
  std::vector<std::size_t> blocks;
  for (std::size_t b = 0; b < codes.size(); ++b)
    blocks.insert(blocks.end(), codes[b]->get_num_qubits(), b);
  return blocks;
}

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

  // Each logical classical output is defined once, from the realization's
  // measurement bits.
  auto fail = [this](std::string message) {
    throw std::invalid_argument("gadget '" + this->name + "': " + message);
  };
  std::unordered_set<WireId> measured;
  for (InstructionNode &node : this->realization.get_nodes())
    measured.insert(node.get_wires().c_out.begin(),
                    node.get_wires().c_out.end());
  std::unordered_set<WireId> defined;
  for (auto &[bit, parity] : this->outcome_map) {
    if (std::find(logical_wires.c_out.begin(), logical_wires.c_out.end(),
                  bit) == logical_wires.c_out.end())
      fail("outcome '" + bit + "' is not a logical action output");
    if (!defined.insert(bit).second)
      fail("outcome '" + bit + "' is defined twice");
    for (OutcomeRef &ref : parity.refs)
      if (!measured.contains(ref))
        fail("outcome '" + bit + "' uses '" + ref +
             "', which the realization does not measure");
  }
  if (defined.size() != logical_wires.c_out.size())
    fail("not every logical action output is in the outcome map");

  // Each input block continues as the output block its first surviving qubit
  // reaches; validate() checks the others agree.
  std::vector<std::size_t> in_blocks = blocks_of(this->in_codes);
  std::vector<std::size_t> out_blocks = blocks_of(this->out_codes);
  traced.assign(this->in_codes.size(), std::nullopt);
  for (std::size_t q = 0; q < in_blocks.size(); ++q)
    if (std::optional<std::size_t> output = this->realization.trace(q))
      if (!traced[in_blocks[q]])
        traced[in_blocks[q]] = out_blocks[*output];
}

bool Gadget::validate() {
  std::vector<std::size_t> in_blocks = blocks_of(in_codes);
  std::vector<std::size_t> out_blocks = blocks_of(out_codes);
  for (std::size_t q = 0; q < in_blocks.size(); ++q)
    if (std::optional<std::size_t> output = realization.trace(q))
      if (traced[in_blocks[q]] != out_blocks[*output])
        return false;
  std::vector<bool> continued(out_codes.size());
  for (std::optional<std::size_t> &block : traced) {
    if (!block)
      continue;
    if (continued[*block])
      return false;
    continued[*block] = true;
  }
  return true;
}

GadgetContract::GadgetContract(std::shared_ptr<Gadget> target,
                               std::vector<ParityExpr> detectors,
                               std::vector<ParityExpr> inactive_detectors,
                               std::vector<ParityExpr> heralding_detectors,
                               std::vector<ParityExpr> output_syndromes)
    : target(std::move(target)), detectors(std::move(detectors)),
      inactive_detectors(std::move(inactive_detectors)),
      heralding_detectors(std::move(heralding_detectors)),
      output_syndromes(std::move(output_syndromes)) {
  std::size_t generators = 0;
  for (std::shared_ptr<SubsystemCode> &code : this->target->get_out_codes())
    generators += code->get_generators().size();
  if (this->output_syndromes.size() != generators)
    throw std::invalid_argument(
        "gadget '" + this->target->get_name() +
        "': " + std::to_string(this->output_syndromes.size()) +
        " output syndromes for " + std::to_string(generators) +
        " output code generators");
}

} // namespace v0
} // namespace cudaq::gadgets
