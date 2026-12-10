/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/gadget/gadget.h"
#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace cudaq::gadgets {
inline namespace v0 {
/// The block of each physical qubit of codes, in order.
static std::vector<std::size_t>
blocks_of(const std::vector<std::shared_ptr<subsystem_code>> &codes) {
  std::vector<std::size_t> blocks;
  for (std::size_t b = 0; b < codes.size(); ++b)
    blocks.insert(blocks.end(), codes[b]->get_num_qubits(), b);
  return blocks;
}

/// Total physical (or logical) qubits of codes.
static std::size_t
count_qubits(const std::vector<std::shared_ptr<subsystem_code>> &codes,
             bool logical) {
  std::size_t total = 0;
  for (auto &code : codes)
    total += logical ? code->get_logicals().size() : code->get_num_qubits();
  return total;
}

gadget::gadget(const std::string &name,
               const std::vector<std::shared_ptr<subsystem_code>> &in_codes,
               const std::vector<std::shared_ptr<subsystem_code>> &out_codes,
               const semantic_circuit &logical_action,
               const instruction_circuit &realization,
               const outcome_map &outcome_map)
    : name(name), in_codes(in_codes), out_codes(out_codes),
      logical_action(logical_action), realization(realization),
      outcomes(outcome_map) {
  auto check_codes =
      [this](const std::vector<std::shared_ptr<subsystem_code>> &codes,
             const char *side) {
        for (std::size_t i = 0; i < codes.size(); ++i)
          non_null(codes[i], "gadget '" + this->name + "': " + side + " code " +
                                 std::to_string(i));
      };
  check_codes(this->in_codes, "input");
  check_codes(this->out_codes, "output");
  auto check_matches = [this](std::size_t wires, std::size_t qubits,
                              const char *what) {
    if (wires != qubits)
      throw std::invalid_argument("gadget '" + this->name + "': " + what +
                                  " do not match the codes");
  };
  auto &physical_wires = this->realization.get_wires();
  auto &logical_wires = this->logical_action.get_wires();
  check_matches(physical_wires.qubit_inputs.size(),
                count_qubits(this->in_codes, false), "realization inputs");
  check_matches(physical_wires.qubit_outputs.size(),
                count_qubits(this->out_codes, false), "realization outputs");
  check_matches(logical_wires.qubit_inputs.size(),
                count_qubits(this->in_codes, true), "logical action inputs");
  check_matches(logical_wires.qubit_outputs.size(),
                count_qubits(this->out_codes, true), "logical action outputs");

  // Each logical classical output is defined once, from the realization's
  // measurement bits.
  auto throw_invalid = [this](std::string message) {
    throw std::invalid_argument("gadget '" + this->name + "': " + message);
  };
  std::unordered_set<wire_id> measured;
  for (auto &node : this->realization.get_nodes())
    measured.insert(node.get_wires().bit_outputs.begin(),
                    node.get_wires().bit_outputs.end());
  std::unordered_set<wire_id> defined;
  for (auto &[bit, parity] : outcomes) {
    if (std::find(logical_wires.bit_outputs.begin(),
                  logical_wires.bit_outputs.end(),
                  bit) == logical_wires.bit_outputs.end())
      throw_invalid("outcome '" + bit + "' is not a logical action output");
    if (!defined.insert(bit).second)
      throw_invalid("outcome '" + bit + "' is defined twice");
    for (outcome_ref &ref : parity.refs)
      if (!measured.contains(ref))
        throw_invalid("outcome '" + bit + "' uses '" + ref +
                      "', which the realization does not measure");
  }
  if (defined.size() != logical_wires.bit_outputs.size())
    throw_invalid("not every logical action output is in the outcome map");

  // Each input block continues as the output block its first surviving qubit
  // reaches; check_legal() checks the others agree.
  std::vector<std::size_t> in_blocks = blocks_of(this->in_codes);
  std::vector<std::size_t> out_blocks = blocks_of(this->out_codes);
  traced.assign(this->in_codes.size(), std::nullopt);
  for (std::size_t q = 0; q < in_blocks.size(); ++q)
    if (std::optional<std::size_t> output = this->realization.trace(q))
      if (!traced[in_blocks[q]])
        traced[in_blocks[q]] = out_blocks[*output];
}

bool gadget::check_legal() const {
  std::vector<std::size_t> in_blocks = blocks_of(in_codes);
  std::vector<std::size_t> out_blocks = blocks_of(out_codes);
  for (std::size_t q = 0; q < in_blocks.size(); ++q)
    if (std::optional<std::size_t> output = realization.trace(q))
      if (traced[in_blocks[q]] != out_blocks[*output])
        return false;
  std::vector<bool> continued(out_codes.size());
  for (auto &block : traced) {
    if (!block)
      continue;
    if (continued[*block])
      return false;
    continued[*block] = true;
  }
  return true;
}

bool gadget_contract::check_legal() const {
  if (!target)
    return false;
  std::size_t generators = 0;
  for (auto &code : target->get_out_codes())
    generators += code->get_generators().size();
  return output_syndromes.size() == generators;
}

} // namespace v0
} // namespace cudaq::gadgets
