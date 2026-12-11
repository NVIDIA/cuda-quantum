/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/gadget/gadget.h"
#include "../internal.h"
#include <set>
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

/// Throws std::invalid_argument unless each code is set.
static void
check_codes(const std::vector<std::shared_ptr<subsystem_code>> &codes,
            const std::string &what) {
  for (std::size_t i = 0; i < codes.size(); ++i)
    non_null(codes[i], what + " code " + std::to_string(i));
}

/// Throws std::invalid_argument unless a wire count matches the codes' qubit
/// count; what names the wires.
static void check_matches(std::size_t wires, std::size_t qubits,
                          const std::string &what) {
  if (wires != qubits)
    throw std::invalid_argument(what + " do not match the codes");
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
  std::string where = "gadget '" + this->name + "': ";
  check_codes(this->in_codes, where + "input");
  check_codes(this->out_codes, where + "output");
  auto &physical_wires = this->realization.get_wires();
  auto &logical_wires = this->logical_action.get_wires();
  check_matches(physical_wires.qubit_inputs.size(),
                count_qubits(this->in_codes, false),
                where + "realization inputs");
  check_matches(physical_wires.qubit_outputs.size(),
                count_qubits(this->out_codes, false),
                where + "realization outputs");
  check_matches(logical_wires.qubit_inputs.size(),
                count_qubits(this->in_codes, true),
                where + "logical action inputs");
  check_matches(logical_wires.qubit_outputs.size(),
                count_qubits(this->out_codes, true),
                where + "logical action outputs");
  if (physical_wires.bit_inputs.size() != logical_wires.bit_inputs.size())
    throw std::invalid_argument(
        where + "realization and logical action classical inputs differ");

  // One parity per logical classical output, from the gadget's outcomes.
  for (auto &node : this->realization.get_nodes())
    measured.insert(node.get_wires().bit_outputs.begin(),
                    node.get_wires().bit_outputs.end());
  if (outcomes.size() != logical_wires.bit_outputs.size())
    throw std::invalid_argument(
        where + "the outcome map does not match the logical action outputs");
  for (std::size_t i = 0; i < outcomes.size(); ++i)
    if (!has_outcomes(outcomes[i]))
      throw std::invalid_argument(
          where + "outcome " + std::to_string(i) +
          " repeats an outcome, or uses an unmeasured bit or a virtual outcome "
          "with no generator");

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

bool gadget::has_outcomes(const extended_outcome_parity &parity) const {
  std::unordered_set<wire_id> bits;
  for (auto &outcome : parity.realization_outcomes)
    if (!measured.contains(outcome) || !bits.insert(outcome).second)
      return false;
  std::set<virtual_outcome> generators;
  for (auto &outcome : parity.virtual_outcomes) {
    auto &[code, generator] = outcome;
    if (code >= in_codes.size() ||
        generator >= in_codes[code]->get_generators().size() ||
        !generators.insert(outcome).second)
      return false;
  }
  return true;
}

bool gadget::check_legal() const {
  if (!logical_action.check_legal() || !realization.check_legal())
    return false;
  for (auto *codes : {&in_codes, &out_codes})
    for (auto &code : *codes)
      if (!code->check_legal())
        return false;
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

gadget_circuit::gadget_circuit(const gadget_signature &signature,
                               const wires &wires,
                               std::vector<gadget_node> &&nodes)
    : circuit(signature.to_signature(), wires, std::move(nodes)),
      gadget_sig(signature) {
  check_codes(gadget_sig.in_codes, "gadget circuit: input");
  check_codes(gadget_sig.out_codes, "gadget circuit: output");
}

gadget_node::gadget_node(const std::shared_ptr<gadget> &gadget,
                         const wires &wires)
    : node(wires, non_null(gadget, "gadget")->get_signature()), callee(gadget) {
}

bool gadget_circuit::check_legal() const {
  return circuit::check_legal() &&
         qubit_labels_agree(
             gadget_sig.in_codes,
             [](auto &node) -> auto & {
               return node.get_gadget().get_in_codes();
             },
             [](auto &node) -> auto & {
               return node.get_gadget().get_out_codes();
             },
             gadget_sig.out_codes);
}

bool gadget_contract::check_legal() const {
  if (!target || !target->check_legal())
    return false;
  std::size_t generators = 0;
  for (auto &code : target->get_out_codes())
    generators += code->get_generators().size();
  if (output_syndromes.size() != generators)
    return false;
  for (auto *exprs : {&detectors, &output_syndromes, &inactive_detectors,
                      &heralding_detectors})
    for (auto &expr : *exprs)
      if (!target->has_outcomes(expr))
        return false;
  return true;
}

} // namespace v0
} // namespace cudaq::gadgets
