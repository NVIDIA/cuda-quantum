/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/noise/noise.h"
#include "../internal.h"
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace cudaq::gadgets {
inline namespace v0 {

discrete_distribution::discrete_distribution(
    const std::vector<std::size_t> &support,
    const std::vector<double> &probabilities)
    : support(support), probabilities(probabilities) {
  if (this->probabilities.size() != this->support.size())
    throw std::invalid_argument("one probability is needed per outcome");
  for (std::size_t i = 1; i < this->support.size(); ++i)
    if (this->support[i - 1] >= this->support[i])
      throw std::invalid_argument("support must be sorted without repeats");
}

bool discrete_distribution::check_legal() const {
  double total = 0;
  for (double probability : probabilities) {
    if (!(probability >= 0 && probability <= 1))
      return false;
    total += probability;
  }
  // Allow one rounding error per addition.
  return total <=
         1 + probabilities.size() * std::numeric_limits<double>::epsilon();
}

probability_distribution::probability_distribution(
    std::size_t support_size, const std::vector<discrete_distribution> &groups)
    : support_size(support_size), groups(groups) {
  std::vector<bool> covered(support_size);
  for (auto &group : this->groups)
    for (std::size_t outcome : group.get_support()) {
      if (outcome >= support_size)
        throw std::invalid_argument("outcome " + std::to_string(outcome) +
                                    " is outside the support");
      if (covered[outcome])
        throw std::invalid_argument("outcome " + std::to_string(outcome) +
                                    " is in two groups");
      covered[outcome] = true;
    }
  for (std::size_t outcome = 0; outcome < support_size; ++outcome)
    if (!covered[outcome])
      throw std::invalid_argument("outcome " + std::to_string(outcome) +
                                  " is in no group");
}

stochastic_pauli_noise::stochastic_pauli_noise(
    const std::vector<elementary_fault> &faults,
    const probability_distribution &distribution)
    : faults(faults), distribution(distribution) {
  if (this->distribution.get_support_size() != this->faults.size())
    throw std::invalid_argument(
        "the distribution's support size must be the number of faults");
}

/// The wires of realization's boundary and nodes, from the given lists.
static std::unordered_set<wire_id>
collect_realization_wires(const instruction_circuit &realization,
                          std::vector<std::vector<wire_id> wires::*> lists) {
  std::vector<const wires *> all = {&realization.get_wires()};
  for (auto &node : realization.get_nodes())
    all.push_back(&node.get_wires());
  std::unordered_set<wire_id> collected;
  for (auto *node_wires : all)
    for (std::vector<wire_id> wires::*list : lists)
      collected.insert((node_wires->*list).begin(), (node_wires->*list).end());
  return collected;
}

gadget_noise::gadget_noise(const std::shared_ptr<gadget> &target,
                           const std::vector<elementary_fault> &faults,
                           const probability_distribution &distribution)
    : stochastic_pauli_noise(faults, distribution),
      target(non_null(target, "noise target")) {
  std::unordered_set<wire_id> realization_wires =
      collect_realization_wires(this->target->get_realization(),
                                {&wires::qubit_inputs, &wires::qubit_outputs,
                                 &wires::bit_inputs, &wires::bit_outputs});
  for (auto &fault : get_faults())
    for (auto &[wire, pauli] : fault)
      if (!realization_wires.contains(wire))
        throw std::invalid_argument("fault on wire '" + to_string(wire) +
                                    "' outside the realization");
}

bool gadget_noise::check_legal() const {
  // Classical wires only flip.
  std::unordered_set<wire_id> classical = collect_realization_wires(
      target->get_realization(), {&wires::bit_inputs, &wires::bit_outputs});
  for (auto &fault : get_faults())
    for (auto &[wire, pauli] : fault)
      if (classical.contains(wire) && pauli != pauli::X)
        return false;
  return stochastic_pauli_noise::check_legal();
}

instruction_set_noise_model::instruction_set_noise_model(
    const std::shared_ptr<physical_instruction_set> &instruction_set,
    const std::vector<physical_instruction_noise> &noise)
    : instruction_set(non_null(instruction_set, "instruction set")) {
  for (auto &entry : noise) {
    auto &name = entry.get_target();
    auto *instruction = this->instruction_set->find(name);
    if (!instruction)
      throw std::invalid_argument("no instruction '" + name + "'");
    // Each boundary wire's port; outputs take precedence for wires that pass
    // straight through.
    auto &action = instruction->get_action().get_wires();
    std::unordered_map<wire_id, port> ports;
    for (std::vector<wire_id> wires::*list :
         {&wires::qubit_inputs, &wires::bit_inputs, &wires::qubit_outputs,
          &wires::bit_outputs})
      for (std::size_t k = 0; k < (action.*list).size(); ++k)
        ports[(action.*list)[k]] = {list, k};
    port_noise resolved{{}, entry.get_distribution()};
    for (auto &fault : entry.get_faults()) {
      std::vector<std::pair<port, pauli>> &placed =
          resolved.faults.emplace_back();
      for (auto &[wire, pauli] : fault) {
        auto it = ports.find(wire);
        if (it == ports.end())
          throw std::invalid_argument("noise for '" + name + "' on wire '" +
                                      to_string(wire) + "' that is not a port");
        placed.emplace_back(it->second, pauli);
      }
    }
    if (!instruction_noise.emplace(name, std::move(resolved)).second)
      throw std::invalid_argument("two noise entries for '" + name + "'");
  }
}

bool instruction_set_noise_model::check_legal() const {
  for (auto &[name, entry] : instruction_noise) {
    for (auto &fault : entry.faults)
      for (auto &[port, pauli] : fault)
        // Classical ports only flip.
        if ((port.first == &wires::bit_inputs ||
             port.first == &wires::bit_outputs) &&
            pauli != pauli::X)
          return false;
    if (!entry.distribution.check_legal())
      return false;
  }
  return true;
}

stochastic_pauli_noise
instruction_set_noise_model::noise(const instruction_circuit &circuit) const {
  if (&circuit.get_instruction_set() != instruction_set.get())
    throw std::invalid_argument("circuit does not use the instruction set");

  std::vector<elementary_fault> faults;
  std::vector<discrete_distribution> groups;
  for (auto &node : circuit.get_nodes()) {
    auto it = instruction_noise.find(node.get_instruction());
    if (it == instruction_noise.end())
      continue;
    auto &entry = it->second;
    auto &call = node.get_wires();
    std::size_t offset = faults.size();
    for (auto &fault : entry.faults) {
      elementary_fault &placed = faults.emplace_back();
      for (auto &[port, pauli] : fault)
        placed.emplace_back((call.*port.first)[port.second], pauli);
    }
    for (auto &group : entry.distribution.get_groups()) {
      std::vector<std::size_t> support;
      for (std::size_t outcome : group.get_support())
        support.push_back(offset + outcome);
      groups.emplace_back(support, group.get_probabilities());
    }
  }
  std::size_t size = faults.size();
  return stochastic_pauli_noise(faults, probability_distribution(size, groups));
}

} // namespace v0
} // namespace cudaq::gadgets
