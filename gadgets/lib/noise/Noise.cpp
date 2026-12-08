/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/noise/Noise.h"
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace cudaq::gadgets {
inline namespace v0 {

DiscreteDistribution::DiscreteDistribution(std::vector<std::size_t> support,
                                           std::vector<double> probabilities)
    : support(std::move(support)), probabilities(std::move(probabilities)) {
  if (this->probabilities.size() != this->support.size())
    throw std::invalid_argument("one probability is needed per outcome");
  double total = 0;
  for (std::size_t i = 0; i < this->support.size(); ++i) {
    if (i > 0 && this->support[i - 1] >= this->support[i])
      throw std::invalid_argument("support must be sorted without repeats");
    if (!(this->probabilities[i] >= 0 && this->probabilities[i] <= 1))
      throw std::invalid_argument("probabilities must be in [0, 1]");
    total += this->probabilities[i];
  }
  // Allow one rounding error per addition.
  if (!(total <= 1 + this->probabilities.size() *
                         std::numeric_limits<double>::epsilon()))
    throw std::invalid_argument("probabilities sum to more than 1");
}

ProbabilityDistribution::ProbabilityDistribution(
    std::size_t support_size, std::vector<DiscreteDistribution> groups)
    : support_size(support_size), groups(std::move(groups)) {
  std::vector<bool> covered(support_size);
  for (DiscreteDistribution group : this->groups)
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

StochasticPauliNoise::StochasticPauliNoise(std::vector<ElementaryFault> faults,
                                           ProbabilityDistribution distribution)
    : faults(std::move(faults)), distribution(std::move(distribution)) {
  if (this->distribution.get_support_size() != this->faults.size())
    throw std::invalid_argument(
        "the distribution's support size must be the number of faults");
}

GadgetNoise::GadgetNoise(std::shared_ptr<Gadget> target,
                         std::vector<ElementaryFault> faults,
                         ProbabilityDistribution distribution)
    : StochasticPauliNoise(std::move(faults), std::move(distribution)),
      target(std::move(target)) {

  // Every wire of the realization: its boundary and its nodes' wires.
  InstructionCircuit &realization = this->target->get_realization();
  std::vector<Wires *> all = {&realization.get_wires()};
  for (InstructionNode &node : realization.get_nodes())
    all.push_back(&node.get_wires());
  std::unordered_set<WireId> quantum, classical;
  for (Wires *wires : all) {
    quantum.insert(wires->q_in.begin(), wires->q_in.end());
    quantum.insert(wires->q_out.begin(), wires->q_out.end());
    classical.insert(wires->c_in.begin(), wires->c_in.end());
    classical.insert(wires->c_out.begin(), wires->c_out.end());
  }
  for (ElementaryFault fault : get_faults())
    for (auto &[wire, pauli] : fault) {
      if (!quantum.contains(wire) && !classical.contains(wire))
        throw std::invalid_argument("fault on wire '" + wire +
                                    "' outside the realization");
      // Classical wires only flip.
      if (classical.contains(wire) && pauli != Pauli::X)
        throw std::invalid_argument("fault on classical wire '" + wire +
                                    "' must be X");
    }
}

InstructionSetNoiseModel::InstructionSetNoiseModel(
    std::shared_ptr<PhysicalInstructionSet> instruction_set,
    std::vector<PhysicalInstructionNoise> noise)
    : instruction_set(std::move(instruction_set)) {
  for (PhysicalInstructionNoise &entry : noise) {
    std::string &name = entry.get_target();
    std::optional<std::size_t> index = this->instruction_set->index_of(name);
    if (!index)
      throw std::invalid_argument("no instruction '" + name + "'");
    // Each boundary wire's port; outputs take precedence for wires that pass
    // straight through.
    Wires &action = this->instruction_set->get_instructions()[*index]
                        .get_action()
                        .get_wires();
    std::unordered_map<WireId, Port> ports;
    for (std::vector<WireId> Wires::*list :
         {&Wires::q_in, &Wires::c_in, &Wires::q_out, &Wires::c_out})
      for (std::size_t k = 0; k < (action.*list).size(); ++k)
        ports[(action.*list)[k]] = {list, k};
    PortNoise resolved{{}, entry.get_distribution()};
    for (ElementaryFault fault : entry.get_faults()) {
      std::vector<std::pair<Port, Pauli>> &placed =
          resolved.faults.emplace_back();
      for (auto &[wire, pauli] : fault) {
        auto it = ports.find(wire);
        if (it == ports.end())
          throw std::invalid_argument("noise for '" + name + "' on wire '" +
                                      wire + "' that is not a port");
        // Classical wires only flip.
        if ((it->second.first == &Wires::c_in ||
             it->second.first == &Wires::c_out) &&
            pauli != Pauli::X)
          throw std::invalid_argument("fault on classical wire '" + wire +
                                      "' must be X");
        placed.emplace_back(it->second, pauli);
      }
    }
    if (!instruction_noise.emplace(*index, std::move(resolved)).second)
      throw std::invalid_argument("two noise entries for '" + name + "'");
  }
}

StochasticPauliNoise
InstructionSetNoiseModel::noise(InstructionCircuit &circuit) {
  if (&circuit.get_instruction_set() != instruction_set.get())
    throw std::invalid_argument("circuit does not use the instruction set");

  std::vector<ElementaryFault> faults;
  std::vector<DiscreteDistribution> groups;
  for (InstructionNode &node : circuit.get_nodes()) {
    auto it = instruction_noise.find(node.get_instruction());
    if (it == instruction_noise.end())
      continue;
    PortNoise &entry = it->second;
    Wires &call = node.get_wires();
    std::size_t offset = faults.size();
    for (auto &fault : entry.faults) {
      ElementaryFault &placed = faults.emplace_back();
      for (auto &[port, pauli] : fault)
        placed.emplace_back((call.*port.first)[port.second], pauli);
    }
    for (DiscreteDistribution group : entry.distribution.get_groups()) {
      std::vector<std::size_t> support;
      for (std::size_t outcome : group.get_support())
        support.push_back(offset + outcome);
      groups.emplace_back(std::move(support), group.get_probabilities());
    }
  }
  std::size_t size = faults.size();
  return StochasticPauliNoise(std::move(faults),
                              ProbabilityDistribution(size, std::move(groups)));
}

} // namespace v0
} // namespace cudaq::gadgets
