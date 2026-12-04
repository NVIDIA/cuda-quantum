/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/noise/noise.h"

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
    if (this->probabilities[i] < 0)
      throw std::invalid_argument("probabilities must be non-negative");
    total += this->probabilities[i];
  }
  if (total > 1 + 1e-6)
    throw std::invalid_argument("probabilities sum to more than 1");
}

ProbabilityDistribution::ProbabilityDistribution(
    std::size_t support_size, std::vector<DiscreteDistribution> groups)
    : support_size(support_size), groups(std::move(groups)) {
  std::vector<bool> covered(support_size);
  for (const DiscreteDistribution &group : this->groups)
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

namespace {
/// Adds every wire of wires to set.
void insert_wires(std::unordered_set<WireId> &set, const Wires &wires) {
  for (const auto *list :
       {&wires.q_in, &wires.q_out, &wires.c_in, &wires.c_out})
    set.insert(list->begin(), list->end());
}
} // namespace

GadgetNoise::GadgetNoise(const Gadget &target,
                         std::vector<ElementaryFault> faults,
                         ProbabilityDistribution distribution)
    : StochasticPauliNoise(std::move(faults), std::move(distribution)),
      target(&target) {

  // Every wire of the realization: its boundary and its nodes' wires.
  const InstructionCircuit &realization = target.get_realization();
  std::unordered_set<WireId> wires;
  insert_wires(wires, realization.get_wires());
  for (const InstructionNode &node : realization.get_nodes())
    insert_wires(wires, node.get_wires());
  for (const ElementaryFault &fault : get_faults())
    for (const auto &[wire, pauli] : fault)
      if (!wires.count(wire))
        throw std::invalid_argument("fault on wire '" + wire +
                                    "' outside the realization");
}

namespace {
/// Each boundary wire of action, mapped to the wire bound to the same port of
/// a call; outputs take precedence for wires that pass straight through.
std::unordered_map<WireId, WireId> bind_ports(const Wires &action,
                                              const Wires &call) {
  std::unordered_map<WireId, WireId> bound;
  for (auto [from, to] : {std::make_pair(&action.q_in, &call.q_in),
                          std::make_pair(&action.c_in, &call.c_in),
                          std::make_pair(&action.q_out, &call.q_out),
                          std::make_pair(&action.c_out, &call.c_out)})
    for (std::size_t k = 0; k < from->size() && k < to->size(); ++k)
      bound[(*from)[k]] = (*to)[k];
  return bound;
}
} // namespace

InstructionSetNoiseModel::InstructionSetNoiseModel(
    const PhysicalInstructionSet &instruction_set,
    std::vector<PhysicalInstructionNoise> noise)
    : instruction_set(&instruction_set) {
  for (PhysicalInstructionNoise &entry : noise) {
    const std::string &name = entry.get_target();
    std::optional<std::size_t> index = instruction_set.index_of(name);
    if (!index)
      throw std::invalid_argument("no instruction '" + name + "'");
    std::unordered_set<WireId> ports;
    insert_wires(
        ports,
        instruction_set.get_instructions()[*index].get_action().get_wires());
    for (const ElementaryFault &fault : entry.get_faults())
      for (const auto &[wire, pauli] : fault)
        if (!ports.count(wire))
          throw std::invalid_argument("noise for '" + name + "' on wire '" +
                                      wire + "' that is not a port");
    if (!instruction_noise.emplace(*index, std::move(entry)).second)
      throw std::invalid_argument("two noise entries for '" + name + "'");
  }
}

StochasticPauliNoise
InstructionSetNoiseModel::noise(const InstructionCircuit &circuit) const {
  if (&circuit.get_instruction_set() != instruction_set)
    throw std::invalid_argument("circuit does not use the instruction set");

  std::vector<ElementaryFault> faults;
  std::vector<DiscreteDistribution> groups;
  for (const InstructionNode &node : circuit.get_nodes()) {
    auto it = instruction_noise.find(node.get_instruction());
    if (it == instruction_noise.end())
      continue;
    const PhysicalInstructionNoise &entry = it->second;
    std::unordered_map<WireId, WireId> bound =
        bind_ports(instruction_set->get_instructions()[node.get_instruction()]
                       .get_action()
                       .get_wires(),
                   node.get_wires());
    std::size_t offset = faults.size();
    for (const ElementaryFault &fault : entry.get_faults()) {
      ElementaryFault placed;
      for (const auto &[wire, pauli] : fault)
        placed.emplace_back(bound.at(wire), pauli);
      faults.push_back(std::move(placed));
    }
    for (const DiscreteDistribution &group :
         entry.get_distribution().get_groups()) {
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
