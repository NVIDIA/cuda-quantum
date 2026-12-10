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

DiscreteDistribution::DiscreteDistribution(
    const std::vector<std::size_t> &support,
    const std::vector<double> &probabilities)
    : support(support), probabilities(probabilities) {
  if (this->probabilities.size() != this->support.size())
    throw std::invalid_argument("one probability is needed per outcome");
  for (std::size_t i = 1; i < this->support.size(); ++i)
    if (this->support[i - 1] >= this->support[i])
      throw std::invalid_argument("support must be sorted without repeats");
}

bool DiscreteDistribution::validate() const {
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

ProbabilityDistribution::ProbabilityDistribution(
    std::size_t supportSize, const std::vector<DiscreteDistribution> &groups)
    : supportSize(supportSize), groups(groups) {
  std::vector<bool> covered(supportSize);
  for (DiscreteDistribution group : this->groups)
    for (std::size_t outcome : group.getSupport()) {
      if (outcome >= supportSize)
        throw std::invalid_argument("outcome " + std::to_string(outcome) +
                                    " is outside the support");
      if (covered[outcome])
        throw std::invalid_argument("outcome " + std::to_string(outcome) +
                                    " is in two groups");
      covered[outcome] = true;
    }
  for (std::size_t outcome = 0; outcome < supportSize; ++outcome)
    if (!covered[outcome])
      throw std::invalid_argument("outcome " + std::to_string(outcome) +
                                  " is in no group");
}

StochasticPauliNoise::StochasticPauliNoise(
    const std::vector<ElementaryFault> &faults,
    const ProbabilityDistribution &distribution)
    : faults(faults), distribution(distribution) {
  if (this->distribution.getSupportSize() != this->faults.size())
    throw std::invalid_argument(
        "the distribution's support size must be the number of faults");
}

/// The wires of realization's boundary and nodes, from the given lists.
static std::unordered_set<WireId>
realizationWires(const InstructionCircuit &realization,
                 std::vector<std::vector<WireId> Wires::*> lists) {
  std::vector<const Wires *> all = {&realization.getWires()};
  for (auto &node : realization.getNodes())
    all.push_back(&node.getWires());
  std::unordered_set<WireId> wires;
  for (auto *nodeWires : all)
    for (std::vector<WireId> Wires::*list : lists)
      wires.insert((nodeWires->*list).begin(), (nodeWires->*list).end());
  return wires;
}

GadgetNoise::GadgetNoise(const std::shared_ptr<Gadget> &target,
                         const std::vector<ElementaryFault> &faults,
                         const ProbabilityDistribution &distribution)
    : StochasticPauliNoise(faults, distribution),
      target(nonNull(target, "noise target")) {
  std::unordered_set<WireId> wires =
      realizationWires(this->target->getRealization(),
                       {&Wires::qIn, &Wires::qOut, &Wires::cIn, &Wires::cOut});
  for (auto &fault : getFaults())
    for (auto &[wire, pauli] : fault)
      if (!wires.contains(wire))
        throw std::invalid_argument("fault on wire '" + wire +
                                    "' outside the realization");
}

bool GadgetNoise::validate() const {
  // Classical wires only flip.
  std::unordered_set<WireId> classical =
      realizationWires(target->getRealization(), {&Wires::cIn, &Wires::cOut});
  for (auto &fault : getFaults())
    for (auto &[wire, pauli] : fault)
      if (classical.contains(wire) && pauli != Pauli::X)
        return false;
  return StochasticPauliNoise::validate();
}

InstructionSetNoiseModel::InstructionSetNoiseModel(
    const std::shared_ptr<PhysicalInstructionSet> &instructionSet,
    const std::vector<PhysicalInstructionNoise> &noise)
    : instructionSet(nonNull(instructionSet, "instruction set")) {
  for (auto &entry : noise) {
    auto &name = entry.getTarget();
    auto *instruction = this->instructionSet->find(name);
    if (!instruction)
      throw std::invalid_argument("no instruction '" + name + "'");
    // Each boundary wire's port; outputs take precedence for wires that pass
    // straight through.
    auto &action = instruction->getAction().getWires();
    std::unordered_map<WireId, Port> ports;
    for (std::vector<WireId> Wires::*list :
         {&Wires::qIn, &Wires::cIn, &Wires::qOut, &Wires::cOut})
      for (std::size_t k = 0; k < (action.*list).size(); ++k)
        ports[(action.*list)[k]] = {list, k};
    PortNoise resolved{{}, entry.getDistribution()};
    for (auto &fault : entry.getFaults()) {
      std::vector<std::pair<Port, Pauli>> &placed =
          resolved.faults.emplace_back();
      for (auto &[wire, pauli] : fault) {
        auto it = ports.find(wire);
        if (it == ports.end())
          throw std::invalid_argument("noise for '" + name + "' on wire '" +
                                      wire + "' that is not a port");
        placed.emplace_back(it->second, pauli);
      }
    }
    if (!instructionNoise.emplace(name, std::move(resolved)).second)
      throw std::invalid_argument("two noise entries for '" + name + "'");
  }
}

bool InstructionSetNoiseModel::validate() const {
  for (auto &[name, entry] : instructionNoise) {
    for (auto &fault : entry.faults)
      for (auto &[port, pauli] : fault)
        // Classical ports only flip.
        if ((port.first == &Wires::cIn || port.first == &Wires::cOut) &&
            pauli != Pauli::X)
          return false;
    if (!entry.distribution.validate())
      return false;
  }
  return true;
}

StochasticPauliNoise
InstructionSetNoiseModel::noise(const InstructionCircuit &circuit) const {
  if (&circuit.getInstructionSet() != instructionSet.get())
    throw std::invalid_argument("circuit does not use the instruction set");

  std::vector<ElementaryFault> faults;
  std::vector<DiscreteDistribution> groups;
  for (auto &node : circuit.getNodes()) {
    auto it = instructionNoise.find(node.getInstruction());
    if (it == instructionNoise.end())
      continue;
    auto &entry = it->second;
    auto &call = node.getWires();
    std::size_t offset = faults.size();
    for (auto &fault : entry.faults) {
      ElementaryFault &placed = faults.emplace_back();
      for (auto &[port, pauli] : fault)
        placed.emplace_back((call.*port.first)[port.second], pauli);
    }
    for (DiscreteDistribution group : entry.distribution.getGroups()) {
      std::vector<std::size_t> support;
      for (std::size_t outcome : group.getSupport())
        support.push_back(offset + outcome);
      groups.emplace_back(support, group.getProbabilities());
    }
  }
  std::size_t size = faults.size();
  return StochasticPauliNoise(faults, ProbabilityDistribution(size, groups));
}

} // namespace v0
} // namespace cudaq::gadgets
