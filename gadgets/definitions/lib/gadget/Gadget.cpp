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
blocksOf(const std::vector<std::shared_ptr<SubsystemCode>> &codes) {
  std::vector<std::size_t> blocks;
  for (std::size_t b = 0; b < codes.size(); ++b)
    blocks.insert(blocks.end(), codes[b]->getNumQubits(), b);
  return blocks;
}

Gadget::Gadget(const std::string &name,
               const std::vector<std::shared_ptr<SubsystemCode>> &inCodes,
               const std::vector<std::shared_ptr<SubsystemCode>> &outCodes,
               const SemanticCircuit &logicalAction,
               const InstructionCircuit &realization,
               const OutcomeMap &outcomeMap)
    : name(name), inCodes(inCodes), outCodes(outCodes),
      logicalAction(logicalAction), realization(realization),
      outcomeMap(outcomeMap) {
  auto checkCodes =
      [this](const std::vector<std::shared_ptr<SubsystemCode>> &codes,
             const char *side) {
        for (std::size_t i = 0; i < codes.size(); ++i)
          nonNull(codes[i], "gadget '" + this->name + "': " + side + " code " +
                                std::to_string(i));
      };
  checkCodes(this->inCodes, "input");
  checkCodes(this->outCodes, "output");
  // Total physical (or logical) qubits of codes.
  auto qubits = [](const std::vector<std::shared_ptr<SubsystemCode>> &codes,
                   bool logical) {
    std::size_t total = 0;
    for (auto &code : codes)
      total += logical ? code->getLogicals().size() : code->getNumQubits();
    return total;
  };
  auto check = [this](std::size_t wires, std::size_t qubits, const char *what) {
    if (wires != qubits)
      throw std::invalid_argument("gadget '" + this->name + "': " + what +
                                  " do not match the codes");
  };
  auto &physicalWires = this->realization.getWires();
  auto &logicalWires = this->logicalAction.getWires();
  check(physicalWires.qIn.size(), qubits(this->inCodes, false),
        "realization inputs");
  check(physicalWires.qOut.size(), qubits(this->outCodes, false),
        "realization outputs");
  check(logicalWires.qIn.size(), qubits(this->inCodes, true),
        "logical action inputs");
  check(logicalWires.qOut.size(), qubits(this->outCodes, true),
        "logical action outputs");

  // Each logical classical output is defined once, from the realization's
  // measurement bits.
  auto fail = [this](std::string message) {
    throw std::invalid_argument("gadget '" + this->name + "': " + message);
  };
  std::unordered_set<WireId> measured;
  for (auto &node : this->realization.getNodes())
    measured.insert(node.getWires().cOut.begin(), node.getWires().cOut.end());
  std::unordered_set<WireId> defined;
  for (auto &[bit, parity] : this->outcomeMap) {
    if (std::find(logicalWires.cOut.begin(), logicalWires.cOut.end(), bit) ==
        logicalWires.cOut.end())
      fail("outcome '" + bit + "' is not a logical action output");
    if (!defined.insert(bit).second)
      fail("outcome '" + bit + "' is defined twice");
    for (OutcomeRef &ref : parity.refs)
      if (!measured.contains(ref))
        fail("outcome '" + bit + "' uses '" + ref +
             "', which the realization does not measure");
  }
  if (defined.size() != logicalWires.cOut.size())
    fail("not every logical action output is in the outcome map");

  // Each input block continues as the output block its first surviving qubit
  // reaches; validate() checks the others agree.
  std::vector<std::size_t> inBlocks = blocksOf(this->inCodes);
  std::vector<std::size_t> outBlocks = blocksOf(this->outCodes);
  traced.assign(this->inCodes.size(), std::nullopt);
  for (std::size_t q = 0; q < inBlocks.size(); ++q)
    if (std::optional<std::size_t> output = this->realization.trace(q))
      if (!traced[inBlocks[q]])
        traced[inBlocks[q]] = outBlocks[*output];
}

bool Gadget::validate() const {
  std::vector<std::size_t> inBlocks = blocksOf(inCodes);
  std::vector<std::size_t> outBlocks = blocksOf(outCodes);
  for (std::size_t q = 0; q < inBlocks.size(); ++q)
    if (std::optional<std::size_t> output = realization.trace(q))
      if (traced[inBlocks[q]] != outBlocks[*output])
        return false;
  std::vector<bool> continued(outCodes.size());
  for (auto &block : traced) {
    if (!block)
      continue;
    if (continued[*block])
      return false;
    continued[*block] = true;
  }
  return true;
}

bool GadgetContract::validate() const {
  if (!target)
    return false;
  std::size_t generators = 0;
  for (auto &code : target->getOutCodes())
    generators += code->getGenerators().size();
  return outputSyndromes.size() == generators;
}

} // namespace v0
} // namespace cudaq::gadgets
