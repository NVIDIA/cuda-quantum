/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/circuit/Instructions.h"

namespace cudaq::gadgets {
inline namespace v0 {
/// The instruction named name in instructionSet; throws
/// std::invalid_argument if there is none.
static const PhysicalInstructionDefinition &
find(const PhysicalInstructionSet &instructionSet, const std::string &name) {
  auto *instruction = instructionSet.find(name);
  if (!instruction)
    throw std::invalid_argument("no instruction '" + name +
                                "' in the instruction set");
  return *instruction;
}

InstructionNode::InstructionNode(const PhysicalInstructionSet &instructionSet,
                                 const std::string &instruction,
                                 const Wires &wires)
    : Node(wires, find(instructionSet, instruction).getSignature()),
      instruction(instruction) {
  auto &definition = find(instructionSet, this->instruction);
  for (std::size_t k = 0; k < getWires().qIn.size(); ++k)
    outputs.push_back(definition.trace(k));
}

std::vector<InstructionNode>
InstructionCircuit::makeNodes(const PhysicalInstructionSet &instructionSet,
                              const std::vector<InstructionCall> &calls) {
  std::vector<InstructionNode> nodes;
  for (auto &[instruction, wires] : calls)
    nodes.push_back(InstructionNode(instructionSet, instruction, wires));
  return nodes;
}

InstructionCircuit::InstructionCircuit(
    const std::shared_ptr<PhysicalInstructionSet> &instructionSet,
    const Signature &signature, const Wires &wires,
    const std::vector<InstructionCall> &calls)
    : Circuit(signature, wires,
              makeNodes(*nonNull(instructionSet, "instruction set"), calls)),
      instructionSet(instructionSet) {}

PhysicalInstructionDefinition::PhysicalInstructionDefinition(
    const std::string &name, const SemanticCircuit &action,
    const Signature &signature)
    : name(name), signature(signature), action(action) {
  if (this->signature != this->action.getSignature())
    throw std::invalid_argument("instruction '" + this->name +
                                "': signature does not match the action's");
}

} // namespace v0
} // namespace cudaq::gadgets
