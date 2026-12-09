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
/// The instruction named name in instruction_set; throws
/// std::invalid_argument if there is none.
static PhysicalInstructionDefinition &
find(PhysicalInstructionSet &instruction_set, std::string &name) {
  PhysicalInstructionDefinition *instruction = instruction_set.find(name);
  if (!instruction)
    throw std::invalid_argument("no instruction '" + name +
                                "' in the instruction set");
  return *instruction;
}

InstructionNode::InstructionNode(
    std::shared_ptr<PhysicalInstructionSet> instruction_set,
    std::string instruction, Wires wires)
    : Node(std::move(wires),
           find(*instruction_set, instruction).get_signature()),
      instruction_set(std::move(instruction_set)),
      instruction(std::move(instruction)) {}

std::optional<std::size_t> InstructionNode::trace(std::size_t k) {
  return find(*instruction_set, instruction).trace(k);
}

PhysicalInstructionDefinition::PhysicalInstructionDefinition(
    std::string name, SemanticCircuit action, Signature signature)
    : name(std::move(name)), signature(std::move(signature)),
      action(std::move(action)) {
  if (this->signature != this->action.get_signature())
    throw std::invalid_argument("instruction '" + this->name +
                                "': signature does not match the action's");
}

} // namespace v0
} // namespace cudaq::gadgets
