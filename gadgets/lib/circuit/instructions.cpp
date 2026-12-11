/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/circuit/instructions.h"
#include "../internal.h"

namespace cudaq::gadgets {
inline namespace v0 {
/// The instruction named name in instruction_set; throws
/// std::invalid_argument if there is none.
static const physical_instruction_definition &
find(const physical_instruction_set &instruction_set, const std::string &name) {
  auto *instruction = instruction_set.find(name);
  if (!instruction)
    throw std::invalid_argument("no instruction '" + name +
                                "' in the instruction set");
  return *instruction;
}

instruction_node::instruction_node(
    const physical_instruction_set &instruction_set,
    const std::string &instruction, const wires &wires)
    : node(wires, find(instruction_set, instruction).get_signature()),
      instruction(instruction) {
  auto &definition = find(instruction_set, this->instruction);
  for (std::size_t k = 0; k < get_wires().qubit_inputs.size(); ++k)
    outputs.push_back(definition.trace(k));
}

std::vector<instruction_node>
instruction_circuit::make_nodes(const physical_instruction_set &instruction_set,
                                const std::vector<instruction_call> &calls) {
  std::vector<instruction_node> nodes;
  for (auto &[instruction, wires] : calls)
    nodes.push_back(instruction_node(instruction_set, instruction, wires));
  return nodes;
}

instruction_circuit::instruction_circuit(
    const std::shared_ptr<physical_instruction_set> &instruction_set,
    const signature &signature, const wires &wires,
    const std::vector<instruction_call> &calls)
    : circuit(signature, wires,
              make_nodes(*non_null(instruction_set, "instruction set"), calls)),
      instruction_set(instruction_set) {}

physical_instruction_definition::physical_instruction_definition(
    const std::string &name, const semantic_circuit &action,
    const signature &signature)
    : name(name), sig(signature), action(action) {
  if (sig != this->action.get_signature())
    throw std::invalid_argument("instruction '" + this->name +
                                "': signature does not match the action's");
}

} // namespace v0
} // namespace cudaq::gadgets
