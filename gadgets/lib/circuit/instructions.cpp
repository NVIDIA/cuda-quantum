/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/circuit/instructions.h"

#include <algorithm>

namespace cudaq::gadgets {
inline namespace v0 {
std::size_t InstructionCircuit::append(InstructionNode node) {
  const auto &instructions = instruction_set->get_instructions();
  if (node.get_instruction() >= instructions.size())
    throw std::invalid_argument("instruction " +
                                std::to_string(node.get_instruction()) +
                                " is not in the instruction set");
  node.check_signature(instructions[node.get_instruction()].get_signature());
  return Circuit::append(std::move(node));
}

PhysicalInstructionDefinition::PhysicalInstructionDefinition(
    std::string name, SemanticCircuit action)
    : name(std::move(name)), action(std::move(action)) {
  this->action.validate();

  // Each boundary qubit takes its kind from the node that consumes or produces
  // it; one no node touches is real.
  const Wires &boundary = this->action.get_wires();
  signature = {std::vector<QubitKind>(boundary.q_in.size(), QubitKind::Real),
               std::vector<QubitKind>(boundary.q_out.size(), QubitKind::Real),
               boundary.c_in.size(), boundary.c_out.size()};
  auto mark = [](const std::vector<WireId> &ports,
                 const std::vector<WireId> &wires,
                 const std::vector<QubitKind> &kinds,
                 std::vector<QubitKind> &port_kinds) {
    for (std::size_t k = 0; k < wires.size(); ++k)
      for (std::size_t i = 0; i < ports.size(); ++i)
        if (ports[i] == wires[k])
          port_kinds[i] = kinds[k];
  };
  for (const OpcodeNode &node : this->action.get_nodes()) {
    Signature node_signature =
        cudaq::gadgets::get_signature(node.get_opcode(), node.get_payload());
    mark(boundary.q_in, node.get_wires().q_in, node_signature.q_in,
         signature.q_in);
    mark(boundary.q_out, node.get_wires().q_out, node_signature.q_out,
         signature.q_out);
  }

  // Current wire of each input port; empty once discarded.
  const std::vector<WireId> &outputs = boundary.q_out;
  std::vector<WireId> wires = boundary.q_in;
  for (const OpcodeNode &node : this->action.get_nodes())
    for (std::size_t k = 0; k < node.get_wires().q_in.size(); ++k) {
      auto it = std::find(wires.begin(), wires.end(), node.get_wires().q_in[k]);
      if (it == wires.end())
        continue; // Prepared inside the action.
      // Semantic input k continues as output k, if there is one.
      const std::vector<WireId> &out = node.get_wires().q_out;
      *it = k < out.size() ? out[k] : WireId();
    }

  for (std::size_t i = 0; i < wires.size(); ++i)
    if (!wires[i].empty()) // A valid action ends each live input at an output.
      port_map.emplace_back(
          i, std::find(outputs.begin(), outputs.end(), wires[i]) -
                 outputs.begin());
}

} // namespace v0
} // namespace cudaq::gadgets
