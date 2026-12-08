/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/circuit/Instructions.h"
#include <algorithm>
#include <tuple>

namespace cudaq::gadgets {
inline namespace v0 {
std::size_t InstructionCircuit::append(InstructionNode node) {
  auto &instructions = instruction_set->get_instructions();
  if (node.get_instruction() >= instructions.size())
    throw std::invalid_argument("instruction " +
                                std::to_string(node.get_instruction()) +
                                " is not in the instruction set");
  node.check_signature(instructions[node.get_instruction()].get_signature());
  return Circuit::append(std::move(node));
}

PhysicalInstructionDefinition::PhysicalInstructionDefinition(
    std::string name, SemanticCircuit action, Signature signature)
    : name(std::move(name)), signature(std::move(signature)),
      action(std::move(action)) {
  this->action.validate();
  auto fail = [this](std::string message) {
    throw std::invalid_argument("instruction '" + this->name + "': " + message);
  };

  Wires &boundary = this->action.get_wires();
  if (this->signature.q_in.size() != boundary.q_in.size() ||
      this->signature.q_out.size() != boundary.q_out.size() ||
      this->signature.c_in != boundary.c_in.size() ||
      this->signature.c_out != boundary.c_out.size())
    fail("signature does not match the action's boundary");
  // A node that consumes or produces a boundary qubit must agree on its kind.
  for (OpcodeNode &node : this->action.get_nodes()) {
    Signature node_signature =
        cudaq::gadgets::get_signature(node.get_opcode(), node.get_payload());
    for (auto [ports, port_kinds, wires, kinds] :
         {std::tuple(&boundary.q_in, &this->signature.q_in,
                     &node.get_wires().q_in, &node_signature.q_in),
          std::tuple(&boundary.q_out, &this->signature.q_out,
                     &node.get_wires().q_out, &node_signature.q_out)})
      for (std::size_t k = 0; k < wires->size(); ++k)
        for (std::size_t i = 0; i < ports->size(); ++i)
          if ((*ports)[i] == (*wires)[k] && (*port_kinds)[i] != (*kinds)[k])
            fail("port '" + (*ports)[i] + "' has the wrong qubit kind");
  }

  // Current wire of each input port; nullopt once discarded.
  std::vector<WireId> &outputs = boundary.q_out;
  std::vector<std::optional<WireId>> wires(boundary.q_in.begin(),
                                           boundary.q_in.end());
  for (OpcodeNode &node : this->action.get_nodes())
    for (std::size_t k = 0; k < node.get_wires().q_in.size(); ++k) {
      auto it = std::find(wires.begin(), wires.end(), node.get_wires().q_in[k]);
      if (it == wires.end())
        continue; // Prepared inside the action.
      // Semantic input k continues as output k, if there is one.
      std::vector<WireId> &out = node.get_wires().q_out;
      *it = k < out.size() ? std::optional(out[k]) : std::nullopt;
    }

  for (std::size_t i = 0; i < wires.size(); ++i) {
    if (!wires[i])
      continue;
    auto it = std::find(outputs.begin(), outputs.end(), *wires[i]);
    if (it == outputs.end())
      fail("input port " + std::to_string(i) + " reaches no output port");
    std::size_t o = it - outputs.begin();
    // A qubit keeps its kind as it passes through.
    if (this->signature.q_in[i] != this->signature.q_out[o])
      fail("input port " + std::to_string(i) + " and output port " +
           std::to_string(o) + " have different qubit kinds");
    port_map.emplace_back(i, o);
  }
}

} // namespace v0
} // namespace cudaq::gadgets
