/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/circuit/Standard.h"
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cudaq::gadgets {
inline namespace v0 {

// Instruction sets, codes, and gadgets are immutable and shared.
template <typename Instruction>
class InstructionSet;
class PhysicalInstructionDefinition;
using PhysicalInstructionSet = InstructionSet<PhysicalInstructionDefinition>;

/// A call to an instruction of an instruction set, by name.
class InstructionNode : public Node {
public:
  /// Throws std::invalid_argument unless instruction_set has instruction and
  /// wires fit its signature.
  InstructionNode(std::shared_ptr<PhysicalInstructionSet> instruction_set,
                  std::string instruction, Wires wires);
  PhysicalInstructionSet &get_instruction_set() { return *instruction_set; }
  std::string &get_instruction() { return instruction; }
  /// Qubit input k continues as its instruction traces it.
  std::optional<std::size_t> trace(std::size_t k);

private:
  std::shared_ptr<PhysicalInstructionSet> instruction_set;
  std::string instruction;
};

/// A circuit of calls to the instructions of an instruction set.
class InstructionCircuit : public Circuit<InstructionNode> {
public:
  /// Takes ownership of nodes. Throws std::invalid_argument as Circuit does.
  InstructionCircuit(std::shared_ptr<PhysicalInstructionSet> instruction_set,
                     Signature signature, Wires wires,
                     std::vector<InstructionNode> &&nodes)
      : Circuit(std::move(signature), std::move(wires), std::move(nodes)),
        instruction_set(std::move(instruction_set)) {}

  PhysicalInstructionSet &get_instruction_set() { return *instruction_set; }

  /// Whether each node calls an instruction of this circuit's set, and as
  /// for Circuit::validate.
  bool validate() override {
    for (InstructionNode &node : get_nodes())
      if (&node.get_instruction_set() != instruction_set.get())
        return false;
    return Circuit::validate();
  }

private:
  std::shared_ptr<PhysicalInstructionSet> instruction_set;
};

/// A physical instruction, defined by an action of standard operations whose
/// boundary wires bind to its ports by index.
class PhysicalInstructionDefinition {
public:
  /// Throws std::invalid_argument unless signature is the action's.
  /// TODO: Queries for port flags (prepared, reset, discarded, inactive).
  PhysicalInstructionDefinition(std::string name, SemanticCircuit action,
                                Signature signature);

  std::string &get_name() { return name; }
  Signature &get_signature() { return signature; }
  /// The output port that input port k continues as, or nullopt if it ends.
  std::optional<std::size_t> trace(std::size_t k) { return action.trace(k); }
  SemanticCircuit &get_action() { return action; }

private:
  std::string name;
  Signature signature;
  SemanticCircuit action;
};

/// Named instructions; names are unique and are how instructions are referred
/// to. Immutable, since circuits and noise models share it.
template <typename Instruction>
class InstructionSet {
public:
  /// Throws std::invalid_argument on a duplicate instruction name.
  InstructionSet(std::string name, std::vector<Instruction> instructions)
      : name(std::move(name)), instructions(std::move(instructions)) {
    for (Instruction &instruction : this->instructions)
      if (find(instruction.get_name()) != &instruction)
        throw std::invalid_argument("instruction set already has '" +
                                    instruction.get_name() + "'");
  }
  InstructionSet &operator=(InstructionSet &) = delete;

  std::string &get_name() { return name; }
  std::vector<Instruction> &get_instructions() { return instructions; }

  /// The instruction with this name, or null.
  Instruction *find(std::string_view name) {
    for (Instruction &instruction : instructions)
      if (instruction.get_name() == name)
        return &instruction;
    return nullptr;
  }

private:
  std::string name;
  std::vector<Instruction> instructions;
};

} // namespace v0
} // namespace cudaq::gadgets
