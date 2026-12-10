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

/// A call to an instruction of an instruction set, by name. Made only by its
/// InstructionCircuit, from the circuit's set.
class InstructionNode : public Node {
public:
  const std::string &getInstruction() const { return instruction; }
  /// Qubit input k continues as its instruction traces it.
  std::optional<std::size_t> trace(std::size_t k) const {
    return outputs.at(k);
  }

private:
  friend class InstructionCircuit;
  /// Takes its signature and outputs from instruction in instructionSet.
  /// Throws std::invalid_argument unless instructionSet has instruction and
  /// wires fit its signature.
  InstructionNode(const PhysicalInstructionSet &instructionSet,
                  const std::string &instruction, const Wires &wires);

  std::string instruction;
  /// For each qubit input, the output it continues as, or none.
  std::vector<std::optional<std::size_t>> outputs;
};

/// A call to an instruction by name, on wires.
using InstructionCall = std::pair<std::string, Wires>;

/// A circuit of calls to the instructions of an instruction set.
class InstructionCircuit : public Circuit<InstructionNode> {
public:
  /// Makes a node for each call, in order. Throws std::invalid_argument unless
  /// instructionSet is set and has each call's instruction and its wires fit,
  /// or as Circuit does.
  InstructionCircuit(
      const std::shared_ptr<PhysicalInstructionSet> &instructionSet,
      const Signature &signature, const Wires &wires,
      const std::vector<InstructionCall> &calls);

  const PhysicalInstructionSet &getInstructionSet() const {
    return *instructionSet;
  }

private:
  static std::vector<InstructionNode>
  makeNodes(const PhysicalInstructionSet &instructionSet,
            const std::vector<InstructionCall> &calls);

  std::shared_ptr<PhysicalInstructionSet> instructionSet;
};

/// A physical instruction, defined by an action of standard operations whose
/// boundary wires bind to its ports by index.
class PhysicalInstructionDefinition {
public:
  /// Throws std::invalid_argument unless signature is the action's.
  /// TODO: Queries for port flags (prepared, reset, discarded, inactive).
  PhysicalInstructionDefinition(const std::string &name,
                                const SemanticCircuit &action,
                                const Signature &signature);

  const std::string &getName() const { return name; }
  const Signature &getSignature() const { return signature; }
  /// The output port that input port k continues as, or none if it ends.
  /// Throws std::out_of_range unless k is a qubit input.
  std::optional<std::size_t> trace(std::size_t k) const {
    return action.trace(k);
  }
  const SemanticCircuit &getAction() const { return action; }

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
  InstructionSet(const std::string &name,
                 const std::vector<Instruction> &instructions)
      : name(name), instructions(instructions) {
    for (Instruction &instruction : this->instructions)
      if (find(instruction.getName()) != &instruction)
        throw std::invalid_argument("instruction set already has '" +
                                    instruction.getName() + "'");
  }

  const std::string &getName() const { return name; }
  const std::vector<Instruction> &getInstructions() const {
    return instructions;
  }

  /// The instruction with this name, or null.
  const Instruction *find(std::string_view name) const {
    for (auto &instruction : instructions)
      if (instruction.getName() == name)
        return &instruction;
    return nullptr;
  }

private:
  std::string name;
  std::vector<Instruction> instructions;
};

} // namespace v0
} // namespace cudaq::gadgets
