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
struct InstructionSet;
struct PhysicalInstructionDefinition;
using PhysicalInstructionSet = InstructionSet<PhysicalInstructionDefinition>;

/// A call to the instruction at an index of an instruction set.
struct InstructionNode : Node {
  InstructionNode(std::size_t instruction, Wires wires)
      : Node(std::move(wires)), instruction(instruction) {}
  std::size_t get_instruction() { return instruction; }

private:
  std::size_t instruction;
};

/// A circuit of calls to the instructions of an instruction set.
struct InstructionCircuit : Circuit<InstructionNode> {
  explicit InstructionCircuit(
      std::shared_ptr<PhysicalInstructionSet> instruction_set, Wires wires = {})
      : Circuit(std::move(wires)), instruction_set(std::move(instruction_set)) {
  }

  PhysicalInstructionSet &get_instruction_set() { return *instruction_set; }
  /// Appends node and returns its index. Throws std::invalid_argument if its
  /// instruction is not in the set, or its wires do not fit the instruction.
  std::size_t append(InstructionNode node) override;

  /// Appends an InstructionNode built from instruction and wires.
  std::size_t append(std::size_t instruction, Wires wires) {
    return append(InstructionNode(instruction, std::move(wires)));
  }

private:
  std::shared_ptr<PhysicalInstructionSet> instruction_set;
};

/// A physical instruction, defined by an action of standard operations whose
/// boundary wires bind to its ports by index.
struct PhysicalInstructionDefinition {
  /// Derives port_map by tracing each input to the output it reaches. Throws
  /// std::invalid_argument unless signature matches action's boundary, and
  /// each node that consumes or produces a boundary qubit agrees on its kind,
  /// or if an input that is not discarded reaches no output, or reaches one of
  /// a different kind.
  /// TODO: Queries for port flags (prepared, reset, discarded, inactive).
  PhysicalInstructionDefinition(std::string name, SemanticCircuit action,
                                Signature signature);

  std::string &get_name() { return name; }
  Signature &get_signature() { return signature; }
  /// (input port, output port) for each qubit passing through.
  std::vector<std::pair<std::size_t, std::size_t>> &get_port_map() {
    return port_map;
  }
  SemanticCircuit &get_action() { return action; }

private:
  std::string name;
  Signature signature;
  std::vector<std::pair<std::size_t, std::size_t>> port_map;
  SemanticCircuit action;
};

/// Named instructions; names are unique. Immutable, since circuits and noise
/// models share it and refer to its instructions by index.
template <typename Instruction>
struct InstructionSet {
  /// Throws std::invalid_argument on a duplicate instruction name.
  InstructionSet(std::string name, std::vector<Instruction> instructions)
      : name(std::move(name)), instructions(std::move(instructions)) {
    for (std::size_t i = 0; i < this->instructions.size(); ++i)
      if (index_of(this->instructions[i].get_name()) != i)
        throw std::invalid_argument("instruction set already has '" +
                                    this->instructions[i].get_name() + "'");
  }
  InstructionSet &operator=(InstructionSet &) = delete;

  std::string &get_name() { return name; }
  std::vector<Instruction> &get_instructions() { return instructions; }

  /// The index of the instruction with this name, if any.
  std::optional<std::size_t> index_of(std::string_view name) {
    for (std::size_t i = 0; i < instructions.size(); ++i)
      if (instructions[i].get_name() == name)
        return i;
    return std::nullopt;
  }

  /// The instruction with this name, or null.
  Instruction *find(std::string_view name) {
    std::optional<std::size_t> index = index_of(name);
    return index ? &instructions[*index] : nullptr;
  }

private:
  std::string name;
  std::vector<Instruction> instructions;
};

} // namespace v0
} // namespace cudaq::gadgets
