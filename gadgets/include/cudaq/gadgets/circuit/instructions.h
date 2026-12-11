/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/circuit/standard.h"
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

template <typename Instruction>
class instruction_set;
class physical_instruction_definition;
using physical_instruction_set =
    instruction_set<physical_instruction_definition>;

/// A call to an instruction of an instruction set, by name. Made only by its
/// instruction_circuit, from the circuit's set.
class instruction_node : public node {
public:
  const std::string &get_instruction() const { return instruction; }
  /// Qubit input k continues as its instruction traces it.
  std::optional<std::size_t> trace(std::size_t k) const {
    return outputs.at(k);
  }
  /// Always true: the instruction's definition is checked when it is built.
  bool check_legal() const { return true; }

private:
  friend class instruction_circuit;
  /// Takes its signature and outputs from instruction in instruction_set.
  /// Throws std::invalid_argument unless instruction_set has instruction and
  /// wires fit its signature.
  instruction_node(const physical_instruction_set &instruction_set,
                   const std::string &instruction, const wires &wires);

  std::string instruction;
  /// For each qubit input, the output it continues as, or none.
  std::vector<std::optional<std::size_t>> outputs;
};

/// A call to an instruction by name, on wires.
using instruction_call = std::pair<std::string, wires>;

/// A circuit of calls to the instructions of an instruction set.
class instruction_circuit : public circuit<instruction_node> {
public:
  /// Makes a node for each call, in order. Throws std::invalid_argument unless
  /// instruction_set is set and has each call's instruction and its wires fit,
  /// or as circuit does.
  instruction_circuit(
      const std::shared_ptr<physical_instruction_set> &instruction_set,
      const signature &signature, const wires &wires,
      const std::vector<instruction_call> &calls);

  const physical_instruction_set &get_instruction_set() const {
    return *instruction_set;
  }

private:
  static std::vector<instruction_node>
  make_nodes(const physical_instruction_set &instruction_set,
             const std::vector<instruction_call> &calls);

  std::shared_ptr<physical_instruction_set> instruction_set;
};

/// A physical instruction, defined by an action of standard operations whose
/// boundary wires bind to its ports by index.
class physical_instruction_definition {
public:
  /// Throws std::invalid_argument unless signature is the action's.
  /// TODO: Queries for port flags (prepared, reset, discarded, inactive).
  physical_instruction_definition(const std::string &name,
                                  const semantic_circuit &action,
                                  const signature &signature);

  const std::string &get_name() const { return name; }
  const signature &get_signature() const { return sig; }
  /// The output port that input port k continues as, or none if it ends.
  /// Throws std::out_of_range unless k is a qubit input.
  std::optional<std::size_t> trace(std::size_t k) const {
    return action.trace(k);
  }
  const semantic_circuit &get_action() const { return action; }

private:
  std::string name;
  signature sig;
  semantic_circuit action;
};

/// Named instructions; names are unique and are how instructions are referred
/// to. Immutable.
template <typename Instruction>
class instruction_set {
public:
  /// Throws std::invalid_argument on a duplicate instruction name.
  instruction_set(const std::string &name,
                  const std::vector<Instruction> &instructions)
      : name(name), instructions(instructions) {
    for (Instruction &instruction : this->instructions)
      if (find(instruction.get_name()) != &instruction)
        throw std::invalid_argument("instruction set already has '" +
                                    instruction.get_name() + "'");
  }
  instruction_set(const instruction_set &) = default;
  instruction_set &operator=(const instruction_set &) = delete;

  const std::string &get_name() const { return name; }
  const std::vector<Instruction> &get_instructions() const {
    return instructions;
  }

  /// The instruction with this name, or null.
  const Instruction *find(std::string_view name) const {
    for (auto &instruction : instructions)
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
