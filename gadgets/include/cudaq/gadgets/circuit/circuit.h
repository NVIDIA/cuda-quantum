/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/utils.h"
#include <concepts>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cudaq::gadgets {
inline namespace v0 {

/// An operation's wires and signature.
class node {
public:
  const wires &get_wires() const { return wiring; }
  const signature &get_signature() const { return sig; }

protected:
  /// Throws std::invalid_argument unless the wire counts fit signature.
  node(const wires &wires, const signature &signature)
      : wiring(wires), sig(signature) {
    if (!wiring.fits(sig))
      throw std::invalid_argument("wire counts do not match the operation");
  }

private:
  wires wiring;
  signature sig;
};

/// A node type: a node whose trace(k) gives the qubit output that qubit input
/// k continues as, or none if it ends, and throws std::out_of_range unless k is
/// a qubit input; and whose check_legal() checks its content.
template <typename NodeType>
concept circuit_node = std::is_base_of_v<node, NodeType> &&
                       requires(const NodeType &node, std::size_t k) {
                         {
                           node.trace(k)
                         } -> std::same_as<std::optional<std::size_t>>;
                         { node.check_legal() } -> std::same_as<bool>;
                       };

/// An immutable circuit: boundary wires and nodes of NodeType, in order.
template <circuit_node NodeType>
class circuit {
public:
  using node_type = NodeType;

  /// Takes ownership of nodes. Throws std::invalid_argument unless wires fit
  /// signature and the wiring is sound: each wire is defined once, by an input
  /// or a node; each node reads live qubits (defined, not yet used) and
  /// defined bits; the live qubits at the end are exactly the qubit
  /// outputs; and classical outputs are distinct defined bits.
  circuit(const signature &signature, const wires &wires,
          std::vector<NodeType> &&nodes)
      : sig(signature), boundary(wires), nodes(std::move(nodes)) {
    if (!boundary.fits(sig))
      throw std::invalid_argument("boundary wires do not match the signature");

    // Live qubits: defined and not yet used. Each use removes the qubit, so it
    // can be used only once.
    std::unordered_set<wire_id> qubits;
    // The circuit input each live qubit continues, if any.
    std::unordered_map<wire_id, std::size_t> inputs;
    std::unordered_set<wire_id> bits;
    // Exists to ensure wire names are unique
    std::unordered_set<wire_id> seen;
    auto define = [&](const wire_id &wire,
                      std::unordered_set<wire_id> &defined) {
      if (!seen.insert(wire).second)
        throw std::invalid_argument("wire '" + to_string(wire) +
                                    "' is defined twice");
      defined.insert(wire);
    };
    // Process input qubits
    for (std::size_t k = 0; k < boundary.qubit_inputs.size(); ++k) {
      define(boundary.qubit_inputs[k], qubits);
      inputs[boundary.qubit_inputs[k]] = k;
    }
    // Process input classical bits
    for (auto &bit : boundary.bit_inputs)
      define(bit, bits);
    // Process each node, tracing input qubits through the circuit.
    for (auto &node : this->nodes) {
      auto &node_wires = node.get_wires();
      for (std::size_t k = 0; k < node_wires.qubit_inputs.size(); ++k) {
        auto &qubit = node_wires.qubit_inputs[k];
        // Illegal qubit use: Either this qubit was already used, or undefined.
        if (!qubits.erase(qubit))
          throw std::invalid_argument(
              "qubit '" + to_string(qubit) +
              "' is inaccessible - used twice or undefined");
        // If this qubit continues a circuit input, so does the output the
        // node traces it to (unless it is destroyed).
        // An output that reuses a wire name throws below.
        auto input = inputs.find(qubit);
        if (input == inputs.end())
          continue;
        if (std::optional<std::size_t> output = node.trace(k)) {
          std::size_t origin = input->second;
          inputs[node_wires.qubit_outputs[*output]] = origin;
        }
      }
      for (auto &bit : node_wires.bit_inputs)
        if (!bits.contains(bit))
          throw std::invalid_argument("bit '" + to_string(bit) +
                                      "' is not defined");
      // Add outputs for definitions
      for (auto &qubit : node_wires.qubit_outputs)
        define(qubit, qubits);
      for (auto &bit : node_wires.bit_outputs)
        define(bit, bits);
    }

    traced.assign(boundary.qubit_inputs.size(), std::nullopt);
    for (std::size_t k = 0; k < boundary.qubit_outputs.size(); ++k) {
      auto &qubit = boundary.qubit_outputs[k];
      if (!qubits.erase(qubit))
        throw std::invalid_argument(
            "output qubit '" + to_string(qubit) +
            "' is inaccessible - used twice or undefined");
      if (auto input = inputs.find(qubit); input != inputs.end())
        traced[input->second] = k;
    }
    if (!qubits.empty())
      throw std::invalid_argument("qubit '" + to_string(*qubits.begin()) +
                                  "' was created and not used");
    std::unordered_set<wire_id> outputs;
    for (auto &bit : boundary.bit_outputs) {
      if (!bits.contains(bit))
        throw std::invalid_argument("output bit '" + to_string(bit) +
                                    "' is undefined");
      if (!outputs.insert(bit).second)
        throw std::invalid_argument("output bit '" + to_string(bit) +
                                    "' is listed twice");
    }
  }
  circuit(const circuit &) = default;
  circuit(circuit &&) noexcept = default;
  circuit &operator=(const circuit &) = default;
  circuit &operator=(circuit &&) noexcept = default;
  virtual ~circuit() = default;

  const signature &get_signature() const { return sig; }
  const wires &get_wires() const { return boundary; }
  const std::vector<NodeType> &get_nodes() const { return nodes; }
  /// The qubit output that qubit input k reaches through the nodes, or
  /// none if it ends. Throws std::out_of_range unless k is a qubit input.
  std::optional<std::size_t> trace(std::size_t k) const { return traced.at(k); }

  /// Whether each node is legal, each qubit has the kind each node that reads
  /// it expects, and the signature's kind at the outputs. Circuit types add
  /// their own checks.
  virtual bool check_legal() const {
    for (auto &node : nodes)
      if (!node.check_legal())
        return false;
    return qubit_labels_agree(
        sig.qubit_inputs,
        [](auto &node) -> auto & { return node.get_signature().qubit_inputs; },
        [](auto &node) -> auto & { return node.get_signature().qubit_outputs; },
        sig.qubit_outputs);
  }

protected:
  /// Whether labels carried along the qubit wires agree: each wire takes its
  /// label from inputs, at a circuit input, or from node_outputs(node), at a
  /// node output; node_inputs(node) gives the labels each node expects, and
  /// outputs those at the circuit outputs.
  template <typename Label, typename NodeInputs, typename NodeOutputs>
  bool qubit_labels_agree(const std::vector<Label> &inputs,
                          NodeInputs node_inputs, NodeOutputs node_outputs,
                          const std::vector<Label> &outputs) const {
    std::unordered_map<wire_id, Label> labels;
    for (std::size_t k = 0; k < boundary.qubit_inputs.size(); ++k)
      labels[boundary.qubit_inputs[k]] = inputs[k];
    for (auto &node : nodes) {
      auto &node_wires = node.get_wires();
      auto &expected = node_inputs(node);
      for (std::size_t k = 0; k < node_wires.qubit_inputs.size(); ++k)
        if (labels[node_wires.qubit_inputs[k]] != expected[k])
          return false;
      auto &defined = node_outputs(node);
      for (std::size_t k = 0; k < node_wires.qubit_outputs.size(); ++k)
        labels[node_wires.qubit_outputs[k]] = defined[k];
    }
    for (std::size_t k = 0; k < boundary.qubit_outputs.size(); ++k)
      if (labels[boundary.qubit_outputs[k]] != outputs[k])
        return false;
    return true;
  }

private:
  signature sig;
  wires boundary;
  std::vector<NodeType> nodes;
  /// The output each qubit input reaches.
  std::vector<std::optional<std::size_t>> traced;
};

} // namespace v0
} // namespace cudaq::gadgets
