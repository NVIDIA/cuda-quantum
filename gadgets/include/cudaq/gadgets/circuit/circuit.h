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
/// a qubit input.
template <typename NodeType>
concept circuit_node = std::is_base_of_v<node, NodeType> &&
                       requires(const NodeType &node, std::size_t k) {
                         {
                           node.trace(k)
                         } -> std::same_as<std::optional<std::size_t>>;
                       };

/// An immutable circuit: boundary wires and nodes of NodeType, in order.
template <circuit_node NodeType>
class circuit {
public:
  using node_type = NodeType;

  /// Takes ownership of nodes. Throws std::invalid_argument unless wires fit
  /// signature and the wiring is sound: each wire is defined once, by an input
  /// or a node; each node reads outstanding qubits (defined, not yet consumed)
  /// and defined bits; the outstanding qubits at the end are exactly the qubit
  /// outputs; and classical outputs are distinct defined bits.
  circuit(const signature &signature, const wires &wires,
          std::vector<NodeType> &&nodes)
      : sig(signature), boundary(wires), nodes(std::move(nodes)) {
    auto throw_invalid = [](std::string message) {
      throw std::invalid_argument(message);
    };
    if (!boundary.fits(sig))
      throw_invalid("boundary wires do not match the signature");

    std::unordered_set<wire_id> seen;
    auto define = [&](auto &wire) {
      if (!seen.insert(wire).second)
        throw_invalid("wire '" + wire + "' is defined twice");
    };
    std::unordered_set<wire_id> outstanding;
    // The circuit input each outstanding qubit continues, if any.
    std::unordered_map<wire_id, std::size_t> inputs;
    std::unordered_set<wire_id> bits;
    for (std::size_t k = 0; k < boundary.qubit_inputs.size(); ++k) {
      define(boundary.qubit_inputs[k]);
      outstanding.insert(boundary.qubit_inputs[k]);
      inputs[boundary.qubit_inputs[k]] = k;
    }
    for (auto &bit : boundary.bit_inputs) {
      define(bit);
      bits.insert(bit);
    }
    for (auto &node : this->nodes) {
      auto &node_wires = node.get_wires();
      std::vector<std::optional<std::size_t>> carried(
          node_wires.qubit_outputs.size());
      for (std::size_t k = 0; k < node_wires.qubit_inputs.size(); ++k) {
        auto &qubit = node_wires.qubit_inputs[k];
        if (!outstanding.erase(qubit))
          throw_invalid("qubit '" + qubit + "' is not outstanding");
        auto input = inputs.find(qubit);
        if (input == inputs.end())
          continue;
        if (std::optional<std::size_t> output = node.trace(k))
          carried[*output] = input->second;
        inputs.erase(input);
      }
      for (auto &bit : node_wires.bit_inputs)
        if (!bits.contains(bit))
          throw_invalid("bit '" + bit + "' is not defined");
      for (std::size_t k = 0; k < node_wires.qubit_outputs.size(); ++k) {
        define(node_wires.qubit_outputs[k]);
        outstanding.insert(node_wires.qubit_outputs[k]);
        if (carried[k])
          inputs[node_wires.qubit_outputs[k]] = *carried[k];
      }
      for (auto &bit : node_wires.bit_outputs) {
        define(bit);
        bits.insert(bit);
      }
    }

    traced.assign(boundary.qubit_inputs.size(), std::nullopt);
    for (std::size_t k = 0; k < boundary.qubit_outputs.size(); ++k) {
      auto &qubit = boundary.qubit_outputs[k];
      if (!outstanding.erase(qubit))
        throw_invalid("output qubit '" + qubit + "' is not outstanding");
      if (auto input = inputs.find(qubit); input != inputs.end())
        traced[input->second] = k;
    }
    if (!outstanding.empty())
      throw_invalid("qubit '" + *outstanding.begin() + "' is not an output");
    std::unordered_set<wire_id> outputs;
    for (auto &bit : boundary.bit_outputs)
      if (!bits.contains(bit) || !outputs.insert(bit).second)
        throw_invalid("output bit '" + bit + "' is not a distinct defined bit");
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

  /// Whether each qubit has the kind each node that reads it expects, and the
  /// signature's kind at the outputs. Circuit types add their own checks.
  virtual bool check_legal() const {
    std::unordered_map<wire_id, qubit_kind> kinds;
    for (std::size_t k = 0; k < boundary.qubit_inputs.size(); ++k)
      kinds[boundary.qubit_inputs[k]] = sig.qubit_inputs[k];
    for (auto &node : nodes) {
      auto &node_wires = node.get_wires();
      auto &node_signature = node.get_signature();
      for (std::size_t k = 0; k < node_wires.qubit_inputs.size(); ++k)
        if (kinds[node_wires.qubit_inputs[k]] != node_signature.qubit_inputs[k])
          return false;
      for (std::size_t k = 0; k < node_wires.qubit_outputs.size(); ++k)
        kinds[node_wires.qubit_outputs[k]] = node_signature.qubit_outputs[k];
    }
    for (std::size_t k = 0; k < boundary.qubit_outputs.size(); ++k)
      if (kinds[boundary.qubit_outputs[k]] != sig.qubit_outputs[k])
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
