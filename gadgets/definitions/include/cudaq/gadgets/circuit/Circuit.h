/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/Utils.h"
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
class Node {
public:
  const Wires &getWires() const { return wires; }
  const Signature &getSignature() const { return signature; }

protected:
  /// Throws std::invalid_argument unless the wire counts fit signature.
  Node(const Wires &wires, const Signature &signature)
      : wires(wires), signature(signature) {
    if (!this->wires.fits(this->signature))
      throw std::invalid_argument("wire counts do not match the operation");
  }

private:
  Wires wires;
  Signature signature;
};

/// A node type: a Node whose trace(k) gives the qubit output that qubit input
/// k continues as, or none if it ends, and throws std::out_of_range unless k is
/// a qubit input.
template <typename NodeType>
concept CircuitNode = std::is_base_of_v<Node, NodeType> &&
                      requires(const NodeType &node, std::size_t k) {
                        {
                          node.trace(k)
                        } -> std::same_as<std::optional<std::size_t>>;
                      };

/// An immutable circuit: boundary wires and nodes of NodeType, in order.
template <CircuitNode NodeType>
class Circuit {
public:
  using node_type = NodeType;

  /// Takes ownership of nodes. Throws std::invalid_argument unless wires fit
  /// signature and the wiring is sound: each wire is defined once, by an input
  /// or a node; each node reads outstanding qubits (defined, not yet consumed)
  /// and defined bits; the outstanding qubits at the end are exactly the qubit
  /// outputs; and classical outputs are distinct defined bits.
  Circuit(const Signature &signature, const Wires &wires,
          std::vector<NodeType> &&nodes)
      : signature(signature), wires(wires), nodes(std::move(nodes)) {
    auto fail = [](std::string message) {
      throw std::invalid_argument(message);
    };
    Wires &boundary = this->wires;
    if (!boundary.fits(this->signature))
      fail("boundary wires do not match the signature");

    std::unordered_set<WireId> seen;
    auto define = [&](auto &wire) {
      if (!seen.insert(wire).second)
        fail("wire '" + wire + "' is defined twice");
    };
    std::unordered_set<WireId> outstanding;
    // The circuit input each outstanding qubit continues, if any.
    std::unordered_map<WireId, std::size_t> inputs;
    std::unordered_set<WireId> bits;
    for (std::size_t k = 0; k < boundary.qIn.size(); ++k) {
      define(boundary.qIn[k]);
      outstanding.insert(boundary.qIn[k]);
      inputs[boundary.qIn[k]] = k;
    }
    for (auto &bit : boundary.cIn) {
      define(bit);
      bits.insert(bit);
    }
    for (auto &node : this->nodes) {
      auto &nodeWires = node.getWires();
      std::vector<std::optional<std::size_t>> carried(nodeWires.qOut.size());
      for (std::size_t k = 0; k < nodeWires.qIn.size(); ++k) {
        auto &qubit = nodeWires.qIn[k];
        if (!outstanding.erase(qubit))
          fail("qubit '" + qubit + "' is not outstanding");
        auto input = inputs.find(qubit);
        if (input == inputs.end())
          continue;
        if (std::optional<std::size_t> output = node.trace(k))
          carried[*output] = input->second;
        inputs.erase(input);
      }
      for (auto &bit : nodeWires.cIn)
        if (!bits.contains(bit))
          fail("bit '" + bit + "' is not defined");
      for (std::size_t k = 0; k < nodeWires.qOut.size(); ++k) {
        define(nodeWires.qOut[k]);
        outstanding.insert(nodeWires.qOut[k]);
        if (carried[k])
          inputs[nodeWires.qOut[k]] = *carried[k];
      }
      for (auto &bit : nodeWires.cOut) {
        define(bit);
        bits.insert(bit);
      }
    }

    traced.assign(boundary.qIn.size(), std::nullopt);
    for (std::size_t k = 0; k < boundary.qOut.size(); ++k) {
      auto &qubit = boundary.qOut[k];
      if (!outstanding.erase(qubit))
        fail("output qubit '" + qubit + "' is not outstanding");
      if (auto input = inputs.find(qubit); input != inputs.end())
        traced[input->second] = k;
    }
    if (!outstanding.empty())
      fail("qubit '" + *outstanding.begin() + "' is not an output");
    std::unordered_set<WireId> outputs;
    for (auto &bit : boundary.cOut)
      if (!bits.contains(bit) || !outputs.insert(bit).second)
        fail("output bit '" + bit + "' is not a distinct defined bit");
  }
  Circuit(const Circuit &) = default;
  Circuit(Circuit &&) noexcept = default;
  Circuit &operator=(const Circuit &) = default;
  Circuit &operator=(Circuit &&) noexcept = default;
  virtual ~Circuit() = default;

  const Signature &getSignature() const { return signature; }
  const Wires &getWires() const { return wires; }
  const std::vector<NodeType> &getNodes() const { return nodes; }
  /// The qubit output that qubit input k reaches through the nodes, or
  /// none if it ends. Throws std::out_of_range unless k is a qubit input.
  std::optional<std::size_t> trace(std::size_t k) const { return traced.at(k); }

  /// Whether each qubit has the kind each node that reads it expects, and the
  /// signature's kind at the outputs. Circuit types add their own checks.
  virtual bool validate() const {
    std::unordered_map<WireId, QubitKind> kinds;
    for (std::size_t k = 0; k < wires.qIn.size(); ++k)
      kinds[wires.qIn[k]] = signature.qIn[k];
    for (auto &node : nodes) {
      auto &nodeWires = node.getWires();
      auto &nodeSignature = node.getSignature();
      for (std::size_t k = 0; k < nodeWires.qIn.size(); ++k)
        if (kinds[nodeWires.qIn[k]] != nodeSignature.qIn[k])
          return false;
      for (std::size_t k = 0; k < nodeWires.qOut.size(); ++k)
        kinds[nodeWires.qOut[k]] = nodeSignature.qOut[k];
    }
    for (std::size_t k = 0; k < wires.qOut.size(); ++k)
      if (kinds[wires.qOut[k]] != signature.qOut[k])
        return false;
    return true;
  }

private:
  Signature signature;
  Wires wires;
  std::vector<NodeType> nodes;
  /// The output each qubit input reaches.
  std::vector<std::optional<std::size_t>> traced;
};

} // namespace v0
} // namespace cudaq::gadgets
