/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/Utils.h"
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
  Wires &get_wires() { return wires; }
  Signature &get_signature() { return signature; }

protected:
  /// Throws std::invalid_argument unless the wire counts fit signature.
  Node(Wires wires, Signature signature)
      : wires(std::move(wires)), signature(std::move(signature)) {
    if (!this->wires.fits(this->signature))
      throw std::invalid_argument("wire counts do not match the operation");
  }

private:
  Wires wires;
  Signature signature;
};

/// An immutable circuit: boundary wires and nodes of NodeType, in order.
template <typename NodeType>
class Circuit {
public:
  static_assert(std::is_base_of_v<Node, NodeType>);
  using node_type = NodeType;

  /// Takes ownership of nodes. Throws std::invalid_argument unless wires fit
  /// signature and the wiring is sound: each wire is defined once, by an input
  /// or a node; each node reads outstanding qubits (defined, not yet consumed)
  /// and defined bits; the outstanding qubits at the end are exactly the qubit
  /// outputs; and classical outputs are distinct defined bits.
  Circuit(Signature signature, Wires wires, std::vector<NodeType> &&nodes)
      : signature(std::move(signature)), wires(std::move(wires)),
        nodes(std::move(nodes)) {
    auto fail = [](std::string message) {
      throw std::invalid_argument(message);
    };
    Wires &boundary = this->wires;
    if (!boundary.fits(this->signature))
      fail("boundary wires do not match the signature");

    std::unordered_set<WireId> seen;
    auto define = [&](WireId &wire) {
      if (!seen.insert(wire).second)
        fail("wire '" + wire + "' is defined twice");
    };
    std::unordered_set<WireId> outstanding;
    // The circuit input each outstanding qubit continues, if any.
    std::unordered_map<WireId, std::size_t> inputs;
    std::unordered_set<WireId> bits;
    for (std::size_t k = 0; k < boundary.q_in.size(); ++k) {
      define(boundary.q_in[k]);
      outstanding.insert(boundary.q_in[k]);
      inputs[boundary.q_in[k]] = k;
    }
    for (WireId &bit : boundary.c_in) {
      define(bit);
      bits.insert(bit);
    }
    for (NodeType &node : this->nodes) {
      Wires &node_wires = node.get_wires();
      std::vector<std::optional<std::size_t>> carried(node_wires.q_out.size());
      for (std::size_t k = 0; k < node_wires.q_in.size(); ++k) {
        WireId &qubit = node_wires.q_in[k];
        if (!outstanding.erase(qubit))
          fail("qubit '" + qubit + "' is not outstanding");
        auto input = inputs.find(qubit);
        if (input == inputs.end())
          continue;
        if (std::optional<std::size_t> output = node.trace(k))
          carried[*output] = input->second;
        inputs.erase(input);
      }
      for (WireId &bit : node_wires.c_in)
        if (!bits.contains(bit))
          fail("bit '" + bit + "' is not defined");
      for (std::size_t k = 0; k < node_wires.q_out.size(); ++k) {
        define(node_wires.q_out[k]);
        outstanding.insert(node_wires.q_out[k]);
        if (carried[k])
          inputs[node_wires.q_out[k]] = *carried[k];
      }
      for (WireId &bit : node_wires.c_out) {
        define(bit);
        bits.insert(bit);
      }
    }

    traced.assign(boundary.q_in.size(), std::nullopt);
    for (std::size_t k = 0; k < boundary.q_out.size(); ++k) {
      WireId &qubit = boundary.q_out[k];
      if (!outstanding.erase(qubit))
        fail("output qubit '" + qubit + "' is not outstanding");
      if (auto input = inputs.find(qubit); input != inputs.end())
        traced[input->second] = k;
    }
    if (!outstanding.empty())
      fail("qubit '" + *outstanding.begin() + "' is not an output");
    std::unordered_set<WireId> outputs;
    for (WireId &bit : boundary.c_out)
      if (!bits.contains(bit) || !outputs.insert(bit).second)
        fail("output bit '" + bit + "' is not a distinct defined bit");
  }
  virtual ~Circuit() = default;

  Signature &get_signature() { return signature; }
  Wires &get_wires() { return wires; }
  std::vector<NodeType> &get_nodes() { return nodes; }
  /// The qubit output that qubit input k reaches through the nodes, or
  /// nullopt if it ends.
  std::optional<std::size_t> trace(std::size_t k) { return traced[k]; }

  /// Whether each qubit has the kind each node that reads it expects, and the
  /// signature's kind at the outputs. Circuit types add their own checks.
  virtual bool validate() {
    std::unordered_map<WireId, QubitKind> kinds;
    for (std::size_t k = 0; k < wires.q_in.size(); ++k)
      kinds[wires.q_in[k]] = signature.q_in[k];
    for (NodeType &node : nodes) {
      Wires &node_wires = node.get_wires();
      Signature &node_signature = node.get_signature();
      for (std::size_t k = 0; k < node_wires.q_in.size(); ++k)
        if (kinds[node_wires.q_in[k]] != node_signature.q_in[k])
          return false;
      for (std::size_t k = 0; k < node_wires.q_out.size(); ++k)
        kinds[node_wires.q_out[k]] = node_signature.q_out[k];
    }
    for (std::size_t k = 0; k < wires.q_out.size(); ++k)
      if (kinds[wires.q_out[k]] != signature.q_out[k])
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
