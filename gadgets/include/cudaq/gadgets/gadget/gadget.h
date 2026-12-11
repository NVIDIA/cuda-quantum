/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/circuit/instructions.h"
#include "cudaq/gadgets/codes/subsystem_code.h"
#include <memory>
#include <unordered_set>

namespace cudaq::gadgets {
inline namespace v0 {

/// An input virtual outcome, (input code index, generator index): the value of
/// that generator of that input code on the incoming state. Known to analysis,
/// but not measured by the gadget.
using virtual_outcome = std::pair<std::size_t, std::size_t>;

/// An extended outcome parity: the XOR of realization outcomes (classical
/// output bits of the realization), input virtual outcomes, and a shift.
struct extended_outcome_parity {
  std::vector<wire_id> realization_outcomes;
  std::vector<virtual_outcome> virtual_outcomes = {};
  bool shift = false;
};

/// Logical outcomes as parities of measurements m and input virtual outcomes
/// v_in: o = A m + B v_in + b. Entry i is row i, giving the logical action's
/// classical output i.
using outcome_map = std::vector<extended_outcome_parity>;

/// A gadget's interface: the code of each input and output block, and its
/// classical input and output counts. Codes are compared by pointer: a code is
/// created once and shared, so a copy is a different code.
struct gadget_signature {
  std::vector<std::shared_ptr<subsystem_code>> in_codes;
  std::vector<std::shared_ptr<subsystem_code>> out_codes;
  std::size_t bit_inputs = 0;
  std::size_t bit_outputs = 0;

  /// One real qubit per code block.
  signature to_signature() const {
    return {std::vector<qubit_kind>(in_codes.size(), qubit_kind::real),
            std::vector<qubit_kind>(out_codes.size(), qubit_kind::real),
            bit_inputs, bit_outputs};
  }
};

/// Code blocks bind to wires by position: the realization's qubit inputs are
/// the in_codes' physical qubits in order, and the logical action's are their
/// logical qubits; outputs likewise with out_codes.
class gadget {
public:
  /// Throws std::invalid_argument unless every code is set, the realization's
  /// qubit inputs (outputs) number the input (output) codes' physical qubits,
  /// the logical action's number their logical qubits, both take the same
  /// number of classical inputs, and outcome_map has one
  /// parity per logical classical output, over the gadget's outcomes (see
  /// has_outcomes).
  gadget(const std::string &name,
         const std::vector<std::shared_ptr<subsystem_code>> &in_codes,
         const std::vector<std::shared_ptr<subsystem_code>> &out_codes,
         const semantic_circuit &logical_action,
         const instruction_circuit &realization,
         const outcome_map &outcome_map);
  gadget(const gadget &) = default;
  gadget &operator=(const gadget &) = delete;

  const std::string &get_name() const { return name; }
  const std::vector<std::shared_ptr<subsystem_code>> &get_in_codes() const {
    return in_codes;
  }
  const std::vector<std::shared_ptr<subsystem_code>> &get_out_codes() const {
    return out_codes;
  }
  const semantic_circuit &get_logical_action() const { return logical_action; }
  const instruction_circuit &get_realization() const { return realization; }
  const outcome_map &get_outcome_map() const { return outcomes; }
  /// Whether parity's realization outcomes are distinct bits the realization
  /// measures and its virtual outcomes are distinct generators of input codes.
  bool has_outcomes(const extended_outcome_parity &parity) const;
  /// The input and output codes, and the logical action's classical inputs
  /// and outputs.
  gadget_signature get_gadget_signature() const {
    auto &logical = logical_action.get_wires();
    return {in_codes, out_codes, logical.bit_inputs.size(),
            logical.bit_outputs.size()};
  }
  /// One real qubit per input (output) code block, and the logical action's
  /// classical inputs and outputs.
  signature get_signature() const {
    return get_gadget_signature().to_signature();
  }
  /// The output code block that the qubits of input block k reach
  /// through the realization, or none if none survive. Throws
  /// std::out_of_range unless k is an input block.
  std::optional<std::size_t> trace(std::size_t k) const { return traced.at(k); }

  /// Whether the logical action, the realization, and every code are legal, and
  /// the surviving qubits of each input block reach one output block, which
  /// continues no other input block.
  bool check_legal() const;

private:
  std::string name;
  std::vector<std::shared_ptr<subsystem_code>> in_codes;
  std::vector<std::shared_ptr<subsystem_code>> out_codes;
  semantic_circuit logical_action;
  instruction_circuit realization;
  outcome_map outcomes;
  /// The bits the realization measures.
  std::unordered_set<wire_id> measured;
  /// The output block each input block reaches.
  std::vector<std::optional<std::size_t>> traced;
};

/// A call to a gadget; its qubit wires are code blocks.
class gadget_node : public node {
public:
  /// Throws std::invalid_argument unless gadget is set and the wires fit its
  /// signature.
  gadget_node(const std::shared_ptr<gadget> &gadget, const wires &wires);
  const gadget &get_gadget() const { return *callee; }
  /// Code block k continues as the gadget traces it.
  std::optional<std::size_t> trace(std::size_t k) const {
    return callee->trace(k);
  }
  /// Whether the gadget is legal.
  bool check_legal() const { return callee->check_legal(); }

private:
  std::shared_ptr<gadget> callee;
};

/// A circuit of gadget calls, joined by code blocks and classical wires. Codes
/// are compared by pointer (see gadget_signature).
class gadget_circuit : public circuit<gadget_node> {
public:
  /// Takes ownership of nodes. Throws std::invalid_argument unless every code
  /// in signature is set and the wiring is sound (see circuit).
  gadget_circuit(const gadget_signature &signature, const wires &wires,
                 std::vector<gadget_node> &&nodes);

  const gadget_signature &get_gadget_signature() const { return gadget_sig; }

  /// Whether each block carries the code each node that reads it expects, and
  /// the signature's code at the outputs.
  bool check_legal() const override;

private:
  gadget_signature gadget_sig;
};

/// The redundancies in a gadget that let us detect and correct errors. Each
/// entry is an extended outcome parity: over the realization's outcomes and
/// the input codes' virtual outcomes. Output syndromes: one per output code
/// generator, redundant ones included.
struct gadget_contract {
  std::shared_ptr<gadget> target;
  std::vector<extended_outcome_parity> detectors;
  std::vector<extended_outcome_parity> output_syndromes;
  std::vector<extended_outcome_parity> inactive_detectors = {};
  std::vector<extended_outcome_parity> heralding_detectors = {};

  /// Whether target is set and legal, there is one output syndrome per
  /// generator of its output codes, and every reference is one of its outcomes
  /// (see gadget::has_outcomes).
  bool check_legal() const;
};

} // namespace v0
} // namespace cudaq::gadgets
