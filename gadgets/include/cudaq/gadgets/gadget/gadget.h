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

namespace cudaq::gadgets {
inline namespace v0 {

/// XOR of distinct outcomes and a constant offset.
struct parity_expr {
  std::vector<outcome_ref> refs;
  bool offset = false;
};

/// Logical outcomes as parities of measurements m and input virtual outcomes
/// v_in: o = A m + B v_in + b.
using outcome_map = std::vector<std::pair<outcome_ref, parity_expr>>;

/// Code blocks bind to wires by position: the realization's qubit inputs are
/// the in_codes' physical qubits in order, and the logical action's are their
/// logical qubits; outputs likewise with out_codes.
// TODO: Outcome-map references to input virtual outcomes.
class gadget {
public:
  /// Throws std::invalid_argument unless every code is set, the realization's
  /// qubit inputs (outputs) number the input (output) codes' physical qubits,
  /// the logical action's number their logical qubits, and outcome_map defines
  /// each logical classical output once from bits the realization measures.
  gadget(const std::string &name,
         const std::vector<std::shared_ptr<subsystem_code>> &in_codes,
         const std::vector<std::shared_ptr<subsystem_code>> &out_codes,
         const semantic_circuit &logical_action,
         const instruction_circuit &realization,
         const outcome_map &outcome_map);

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
  /// One real qubit per input (output) code block, and the logical action's
  /// classical inputs and outputs.
  signature get_signature() const {
    auto &logical = logical_action.get_wires();
    return {std::vector<qubit_kind>(in_codes.size(), qubit_kind::real),
            std::vector<qubit_kind>(out_codes.size(), qubit_kind::real),
            logical.bit_inputs.size(), logical.bit_outputs.size()};
  }
  /// The output code block that the qubits of input block k reach
  /// through the realization, or none if none survive. Throws
  /// std::out_of_range unless k is an input block.
  std::optional<std::size_t> trace(std::size_t k) const { return traced.at(k); }

  /// Whether the surviving qubits of each input block reach one output block,
  /// which continues no other input block.
  bool check_legal() const;

private:
  std::string name;
  std::vector<std::shared_ptr<subsystem_code>> in_codes;
  std::vector<std::shared_ptr<subsystem_code>> out_codes;
  semantic_circuit logical_action;
  instruction_circuit realization;
  outcome_map outcomes;
  /// The output block each input block reaches.
  std::vector<std::optional<std::size_t>> traced;
};

/// A call to a gadget; its qubit wires are code blocks.
class gadget_node : public node {
public:
  /// Throws std::invalid_argument unless gadget is set and the wires fit its
  /// signature.
  gadget_node(const std::shared_ptr<gadget> &gadget, const wires &wires)
      : node(wires, non_null(gadget, "gadget")->get_signature()),
        callee(gadget) {}
  const gadget &get_gadget() const { return *callee; }
  /// Code block k continues as the gadget traces it.
  std::optional<std::size_t> trace(std::size_t k) const {
    return callee->trace(k);
  }

private:
  std::shared_ptr<gadget> callee;
};

/// A circuit of gadget calls, joined by code blocks and classical wires.
// TODO: check_legal() that each block carries the code its consumer expects.
class gadget_circuit : public circuit<gadget_node> {
public:
  using circuit::circuit;
};

/// The redundancies in a gadget that let us detect and correct errors. Each
/// entry is an extended outcome parity: over the realization's outcomes and
/// the input codes' virtual outcomes. Output syndromes: one per output code
/// generator, redundant ones included.
// TODO: check_legal() that outcome references exist, once input virtual
// outcomes can be referred to.
struct gadget_contract {
  std::shared_ptr<gadget> target;
  std::vector<parity_expr> detectors;
  std::vector<parity_expr> output_syndromes;
  std::vector<parity_expr> inactive_detectors = {};
  std::vector<parity_expr> heralding_detectors = {};

  /// Whether target is set and there is one output syndrome per generator of
  /// its output codes.
  bool check_legal() const;
};

} // namespace v0
} // namespace cudaq::gadgets
