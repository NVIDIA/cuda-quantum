/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/circuit/Instructions.h"
#include "cudaq/gadgets/codes/SubsystemCode.h"
#include <memory>

namespace cudaq::gadgets {
inline namespace v0 {

/// XOR of distinct outcomes and a constant offset.
struct ParityExpr {
  std::vector<OutcomeRef> refs;
  bool offset = false;
};

/// Logical outcomes as parities of measurements m and input virtual outcomes
/// v_in: o = A m + B v_in + b.
using OutcomeMap = std::vector<std::pair<OutcomeRef, ParityExpr>>;

/// Code blocks bind to wires by position: the realization's qubit inputs are
/// the in_codes' physical qubits in order, and the logical action's are their
/// logical qubits; outputs likewise with out_codes.
// TODO: Outcome-map references to input virtual outcomes.
class Gadget {
public:
  /// Throws std::invalid_argument unless the realization's qubit inputs
  /// (outputs) number the input (output) codes' physical qubits, the logical
  /// action's number their logical qubits, and outcome_map defines each
  /// logical classical output once from bits the realization measures.
  Gadget(std::string name, std::vector<std::shared_ptr<SubsystemCode>> in_codes,
         std::vector<std::shared_ptr<SubsystemCode>> out_codes,
         SemanticCircuit logical_action, InstructionCircuit realization,
         OutcomeMap outcome_map = {});
  Gadget &operator=(Gadget &) = delete;

  std::string &get_name() { return name; }
  std::vector<std::shared_ptr<SubsystemCode>> &get_in_codes() {
    return in_codes;
  }
  std::vector<std::shared_ptr<SubsystemCode>> &get_out_codes() {
    return out_codes;
  }
  SemanticCircuit &get_logical_action() { return logical_action; }
  InstructionCircuit &get_realization() { return realization; }
  OutcomeMap &get_outcome_map() { return outcome_map; }
  /// One real qubit per input (output) code block, and the logical action's
  /// classical inputs and outputs.
  Signature get_signature() {
    Wires &logical = logical_action.get_wires();
    return {std::vector<QubitKind>(in_codes.size(), QubitKind::Real),
            std::vector<QubitKind>(out_codes.size(), QubitKind::Real),
            logical.c_in.size(), logical.c_out.size()};
  }
  /// The output code block that input block k's qubits reach through the
  /// realization, or nullopt if none survive.
  std::optional<std::size_t> trace(std::size_t k) { return traced[k]; }

  /// Whether the surviving qubits of each input block reach one output block,
  /// which continues no other input block.
  bool validate();

private:
  std::string name;
  std::vector<std::shared_ptr<SubsystemCode>> in_codes;
  std::vector<std::shared_ptr<SubsystemCode>> out_codes;
  SemanticCircuit logical_action;
  InstructionCircuit realization;
  OutcomeMap outcome_map;
  /// The output block each input block reaches.
  std::vector<std::optional<std::size_t>> traced;
};

/// A call to a gadget; its qubit wires are code blocks.
class GadgetNode : public Node {
public:
  /// Throws std::invalid_argument unless the wires fit the gadget's signature.
  GadgetNode(std::shared_ptr<Gadget> gadget, Wires wires)
      : Node(std::move(wires), gadget->get_signature()),
        gadget(std::move(gadget)) {}
  Gadget &get_gadget() { return *gadget; }
  /// Code block k continues as the gadget traces it.
  std::optional<std::size_t> trace(std::size_t k) { return gadget->trace(k); }

private:
  std::shared_ptr<Gadget> gadget;
};

/// A circuit of gadget calls, joined by code blocks and classical wires.
// TODO: validate() that each block carries the code its consumer expects.
class GadgetCircuit : public Circuit<GadgetNode> {
public:
  using Circuit::Circuit;
};

/// The redundancies in a gadget that let us detect and correct errors. Each
/// entry is an extended outcome parity: over the realization's outcomes and
/// the input codes' virtual outcomes. Output syndromes: one per output code
/// generator, redundant ones included.
// TODO: Constructor check that outcome references exist, once input virtual
// outcomes can be referred to.
class GadgetContract {
public:
  /// Throws std::invalid_argument unless there is one output syndrome per
  /// generator of the target's output codes.
  GadgetContract(std::shared_ptr<Gadget> target,
                 std::vector<ParityExpr> detectors,
                 std::vector<ParityExpr> inactive_detectors = {},
                 std::vector<ParityExpr> heralding_detectors = {},
                 std::vector<ParityExpr> output_syndromes = {});

  Gadget &get_target() { return *target; }
  std::vector<ParityExpr> &get_detectors() { return detectors; }
  std::vector<ParityExpr> &get_inactive_detectors() {
    return inactive_detectors;
  }
  std::vector<ParityExpr> &get_heralding_detectors() {
    return heralding_detectors;
  }
  std::vector<ParityExpr> &get_output_syndromes() { return output_syndromes; }

private:
  std::shared_ptr<Gadget> target;
  std::vector<ParityExpr> detectors;
  std::vector<ParityExpr> inactive_detectors;
  std::vector<ParityExpr> heralding_detectors;
  std::vector<ParityExpr> output_syndromes;
};

} // namespace v0
} // namespace cudaq::gadgets
