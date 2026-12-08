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
// TODO: validate(): outcome-map shape.
struct Gadget {
  /// Throws std::invalid_argument unless the realization's qubit inputs
  /// (outputs) number the input (output) codes' physical qubits, and the
  /// logical action's number their logical qubits.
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

private:
  std::string name;
  std::vector<std::shared_ptr<SubsystemCode>> in_codes;
  std::vector<std::shared_ptr<SubsystemCode>> out_codes;
  SemanticCircuit logical_action;
  InstructionCircuit realization;
  OutcomeMap outcome_map;
};

/// A call to a gadget; its qubit wires are code blocks.
struct GadgetNode : Node {
  /// Throws std::invalid_argument unless the wires fit the gadget's signature.
  GadgetNode(std::shared_ptr<Gadget> gadget, Wires wires)
      : Node(std::move(wires)), gadget(std::move(gadget)) {
    check_signature(this->gadget->get_signature());
  }
  Gadget &get_gadget() { return *gadget; }

private:
  std::shared_ptr<Gadget> gadget;
};

/// A circuit of gadget calls, joined by code blocks and classical wires.
// TODO: Check that each block carries the code its consumer expects.
struct GadgetCircuit : Circuit<GadgetNode> {
  explicit GadgetCircuit(Wires wires = {}) : Circuit(std::move(wires)) {}

  using Circuit::append;

  /// Appends a GadgetNode built from gadget and wires.
  std::size_t append(std::shared_ptr<Gadget> gadget, Wires wires) {
    return append(GadgetNode(std::move(gadget), std::move(wires)));
  }
};

/// The redundancies in a gadget that let us detect and correct errors. Each
/// entry is an extended outcome parity: over the realization's outcomes and
/// the input codes' virtual outcomes.
// TODO: validate() against the target: outcome references exist, and one
// output syndrome per independent generator of the output codes.
struct GadgetContract {
  GadgetContract(std::shared_ptr<Gadget> target,
                 std::vector<ParityExpr> detectors,
                 std::vector<ParityExpr> inactive_detectors = {},
                 std::vector<ParityExpr> heralding_detectors = {},
                 std::vector<ParityExpr> output_syndromes = {})
      : target(std::move(target)), detectors(std::move(detectors)),
        inactive_detectors(std::move(inactive_detectors)),
        heralding_detectors(std::move(heralding_detectors)),
        output_syndromes(std::move(output_syndromes)) {}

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
