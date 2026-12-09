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
/// the inCodes' physical qubits in order, and the logical action's are their
/// logical qubits; outputs likewise with outCodes.
// TODO: Outcome-map references to input virtual outcomes.
class Gadget {
public:
  /// Throws std::invalid_argument unless the realization's qubit inputs
  /// (outputs) number the input (output) codes' physical qubits, the logical
  /// action's number their logical qubits, and outcomeMap defines each
  /// logical classical output once from bits the realization measures.
  Gadget(std::string name, std::vector<std::shared_ptr<SubsystemCode>> inCodes,
         std::vector<std::shared_ptr<SubsystemCode>> outCodes,
         SemanticCircuit logicalAction, InstructionCircuit realization,
         OutcomeMap outcomeMap = {});
  Gadget &operator=(Gadget &) = delete;

  const std::string &getName() const { return name; }
  const std::vector<std::shared_ptr<SubsystemCode>> &getInCodes() const {
    return inCodes;
  }
  const std::vector<std::shared_ptr<SubsystemCode>> &getOutCodes() const {
    return outCodes;
  }
  const SemanticCircuit &getLogicalAction() const { return logicalAction; }
  const InstructionCircuit &getRealization() const { return realization; }
  const OutcomeMap &getOutcomeMap() const { return outcomeMap; }
  /// One real qubit per input (output) code block, and the logical action's
  /// classical inputs and outputs.
  Signature getSignature() const {
    auto &logical = logicalAction.getWires();
    return {std::vector<QubitKind>(inCodes.size(), QubitKind::Real),
            std::vector<QubitKind>(outCodes.size(), QubitKind::Real),
            logical.cIn.size(), logical.cOut.size()};
  }
  /// The output code block that the qubits of input block k reach
  /// through the realization, or none if none survive.
  std::optional<std::size_t> trace(std::size_t k) const { return traced[k]; }

  /// Whether the surviving qubits of each input block reach one output block,
  /// which continues no other input block.
  bool validate() const;

private:
  std::string name;
  std::vector<std::shared_ptr<SubsystemCode>> inCodes;
  std::vector<std::shared_ptr<SubsystemCode>> outCodes;
  SemanticCircuit logicalAction;
  InstructionCircuit realization;
  OutcomeMap outcomeMap;
  /// The output block each input block reaches.
  std::vector<std::optional<std::size_t>> traced;
};

/// A call to a gadget; its qubit wires are code blocks.
class GadgetNode : public Node {
public:
  /// Throws std::invalid_argument unless the wires fit the gadget's signature.
  GadgetNode(std::shared_ptr<Gadget> gadget, Wires wires)
      : Node(std::move(wires), gadget->getSignature()),
        gadget(std::move(gadget)) {}
  const Gadget &getGadget() const { return *gadget; }
  /// Code block k continues as the gadget traces it.
  std::optional<std::size_t> trace(std::size_t k) const {
    return gadget->trace(k);
  }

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
                 std::vector<ParityExpr> inactiveDetectors = {},
                 std::vector<ParityExpr> heraldingDetectors = {},
                 std::vector<ParityExpr> outputSyndromes = {});

  const Gadget &getTarget() const { return *target; }
  const std::vector<ParityExpr> &getDetectors() const { return detectors; }
  const std::vector<ParityExpr> &getInactiveDetectors() const {
    return inactiveDetectors;
  }
  const std::vector<ParityExpr> &getHeraldingDetectors() const {
    return heraldingDetectors;
  }
  const std::vector<ParityExpr> &getOutputSyndromes() const {
    return outputSyndromes;
  }

private:
  std::shared_ptr<Gadget> target;
  std::vector<ParityExpr> detectors;
  std::vector<ParityExpr> inactiveDetectors;
  std::vector<ParityExpr> heraldingDetectors;
  std::vector<ParityExpr> outputSyndromes;
};

} // namespace v0
} // namespace cudaq::gadgets
