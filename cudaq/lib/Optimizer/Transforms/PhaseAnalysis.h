/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include <cassert>
#include <memory>

namespace cudaq::opt {

// ============================================================================
// Phase algebra
// ============================================================================

struct PhaseVariable {
  size_t idx;
  PhaseVariable(size_t index) : idx(index) {}
  bool operator==(PhaseVariable other) { return idx == other.idx; }
};

using PhaseKey = std::pair<llvm::SmallVector<unsigned, 4>, bool>;

struct PhaseKeyInfo {
  static PhaseKey getEmptyKey() { return {{unsigned(-1)}, false}; }
  static PhaseKey getTombstoneKey() { return {{unsigned(-1)}, true}; }
  static unsigned getHashValue(const PhaseKey &k) {
    auto h = llvm::hash_value(k.second);
    for (auto idx : k.first)
      h = llvm::hash_combine(h, idx);
    return (unsigned)h;
  }
  static bool isEqual(const PhaseKey &a, const PhaseKey &b) { return a == b; }
};

/// A `Phase` is an exclusive sum of `PhaseVariable`s plus an inversion flag.
/// Two rotations on qubits with equal Phases can be merged into one rotation.
class Phase {
  llvm::SetVector<PhaseVariable *> vars;
  bool isInverted;

public:
  Phase() : isInverted(false) {}
  Phase(PhaseVariable *var) : isInverted(false) { vars.insert(var); }

  bool operator==(Phase other) {
    for (auto var : vars)
      if (!other.vars.contains(var))
        return false;
    for (auto var : other.vars)
      if (!vars.contains(var))
        return false;
    return isInverted == other.isInverted;
  }

  static Phase sum(const Phase &p1, const Phase &p2) {
    Phase p;
    for (auto var : p1.vars)
      p.vars.insert(var);
    for (auto var : p2.vars)
      if (p.vars.contains(var))
        p.vars.remove(var);
      else
        p.vars.insert(var);
    p.isInverted = (p1.isInverted != p2.isInverted);
    return p;
  }

  static Phase invert(const Phase &p1) {
    Phase p;
    p.vars.insert(p1.vars.begin(), p1.vars.end());
    p.isInverted = !p1.isInverted;
    return p;
  }

  PhaseKey toKey() const {
    llvm::SmallVector<unsigned, 4> indices;
    for (auto *var : vars)
      indices.push_back(var->idx);
    llvm::sort(indices);
    return {indices, isInverted};
  }
};

// ============================================================================
// Phase propagation over wires
// ============================================================================

// AXIS-SPECIFIC: the Z-axis rotations, which leave a wire's phase unchanged.
inline bool isZAxisRotation(mlir::Operation *op) {
  return mlir::isa<cudaq::quake::RzOp, cudaq::quake::SOp, cudaq::quake::TOp,
                   cudaq::quake::ZOp>(op);
}

// AXIS-SPECIFIC: could allow controlled y and z here
/// Return whether \p op is a `quake.x` with one control, on wires only.
inline bool isWireCNOT(mlir::Operation *op) {
  if (!mlir::isa<cudaq::quake::XOp>(op))
    return false;
  auto opi = mlir::dyn_cast<cudaq::quake::OperatorInterface>(op);
  if (!opi || opi.getControls().size() != 1)
    return false;
  for (auto operand : cudaq::quake::getQuantumOperands(op))
    if (!mlir::isa<cudaq::quake::WireType>(operand.getType()))
      return false;
  return true;
}

/// Return whether the phase analysis cannot follow wires through \p op. Only a
/// CNOT, or an uncontrolled X, swap, `quake.phase`, or Z-axis rotation, on
/// wires keeps each wire's phase a parity of the inputs.
// TODO: Fold through a Toffoli by keeping its controls' phases and giving its
// target a fresh phase variable. Phase folding would then have to follow all
// three of its wires.
inline bool isPhaseAnalysisBlocker(mlir::Operation *op) {
  if (isWireCNOT(op))
    return false;
  if (!mlir::isa<cudaq::quake::XOp, cudaq::quake::SwapOp,
                 cudaq::quake::PhaseOp>(op) &&
      !isZAxisRotation(op))
    return true;
  if (!mlir::cast<cudaq::quake::OperatorInterface>(op).getControls().empty())
    return true;
  // TODO: support other qubit types (ref, veq)
  for (auto operand : cudaq::quake::getQuantumOperands(op))
    if (!mlir::isa<cudaq::quake::WireType>(operand.getType()))
      return true;
  return false;
}

/// Return whether \p op has a quantum operand or result.
inline bool hasQuantumValues(mlir::Operation *op) {
  auto isQuantum = [](mlir::Value v) {
    return cudaq::quake::isQuantumType(v.getType());
  };
  return llvm::any_of(op->getOperands(), isQuantum) ||
         llvm::any_of(op->getResults(), isQuantum);
}

/// The phase of each wire, updated one operation at a time.
class WirePhases {
  llvm::DenseMap<mlir::Value, Phase> phases;

public:
  Phase get(mlir::Value v) { return phases.at(v); }
  void set(mlir::Value v, Phase p) { phases[v] = p; }

  /// Compute and store the phases for the results of \p op
  /// Return false, changing nothing, if \p op is not phase-traceable.
  bool step(mlir::Operation *op) {
    if (isPhaseAnalysisBlocker(op))
      return false;
    auto opi = mlir::cast<cudaq::quake::OperatorInterface>(op);
    if (isWireCNOT(op)) {
      Phase ctrlPhase = get(opi.getControls().front());
      Phase tgtPhase = get(opi.getTarget(0));
      set(op->getResult(0), ctrlPhase);
      if (auto negations = opi.getNegatedControls())
        if (negations->front())
          ctrlPhase = Phase::invert(ctrlPhase);
      set(op->getResult(1), Phase::sum(ctrlPhase, tgtPhase));
    } else if (mlir::isa<cudaq::quake::XOp>(op)) {
      // AXIS-SPECIFIC: Would want to handle y and z gates here too
      set(op->getResult(0), Phase::invert(get(opi.getTarget(0))));
    } else if (mlir::isa<cudaq::quake::SwapOp>(op)) {
      Phase p0 = get(opi.getTarget(0));
      Phase p1 = get(opi.getTarget(1));
      set(op->getResult(0), p1);
      set(op->getResult(1), p0);
    } else {
      // A Z-axis rotation or `quake.phase` keeps its target's phase.
      set(op->getResult(0), get(opi.getTarget(0)));
    }
    return true;
  }
};

/// Return whether \p block leaves the phase of every wire argument unchanged:
/// terminator operand `i` carries the phase of block argument `i`. This holds
/// for a `cc.loop` body or a `cc.if` region whose wire-level linear map is the
/// identity, so its Z-axis rotations commute with the rest of the block.
/// Conservatively false if a quantum op is not phase-tractable, if a wire
/// enters the block other than as an argument, or if the block has an op with
/// regions.
inline bool isPhaseInvariant(mlir::Block &block) {
  WirePhases phases;
  llvm::SmallVector<std::unique_ptr<PhaseVariable>> vars;
  for (auto arg : block.getArguments())
    if (mlir::isa<cudaq::quake::WireType>(arg.getType())) {
      auto &var = vars.emplace_back(
          std::make_unique<PhaseVariable>(arg.getArgNumber()));
      phases.set(arg, Phase(var.get()));
    }

  for (auto &op : block.without_terminator()) {
    if (op.getNumRegions())
      return false;
    if (!hasQuantumValues(&op))
      continue;
    for (auto operand : op.getOperands())
      if (cudaq::quake::isQuantumType(operand.getType()) &&
          operand.getParentBlock() != &block)
        return false;
    if (!phases.step(&op))
      return false;
  }

  auto *term = block.getTerminator();
  if (term->getNumOperands() != block.getNumArguments())
    return false;
  for (auto arg : block.getArguments()) {
    if (!mlir::isa<cudaq::quake::WireType>(arg.getType()))
      continue;
    auto output = term->getOperand(arg.getArgNumber());
    if (output.getParentBlock() != &block ||
        !(phases.get(output) == phases.get(arg)))
      return false;
  }
  return true;
}

} // namespace cudaq::opt
