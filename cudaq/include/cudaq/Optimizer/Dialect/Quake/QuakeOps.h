/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/Optimizer/Dialect/CC/CCTypes.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeInterfaces.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeTypes.h"
#include "cudaq/Optimizer/Dialect/Traits.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include <cstddef>
#include <optional>

//===----------------------------------------------------------------------===//
// Canonicalizer functions.
//===----------------------------------------------------------------------===//

namespace cudaq::quake {
mlir::Value createConstantAlloca(mlir::PatternRewriter &builder,
                                 mlir::Location loc, mlir::OpResult result,
                                 mlir::ValueRange args);

void getResetEffectsImpl(
    mlir::SmallVectorImpl<
        mlir::SideEffects::EffectInstance<mlir::MemoryEffects::Effect>>
        &effects,
    mlir::MutableArrayRef<mlir::OpOperand> targets);
void getMeasurementEffectsImpl(
    mlir::SmallVectorImpl<
        mlir::SideEffects::EffectInstance<mlir::MemoryEffects::Effect>>
        &effects,
    mlir::MutableArrayRef<mlir::OpOperand> targets);
void getOperatorEffectsImpl(
    mlir::SmallVectorImpl<
        mlir::SideEffects::EffectInstance<mlir::MemoryEffects::Effect>>
        &effects,
    mlir::MutableArrayRef<mlir::OpOperand> controls,
    mlir::MutableArrayRef<mlir::OpOperand> targets);

mlir::ParseResult genericOpParse(mlir::OpAsmParser &parser,
                                 mlir::OperationState &result);
void genericOpPrinter(mlir::OpAsmPrinter &_odsPrinter, mlir::Operation *op,
                      bool isAdj, mlir::OperandRange params,
                      mlir::OperandRange ctrls, mlir::OperandRange targs,
                      mlir::DenseBoolArrayAttr negatedQubitControlsAttr);
} // namespace cudaq::quake

//===----------------------------------------------------------------------===//
// Tablegen generated logic.
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h.inc"

//===----------------------------------------------------------------------===//
// Utility functions to test the form of an operation.
//===----------------------------------------------------------------------===//

// Is \p op in the Quake dialect?
inline bool isQuakeOperation(mlir::Operation *op) {
  if (auto *dialect = op->getDialect())
    return dialect->getNamespace() == "quake";
  return false;
}

namespace cudaq::quake {
namespace detail {
/// Wire inputs and the results that carry the same qubits by position.
struct WireFlow {
  mlir::SmallVector<mlir::Value> inputs;
  mlir::SmallVector<mlir::Value> results;
};

/// Return the one-to-one wire flow for a memory-effect-free operator,
/// measurement, or reset that owns no regions and has no successors.
/// Operator inputs contain controls followed by targets in interface order.
/// Measurement and reset inputs contain targets in interface order.
/// Every operand and result must be a wire; `getThreadedWireFlow` accepts mixed
/// forms. Unsupported forms and mismatched input and result shapes return no
/// value.
std::optional<WireFlow> getWireFlow(mlir::Operation *operation);

/// True if the operation may modify memory or has effects that cannot be
/// determined. Read-only operations (e.g. `quake.exp_pauli` reading a dynamic
/// Pauli word) return false: they cannot change which qubit a wire or
/// reference denotes.
bool mayModifyMemory(mlir::Operation *operation);

/// Return the wire flow of an operator, measurement, or reset, ignoring
/// the operands that thread no wire. A `ref`, `veq`, or `control` operand has
/// no corresponding result, so only the wire operands are paired with the wire
/// results by position. Unlike `getWireFlow`, this accepts the mixed
/// forms that arise when some operands are still in reference or control form.
/// Unsupported forms and mismatched input and result shapes return no value.
std::optional<WireFlow> getThreadedWireFlow(mlir::Operation *operation);
} // namespace detail

/// Returns true if and only if any quantum operand has type `!quake.ref` or
/// `!quake.veq`.
inline bool hasReference(mlir::Operation *op) {
  for (mlir::Value opnd : op->getOperands())
    if (isQuantumReferenceType(opnd.getType()))
      return true;
  return false;
}

/// Return the static size of a `!quake.veq` Value. Looks through RelaxSizeOp
/// when the surface type is dynamically sized but the inner value has a known
/// size.
inline std::optional<std::size_t> getVeqSize(mlir::Value v) {
  auto veqTy = mlir::dyn_cast<cudaq::quake::VeqType>(v.getType());
  if (!veqTy)
    return std::nullopt;
  if (veqTy.hasSpecifiedSize())
    return veqTy.getSize();
  if (auto relaxOp = v.getDefiningOp<cudaq::quake::RelaxSizeOp>()) {
    // RelaxSizeOp verifier guarantees input is VeqType when result is VeqType.
    return getVeqSize(relaxOp.getInputVec());
  }
  return std::nullopt;
}

/// Return whether \p target is a single quantum value rather than an aggregate
/// vector.
bool isScalarQubitTarget(mlir::Value target);

/// Returns true if and only if any quantum operand has type `!quake.ref`.
inline bool hasNonVectorReference(mlir::Operation *op) {
  for (mlir::Value opnd : op->getOperands())
    if (isa<cudaq::quake::RefType>(opnd.getType()))
      return true;
  return false;
}

/// Returns true if and only if all quantum operands do not have type
/// `!quake.wire` or `!quake.control`.
inline bool isAllReferences(mlir::Operation *op) {
  for (mlir::Value opnd : op->getOperands())
    if (isQuantumValueType(opnd.getType()))
      return false;
  return true;
}

/// Returns true if and only if all quantum operands have type `!quake.wire` or
/// `!quake.control`.
inline bool isAllValues(mlir::Operation *op) {
  for (mlir::Value opnd : op->getOperands())
    if (isQuantumReferenceType(opnd.getType()))
      return false;
  return true;
}

/// Returns true if and only if \p op is in the intermediate quantum load/store
/// (QLS) form.
inline bool isWrapped(mlir::Operation *op) {
  for (mlir::Value val : op->getOperands())
    if (isa<cudaq::quake::WireType>(val.getType()) &&
        !val.getDefiningOp<cudaq::quake::UnwrapOp>())
      return false;
  for (mlir::Value val : op->getResults())
    if (isa<cudaq::quake::WireType>(val.getType()))
      for (auto *u : val.getUsers())
        if (!isa<cudaq::quake::WrapOp>(u))
          return false;
  return true;
}

/// Returns true if and only if \p op is fully in linear-value form.
/// Linear-value form is defined such that the Op, \p op, is not in full (or
/// partial) memory-SSA form and is not in the intermediate QLS form.
inline bool isLinearValueForm(mlir::Operation *op) {
  return isa<cudaq::quake::NullWireOp, cudaq::quake::SinkOp>(op) ||
         (isAllValues(op) && !isWrapped(op));
}
inline bool isLinearValueForm(mlir::Value val) {
  if (auto *op = val.getDefiningOp())
    return isLinearValueForm(op);
  return isQuantumValueType(val.getType());
}

template <typename OP>
constexpr bool isMeasure = std::is_same_v<OP, cudaq::quake::MxOp> ||
                           std::is_same_v<OP, cudaq::quake::MyOp> ||
                           std::is_same_v<OP, cudaq::quake::MzOp>;

/// Return true when \p op is a one-target operator for which a `veq` operand
/// in the target position means "apply this operator to every element of the
/// vector". Multi-qubit operators (`swap`, `exp_pauli`, custom unitaries) are
/// excluded: for those a `veq` target is the operand list of a single N-qubit
/// gate, not a broadcast.
inline bool isBroadcastOperator(mlir::Operation *op) {
  return mlir::isa<cudaq::quake::HOp, cudaq::quake::PhasedRxOp,
                   cudaq::quake::R1Op, cudaq::quake::RxOp, cudaq::quake::RyOp,
                   cudaq::quake::RzOp, cudaq::quake::SOp, cudaq::quake::TOp,
                   cudaq::quake::U2Op, cudaq::quake::U3Op, cudaq::quake::XOp,
                   cudaq::quake::YOp, cudaq::quake::ZOp>(op);
}

//===----------------------------------------------------------------------===//
// Control and wire helpers.
//===----------------------------------------------------------------------===//

/// Return true when any control vector cannot be expanded into a statically
/// known number of scalar references.
bool hasUnresolvedControlVeq(mlir::ValueRange controls);

/// Return one polarity per control, where `true` marks a negated control.
/// Controls without an explicit polarity are positive.
mlir::SmallVector<bool>
getControlPolarities(mlir::ValueRange controls,
                     std::optional<mlir::ArrayRef<bool>> negatedControls = {});
mlir::SmallVector<bool> getControlPolarities(OperatorInterface op);

/// The controls and polarities resulting from expanding statically sized
/// vector controls. Controls with unresolved vector sizes remain intact for
/// callers that can lower them without making the predicate scalar.
struct ExpandedControlVeqs {
  mlir::SmallVector<mlir::Value> controls;
  mlir::SmallVector<bool> polarities;
  bool didExpand = false;
};

/// Expand controls with statically known vector sizes into scalar references,
/// including vectors whose known size is visible through RelaxSizeOp. Unknown
/// vector controls are preserved for callers that support them.
ExpandedControlVeqs
expandKnownSizedControlVeqs(mlir::OpBuilder &builder, mlir::Location location,
                            mlir::ValueRange controls,
                            mlir::ArrayRef<bool> polarities);

/// Return the types of a Quake operator's wire operands in wire-result order:
/// controls first, then targets.
mlir::SmallVector<mlir::Type> getWireResultTypes(mlir::ValueRange controls,
                                                 mlir::ValueRange targets);

/// Collect the threaded values of a Quake operator's controls and targets in
/// its wire-result order.
mlir::SmallVector<mlir::Value> getWireValues(mlir::ValueRange controls,
                                             mlir::ValueRange targets);

/// Update controls and targets to the corresponding wire results of the
/// newly created operator op. The ranges must hold the values op was
/// created with.
void threadWireResults(OperatorInterface op,
                       mlir::MutableArrayRef<mlir::Value> controls,
                       mlir::MutableArrayRef<mlir::Value> targets);

/// Create a Quake gate and update controls and targets to its latest wire
/// results. Reference operands are returned unchanged.
template <typename Op>
inline Op createAndThreadGate(mlir::OpBuilder &builder, mlir::Location location,
                              mlir::UnitAttr isAdj, mlir::ValueRange parameters,
                              mlir::MutableArrayRef<mlir::Value> controls,
                              mlir::MutableArrayRef<mlir::Value> targets,
                              mlir::DenseBoolArrayAttr negatedControls = {}) {
  auto resultTypes = getWireResultTypes(controls, targets);
  auto op = Op::create(builder, location, resultTypes, isAdj, parameters,
                       controls, targets, negatedControls);
  threadWireResults(op, controls, targets);
  return op;
}

/// Terse forms of `createAndThreadGate`. A lone `Value &` or a
/// `SmallVectorImpl<Value> &` converts implicitly to `MutableArrayRef<Value>`,
/// so callers pass their controls and targets as ordinary `lvalue`s; each is
/// updated in place to the gate's latest wire result. Reference operands are
/// left unchanged, so the same call works in both reference and value form.
template <typename Op>
inline Op createGate(mlir::OpBuilder &builder, mlir::Location location,
                     bool isAdj, mlir::ValueRange parameters,
                     mlir::MutableArrayRef<mlir::Value> controls,
                     mlir::MutableArrayRef<mlir::Value> targets) {
  return createAndThreadGate<Op>(
      builder, location, isAdj ? builder.getUnitAttr() : mlir::UnitAttr{},
      parameters, controls, targets);
}
template <typename Op>
inline Op createGate(mlir::OpBuilder &builder, mlir::Location location,
                     mlir::ValueRange parameters,
                     mlir::MutableArrayRef<mlir::Value> controls,
                     mlir::MutableArrayRef<mlir::Value> targets) {
  return createGate<Op>(builder, location, /*isAdj=*/false, parameters,
                        controls, targets);
}
template <typename Op>
inline Op createGate(mlir::OpBuilder &builder, mlir::Location location,
                     mlir::MutableArrayRef<mlir::Value> controls,
                     mlir::MutableArrayRef<mlir::Value> targets) {
  return createGate<Op>(builder, location, /*isAdj=*/false, mlir::ValueRange{},
                        controls, targets);
}
template <typename Op>
inline Op createGate(mlir::OpBuilder &builder, mlir::Location location,
                     bool isAdj, mlir::MutableArrayRef<mlir::Value> targets) {
  return createGate<Op>(builder, location, isAdj, mlir::ValueRange{},
                        mlir::MutableArrayRef<mlir::Value>{}, targets);
}
template <typename Op>
inline Op createGate(mlir::OpBuilder &builder, mlir::Location location,
                     mlir::MutableArrayRef<mlir::Value> targets) {
  return createGate<Op>(builder, location, /*isAdj=*/false, targets);
}

/// used to unwrap `!quake.control` from `quake.from_control`
inline mlir::Value unwrapFromControlVal(mlir::Value value) {
  while (auto fromControl = value.getDefiningOp<cudaq::quake::FromControlOp>())
    value = fromControl.getCtrlbit();
  return value;
}

/// take input `veq` and find it's defining op
inline mlir::Value getKnownAllocaVeq(mlir::Value veq) {
  if (auto relax = veq.getDefiningOp<cudaq::quake::RelaxSizeOp>())
    veq = relax.getInputVec();

  if (!veq.getDefiningOp<cudaq::quake::AllocaOp>())
    return {};

  return veq;
}

} // namespace cudaq::quake
