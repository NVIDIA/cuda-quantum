/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "DecompositionPatterns.h"
#include "PassDetails.h"
#include "cudaq/Optimizer/Builder/CompilerNames.h"
#include "cudaq/Optimizer/Builder/RuntimeNames.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeInterfaces.h"
#include "cudaq/Optimizer/Transforms/Passes.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_MULTICONTROLDECOMPOSITION
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

using namespace mlir;

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

static Operation *createOperator(Location loc, StringRef name,
                                 ValueRange parameters,
                                 llvm::MutableArrayRef<Value> controls,
                                 llvm::MutableArrayRef<Value> targets,
                                 OpBuilder &builder) {
  StringAttr nameAttr = builder.getStringAttr(name);
  SmallVector<Value> operands(parameters);
  operands.append(controls.begin(), controls.end());
  operands.append(targets.begin(), targets.end());
  auto segmentSizes = builder.getDenseI32ArrayAttr(
      {static_cast<std::int32_t>(parameters.size()),
       static_cast<std::int32_t>(controls.size()),
       static_cast<std::int32_t>(targets.size())});

  OperationState state(loc, nameAttr);
  state.addOperands(operands);
  state.addTypes(cudaq::quake::getWireResultTypes(controls, targets));
  state.addAttribute(cudaq::runtime::operandSegmentSizes, segmentSizes);
  Operation *createdOp = builder.create(state);
  cudaq::quake::threadWireResults(
      cast<cudaq::quake::OperatorInterface>(createdOp), controls, targets);
  return createdOp;
}

//===----------------------------------------------------------------------===//
// Decomposer
//===----------------------------------------------------------------------===//

namespace {

class Decomposer {
public:
  Decomposer(func::FuncOp func) : builder(func) {
    entryBlock = &(*func.getBody().begin());
  }

  LogicalResult v_decomposition(cudaq::quake::OperatorInterface op);

private:
  LogicalResult extractControls(cudaq::quake::OperatorInterface op,
                                SmallVectorImpl<Value> &newControls,
                                SmallVectorImpl<bool> &negatedControls);

  SmallVector<Value> getAncillas(Location loc, std::size_t numAncillas,
                                 bool useRefSemantics);

  OpBuilder builder;
  Block *entryBlock;
  SmallVector<Value> allocatedRefAncillas;
};

} // namespace

LogicalResult
Decomposer::extractControls(cudaq::quake::OperatorInterface op,
                            SmallVectorImpl<Value> &newControls,
                            SmallVectorImpl<bool> &negatedControls) {
  auto negControls = op.getNegatedControls();
  for (auto [index, control] : llvm::enumerate(op.getControls())) {
    size_t size = 1;
    Type controlTy = control.getType();
    if (isa<cudaq::quake::RefType, cudaq::quake::WireType>(controlTy)) {
      newControls.push_back(control);
    } else if (auto veq = dyn_cast<cudaq::quake::VeqType>(controlTy)) {
      if (!veq.hasSpecifiedSize())
        return failure();
      size = veq.getSize();
      for (size_t i = 0; i < size; ++i)
        newControls.push_back(cudaq::quake::ExtractRefOp::create(
            builder, op.getLoc(), control, i));
    } else
      return failure();
    if (negControls)
      negatedControls.append(size, (*negControls)[index]);
  }
  return success();
}

/// Allocate `!quake.ref` ancillas if op's operands are all refs. Otherwise, the
/// representation is either all wires or a mix of wire/ref semantics.
SmallVector<Value> Decomposer::getAncillas(Location loc,
                                           std::size_t numAncillas,
                                           bool useRefSemantics) {
  if (useRefSemantics) {
    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(entryBlock);
    // If we don't have enough ancillas, allocate some more.
    for (size_t i = allocatedRefAncillas.size(); i < numAncillas; ++i) {
      allocatedRefAncillas.push_back(cudaq::quake::AllocaOp::create(
          builder, loc, cudaq::quake::RefType::get(builder.getContext())));
    }

    return {allocatedRefAncillas.begin(),
            allocatedRefAncillas.begin() + numAncillas};
  }

  SmallVector<Value> ancillas;
  auto wireTy = cudaq::quake::WireType::get(builder.getContext());
  for (size_t i = 0; i < numAncillas; ++i) {
    ancillas.push_back(cudaq::quake::NullWireOp::create(builder, loc, wireTy));
  }
  return ancillas;
}

/// The decomposition happens in 3 stages:
/// 1. compute
/// 2. apply
/// 3. uncompute
LogicalResult Decomposer::v_decomposition(cudaq::quake::OperatorInterface op) {

  builder.setInsertionPoint(op);
  // First, we need to extract controls from any `veq` that might been used as
  // a control for this operation.
  SmallVector<Value> controls;
  SmallVector<bool> negatedControls;
  if (failed(extractControls(op, controls, negatedControls)))
    return failure();

  // We only decompose operations with multiple controls.
  if (controls.size() <= 1)
    return failure();

  // We don't decompose CCX and CCZ as they are handle by another pass.
  if (controls.size() == 2 && isa<cudaq::quake::XOp, cudaq::quake::ZOp>(op))
    return failure();

  // Operator info
  Location loc = op->getLoc();
  StringRef name = op->getName().getStringRef();
  ValueRange parameters = op.getParameters();
  auto originalTargets = op.getTargets();
  SmallVector<Value> targets(originalTargets.begin(), originalTargets.end());
  bool operandsAreRefOnly = isAllReferences(op);

  // Compute the required number of ancillas to decompose this operation.
  // Allocate new qubits if necessary.
  size_t requiredAncillas = isa<cudaq::quake::XOp, cudaq::quake::ZOp>(op)
                                ? controls.size() - 2
                                : controls.size() - 1;
  auto ancillas = getAncillas(loc, requiredAncillas, operandsAreRefOnly);

  /*** 1. Compute intermediate results ***/
  mlir::SmallVector<Value, 2> cs = {controls[0], controls[1]};
  Value targetAncilla = ancillas[0];

  // special case for seting the first ancilla where we use the first two
  // controls
  auto setFirstAncilla = [&](Value &ancilla) -> void {
    cudaq::quake::createAndThreadGate<cudaq::quake::XOp>(
        builder, loc,
        /*isAdj=*/{},
        /*parameters=*/{}, llvm::MutableArrayRef<Value>(controls.data(), 2),
        ancilla,
        !negatedControls.empty() && (negatedControls[0] || negatedControls[1])
            ? builder.getDenseBoolArrayAttr(
                  {negatedControls[0], negatedControls[1]})
            : mlir::DenseBoolArrayAttr());
  };

  auto setNthAncilla = [&](size_t n) {
    // to set the n^th ancilla, we need to use the previous ancilla and (n+1)^th
    // control
    size_t controlAncillaIdx = n - 1;
    size_t controlIdx = n + 1;

    cs = {controls[controlIdx], ancillas[controlAncillaIdx]};
    targetAncilla = ancillas[n];
    cudaq::quake::createAndThreadGate<cudaq::quake::XOp>(
        builder, loc,
        /*isAdj=*/{},
        /*parameters=*/{}, cs, targetAncilla,
        !negatedControls.empty() && negatedControls[controlIdx]
            ? builder.getDenseBoolArrayAttr({true, false})
            : mlir::DenseBoolArrayAttr());

    if (!operandsAreRefOnly) {
      controls[controlIdx] = cs[0];
      ancillas[controlAncillaIdx] = cs[1];
      ancillas[n] = targetAncilla;
    }
  };

  // special first case where we use the first two controls to compute the first
  // ancilla
  setFirstAncilla(ancillas[0]);

  // handle intermediate controls past the first 2
  for (size_t aIdx = 1; aIdx < ancillas.size(); ++aIdx) {
    setNthAncilla(aIdx);
  }

  /*** 2. Compute output ***/
  Operation *out;
  if (!isa<cudaq::quake::XOp, cudaq::quake::ZOp>(op)) {
    out = createOperator(loc, name, parameters, ancillas.back(), targets,
                         builder);
  } else {
    cs = {controls.back(), ancillas.back()};
    out = createOperator(loc, name, parameters, cs, targets, builder);
    if (!negatedControls.empty() && negatedControls.back())
      out->setAttr("negated_qubit_controls",
                   builder.getDenseBoolArrayAttr({true, false}));

    // Update wire semantics handles for this created gate since we passed
    // in copies for the controls and not mutable references
    if (!operandsAreRefOnly) {
      controls.back() = cs[0];
      ancillas.back() = cs[1];
    }
  }

  // The compute/uncompute ladder is self-inverse, so only the output operator
  // carries the source operator's adjoint.
  if (op.isAdj())
    out->setAttr("is_adj", builder.getUnitAttr());

  /*** 2. Uncompute (read: clean up) output ***/
  // bound loop by num ancilllas since it varies based on whether the op is
  // X/Z or not.
  for (std::size_t aIdx = ancillas.size() - 1; aIdx > 0; --aIdx) {
    setNthAncilla(aIdx);
  }
  // uncompute last ancilla
  setFirstAncilla(ancillas[0]);

  // handle sinking of ancillas and replacement of original op`s if wires are
  // present
  if (!operandsAreRefOnly) {
    for (Value ancilla : ancillas)
      cudaq::quake::SinkOp::create(builder, loc, ancilla);

    auto finalWires = cudaq::quake::getWireValues(controls, targets);
    for (auto [oldWire, finalWire] : llvm::zip_equal(op.getWires(), finalWires))
      oldWire.replaceAllUsesWith(finalWire);
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Pass implementation
//===----------------------------------------------------------------------===//
namespace {
struct Decomposition
    : public cudaq::opt::impl::MultiControlDecompositionBase<Decomposition> {
  using MultiControlDecompositionBase::MultiControlDecompositionBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    if (func.isExternal())
      return;

    Decomposer decomposer(func);
    func.walk([&](cudaq::quake::OperatorInterface op) {
      if (failed(decomposer.v_decomposition(op)))
        return;
      op.erase();
    });
  }
};
} // namespace
