/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PassDetails.h"
#include "PhaseAnalysis.h"
#include "cudaq/Optimizer/Builder/Factory.h"
#include "cudaq/Optimizer/Builder/OptimizationLevel.h"
#include "cudaq/Optimizer/Dialect/CC/CCOps.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_HOISTPHASEINVARIANTOPS
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "hoist-phase-invariant-ops"

using namespace mlir;

/// Return whether the terminator of \p block forwards each wire argument
/// unchanged, after its first \p skip operands.
static bool forwardsWires(Block &block, unsigned skip) {
  auto *term = block.getTerminator();
  if (term->getNumOperands() != block.getNumArguments() + skip)
    return false;
  for (auto arg : block.getArguments())
    if (isa<cudaq::quake::WireType>(arg.getType()) &&
        term->getOperand(arg.getArgNumber() + skip) != arg)
      return false;
  return true;
}

/// Apply the body of a phase-invariant \p loop once, after the loop, with each
/// rotation angle replaced by its sum over the iterations.
static void hoistPhaseInvariantBody(cudaq::cc::LoopOp loop) {
  if (loop.hasPythonElse() || !loop.getBodyRegion().hasOneBlock())
    return;
  Block &body = loop.getBodyRegion().front();
  unsigned numResults = loop.getNumResults();
  if (body.getNumArguments() != numResults ||
      !isa<cudaq::cc::ContinueOp>(body.getTerminator()) ||
      !forwardsWires(*loop.getWhileBlock(), 1) ||
      (loop.hasStep() && !forwardsWires(*loop.getStepBlock(), 0)) ||
      !cudaq::opt::isPhaseInvariant(body))
    return;

  SmallVector<Operation *> quantumOps;
  SmallVector<OpOperand *> angles;
  for (auto &op : body.without_terminator()) {
    if (!cudaq::opt::hasQuantumValues(&op))
      continue;
    // TODO: fold named rotations into the angle sums, preserving their global
    // phase as phase folding does.
    if (isa<cudaq::quake::SOp, cudaq::quake::TOp, cudaq::quake::ZOp>(op))
      return;
    quantumOps.push_back(&op);
    auto params = cast<cudaq::quake::OperatorInterface>(op).getParameters();
    for (unsigned i = 0; i < params.size(); ++i)
      angles.push_back(&op.getOpOperand(params.getBeginOperandIndex() + i));
  }
  if (quantumOps.empty())
    return;

  // Rebuild the loop with one more loop-carried value per angle, its sum.
  OpBuilder builder(loop);
  auto loc = loop.getLoc();
  SmallVector<Value> inits(loop.getInitialArgs());
  SmallVector<Type> types(loop.getResultTypes());
  for (auto *angle : angles) {
    auto ty = cast<FloatType>(angle->get().getType());
    inits.push_back(
        cudaq::opt::factory::createFloatConstant(loc, builder, 0.0, ty));
    types.push_back(ty);
  }
  OperationState state(loc, loop->getName());
  state.addOperands(inits);
  state.addTypes(types);
  state.addAttributes(loop->getAttrs());
  for (unsigned i = 0; i < loop->getNumRegions(); ++i)
    state.addRegion();
  auto newLoop = cast<cudaq::cc::LoopOp>(builder.create(state));
  for (unsigned i = 0; i < loop->getNumRegions(); ++i)
    newLoop->getRegion(i).takeBody(loop->getRegion(i));

  auto addSumArgs = [&](Block *block) {
    for (auto *angle : angles)
      block->addArgument(angle->get().getType(), loc);
  };
  auto forwardSumArgs = [&](Block *block) {
    addSumArgs(block);
    auto *term = block->getTerminator();
    term->insertOperands(term->getNumOperands(),
                         block->getArguments().drop_front(numResults));
  };
  forwardSumArgs(newLoop.getWhileBlock());
  if (newLoop.hasStep())
    forwardSumArgs(newLoop.getStepBlock());

  // In the body, add each angle to its sum and forward the wires unchanged.
  addSumArgs(&body);
  auto *cont = body.getTerminator();
  OpBuilder bodyBuilder(cont);
  SmallVector<Value> sums;
  for (auto [i, angle] : llvm::enumerate(angles))
    sums.push_back(arith::AddFOp::create(
        bodyBuilder, loc, body.getArgument(numResults + i), angle->get()));
  SmallVector<Value> bodyOutputs(cont->getOperands());
  for (auto arg : body.getArguments().take_front(numResults))
    if (isa<cudaq::quake::WireType>(arg.getType()))
      cont->setOperand(arg.getArgNumber(), arg);
  cont->insertOperands(numResults, sums);

  // Apply the quantum ops once, after the loop, with the summed angles.
  Operation *last = newLoop;
  for (auto *op : quantumOps) {
    op->moveAfter(last);
    last = op;
    for (unsigned i = 0; i < numResults; ++i)
      op->replaceUsesOfWith(body.getArgument(i), newLoop.getResult(i));
  }
  for (auto [i, angle] : llvm::enumerate(angles))
    angle->set(newLoop.getResult(numResults + i));

  for (unsigned i = 0; i < numResults; ++i) {
    Value replacement = newLoop.getResult(i);
    if (isa<cudaq::quake::WireType>(replacement.getType())) {
      Value output = bodyOutputs[i];
      auto arg = dyn_cast<BlockArgument>(output);
      replacement = arg && arg.getOwner() == &body
                        ? newLoop.getResult(arg.getArgNumber())
                        : output;
    }
    loop.getResult(i).replaceAllUsesWith(replacement);
  }
  loop.erase();
}

namespace {
class HoistPhaseInvariantOpsPass
    : public cudaq::opt::impl::HoistPhaseInvariantOpsBase<
          HoistPhaseInvariantOpsPass> {
  using HoistPhaseInvariantOpsBase::HoistPhaseInvariantOpsBase;

public:
  void runOnOperation() override {
    auto func = getOperation();
    if (cudaq::runtime::isQuantumOptimizationDisabled(func))
      return;
    // Collect first: hoisting replaces the loop op.
    SmallVector<cudaq::cc::LoopOp> loops;
    func.walk([&](cudaq::cc::LoopOp loop) { loops.push_back(loop); });
    for (auto loop : loops)
      hoistPhaseInvariantBody(loop);
  }
};
} // namespace
