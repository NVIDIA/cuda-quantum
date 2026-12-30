/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "LoopAnalysis.h"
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
  for (auto arg : block.getArguments())
    if (isa<cudaq::quake::WireType>(arg.getType()) &&
        term->getOperand(arg.getArgNumber() + skip) != arg)
      return false;
  return true;
}

/// Return whether \p loop has the shape the rewrite handles and a
/// phase-invariant body.
static bool isHoistable(cudaq::cc::LoopOp loop) {
  if (loop.hasPythonElse() || !loop.getBodyRegion().hasOneBlock() ||
      cudaq::opt::loopContainsBreak(loop))
    return false;
  // The condition and step regions only pass the wires along.
  if (!forwardsWires(*loop.getWhileBlock(), /*skip=*/1))
    return false;
  if (loop.hasStep() && !forwardsWires(*loop.getStepBlock(), /*skip=*/0))
    return false;
  return cudaq::opt::isPhaseInvariant(loop.getBodyRegion().front());
}

/// Return the compile-time trip count of \p loop, if known.
static std::optional<std::size_t> getTripCount(cudaq::cc::LoopOp loop) {
  cudaq::opt::LoopComponents c;
  if (!cudaq::opt::isaMonotonicLoop(loop, /*allowEarlyExit=*/false, &c))
    return std::nullopt;
  return c.getIterationsConstant();
}

/// Apply the body of a phase-invariant \p loop once, after the loop, with each
/// rotation angle replaced by its sum over the iterations. A constant angle in
/// a loop with a constant trip count becomes the constant product.
static void hoistPhaseInvariantBody(cudaq::cc::LoopOp loop,
                                    bool constantAnglesOnly,
                                    bool nonEmptyLoopsOnly) {
  if (!isHoistable(loop))
    return;
  auto tripCount = getTripCount(loop);
  Block &body = loop.getBodyRegion().front();
  unsigned numResults = loop.getNumResults();

  SmallVector<Operation *> quantumOps;
  SmallVector<OpOperand *> angles;
  SmallVector<std::pair<OpOperand *, double>> constantAngles;
  for (auto &op : body.without_terminator()) {
    if (!cudaq::opt::hasQuantumValues(&op))
      continue;
    // TODO: fold named rotations into the angle sums, preserving their global
    // phase as phase folding does.
    if (isa<cudaq::quake::SOp, cudaq::quake::TOp, cudaq::quake::ZOp>(op))
      return;
    quantumOps.push_back(&op);
    auto params = cast<cudaq::quake::OperatorInterface>(op).getParameters();
    for (unsigned i = 0; i < params.size(); ++i) {
      auto *angle = &op.getOpOperand(params.getBeginOperandIndex() + i);
      auto value = cudaq::opt::factory::maybeValueOfFloatConstant(angle->get());
      if (value && tripCount)
        constantAngles.emplace_back(angle, *value * *tripCount);
      else if (value && constantAnglesOnly)
        return;
      else
        angles.push_back(angle);
    }
  }
  if (quantumOps.empty())
    return;

  // Without rotations the body is the identity, whatever the trip count.
  if (angles.empty() && constantAngles.empty()) {
    auto *cont = body.getTerminator();
    for (auto arg : body.getArguments())
      if (isa<cudaq::quake::WireType>(arg.getType()))
        cont->setOperand(arg.getArgNumber(), arg);
    for (auto *op : llvm::reverse(quantumOps))
      op->erase();
    return;
  }

  if (nonEmptyLoopsOnly && !loop.isPostConditional() &&
      tripCount.value_or(0) == 0)
    return;

  // Rebuild the loop with one more loop-carried value per angle, its f64 sum.
  OpBuilder builder(loop);
  auto loc = loop.getLoc();
  auto f64Ty = builder.getF64Type();
  SmallVector<Value> inits(loop.getInitialArgs());
  SmallVector<Type> types(loop.getResultTypes());
  for (unsigned i = 0; i < angles.size(); ++i) {
    inits.push_back(cudaq::opt::factory::createF64Constant(loc, builder, 0.0));
    types.push_back(f64Ty);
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
    for (unsigned i = 0; i < angles.size(); ++i)
      block->addArgument(f64Ty, loc);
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
        bodyBuilder, loc, body.getArgument(numResults + i),
        cudaq::opt::factory::createCast(bodyBuilder, loc, f64Ty,
                                        angle->get())));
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
  builder.setInsertionPoint(newLoop);
  for (auto [angle, value] : constantAngles)
    angle->set(cudaq::opt::factory::createFloatConstant(
        loc, builder, value, cast<FloatType>(angle->get().getType())));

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
      hoistPhaseInvariantBody(loop, constantAnglesOnly, nonEmptyLoopsOnly);
  }
};
} // namespace
