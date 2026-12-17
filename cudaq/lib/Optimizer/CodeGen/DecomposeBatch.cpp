/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PassDetails.h"
#include "cudaq/Optimizer/Builder/Factory.h"
#include "cudaq/Optimizer/Builder/Intrinsics.h"
#include "cudaq/Optimizer/CodeGen/Passes.h"
#include "cudaq/Optimizer/CodeGen/QIRAttributeNames.h"
#include "cudaq/Optimizer/CodeGen/QIRFunctionNames.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_DECOMPOSEBATCH
#include "cudaq/Optimizer/CodeGen/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "decompose-batch"

using namespace mlir;

namespace {
/// Write a marker: a one-element tuple with the reserved \p label, followed by
/// the integer \p value.
void writeMarker(OpBuilder &builder, Location loc, StringRef label,
                 Value value) {
  Value one = arith::ConstantIntOp::create(builder, loc, 1, 64);
  Value name = cudaq::opt::factory::createCStringLiteral(builder, loc, label);
  func::CallOp::create(builder, loc, TypeRange{},
                       cudaq::opt::QIRTupleRecordOutput,
                       ArrayRef<Value>{one, name});
  Value noLabel = cudaq::opt::factory::createCStringLiteral(builder, loc, "");
  func::CallOp::create(builder, loc, TypeRange{},
                       cudaq::opt::QIRIntegerRecordOutput,
                       ArrayRef<Value>{value, noLabel});
}

class DecomposeBatchPattern : public OpRewritePattern<cudaq::quake::BatchOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(cudaq::quake::BatchOp batch,
                                PatternRewriter &rewriter) const override {
    auto loc = batch.getLoc();
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        batch, batch.getCalleeAttr());
    writeMarker(rewriter, loc, cudaq::opt::BatchFrameLabel, batch.getCount());
    cudaq::opt::factory::createInvariantLoop(
        rewriter, loc, batch.getCount(),
        [&](OpBuilder &builder, Location loc, Region &, Block &block) {
          writeMarker(builder, loc, cudaq::opt::ShotBeginLabel,
                      block.getArgument(0));
          func::CallOp::create(builder, loc,
                               callee.getFunctionType().getResults(),
                               callee.getName(), batch.getArgs());
          Value succeeded = arith::ConstantIntOp::create(builder, loc, 0, 64);
          writeMarker(builder, loc, cudaq::opt::ShotEndLabel, succeeded);
        });
    rewriter.eraseOp(batch);
    return success();
  }
};

struct DecomposeBatchPass
    : public cudaq::opt::impl::DecomposeBatchBase<DecomposeBatchPass> {
  using DecomposeBatchBase::DecomposeBatchBase;

  void runOnOperation() override {
    auto module = getOperation();
    bool hasBatch = false;
    module.walk([&](cudaq::quake::BatchOp) {
      hasBatch = true;
      return WalkResult::interrupt();
    });
    if (!hasBatch)
      return;
    // The declarations of the output calls come as a group, which this loads
    // through one of its members.
    auto irBuilder = cudaq::IRBuilder::atBlockEnd(module.getBody());
    if (failed(irBuilder.loadIntrinsic(module,
                                       cudaq::opt::QIRArrayRecordOutput))) {
      module.emitError("could not load QIR output logging functions.");
      signalPassFailure();
      return;
    }
    RewritePatternSet patterns(&getContext());
    patterns.insert<DecomposeBatchPattern>(&getContext());
    if (failed(applyPatternsGreedily(module, std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace
