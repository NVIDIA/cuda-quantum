/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PassDetails.h"
#include "cudaq/Optimizer/Builder/Intrinsics.h"
#include "cudaq/Optimizer/CodeGen/CudaqFunctionNames.h"
#include "cudaq/Optimizer/CodeGen/Passes.h"
#include "cudaq/Optimizer/CodeGen/QuakeToExecMgr.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "llvm/Support/Debug.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_QUAKETOCCPREP
#define GEN_PASS_DEF_QUAKETOCC
#include "cudaq/Optimizer/CodeGen/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "convert-to-cc"

using namespace mlir;

namespace {
struct QuakeTypeConverter : public TypeConverter {
  QuakeTypeConverter() {
    addConversion([](Type ty) { return ty; });
    addConversion([](cudaq::quake::VeqType ty) {
      return cudaq::cc::PointerType::get(
          cudaq::opt::getCudaqQubitSpanType(ty.getContext()));
    });
    addConversion([](cudaq::quake::RefType ty) {
      return cudaq::cc::PointerType::get(
          cudaq::opt::getCudaqQubitSpanType(ty.getContext()));
    });
    addConversion([&](cudaq::quake::StruqType ty) {
      SmallVector<Type> mems;
      for (auto m : ty.getMembers())
        mems.push_back(convertType(m));
      return cudaq::cc::StructType::get(ty.getContext(), mems);
    });
    addConversion([](cudaq::quake::MeasureType ty) {
      return IntegerType::get(ty.getContext(), 64);
    });
  }
};

struct QuakeToCCPass : public cudaq::opt::impl::QuakeToCCBase<QuakeToCCPass> {
  using QuakeToCCBase::QuakeToCCBase;

  void runOnOperation() override {
    auto op = getOperation();
    auto *context = &getContext();
    RewritePatternSet patterns(context);
    QuakeTypeConverter quakeTypeConverter;
    cudaq::opt::populateQuakeToCCPatterns(quakeTypeConverter, patterns);
    ConversionTarget target(*context);
    cudaq::opt::setQuakeToCCLegality(target);

    LLVM_DEBUG(llvm::dbgs() << "Module before:\n"; op.dump());
    if (failed(applyPartialConversion(op, target, std::move(patterns))))
      signalPassFailure();
    LLVM_DEBUG(llvm::dbgs() << "Module after:\n"; op->dump());
  }
};

struct QuakeToCCPrepPass
    : public cudaq::opt::impl::QuakeToCCPrepBase<QuakeToCCPrepPass> {
  using QuakeToCCPrepBase::QuakeToCCPrepBase;

  void runOnOperation() override {
    auto op = getOperation();
    auto *context = &getContext();
    RewritePatternSet patterns(context);
    cudaq::opt::populateQuakeToCCPrepPatterns(patterns);
    ConversionTarget target(*context);
    cudaq::opt::setQuakeToCCPrepLegality(target);

    LLVM_DEBUG(llvm::dbgs() << "Module before prep:\n"; op.dump());
    // Preload all our intrinsics.
    cudaq::IRBuilder irBuilder(context);
    if (failed(irBuilder.loadIntrinsic(op, cudaq::opt::CudaqEMAllocate)) ||
        failed(irBuilder.loadIntrinsic(op, cudaq::opt::CudaqEMAllocateVeq)) ||
        failed(irBuilder.loadIntrinsic(op, cudaq::opt::CudaqEMApply)) ||
        failed(irBuilder.loadIntrinsic(op, cudaq::opt::CudaqEMConcatSpan)) ||
        failed(irBuilder.loadIntrinsic(op, cudaq::opt::CudaqEMMeasure)) ||
        failed(irBuilder.loadIntrinsic(op, cudaq::opt::CudaqEMReset)) ||
        failed(irBuilder.loadIntrinsic(op, cudaq::opt::CudaqEMReturn)) ||
        failed(irBuilder.loadIntrinsic(op, cudaq::opt::CudaqEMWriteToSpan))) {
      signalPassFailure();
      return;
    }

    if (failed(applyPartialConversion(op, target, std::move(patterns))))
      signalPassFailure();
    LLVM_DEBUG(llvm::dbgs() << "Module after prep:\n"; op->dump());
  }
};
} // namespace

void cudaq::opt::addLowerToCCPipeline(mlir::OpPassManager &pm) {
  cudaq::opt::addPhaseLifecycle(pm);
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createExpandControlNegations());
  pm.addPass(cudaq::opt::createQuakeToCCPrep());
  pm.addPass(cudaq::opt::createQuakeToCC());
}

void cudaq::opt::registerToExecutionManagerCCPipeline() {
  PassPipelineRegistration<>(
      "lower-quake", "Convert quake directly to calls to execution manager.",
      addLowerToCCPipeline);
}
