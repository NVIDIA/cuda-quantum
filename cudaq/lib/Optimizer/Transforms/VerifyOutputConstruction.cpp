/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PassDetails.h"
#include "cudaq/Frontend/nvqpp/AttributeNames.h"
#include "cudaq/Optimizer/Analysis/OutputProvenanceAnalysis.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_VERIFYOUTPUTCONSTRUCTION
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "verify-output-construction"

using namespace mlir;

namespace {
class VerifyOutputConstructionPass
    : public cudaq::opt::impl::VerifyOutputConstructionBase<
          VerifyOutputConstructionPass> {
public:
  using VerifyOutputConstructionBase::VerifyOutputConstructionBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (func.empty() || !func->hasAttr(cudaq::entryPointAttrName) ||
        !func->hasAttr(cudaq::outputTypeAttrName)) {
      markAllAnalysesPreserved();
      return;
    }
    auto &analysis = getAnalysis<cudaq::opt::OutputProvenanceAnalysis>();
    // A value that comes back through a call is not seen: leave it to the
    // launcher.
    if (analysis.isComplete())
      if (auto message = cudaq::opt::checkOutputConstruction(func, analysis)) {
        func.emitError() << *message;
        signalPassFailure();
        return;
      }
    markAllAnalysesPreserved();
  }
};
} // namespace
