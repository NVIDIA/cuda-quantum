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
#define GEN_PASS_DEF_OUTPUTPROVENANCE
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "output-provenance"

using namespace mlir;

namespace {
using cudaq::opt::OutputPosition;

class OutputProvenancePass
    : public cudaq::opt::impl::OutputProvenanceBase<OutputProvenancePass> {
public:
  using OutputProvenanceBase::OutputProvenanceBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool failed = false;
    for (auto func : module.getOps<func::FuncOp>()) {
      if (func.empty() || !func->hasAttr(cudaq::entryPointAttrName))
        continue;
      auto &analysis =
          getChildAnalysis<cudaq::opt::OutputProvenanceAnalysis>(func);

      if (requireOutput) {
        switch (cudaq::opt::outputPresence(module, func)) {
        case cudaq::opt::OutputPresence::No:
          func.emitError() << "entry-point kernel '" << func.getName()
                           << "' has no output; every launchable kernel must "
                              "call `cudaq::log_output`";
          failed = true;
          continue;
        case cudaq::opt::OutputPresence::Unknown:
          func.emitRemark()
              << "output could not be determined: a call was not resolved";
          continue;
        case cudaq::opt::OutputPresence::Yes:
          break;
        }
      }

      auto positions = analysis.getPositions();
      func.emitRemark() << "output: " << (analysis.isStatic() ? "static" : "dynamic")
                        << ", " << positions.size() << " position(s)"
                        << (analysis.isComplete() ? "" : ", incomplete");
      for (auto [k, pos] : llvm::enumerate(positions))
        report(analysis, k, pos);
    }
    if (failed)
      return signalPassFailure();
    markAllAnalysesPreserved();
  }

  static void terminalText(InFlightDiagnostic &diag, const OutputPosition &pos) {
    if (pos.terminal) {
      diag << ", terminal";
      if (!pos.reason.empty())
        diag << " (" << pos.reason << ")";
    } else {
      diag << ", not terminal (" << pos.reason << ")";
    }
  }

  static void report(const cudaq::opt::OutputProvenanceAnalysis &analysis,
                     size_t k, const OutputPosition &pos) {
    auto diag = pos.evince->emitRemark();
    diag << "position " << k << ": ";
    switch (pos.kind) {
    case OutputPosition::Kind::Direct:
      diag << "direct, qubit " << analysis.describe(*pos.qubit);
      terminalText(diag, pos);
      break;
    case OutputPosition::Kind::Derived:
      diag << "derived from " << pos.measurements.size() << " measurement(s)";
      terminalText(diag, pos);
      break;
    case OutputPosition::Kind::Other:
      diag << "not from a measurement (" << pos.reason << ")";
      break;
    }
  }
};
} // namespace
