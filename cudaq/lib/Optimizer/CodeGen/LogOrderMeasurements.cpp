/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/Optimizer/Analysis/LoggedResults.h"
#include "PassDetails.h"
#include "cudaq/Optimizer/CodeGen/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_LOGORDERMEASUREMENTS
#include "cudaq/Optimizer/CodeGen/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "log-order-measurements"

using namespace mlir;

namespace {
struct LogOrderMeasurementsPass
    : public cudaq::opt::impl::LogOrderMeasurementsBase<
          LogOrderMeasurementsPass> {
  using LogOrderMeasurementsBase::LogOrderMeasurementsBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (func.empty() || !cudaq::opt::declaresOutput(func))
      return;
    OpBuilder builder(func.getContext());
    DenseMap<Operation *, std::size_t> rank;
    if (failed(cudaq::opt::planLoggedResults(func, rank, builder)))
      return signalPassFailure();
    if (rank.empty())
      return;
    if (!func.getBody().hasOneBlock()) {
      func.emitError("a kernel that logs its output must be straight-line "
                     "code to be run on this target");
      return signalPassFailure();
    }

    // Measure the qubits that are logged last, in the order they are logged,
    // and not at all the ones that are not.
    SmallVector<cudaq::quake::MzOp> logged(rank.size());
    SmallVector<Operation *> unlogged;
    func.walk([&](cudaq::quake::MzOp mz) {
      auto it = rank.find(mz);
      if (it != rank.end())
        logged[it->second] = mz;
      else
        unlogged.push_back(mz);
    });
    for (Operation *mz : unlogged) {
      for (Value r : mz->getResults())
        cudaq::opt::eraseDeadBitUsers(r);
      if (mz->use_empty())
        mz->erase();
    }
    Operation *end = func.getBody().front().getTerminator();
    for (auto mz : logged) {
      // A measurement in a loop measures the register in order already.
      if (mz->getBlock() == &func.getBody().front())
        mz->moveBefore(end);
      // The sample is the one string of the bits, not a register for each
      // name the measurements were given in the kernel.
      mz->removeAttr("registerName");
    }

    // The kernel no longer logs: what it measures is its output, as for a
    // kernel that has no declared output. Say so, so that nothing later looks
    // for the log that was removed.
    func->removeAttr(cudaq::outputTypeAttrName);
    func->removeAttr(cudaq::kernelSelfArgAttrName);
    // An `observe` of the kernel still needs to know that the measurements are
    // the output, and in what order.
    func->setAttr(cudaq::opt::kLogOrderedAttrName,
                  UnitAttr::get(func.getContext()));
  }
};
} // namespace
