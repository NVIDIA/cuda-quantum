/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq_internal/compiler/LoweringHandler.h"
#include "common/CommandLineOptions.h"
#include "cudaq/Optimizer/CodeGen/Passes.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"

const cudaq_internal::compiler::LoweringHandler *
cudaq_internal::compiler::selectLoweringHandler(
    const std::vector<std::unique_ptr<LoweringHandler>> &handlers,
    const cudaq::config::Profile &input, const cudaq::config::Profile &output) {
  for (const auto &handler : handlers)
    if (handler->supports(input, output))
      return handler.get();
  return nullptr;
}

std::vector<std::unique_ptr<cudaq_internal::compiler::LoweringHandler>>
cudaq_internal::compiler::makeBuiltinLoweringHandlers() {
  std::vector<std::unique_ptr<LoweringHandler>> handlers;
  handlers.push_back(makeQuakeReferenceSemanticsHandler());
  handlers.push_back(makeQuakeUnmappedHandler());
  handlers.push_back(makeQuakeMappedHandler());
  return handlers;
}

void cudaq_internal::compiler::addConvertToWires(
    mlir::OpPassManager &pm, const cudaq::config::QuakeUnmappedProfile &profile,
    bool addWireSet, bool decomposeExpPauli) {
  cudaq::opt::LoopUnrollOptions unrollOptions;
  unrollOptions.threshold = profile.maxUnrollIterations;
  unrollOptions.unrollOnlyIndexUseLoops =
      profile.unrollLoops == cudaq::config::LoopUnrolling::index_use;
  // When the profile compiles for a simulator, the kernel keeps the implicit
  // output that holds every qubit, so that `dqe` removes no idle qubit, and
  // keeps its register names, so that a register measured as several bits
  // stays one register.
  const bool forSimulator = compilesForSimulator(profile);
  cudaq::opt::addPrepareForWiresetPipeline(
      pm, unrollOptions, addWireSet, decomposeExpPauli,
      /*eraseImplicitOutput=*/!forSimulator,
      /*uniqueRegisterNames=*/!forSimulator,
      /*disableInlining=*/cudaq::isInliningDisabled());
}
