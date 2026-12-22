/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/Optimizer/Dialect/Quake/QuakeDialect.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "cudaq/Target/Profile/QuakeUnmappedProfile.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include <gtest/gtest.h>
#include <string>

using namespace mlir;

namespace {

constexpr const char *twoU3Module = R"mlir(
  func.func @two_u3() {
    %theta = arith.constant 0.1 : f64
    %phi = arith.constant 0.2 : f64
    %lambda = arith.constant 0.3 : f64
    %wire = quake.null_wire
    %wire1 = quake.u3 (%theta, %phi, %lambda) %wire : (f64, f64, f64, !quake.wire) -> !quake.wire
    %wire2 = quake.u3 (%theta, %phi, %lambda) %wire1 : (f64, f64, f64, !quake.wire) -> !quake.wire
    return
  }
)mlir";

} // namespace

static OwningOpRef<ModuleOp> parseTwoU3Module(MLIRContext &context) {
  context.loadDialect<arith::ArithDialect, func::FuncDialect,
                      cudaq::quake::QuakeDialect>();
  return parseSourceString<ModuleOp>(twoU3Module, &context);
}

namespace {

TEST(U3Synthesis, ReusesDecompositionForEqualAngles) {
  MLIRContext context;
  auto module = parseTwoU3Module(context);
  ASSERT_TRUE(module);

  unsigned calls = 0;
  cudaq::config::U3SynthesisFn synthesizer{
      .fn = std::make_shared<const cudaq::config::U3SynthesisFn::Fn>(
          [&calls](double theta, double phi, double lambda,
                   double epsilon) -> cudaq::config::U3SynthesisFn::Result {
            ++calls;
            EXPECT_DOUBLE_EQ(theta, 0.1);
            EXPECT_DOUBLE_EQ(phi, 0.2);
            EXPECT_DOUBLE_EQ(lambda, 0.3);
            EXPECT_DOUBLE_EQ(epsilon, 1e-8);
            return {.gates = {"h", "t", "sdg"}};
          })};

  PassManager pm(&context);
  pm.addPass(cudaq::opt::createU3Synthesis(1e-8, synthesizer));
  ASSERT_TRUE(succeeded(pm.run(*module)));
  EXPECT_EQ(calls, 1u);

  unsigned u3Count = 0;
  unsigned gateCount = 0;
  module->walk([&](Operation *op) {
    if (isa<cudaq::quake::U3Op>(op))
      ++u3Count;
    if (isa<cudaq::quake::HOp, cudaq::quake::TOp, cudaq::quake::SOp>(op))
      ++gateCount;
  });
  EXPECT_EQ(u3Count, 0u);
  EXPECT_EQ(gateCount, 6u);
}

TEST(U3Synthesis, RejectsUnknownGateName) {
  MLIRContext context;
  auto module = parseTwoU3Module(context);
  ASSERT_TRUE(module);

  std::string diagnostics;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diagnostic) {
    diagnostics += diagnostic.str();
    diagnostics += '\n';
    return success();
  });

  cudaq::config::U3SynthesisFn synthesizer{
      .fn = std::make_shared<const cudaq::config::U3SynthesisFn::Fn>(
          [](double, double, double,
             double) -> cudaq::config::U3SynthesisFn::Result {
            return {.gates = {"not-a-gate"}};
          })};
  PassManager pm(&context);
  pm.addPass(cudaq::opt::createU3Synthesis(1e-8, synthesizer));

  EXPECT_TRUE(failed(pm.run(*module)));
  EXPECT_NE(diagnostics.find("u3-synthesis: unknown gate 'not-a-gate'"),
            std::string::npos)
      << diagnostics;
}

} // namespace
