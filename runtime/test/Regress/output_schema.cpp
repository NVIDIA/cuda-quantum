/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// The output of a kernel, what it makes observable with `cudaq::log_output`, is
// recorded when the kernel is compiled. This test compiles kernels and prints
// the output schema from the compilation metadata.

// RUN: output_schema | FileCheck %s

#include "common/KernelArgs.h"
#include "cudaq_internal/compiler/Compiler.h"
#include "cudaq_internal/compiler/RuntimeMLIR.h"
#include "cudaq/Target/CompileTarget.h"
#include "cudaq/Target/TargetConfig.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include <optional>

using namespace cudaq_internal::compiler;

static cudaq::CompileTarget noBackendTarget() {
  cudaq::config::TargetConfig cfg;
  return cudaq::CompileTarget::createFromConfig(cfg, {});
}

static const char *valueName(cudaq::OutputSlot::Value value) {
  switch (value) {
  case cudaq::OutputSlot::Value::Bit:
    return "bit";
  case cudaq::OutputSlot::Value::Integer:
    return "integer";
  case cudaq::OutputSlot::Value::Float:
    return "float";
  case cudaq::OutputSlot::Value::Other:
    return "other";
  }
  return "?";
}

static const char *sourceName(cudaq::OutputSlot::Source source) {
  switch (source) {
  case cudaq::OutputSlot::Source::Measurement:
    return "measurement";
  case cudaq::OutputSlot::Source::Computed:
    return "computed";
  case cudaq::OutputSlot::Source::Other:
    return "other";
  }
  return "?";
}

/// Compile \p quake and print the output schema under \p heading.
static void compileAndPrintOutputs(mlir::MLIRContext *ctx,
                                   const std::string &heading,
                                   const std::string &kernelName,
                                   const std::string &quake) {
  llvm::outs() << heading << ":\n";
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(quake, ctx);
  if (!mod) {
    llvm::outs() << "FAILED TO PARSE\n";
    return;
  }
  Compiler compiler(noBackendTarget(), cudaq::CompileOptions{});
  std::optional<cudaq::CompiledModule> compiled;
  try {
    compiled = compiler.compile(kernelName, mod.release().getAsOpaquePointer(),
                                cudaq::KernelArgs{}, /*isEntryPoint=*/true);
  } catch (const std::exception &e) {
    llvm::outs() << "error: " << e.what() << "\n";
    return;
  }

  const cudaq::OutputInfo &outputs = compiled->getMetadata().outputs;
  const char *presence = "unknown";
  if (outputs.presence == cudaq::OutputInfo::Presence::Yes)
    presence = "yes";
  else if (outputs.presence == cudaq::OutputInfo::Presence::No)
    presence = "no";
  llvm::outs() << "output: " << presence << ", "
               << (outputs.isStatic ? "static" : "dynamic") << ", "
               << (outputs.isComplete ? "complete" : "incomplete") << ", "
               << outputs.slots.size() << " slot(s)\n";
  if (outputs.record)
    llvm::outs() << "record: " << valueName(outputs.record->value) << " "
                 << outputs.record->width
                 << (outputs.record->isVector ? ", vector" : "") << "\n";
  for (const auto &[k, slot] : llvm::enumerate(outputs.slots)) {
    llvm::outs() << "slot " << k << ": " << valueName(slot.value) << " "
                 << slot.width << ", " << sourceName(slot.source)
                 << (slot.terminal ? ", terminal" : "") << "\n";
  }
}

/// One bit, measured and logged.
static const char *directKernel = R"#(
func.func @__nvqpp__mlirgen__direct() attributes {"cudaq-entrypoint", "cudaq-kernel", "cudaq-output-type" = i1, no_this} {
  %0 = quake.alloca !quake.veq<2>
  %1 = quake.extract_ref %0[0] : (!quake.veq<2>) -> !quake.ref
  quake.h %1 : (!quake.ref) -> ()
  %2 = quake.mz %1 : (!quake.ref) -> !quake.measure
  %3 = quake.discriminate %2 : (!quake.measure) -> i1
  quake.evince %3 : (i1) -> ()
  quake.dealloc %0 : !quake.veq<2>
  return
}
)#";

// CHECK-LABEL: direct:
// CHECK: output: yes, static, complete, 1 slot(s)
// CHECK-NEXT: record: bit 1
// CHECK-NEXT: slot 0: bit 1, measurement, terminal

/// The order of the output is the order of the `log_output` calls: qubit 2 is
/// measured second and logged first.
static const char *orderedKernel = R"#(
func.func @__nvqpp__mlirgen__ordered() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %0 = quake.alloca !quake.veq<3>
  %1 = quake.extract_ref %0[0] : (!quake.veq<3>) -> !quake.ref
  %2 = quake.extract_ref %0[2] : (!quake.veq<3>) -> !quake.ref
  %3 = quake.mz %1 : (!quake.ref) -> !quake.measure
  %4 = quake.mz %2 : (!quake.ref) -> !quake.measure
  %5 = quake.discriminate %3 : (!quake.measure) -> i1
  %6 = quake.discriminate %4 : (!quake.measure) -> i1
  quake.evince %6 : (i1) -> ()
  quake.evince %5 : (i1) -> ()
  quake.dealloc %0 : !quake.veq<3>
  return
}
)#";

// CHECK-LABEL: ordered:
// CHECK: output: yes, static, complete, 2 slot(s)
// CHECK-NEXT: slot 0: bit 1, measurement, terminal
// CHECK-NEXT: slot 1: bit 1, measurement, terminal

/// A bit, an integer and a float, and a bit computed from two measurements.
static const char *typedKernel = R"#(
func.func @__nvqpp__mlirgen__typed() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %c3 = arith.constant 3 : i32
  %cst = arith.constant 1.500000e+00 : f64
  %0 = quake.alloca !quake.veq<2>
  %1 = quake.extract_ref %0[0] : (!quake.veq<2>) -> !quake.ref
  %2 = quake.extract_ref %0[1] : (!quake.veq<2>) -> !quake.ref
  %3 = quake.mz %1 : (!quake.ref) -> !quake.measure
  %4 = quake.mz %2 : (!quake.ref) -> !quake.measure
  %5 = quake.discriminate %3 : (!quake.measure) -> i1
  %6 = quake.discriminate %4 : (!quake.measure) -> i1
  %7 = arith.cmpi ne, %5, %6 : i1
  quake.evince %c3 : (i32) -> ()
  quake.evince %cst : (f64) -> ()
  quake.evince %7 : (i1) -> ()
  quake.dealloc %0 : !quake.veq<2>
  return
}
)#";

// CHECK-LABEL: typed:
// CHECK: output: yes, static, complete, 3 slot(s)
// CHECK-NEXT: slot 0: integer 32, other
// CHECK-NEXT: slot 1: float 64, other
// CHECK-NEXT: slot 2: bit 1, computed, terminal

/// A measurement is part of the program but it is not an output.
static const char *silentKernel = R"#(
func.func @__nvqpp__mlirgen__silent() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %0 = quake.alloca !quake.veq<1>
  %1 = quake.extract_ref %0[0] : (!quake.veq<1>) -> !quake.ref
  %2 = quake.mz %1 : (!quake.ref) -> !quake.measure
  quake.dealloc %0 : !quake.veq<1>
  return
}
)#";

// CHECK-LABEL: silent:
// CHECK: output: no, static, complete, 0 slot(s)

/// The output is logged by a kernel that is called and has not been inlined, so
/// where it falls in the order of the output depends on the call.
static const char *calleeKernel = R"#(
func.func @helper() {
  %c1 = arith.constant 1 : i32
  quake.evince %c1 : (i32) -> ()
  return
}
func.func @__nvqpp__mlirgen__caller() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  call @helper() : () -> ()
  return
}
)#";

// CHECK-LABEL: callee:
// CHECK: output: yes, dynamic, incomplete, 0 slot(s)

/// A kernel that declares a record of bits logs a vector of bits.
static const char *vectorKernel = R"#(
func.func @__nvqpp__mlirgen__vector() attributes {"cudaq-entrypoint", "cudaq-kernel", "cudaq-output-type" = !cc.sequence<i1>, no_this} {
  %0 = quake.alloca !quake.veq<3>
  %1 = quake.mz %0 : (!quake.veq<3>) -> !cc.sequence<!quake.measure>
  %2 = quake.discriminate %1 : (!cc.sequence<!quake.measure>) -> !cc.sequence<i1>
  quake.evince %2 : (!cc.sequence<i1>) -> ()
  quake.dealloc %0 : !quake.veq<3>
  return
}
)#";

// CHECK-LABEL: vector:
// CHECK: output: yes, static, complete, 3 slot(s)
// CHECK-NEXT: record: bit 1, vector
// CHECK-NEXT: slot 0: bit 1, measurement, terminal
// CHECK-NEXT: slot 1: bit 1, measurement, terminal
// CHECK-NEXT: slot 2: bit 1, measurement, terminal

/// The kernel logs a value that is not of the type it declares.
static const char *mismatchKernel = R"#(
func.func @__nvqpp__mlirgen__mismatch() attributes {"cudaq-entrypoint", "cudaq-kernel", "cudaq-output-type" = i32, no_this} {
  %0 = quake.alloca !quake.veq<1>
  %1 = quake.extract_ref %0[0] : (!quake.veq<1>) -> !quake.ref
  %2 = quake.mz %1 : (!quake.ref) -> !quake.measure
  %3 = quake.discriminate %2 : (!quake.measure) -> i1
  quake.evince %3 : (i1) -> ()
  quake.dealloc %0 : !quake.veq<1>
  return
}
)#";

// CHECK-LABEL: mismatch:
// CHECK: error: kernel '__nvqpp__mlirgen__mismatch' logs a value of type i1 as
// value 0 where i32 is needed, which cannot construct its output type i32

/// A vector is logged whole. Its elements, logged one at a time, have no end:
/// nothing says that the last one has been logged.
static const char *componentsKernel = R"#(
func.func @__nvqpp__mlirgen__components() attributes {"cudaq-entrypoint", "cudaq-kernel", "cudaq-output-type" = !cc.sequence<i1>, no_this} {
  %0 = quake.alloca !quake.veq<3>
  %1 = quake.extract_ref %0[0] : (!quake.veq<3>) -> !quake.ref
  %2 = quake.extract_ref %0[1] : (!quake.veq<3>) -> !quake.ref
  %3 = quake.extract_ref %0[2] : (!quake.veq<3>) -> !quake.ref
  %4 = quake.mz %1 : (!quake.ref) -> !quake.measure
  %5 = quake.mz %2 : (!quake.ref) -> !quake.measure
  %6 = quake.mz %3 : (!quake.ref) -> !quake.measure
  %7 = quake.discriminate %4 : (!quake.measure) -> i1
  %8 = quake.discriminate %5 : (!quake.measure) -> i1
  %9 = quake.discriminate %6 : (!quake.measure) -> i1
  quake.evince %7 : (i1) -> ()
  quake.evince %8 : (i1) -> ()
  quake.evince %9 : (i1) -> ()
  quake.dealloc %0 : !quake.veq<3>
  return
}
)#";

// CHECK-LABEL: components:
// CHECK: error: kernel '__nvqpp__mlirgen__components' logs 3 value(s) instead
// of 1, which cannot construct its output type !cc.sequence<i1>

/// A scalar output takes one call, not two.
static const char *twoForOneKernel = R"#(
func.func @__nvqpp__mlirgen__two_for_one() attributes {"cudaq-entrypoint", "cudaq-kernel", "cudaq-output-type" = i1, no_this} {
  %true = arith.constant true
  quake.evince %true : (i1) -> ()
  quake.evince %true : (i1) -> ()
  return
}
)#";

// CHECK-LABEL: two_for_one:
// CHECK: error: kernel '__nvqpp__mlirgen__two_for_one' logs 2 value(s) instead
// of 1, which cannot construct its output type i1

/// A vector is logged whole, and its elements must have the type of the
/// elements of the output.
static const char *wrongElementKernel = R"#(
func.func @__nvqpp__mlirgen__wrong_element(%arg0: !cc.sequence<i32>) attributes {"cudaq-entrypoint", "cudaq-kernel", "cudaq-output-type" = !cc.sequence<i1>, no_this} {
  quake.evince %arg0 : (!cc.sequence<i32>) -> ()
  return
}
)#";

// CHECK-LABEL: wrong_element:
// CHECK: error: kernel '__nvqpp__mlirgen__wrong_element' logs a value of type
// !cc.sequence<i32> as value 0 where !cc.sequence<i1> is needed, which cannot
// construct its output type !cc.sequence<i1>

/// The members of a struct take the calls in order.
static const char *structKernel = R"#(
func.func @__nvqpp__mlirgen__members() attributes {"cudaq-entrypoint", "cudaq-kernel", "cudaq-output-type" = !cc.struct<{i1, i64}>, no_this} {
  %true = arith.constant true
  %c3 = arith.constant 3 : i64
  quake.evince %true : (i1) -> ()
  quake.evince %c3 : (i64) -> ()
  return
}
)#";

// CHECK-LABEL: members:
// CHECK: output: yes, static, complete, 2 slot(s)

/// Out of order, the same calls do not construct it.
static const char *swappedKernel = R"#(
func.func @__nvqpp__mlirgen__swapped() attributes {"cudaq-entrypoint", "cudaq-kernel", "cudaq-output-type" = !cc.struct<{i1, i64}>, no_this} {
  %true = arith.constant true
  %c3 = arith.constant 3 : i64
  quake.evince %c3 : (i64) -> ()
  quake.evince %true : (i1) -> ()
  return
}
)#";

// CHECK-LABEL: swapped:
// CHECK: error: kernel '__nvqpp__mlirgen__swapped' logs a value of type i64 as
// value 0 where i1 is needed

/// A scalar takes one call, and the branch may or may not log it. One is in the
/// range of the calls, so the compiler accepts it, and the launcher checks each
/// shot. The number of calls is not known, so the output is dynamic.
static const char *conditionalKernel = R"#(
func.func @__nvqpp__mlirgen__conditional(%arg0: i1) attributes {"cudaq-entrypoint", "cudaq-kernel", "cudaq-output-type" = i1, no_this} {
  %true = arith.constant true
  cc.if(%arg0) {
    quake.evince %true : (i1) -> ()
  }
  return
}
)#";

// CHECK-LABEL: conditional:
// CHECK: output: yes, dynamic, complete, 1 slot(s)

/// The arms of a branch that each log once log one value on every path.
static const char *exclusiveKernel = R"#(
func.func @__nvqpp__mlirgen__exclusive(%arg0: i1) attributes {"cudaq-entrypoint", "cudaq-kernel", "cudaq-output-type" = i1, no_this} {
  %true = arith.constant true
  %false = arith.constant false
  cf.cond_br %arg0, ^bb1, ^bb2
^bb1:
  quake.evince %true : (i1) -> ()
  return
^bb2:
  quake.evince %false : (i1) -> ()
  return
}
)#";

// CHECK-LABEL: exclusive:
// CHECK: output: yes, dynamic, complete, 2 slot(s)

/// No path logs the one value a scalar takes.
static const char *everyPathTwiceKernel = R"#(
func.func @__nvqpp__mlirgen__every_path_twice(%arg0: i1) attributes {"cudaq-entrypoint", "cudaq-kernel", "cudaq-output-type" = i1, no_this} {
  %true = arith.constant true
  cf.cond_br %arg0, ^bb1, ^bb2
^bb1:
  quake.evince %true : (i1) -> ()
  quake.evince %true : (i1) -> ()
  return
^bb2:
  quake.evince %true : (i1) -> ()
  quake.evince %true : (i1) -> ()
  return
}
)#";

// CHECK-LABEL: every_path_twice:
// CHECK: error: kernel '__nvqpp__mlirgen__every_path_twice' logs 2 value(s)
// instead of 1, which cannot construct its output type i1

int main() {
  auto context = getOwningMLIRContext();
  compileAndPrintOutputs(context.get(), "direct", "direct", directKernel);
  compileAndPrintOutputs(context.get(), "ordered", "ordered", orderedKernel);
  compileAndPrintOutputs(context.get(), "typed", "typed", typedKernel);
  compileAndPrintOutputs(context.get(), "silent", "silent", silentKernel);
  compileAndPrintOutputs(context.get(), "callee", "caller", calleeKernel);
  compileAndPrintOutputs(context.get(), "vector", "vector", vectorKernel);
  compileAndPrintOutputs(context.get(), "mismatch", "mismatch", mismatchKernel);
  compileAndPrintOutputs(context.get(), "components", "components",
                         componentsKernel);
  compileAndPrintOutputs(context.get(), "two_for_one", "two_for_one",
                         twoForOneKernel);
  compileAndPrintOutputs(context.get(), "wrong_element", "wrong_element",
                         wrongElementKernel);
  compileAndPrintOutputs(context.get(), "members", "members", structKernel);
  compileAndPrintOutputs(context.get(), "swapped", "swapped", swappedKernel);
  compileAndPrintOutputs(context.get(), "conditional", "conditional",
                         conditionalKernel);
  compileAndPrintOutputs(context.get(), "exclusive", "exclusive",
                         exclusiveKernel);
  compileAndPrintOutputs(context.get(), "every_path_twice", "every_path_twice",
                         everyPathTwiceKernel);
  return 0;
}
