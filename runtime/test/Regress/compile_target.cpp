/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// This test is compiled inside the runtime directory tree. We include it as a
// regression test and use FileCheck to verify the output.

// RUN: compile_target | FileCheck %s

#include "common/KernelArgs.h"
#include "common/KernelExecution.h"
#include "cudaq_internal/compiler/CompiledModuleHelper.h"
#include "cudaq_internal/compiler/Compiler.h"
#include "cudaq_internal/compiler/RuntimeMLIR.h"
#include "cudaq/Optimizer/Builder/OptimizationLevel.h"
#include "cudaq/Optimizer/Dialect/CC/CCOps.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "cudaq/Target/CompileTarget.h"
#include "cudaq/Target/TargetConfig.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <span>

using namespace cudaq_internal::compiler;

/// Compile \p quake and print the resulting MLIR module to stdout.
static void compileAndDump(mlir::MLIRContext *ctx,
                           const std::string &kernelName,
                           const std::string &quake,
                           cudaq::CompileTarget target,
                           cudaq::CompileOptions options = {},
                           cudaq::KernelArgs args = {}) {
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(quake, ctx);
  if (!mod) {
    llvm::outs() << "FAILED TO PARSE\n";
    return;
  }

  Compiler compiler(std::move(target), std::move(options));
  auto compiled = compiler.compile(
      kernelName, mod.release().getAsOpaquePointer(), args, /*isEntryPoint=*/
      true);

  auto mlirArtifact = compiled.getMlir();
  if (!mlirArtifact) {
    llvm::outs() << "NO MLIR ARTIFACT\n";
    return;
  }
  auto moduleOp = CompiledModuleHelper::getMlirModuleOp(*mlirArtifact);
  llvm::outs() << "Compiled module:\n" << moduleOp << "\n";
}

/// Compile \p quake and print selected resource metrics in a stable order
/// under \p heading.
static void compileAndDumpResources(mlir::MLIRContext *ctx,
                                    const std::string &heading,
                                    const std::string &kernelName,
                                    const std::string &quake,
                                    cudaq::CompileTarget target,
                                    cudaq::CompileOptions options) {
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(quake, ctx);
  if (!mod) {
    llvm::outs() << "FAILED TO PARSE\n";
    return;
  }

  Compiler compiler(std::move(target), std::move(options));
  auto compiled = compiler.compile(
      kernelName, mod.release().getAsOpaquePointer(), cudaq::KernelArgs{},
      /*isEntryPoint=*/true);

  auto *resources = compiled.getResources();
  if (!resources) {
    llvm::outs() << "NO RESOURCE ARTIFACT\n";
    return;
  }

  llvm::outs() << heading << " resource counts:\n"
               << "phase: " << resources->count("phase") << "\n"
               << "rz: " << resources->count("rz") << "\n"
               << "rz(0): " << resources->count_controls("rz", 0) << "\n"
               << "rz(1): " << resources->count_controls("rz", 1) << "\n"
               << "r1: " << resources->count("r1") << "\n"
               << "r1(0): " << resources->count_controls("r1", 0) << "\n"
               << "x: " << resources->count("x") << "\n"
               << "total: " << resources->count() << "\n"
               << "qubits: " << resources->getNumQubits() << "\n"
               << "used qubits: " << resources->getNumUsedQubits() << "\n"
               << "1Q gates: " << resources->getGateCountByArity(1) << "\n"
               << "2Q gates: " << resources->getGateCountByArity(2) << "\n";
}

/// Build a CompileTarget with no backend configuration
static cudaq::CompileTarget noBackendTarget() {
  cudaq::config::TargetConfig cfg;
  return cudaq::CompileTarget::createFromConfig(cfg, {});
}

/// Build a CompileTarget with a backend configuration with an empty pass
/// pipeline
static cudaq::CompileTarget emptyPipelineTarget() {
  cudaq::config::TargetConfig cfg;
  cfg.BackendConfig = cudaq::config::BackendEndConfigEntry{};
  return cudaq::CompileTarget::createFromConfig(cfg, {});
}

/// Build a CompileTarget with a backend configuration with a non-empty pass
/// pipeline
static cudaq::CompileTarget
nonEmptyPipelineTarget(const std::string &pipeline) {
  cudaq::config::TargetConfig cfg;
  cudaq::config::BackendEndConfigEntry backend;
  cudaq::config::CustomPipelineLowering lowering;
  lowering.overridePassPipeline = pipeline;
  backend.CompileTarget.stages.push_back(cudaq::config::CompilationStage{
      .irOutputProfile = cudaq::config::UncheckedProfile{},
      .lowering = std::move(lowering)});
  cfg.BackendConfig = backend;
  return cudaq::CompileTarget::createFromConfig(cfg, {});
}

/// Kernel with statically-sized qubit register
static const char *quantumKernel = R"#(
func.func @__nvqpp__mlirgen__foo() -> i64 attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %0 = quake.alloca !quake.veq<2>
  %1 = quake.veq_size %0 : (!quake.veq<2>) -> i64
  return %1 : i64
}
)#";

/// Kernel with a device call
static const char *deviceCallKernel = R"#(
func.func @__nvqpp__mlirgen__devKernel(%arg0: i64) attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  cc.device_call @consume(%arg0) : (i64) -> ()
  return
}
func.func private @consume(i64) attributes {"cudaq-devicecall"}
)#";

/// R1ToRz emits an Rz and a Phase correction for each R1. The first Phase is
/// global and must disappear. The negative-controlled Phase must become an R1,
/// with the negative control expanded into surrounding X gates.
static const char *phaseResourceKernel = R"#(
func.func @__nvqpp__mlirgen__phaseResources() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %angle = arith.constant 5.000000e-01 : f64
  %q0 = quake.alloca !quake.ref
  %q1 = quake.alloca !quake.ref
  %q2 = quake.alloca !quake.ref
  quake.r1 (%angle) %q0 : (f64, !quake.ref) -> ()
  quake.r1 (%angle) [%q1 neg [true]] %q2 : (f64, !quake.ref, !quake.ref) -> ()
  return
}
)#";

void test_device_calls_supported(mlir::MLIRContext *ctx) {
  std::int64_t arg = 42;
  std::vector<void *> v = {static_cast<void *>(&arg)};
  cudaq::KernelArgs args(std::span<void *const>(v.data(), v.size()));

  auto target = cudaq::CompileTarget{};
  target.supportDeviceCalls = true;
  // Isolate the device-call lowering performed during argument synthesis from
  // the rest of the target lowering pipeline.
  cudaq::CompileOptions options;
  options.skipTargetLoweringPipeline = true;
  compileAndDump(ctx, "devKernel", deviceCallKernel, std::move(target),
                 std::move(options), args);
}

// clang-format off
// CHECK-LABEL: Compiled module:
// CHECK:         func.func @__nvqpp__mlirgen__devKernel()
// CHECK:           %[[VAL_0:.*]] = arith.constant 42 : i64
// CHECK:           call @consume(%[[VAL_0]]) : (i64) -> ()
// CHECK-NOT:       cc.device_call
// CHECK:         func.func private @consume(i64) attributes {{.*}}cudaq-devicecall
// clang-format on

void test_device_calls_unsupported(mlir::MLIRContext *ctx) {
  std::int64_t arg = 42;
  std::vector<void *> v = {static_cast<void *>(&arg)};
  cudaq::KernelArgs args(std::span<void *const>(v.data(), v.size()));

  auto target = cudaq::CompileTarget{};
  target.supportDeviceCalls = false;
  cudaq::CompileOptions options;
  options.skipTargetLoweringPipeline = true;
  compileAndDump(ctx, "devKernel", deviceCallKernel, std::move(target),
                 std::move(options), args);
}

// CHECK-LABEL: Compiled module:
// CHECK:         func.func @__nvqpp__mlirgen__devKernel()
// CHECK:           cc.device_call @consume

void test_no_backend_config(mlir::MLIRContext *ctx) {
  compileAndDump(ctx, "foo", quantumKernel, noBackendTarget());
}

// CHECK-LABEL: Compiled module:
// CHECK:         func.func @__nvqpp__mlirgen__foo()
// CHECK:           quake.veq_size
// CHECK:           return

void test_empty_pipeline(mlir::MLIRContext *ctx) {
  compileAndDump(ctx, "foo", quantumKernel, emptyPipelineTarget());
}

// CHECK-LABEL: Compiled module:
// CHECK:         func.func @__nvqpp__mlirgen__foo()
// CHECK:           quake.veq_size
// CHECK:           return

void test_non_empty_pipeline(mlir::MLIRContext *ctx) {
  compileAndDump(ctx, "foo", quantumKernel,
                 nonEmptyPipelineTarget("canonicalize"));
}

// CHECK-LABEL: Compiled module:
// CHECK:         func.func @__nvqpp__mlirgen__foo()
// CHECK-NOT:       quake.veq_size
// CHECK:           %[[VAL_0:.*]] = arith.constant 2 : i64
// CHECK:           return %[[VAL_0]] : i64

void test_resource_count_completes_phase_lifecycle(mlir::MLIRContext *ctx) {
  auto target = nonEmptyPipelineTarget("decomposition{enable-patterns=R1ToRz}");

  cudaq::CompileOptions options;
  options.emitResourceCounts = true;
  options.emitTargetCode = false;
  compileAndDumpResources(ctx, "Phase", "phaseResources", phaseResourceKernel,
                          std::move(target), std::move(options));
}

// CHECK-LABEL: Phase resource counts:
// CHECK-NEXT: phase: 0
// CHECK-NEXT: rz: 2
// CHECK-NEXT: rz(0): 1
// CHECK-NEXT: rz(1): 1
// CHECK-NEXT: r1: 1
// CHECK-NEXT: r1(0): 1
// CHECK-NEXT: x: 4
// CHECK-NEXT: total: 7
// CHECK-NEXT: qubits: 3
// CHECK-NEXT: used qubits: 3
// CHECK-NEXT: 1Q gates: 6
// CHECK-NEXT: 2Q gates: 1

void test_resource_count_disabled_by_target(mlir::MLIRContext *ctx) {
  auto target = nonEmptyPipelineTarget("decomposition{enable-patterns=R1ToRz}");
  target.supportResourceCounts = false;

  cudaq::CompileOptions options;
  options.emitResourceCounts = true;
  options.emitTargetCode = false;
  compileAndDumpResources(ctx, "Phase", "phaseResources", phaseResourceKernel,
                          std::move(target), std::move(options));
}

// CHECK-LABEL: NO RESOURCE ARTIFACT

/// Handler lowering into quake-reference-semantics with a fixed marker pass
/// before deploy.
class FakeQuakeReferenceSemanticsHandler : public LoweringHandler {
public:
  bool supports(const cudaq::config::Profile &,
                const cudaq::config::Profile &output) const override {
    return std::holds_alternative<
        cudaq::config::QuakeReferenceSemanticsProfile>(output);
  }

  std::optional<StagePasses>
  getStagePasses(const cudaq::config::Profile &,
                 const cudaq::config::Profile &output,
                 const cudaq::CompileOptions &options) const override {
    if (!std::holds_alternative<cudaq::config::QuakeReferenceSemanticsProfile>(
            output))
      return std::nullopt;
    StagePasses stagePasses;
    stagePasses.preDeployPasses = [](mlir::OpPassManager &pm) {
      pm.addNestedPass<mlir::func::FuncOp>(cudaq::opt::createAddMeasurements());
    };
    return stagePasses;
  }
};

/// Count of runPassManager invocations that run the fake stage's passes while
/// the counting hook is installed. The compiler runs other pass managers, such
/// as the one that erases unused symbols first, which this does not count.
static int targetPipelineRuns = 0;

static mlir::LogicalResult countTargetPipelineRun(mlir::PassManager &pm,
                                                  mlir::Operation *op) {
  std::string pipeline;
  llvm::raw_string_ostream os(pipeline);
  pm.printAsTextualPipeline(os);
  if (llvm::StringRef(pipeline).contains("add-measurements"))
    ++targetPipelineRuns;
  return pm.run(op);
}

/// Target with a single inferred quake-reference-semantics stage.
static cudaq::CompileTarget inferredTarget() {
  cudaq::CompileTarget target;
  target.stages.push_back(
      {.irOutputProfile = cudaq::config::QuakeReferenceSemanticsProfile{},
       .lowering = cudaq::config::InferredLowering{}});
  return target;
}

void test_staged_inferred(mlir::MLIRContext *ctx) {
  std::vector<std::unique_ptr<LoweringHandler>> handlers;
  handlers.push_back(std::make_unique<FakeQuakeReferenceSemanticsHandler>());

  targetPipelineRuns = 0;
  cudaq_internal::compiler::setRunPassManagerHook(&countTargetPipelineRun);

  Compiler compiler(inferredTarget(), {}, std::move(handlers));
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(phaseResourceKernel, ctx);
  auto compiled = compiler.compile(
      "phaseResources", mod.release().getAsOpaquePointer(), cudaq::KernelArgs{},
      /*isEntryPoint=*/true);

  cudaq_internal::compiler::setRunPassManagerHook(nullptr);

  auto mlirArtifact = compiled.getMlir();
  auto moduleOp = CompiledModuleHelper::getMlirModuleOp(*mlirArtifact);
  llvm::outs() << "Staged module:\n" << moduleOp << "\n";
  llvm::outs() << "target pipeline runs: " << targetPipelineRuns << "\n";
}

// CHECK-LABEL: Staged module:
// CHECK: func.func @__nvqpp__mlirgen__phaseResources()
// CHECK: quake.r1
// CHECK: quake.mz
// CHECK: target pipeline runs: 1

static const char *modeName(cudaq::opt::CodegenMode mode) {
  switch (mode) {
  case cudaq::opt::CodegenMode::emit_only:
    return "emit_only";
  case cudaq::opt::CodegenMode::normalize:
    return "normalize";
  case cudaq::opt::CodegenMode::normalize_and_optimize:
    return "normalize_and_optimize";
  }
  return "unknown";
}

/// A staged target with skipTargetLoweringPipeline neither runs nor plans any
/// target lowering. Codegen then normalizes and optimizes, where it only
/// emits after the stage runs.
void test_staged_codegen_mode(mlir::MLIRContext *ctx) {
  cudaq::CompileTarget target;
  target.stages.push_back(
      {.irOutputProfile =
           cudaq::config::QuakeUnmappedProfile{
               .costModel = cudaq::config::CostModel::two_qubit_gate_count},
       .lowering = cudaq::config::InferredLowering{}});
  const auto compile =
      [&](bool skip, std::vector<std::unique_ptr<LoweringHandler>> handlers,
          cudaq::OptimizationLevel level = cudaq::OptimizationLevel::O2) {
        cudaq::CompileOptions options;
        options.skipTargetLoweringPipeline = skip;
        options.optimizationLevel = level;
        Compiler compiler(target, std::move(options), std::move(handlers));
        auto mod =
            mlir::parseSourceString<mlir::ModuleOp>(phaseResourceKernel, ctx);
        return compiler.compile("phaseResources",
                                mod.release().getAsOpaquePointer(),
                                cudaq::KernelArgs{}, /*isEntryPoint=*/true);
      };

  auto skipped = compile(/*skip=*/true, {});
  auto moduleOp = CompiledModuleHelper::getMlirModuleOp(*skipped.getMlir());
  llvm::outs() << "Skipped staged module:\n" << moduleOp << "\n";
  llvm::outs() << "skipped stage, codegen mode: "
               << modeName(codegenMode(skipped.getMetadata())) << "\n";
  auto skippedLevel0 = compile(/*skip=*/true, {}, cudaq::OptimizationLevel::O0);
  llvm::outs() << "skipped stage at level 0, codegen mode: "
               << modeName(codegenMode(skippedLevel0.getMetadata())) << "\n";
  auto ran = compile(/*skip=*/false, makeBuiltinLoweringHandlers());
  llvm::outs() << "ran stage, codegen mode: "
               << modeName(codegenMode(ran.getMetadata())) << "\n";
  // Without a cost model the stage adds no pass, so codegen still normalizes.
  target.stages.front().irOutputProfile = cudaq::config::QuakeUnmappedProfile{};
  auto noPasses = compile(/*skip=*/false, makeBuiltinLoweringHandlers());
  llvm::outs() << "stage without passes, codegen mode: "
               << modeName(codegenMode(noPasses.getMetadata())) << "\n";
}

// CHECK-LABEL: Skipped staged module:
// CHECK: quake.r1
// CHECK-NOT: quake.mz
// CHECK: skipped stage, codegen mode: normalize_and_optimize
// CHECK: skipped stage at level 0, codegen mode: normalize{{$}}
// CHECK: ran stage, codegen mode: emit_only
// CHECK: stage without passes, codegen mode: normalize_and_optimize

/// Four one-qubit rotations that `fuse-1q-to-u3` fuses into one `u3`,
/// which decomposes into three rotations.
static const char *fusableRotationsKernel = R"#(
func.func @__nvqpp__mlirgen__fusable() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %a = arith.constant 3.000000e-01 : f64
  %b = arith.constant 5.000000e-01 : f64
  %c = arith.constant 7.000000e-01 : f64
  %d = arith.constant 2.000000e-01 : f64
  %q = quake.alloca !quake.ref
  quake.rz (%a) %q : (f64, !quake.ref) -> ()
  quake.rx (%b) %q : (f64, !quake.ref) -> ()
  quake.rz (%c) %q : (f64, !quake.ref) -> ()
  quake.rx (%d) %q : (f64, !quake.ref) -> ()
  return
}
)#";

/// `exp_pauli(pi/8, Z)` lowers to `rz(-pi/4)`, an exact angle that synthesis
/// rewrites as one `t<adj>` rather than a gridsynth sequence.
static const char *expPauliKernel = R"#(
func.func @__nvqpp__mlirgen__expPauli() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %angle = arith.constant 0.39269908169872414 : f64
  %q = quake.alloca !quake.veq<1>
  quake.exp_pauli (%angle) %q to "Z" : (f64, !quake.veq<1>) -> ()
  return
}
)#";

/// A loop longer than any unroll limit in the quake-unmapped stage.
static const char *observeLoopKernel = R"#(
func.func @__nvqpp__mlirgen__observeLoop() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c3 = arith.constant 3 : i64
  %q = quake.alloca !quake.veq<3>
  %q0 = quake.extract_ref %q[0] : (!quake.veq<3>) -> !quake.ref
  %q1 = quake.extract_ref %q[1] : (!quake.veq<3>) -> !quake.ref
  %0 = cc.loop while ((%i = %c0) -> (i64)) {
    %1 = arith.cmpi slt, %i, %c3 : i64
    cc.condition %1(%i : i64)
  } do {
  ^bb0(%i: i64):
    quake.h %q0 : (!quake.ref) -> ()
    quake.x [%q0] %q1 : (!quake.ref, !quake.ref) -> ()
    cc.continue %i : i64
  } step {
  ^bb0(%i: i64):
    %2 = arith.addi %i, %c1 : i64
    cc.continue %2 : i64
  }
  return
}
)#";

/// Compiling an input kernel for a target that cannot measure observables
/// splits the kernel into one kernel per Pauli term.
void test_observe_after_pipeline(mlir::MLIRContext *ctx) {
  const auto observe = [&](const std::string &heading,
                           std::vector<std::string> basis,
                           cudaq::config::CostModel costModel,
                           const cudaq::spin_op &observable) {
    cudaq::CompileTarget target;
    target.supportObservableMeasurements = false;
    target.stages.push_back(
        {.irOutputProfile =
             cudaq::config::QuakeUnmappedProfile{.basisGates = std::move(basis),
                                                 .approximationTolerance = 1e-3,
                                                 .costModel = costModel},
         .lowering = cudaq::config::InferredLowering{}});
    cudaq::CompileOptions options;
    options.emitTargetCode = false;
    options.measureObservable = observable;
    llvm::outs() << heading << "\n";

    auto mod = mlir::parseSourceString<mlir::ModuleOp>(observeLoopKernel, ctx);
    Compiler compiler(target, options);
    auto compiled = compiler.compile(
        "observeLoop", mod.release().getAsOpaquePointer(), cudaq::KernelArgs{},
        /*isEntryPoint=*/true);

    for (const auto &term : observable) {
      auto artifact = compiled.getMlir(term.get_term_id());
      if (!artifact) {
        llvm::outs() << "term " << term.to_string() << ": NO MLIR ARTIFACT\n";
        continue;
      }
      auto moduleOp = CompiledModuleHelper::getMlirModuleOp(*artifact);
      std::size_t measurements = 0;
      std::size_t inLoops = 0;
      std::set<std::string> gates;
      moduleOp.walk([&](mlir::Operation *op) {
        if (isa<cudaq::quake::OperatorInterface>(op))
          gates.insert(op->getName().stripDialect().str());
        if (!isa<cudaq::quake::MzOp>(op))
          return;
        ++measurements;
        if (op->getParentOfType<cudaq::cc::LoopOp>())
          ++inLoops;
      });
      llvm::outs() << "term " << term.to_string()
                   << ": measurements: " << measurements
                   << ", in loops: " << inLoops << ", gates:";
      for (const auto &gate : gates)
        llvm::outs() << " " << gate;
      llvm::outs() << "\n";
    }
  };

  observe("observe after pipeline",
          {"h", "s", "t", "rx", "ry", "rz", "x", "y", "z", "x(1)"},
          cudaq::config::CostModel::two_qubit_gate_count,
          cudaq::spin_op::x(0) * cudaq::spin_op::z(1) + cudaq::spin_op::z(2));
  // `basis-conversion` legalizes the basis changes after the pipeline.
  observe("observe Clifford+T",
          {"h", "s", "t", "x", "y", "z", "swap", "x(1)", "y(1)", "z(1)"},
          cudaq::config::CostModel::t_count,
          cudaq::spin_op::y(0) * cudaq::spin_op::x(1) + cudaq::spin_op::y(2));
}

// CHECK-LABEL: observe after pipeline
// CHECK: term {{.*}}X0Z1{{.*}}: measurements: 2, in loops: 0
// CHECK: term {{.*}}Z2{{.*}}: measurements: 1, in loops: 0
// CHECK-LABEL: observe Clifford+T
// CHECK: term {{.*}}Y0X1{{.*}}: measurements: 2, in loops: 0, gates: h s x{{$}}
// CHECK: term {{.*}}Y2{{.*}}: measurements: 1, in loops: 0, gates: h s x{{$}}

/// Three gates on three qubits: `h` on 0 and 2, a controlled `x` from 0 to 1.
/// Both observable terms below are diagonal, so splitting the terms adds no
/// basis-change gates and every execution runs exactly these gates.
static const char *observeResourceKernel = R"#(
func.func @__nvqpp__mlirgen__observeResource() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %q = quake.alloca !quake.veq<3>
  %q0 = quake.extract_ref %q[0] : (!quake.veq<3>) -> !quake.ref
  %q1 = quake.extract_ref %q[1] : (!quake.veq<3>) -> !quake.ref
  %q2 = quake.extract_ref %q[2] : (!quake.veq<3>) -> !quake.ref
  quake.h %q0 : (!quake.ref) -> ()
  quake.h %q2 : (!quake.ref) -> ()
  quake.x [%q0] %q1 : (!quake.ref, !quake.ref) -> ()
  return
}
)#";

/// Check that resource estimation only counts resources of the main
/// kernel when splitting into multiple terms
void test_observe_resource_counts(mlir::MLIRContext *ctx) {
  const auto observe = [&](const std::string &heading,
                           const cudaq::spin_op *observable) {
    cudaq::CompileTarget target;
    target.supportObservableMeasurements = false;
    target.stages.push_back(
        {.irOutputProfile =
             cudaq::config::QuakeUnmappedProfile{
                 .basisGates = {"h", "s", "t", "rx", "ry", "rz", "x", "y", "z",
                                "x(1)"},
                 .approximationTolerance = 1e-3,
                 .costModel = cudaq::config::CostModel::two_qubit_gate_count},
         .lowering = cudaq::config::InferredLowering{}});
    cudaq::CompileOptions options;
    options.emitTargetCode = false;
    options.emitResourceCounts = true;
    if (observable)
      options.measureObservable = *observable;

    auto mod =
        mlir::parseSourceString<mlir::ModuleOp>(observeResourceKernel, ctx);
    Compiler compiler(target, options);
    auto compiled =
        compiler.compile("observeResource", mod.release().getAsOpaquePointer(),
                         cudaq::KernelArgs{}, /*isEntryPoint=*/true);

    llvm::outs() << heading << "\n";
    const auto dump = [&](const std::string &name,
                          const cudaq::Resources *resources) {
      if (!resources) {
        llvm::outs() << name << ": NO RESOURCE ARTIFACT\n";
        return;
      }
      llvm::outs() << name << ": total: " << resources->count()
                   << ", h: " << resources->count("h")
                   << ", controlled x: " << resources->count_controls("x", 1)
                   << ", qubits: " << resources->getNumQubits()
                   << ", used qubits: " << resources->getNumUsedQubits()
                   << "\n";
    };
    if (!observable) {
      dump("kernel", compiled.getResources());
      return;
    }
    for (const auto &term : *observable)
      dump("term " + term.to_string(),
           compiled.getResources(term.get_term_id()));
  };

  observe("observe resource counts no observable", nullptr);
  const auto twoTerms =
      cudaq::spin_op::z(0) * cudaq::spin_op::z(1) + cudaq::spin_op::z(2);
  observe("observe resource counts two terms", &twoTerms);
}

// CHECK-LABEL: observe resource counts no observable
// CHECK: kernel: total: 3, h: 2, controlled x: 1, qubits: 3, used qubits: 3
// CHECK-LABEL: observe resource counts two terms
// CHECK: term {{.*}}Z0Z1{{.*}}: total: 3, h: 2, controlled x: 1, qubits: 3,
// used qubits: 3 CHECK: term {{.*}}Z2{{.*}}: total: 3, h: 2, controlled x: 1,
// qubits: 3, used qubits: 3

static const char *longLoopKernel = R"#(
func.func @__nvqpp__mlirgen__longLoop() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c4096 = arith.constant 4096 : i64
  %q = quake.alloca !quake.ref
  %0 = cc.loop while ((%i = %c0) -> (i64)) {
    %1 = arith.cmpi slt, %i, %c4096 : i64
    cc.condition %1(%i : i64)
  } do {
  ^bb0(%i: i64):
    quake.h %q : (!quake.ref) -> ()
    cc.continue %i : i64
  } step {
  ^bb0(%i: i64):
    %2 = arith.addi %i, %c1 : i64
    cc.continue %2 : i64
  }
  return
}
)#";

/// A `quake-unmapped` stage fuses the rotations only from level 1, and a
/// loop it cannot unroll stays rolled and is still counted. Without a rotation
/// in the basis, every level synthesizes, and the strict basis conversion
/// rejects any rotation left over. With `u3` but no rotation in the basis,
/// every rotation is fused into a `u3`, which stays.
void test_quake_unmapped_levels(mlir::MLIRContext *ctx) {
  using cudaq::OptimizationLevel;
  const auto count = [&](const std::string &heading, const char *kernelName,
                         const char *kernel, std::vector<std::string> basis,
                         OptimizationLevel level) {
    cudaq::CompileTarget target;
    target.stages.push_back(
        {.irOutputProfile =
             cudaq::config::QuakeUnmappedProfile{
                 .basisGates = std::move(basis),
                 .approximationTolerance = 1e-3,
                 .costModel = cudaq::config::CostModel::t_count},
         .lowering = cudaq::config::InferredLowering{}});
    cudaq::CompileOptions options;
    options.emitResourceCounts = true;
    options.emitTargetCode = false;
    options.optimizationLevel = level;
    options.seed = 42;
    compileAndDumpResources(ctx, heading, kernelName, kernel, target,
                            std::move(options));
  };
  const std::vector<std::string> rotations = {"h",  "s",  "t", "rx",
                                              "ry", "rz", "x", "x(1)"};
  const std::vector<std::string> cliffordT = {
      "h", "s", "t", "x", "y", "z", "swap", "x(1)", "y(1)", "z(1)"};
  count("Rotations level 0", "fusable", fusableRotationsKernel, rotations,
        OptimizationLevel::O0);
  count("Rotations level 1", "fusable", fusableRotationsKernel, rotations,
        OptimizationLevel::O1);
  count("Rotations level 2", "fusable", fusableRotationsKernel, rotations,
        OptimizationLevel::O2);
  count("Long loop", "longLoop", longLoopKernel, rotations,
        OptimizationLevel::O1);
  count("Clifford+T level 0", "fusable", fusableRotationsKernel, cliffordT,
        OptimizationLevel::O0);
  count("Clifford+T level 2", "fusable", fusableRotationsKernel, cliffordT,
        OptimizationLevel::O2);
  count("Clifford+T exact angle", "expPauli", expPauliKernel, cliffordT,
        OptimizationLevel::O0);
  const std::vector<std::string> u3 = {"u3", "h", "x(1)"};
  count("U3 level 1", "fusable", fusableRotationsKernel, u3,
        OptimizationLevel::O1);
  count("U3 level 2", "fusable", fusableRotationsKernel, u3,
        OptimizationLevel::O2);
}

// CHECK-LABEL: Rotations level 0 resource counts:
// CHECK: total: 4{{$}}
// CHECK-LABEL: Rotations level 1 resource counts:
// CHECK: total: 3{{$}}
// CHECK-LABEL: Rotations level 2 resource counts:
// CHECK: total: 3{{$}}
// CHECK-LABEL: Long loop resource counts:
// CHECK: total: 4096{{$}}
// CHECK-LABEL: Clifford+T level 0 resource counts:
// CHECK: rz: 0{{$}}
// CHECK: r1: 0{{$}}
// CHECK-LABEL: Clifford+T level 2 resource counts:
// CHECK: rz: 0{{$}}
// CHECK: r1: 0{{$}}
// CHECK-LABEL: Clifford+T exact angle resource counts:
// CHECK: total: 1{{$}}
// CHECK-LABEL: U3 level 1 resource counts:
// CHECK: rz: 0{{$}}
// CHECK: total: 1{{$}}
// CHECK-LABEL: U3 level 2 resource counts:
// CHECK: rz: 0{{$}}
// CHECK: total: 1{{$}}

/// A rotation whose angle is the kernel's argument.
static const char *argumentAngleKernel = R"#(
func.func @__nvqpp__mlirgen__argumentAngle(%angle: f64) attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %q = quake.alloca !quake.ref
  quake.rz (%angle) %q : (f64, !quake.ref) -> ()
  return
}
)#";

/// A target that can take arguments at run time, as a simulator can, still
/// substitutes the argument values when its stage synthesizes. A stage that
/// keeps `rz` leaves the argument for run time.
void test_quake_unmapped_specialization(mlir::MLIRContext *ctx) {
  const auto compile = [&](std::vector<std::string> basis,
                           cudaq::OptimizationLevel level) {
    cudaq::CompileTarget target;
    target.fullySpecialize = false;
    target.stages.push_back(
        {.irOutputProfile =
             cudaq::config::QuakeUnmappedProfile{
                 .basisGates = std::move(basis),
                 .approximationTolerance = 1e-3,
                 .costModel = cudaq::config::CostModel::t_count},
         .lowering = cudaq::config::InferredLowering{}});
    cudaq::CompileOptions options;
    options.optimizationLevel = level;
    options.seed = 42;
    double angle = 0.3;
    std::vector<void *> v = {static_cast<void *>(&angle)};
    cudaq::KernelArgs args(std::span<void *const>(v.data(), v.size()));
    compileAndDump(ctx, "argumentAngle", argumentAngleKernel, std::move(target),
                   std::move(options), args);
  };
  compile({"h", "s", "t", "x"}, cudaq::OptimizationLevel::O2);
  compile({"h", "s", "t", "x", "rz"}, cudaq::OptimizationLevel::O2);
}

// CHECK-LABEL: Compiled module:
// CHECK:         func.func @__nvqpp__mlirgen__argumentAngle() attributes
// CHECK:           quake.t
// CHECK-LABEL: Compiled module:
// CHECK:         func.func @__nvqpp__mlirgen__argumentAngle(%[[ANGLE:.*]]: f64)
// CHECK:           quake.rz (%[[ANGLE]])

/// On a path 0 - 1 - 2, each controlled `quake.x` between qubits 0 and 2 needs
/// a swap, but level 1 cancels the pair before routing.
static const char *nisqKernel = R"#(
func.func @__nvqpp__mlirgen__nisq() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %q = quake.alloca !quake.veq<3>
  %q0 = quake.extract_ref %q[0] : (!quake.veq<3>) -> !quake.ref
  %q1 = quake.extract_ref %q[1] : (!quake.veq<3>) -> !quake.ref
  %q2 = quake.extract_ref %q[2] : (!quake.veq<3>) -> !quake.ref
  quake.h %q0 : (!quake.ref) -> ()
  quake.h %q1 : (!quake.ref) -> ()
  quake.h %q2 : (!quake.ref) -> ()
  quake.x [%q0] %q2 : (!quake.ref, !quake.ref) -> ()
  quake.x [%q0] %q2 : (!quake.ref, !quake.ref) -> ()
  return
}
)#";

/// The NISQ target's two stages on `path(3)`, at levels 0 and 1.
void test_quake_mapped_levels(mlir::MLIRContext *ctx) {
  const std::vector<std::string> basis = {"h", "rx", "ry", "rz", "x", "z(1)"};
  cudaq::CompileTarget target;
  target.stages = {
      {.irOutputProfile =
           cudaq::config::QuakeUnmappedProfile{
               .basisGates = basis,
               .costModel = cudaq::config::CostModel::two_qubit_gate_count},
       .lowering = cudaq::config::InferredLowering{}},
      {.irOutputProfile =
           cudaq::config::QuakeMappedProfile{.basisGates = basis,
                                             .device = "path(3)"},
       .lowering = cudaq::config::InferredLowering{}}};
  for (auto level :
       {cudaq::OptimizationLevel::O0, cudaq::OptimizationLevel::O1}) {
    cudaq::CompileOptions options;
    options.emitResourceCounts = true;
    options.emitTargetCode = false;
    options.optimizationLevel = level;
    compileAndDumpResources(
        ctx, "Mapped level " + std::to_string(static_cast<int>(level)), "nisq",
        nisqKernel, target, options);
  }
}

// CHECK-LABEL: Mapped level 0 resource counts:
// CHECK:       2Q gates: {{[1-9][0-9]*$}}
// CHECK-LABEL: Mapped level 1 resource counts:
// CHECK:       2Q gates: 0{{$}}

/// Kernel that the base QIR profile accepts.
static const char *measureKernel = R"#(
func.func @__nvqpp__mlirgen__measure() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
  %q = quake.alloca !quake.ref
  quake.h %q : (!quake.ref) -> ()
  %m = quake.mz %q : (!quake.ref) -> !quake.measure
  return
}
)#";

static mlir::LogicalResult printPipeline(mlir::PassManager &pm,
                                         mlir::Operation *op) {
  pm.printAsTextualPipeline(llvm::outs());
  llvm::outs() << "\n";
  return pm.run(op);
}

/// Level 0 must be honored all the way through codegen
void test_optimization_level_0(mlir::MLIRContext *ctx) {
  cudaq::CompileTarget target;
  target.codegen.emissionFormat = "qir-base";
  cudaq::CompileOptions options;
  options.optimizationLevel = cudaq::OptimizationLevel::O0;
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(measureKernel, ctx);
  llvm::outs() << "Optimization level 0 codegen:\n";
  Compiler compiler(target, std::move(options));
  cudaq_internal::compiler::setRunPassManagerHook(&printPipeline);
  auto compiled = compiler.compile(
      "measure", mod.release().getAsOpaquePointer(), cudaq::KernelArgs{},
      /*isEntryPoint=*/true);
  cudaq_internal::compiler::setRunPassManagerHook(nullptr);
}

// CHECK-LABEL: Optimization level 0 codegen:
// CHECK:         combine-quantum-alloc
// CHECK-NOT:     quake-simplify
// CHECK-NOT:     {{[(,]}}dqe{{[,)]}}
// CHECK:         cc-to-llvm

/// An optimization level specified as MLIR attribute overrides the level in the
/// compile options, through codegen
void test_optimization_level_attr(mlir::MLIRContext *ctx) {
  cudaq::CompileTarget target;
  target.codegen.emissionFormat = "qir-base";
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(measureKernel, ctx);
  cudaq::runtime::setOptimizationLevel(
      mod->lookupSymbol("__nvqpp__mlirgen__measure"), 0);
  llvm::outs() << "Kernel optimization level 0 codegen:\n";
  Compiler compiler(target, cudaq::CompileOptions{});
  cudaq_internal::compiler::setRunPassManagerHook(&printPipeline);
  auto compiled = compiler.compile(
      "measure", mod.release().getAsOpaquePointer(), cudaq::KernelArgs{},
      /*isEntryPoint=*/true);
  cudaq_internal::compiler::setRunPassManagerHook(nullptr);
}

// CHECK-LABEL: Kernel optimization level 0 codegen:
// CHECK:         combine-quantum-alloc
// CHECK-NOT:     quake-simplify
// CHECK-NOT:     {{[(,]}}dqe{{[,)]}}
// CHECK:         cc-to-llvm

int main() {
  auto context = cudaq_internal::compiler::getOwningMLIRContext();

  test_device_calls_supported(context.get());
  test_device_calls_unsupported(context.get());
  test_no_backend_config(context.get());
  test_empty_pipeline(context.get());
  test_non_empty_pipeline(context.get());
  test_resource_count_completes_phase_lifecycle(context.get());
  test_resource_count_disabled_by_target(context.get());
  test_staged_inferred(context.get());
  test_staged_codegen_mode(context.get());
  test_observe_after_pipeline(context.get());
  test_observe_resource_counts(context.get());
  test_quake_unmapped_levels(context.get());
  test_quake_unmapped_specialization(context.get());
  test_quake_mapped_levels(context.get());
  test_optimization_level_0(context.get());
  test_optimization_level_attr(context.get());
  return 0;
}
