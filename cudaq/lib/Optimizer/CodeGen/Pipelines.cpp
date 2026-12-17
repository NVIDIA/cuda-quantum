/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/Optimizer/CodeGen/Passes.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "mlir/Conversion/MathToFuncs/MathToFuncs.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

namespace {
struct TargetCodegenPipelineOptions
    : public PassPipelineOptions<TargetCodegenPipelineOptions> {
  PassOptions::Option<bool> allowBreaksInLoops{
      *this, "loops-may-have-break",
      llvm::cl::desc("Enable break statements in loops."),
      llvm::cl::init(true)};
  PassOptions::Option<std::string> target{
      *this, "convert-to", llvm::cl::desc("Conversion target specifier."),
      llvm::cl::init("")};
};

struct PrepareForWiresetPipelineOptions
    : public PassPipelineOptions<PrepareForWiresetPipelineOptions> {
  PassOptions::Option<unsigned> threshold{
      *this, "maximum-iterations",
      llvm::cl::desc("Maximum iterations to unroll.")};
  PassOptions::Option<bool> signalFailure{
      *this, "signal-failure-if-any-loop-cannot-be-completely-unrolled",
      llvm::cl::desc("Signal failure if pass can't unroll all loops.")};
  PassOptions::Option<bool> allowBreak{
      *this, "allow-early-exit",
      llvm::cl::desc(
          "Allow unrolling of loop with early exit (i.e. break statement).")};
  PassOptions::Option<bool> unrollOnlyAliasingQuantumAccessLoops{
      *this, "unroll-only-aliasing-quantum-access-loops",
      llvm::cl::desc(
          "Unroll only loops containing aliasing quantum accesses or "
          "exp_pauli operands that must be resolved for wire-set lowering.")};
  PassOptions::Option<bool> unrollOnlyIndexUseLoops{
      *this, "unroll-only-index-use-loops",
      llvm::cl::desc(
          "Unroll only loops whose induction variable is used in the loop "
          "body.")};
  PassOptions::Option<bool> addWireset{
      *this, "add-wireset",
      llvm::cl::desc("Add a wire set and assign wire indices.")};
  PassOptions::Option<bool> decomposeExpPauli{
      *this, "decompose-exp-pauli",
      llvm::cl::desc("Decompose each exp_pauli whose Pauli word is known, so "
                     "that its qubits can be converted to wires. Otherwise "
                     "exp_pauli stays on references."),
      llvm::cl::init(true)};
  PassOptions::Option<bool> eraseImplicitOutput{
      *this, "erase-implicit-output",
      llvm::cl::desc("Erase the implicit output, so that qubits the kernel "
                     "never measures can be dropped. A simulator that "
                     "returns the state needs those qubits."),
      llvm::cl::init(true)};
  // TODO: Profile QIR already records a register's bits under a repeated
  // label. Find which output formats need unique names, rename in their
  // codegen, and remove this option.
  PassOptions::Option<bool> uniqueRegisterNames{
      *this, "unique-register-names",
      llvm::cl::desc("Give each measurement that shares a register name a "
                     "unique name. (default: true)"),
      llvm::cl::init(true)};
};
} // namespace

void cudaq::opt::addPrepareForWiresetPipeline(
    OpPassManager &pm, const cudaq::opt::LoopUnrollOptions &loopUnrollOptions,
    bool addWireset, bool decomposeExpPauli, bool eraseImplicitOutput,
    bool uniqueRegisterNames) {
  auto &funcPM = pm.nest<func::FuncOp>();
  funcPM.addPass(cudaq::opt::createExpandMeasurementsPass());
  funcPM.addPass(cudaq::opt::createAddDeallocs());
  if (eraseImplicitOutput)
    funcPM.addPass(cudaq::opt::createEraseCompilerGeneratedEvince());
  funcPM.addPass(cudaq::opt::createExpandControlVeqs());
  funcPM.addPass(cudaq::opt::createCombineQuantumAllocations());
  funcPM.addPass(createCanonicalizerPass());
  funcPM.addPass(cudaq::opt::createLoopNormalize());
  // Unroll and fold together. A loop whose trip count is a constant array
  // element indexed by an outer induction variable only becomes counted once
  // that outer loop is unrolled and the array is lifted back out of memory, so
  // the two have to be interleaved.
  cudaq::opt::createClassicalOptimizationPipeline(
      pm, loopUnrollOptions.threshold, loopUnrollOptions.allowBreak,
      /*allowClosedInterval=*/std::nullopt, /*disableLoopUnrolling=*/false,
      loopUnrollOptions.unrollOnlyAliasingQuantumAccessLoops,
      loopUnrollOptions.unrollOnlyIndexUseLoops, uniqueRegisterNames);
  // That pipeline nests its own func.func passes on pm, so continue in a fresh
  // nest to keep the order clear.
  auto &postFuncPM = pm.nest<func::FuncOp>();
  // Classical optimization never signals failure, so run the unroller again to
  // report anything left rolled.
  postFuncPM.addPass(cudaq::opt::createLoopUnroll(loopUnrollOptions));
  postFuncPM.addPass(createCanonicalizerPass());
  postFuncPM.addPass(createCSEPass());
  // Fold constant array element reads now that the loop is unrolled and the
  // indices are constants. Kernels that interpret a captured gate array reach
  // memtoreg with a dynamic `quake.extract_ref` index otherwise, and the
  // register cannot be promoted to wires.
  postFuncPM.addPass(cudaq::opt::createConstantPropagation());
  postFuncPM.addPass(createCanonicalizerPass());
  // Classically scalarize and promote Pauli words for early exp_pauli
  // decomposition because quantum mem2reg cannot handle that operation. The
  // pipeline above runs these too, but too early to help: a Pauli word is only
  // promotable once the loop reading it has been unrolled.
  postFuncPM.addPass(cudaq::opt::createSROA());
  postFuncPM.addPass(cudaq::opt::createClassicalMemToReg());
  postFuncPM.addPass(createCanonicalizerPass());
  // When a stage normalizes the kernel, prep specializes before any loop is
  // unrolled, so it can't build the adjoint of a kernel in which a loop feeds a
  // later gate, such as a counter carried out of the loop. Specialize again now
  // that the loops are unrolled, inline the adjoint and controlled calls this
  // creates, and clean up the inlined code.
  pm.addPass(cudaq::opt::createApplySpecialization());
  cudaq::opt::addAggressiveInlining(pm);
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  if (decomposeExpPauli)
    cudaq::opt::addDecomposition(pm, {"ExpPauliDecomposition"});
  cudaq::opt::addConvertToLinearValues(pm);
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  if (addWireset) {
    pm.addPass(cudaq::opt::createAddWireset());
    pm.addNestedPass<func::FuncOp>(cudaq::opt::createAssignWireIndices());
  }
}

void cudaq::opt::registerPrepareForWiresetPipeline() {
  PassPipelineRegistration<PrepareForWiresetPipelineOptions>(
      "prepare-for-wireset",
      "Prepare supported Quake IR for wire-set conversion.",
      [](OpPassManager &pm, const PrepareForWiresetPipelineOptions &opt) {
        auto setIt = [](auto &to, const auto &from) {
          if (from.hasValue())
            to = from;
        };

        cudaq::opt::LoopUnrollOptions loopUnrollOptions;
        setIt(loopUnrollOptions.threshold, opt.threshold);
        setIt(loopUnrollOptions.signalFailure, opt.signalFailure);
        setIt(loopUnrollOptions.allowBreak, opt.allowBreak);
        setIt(loopUnrollOptions.unrollOnlyAliasingQuantumAccessLoops,
              opt.unrollOnlyAliasingQuantumAccessLoops);
        setIt(loopUnrollOptions.unrollOnlyIndexUseLoops,
              opt.unrollOnlyIndexUseLoops);
        addPrepareForWiresetPipeline(
            pm, loopUnrollOptions, opt.addWireset, opt.decomposeExpPauli,
            opt.eraseImplicitOutput, opt.uniqueRegisterNames);
      });
}

static void addQIRConversionPipeline(OpPassManager &pm, StringRef convertTo) {
  auto convertFields = convertTo.split(':');
  if (convertFields.first == "qir" || convertFields.first == "qir-full") {
    cudaq::opt::addConvertToQIRAPIPipeline(pm, "full:" +
                                                   convertFields.second.str());
  } else if (convertFields.first == "qir-base") {
    pm.addNestedPass<func::FuncOp>(cudaq::opt::createDelayMeasurements());
    cudaq::opt::addConvertToQIRAPIPipeline(pm, "base-profile:" +
                                                   convertFields.second.str());
  } else if (convertFields.first == "qir-adaptive") {
    cudaq::opt::addConvertToQIRAPIPipeline(pm, "adaptive-profile:" +
                                                   convertFields.second.str());
  } else {
    [[maybe_unused]] auto droppedOnTheFloor = emitOptionalError(
        {}, "convert to QIR must be given a valid specification to use.");
  }
}

static void
createCommonTargetCodegenPipeline(OpPassManager &pm,
                                  const TargetCodegenPipelineOptions &options) {
  cudaq::opt::addAggressiveInlining(pm);
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createUnwindLowering());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createExpandMeasurementsPass());
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createClassicalMemToReg());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createCSEPass());
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createAddDeallocs());
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createQuakeAddMetadata());
  pm.addPass(cudaq::opt::createQuakePropagateMetadata());
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createLoopNormalize());
  cudaq::opt::LoopUnrollOptions luo;
  luo.allowBreak = options.allowBreaksInLoops;
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createLoopUnroll(luo));
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createCSEPass());
  // A final round of apply specialization after loop unrolling. This should
  // eliminate any residual control structures so the kernel specializations
  // can succeed.
  pm.addPass(cudaq::opt::createApplySpecialization());
  // If there was any specialization, we want another round in inlining to
  // inline the apply calls properly.
  cudaq::opt::addAggressiveInlining(pm);
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createStackFramePrealloc());
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createCombineQuantumAllocations());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createCSEPass());
}

/// Build the passes that remain before emission once a stage has run
/// `prepare-for-wireset`. `stack-frame-prealloc` is needed for correctness.
/// Without it, a value that is allocated in a `cc.scope` and returned is freed
/// with the scope's stack frame before it is read.
static void createEmitOnlyCodegenPipeline(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createStackFramePrealloc());
}

static void
createTargetCodegenPipeline(OpPassManager &pm,
                            const TargetCodegenPipelineOptions &options,
                            cudaq::opt::CodegenMode mode) {
  auto tgt = StringRef(options.target).split(':').first;
  bool fullQIR = tgt == "qir" || tgt == "qir-full";
  // QIR without a profile can't lower borrowed wires, so swap them for null
  // wires first. Profile QIR lowers wire sets with `wireset-to-profile-qir`
  // instead, so it still rejects borrowed wires here.
  if (fullQIR)
    pm.addPass(cudaq::opt::createWireSetToNullWires());
  // A QIR API that cannot lower negated controls gets them expanded. When
  // codegen optimizes, the simplification below can then cancel the X pairs.
  const bool supportNegatedControls = cudaq::opt::qirAPISupportsNegatedControls(
      fullQIR ? "full" : "base-profile");
  if (!supportNegatedControls)
    pm.addNestedPass<func::FuncOp>(cudaq::opt::createExpandControlNegations());
  // TODO: Once REST targets and `nvq++` also compile through stages that
  // normalize the kernel and apply the level, remove the common pipeline and
  // the optimization below, so that codegen always only emits.
  if (mode == cudaq::opt::CodegenMode::emit_only)
    createEmitOnlyCodegenPipeline(pm);
  else
    createCommonTargetCodegenPipeline(pm, options);
  if (mode == cudaq::opt::CodegenMode::normalize_and_optimize) {
    cudaq::opt::addConvertToLinearValues(pm);
    pm.addNestedPass<func::FuncOp>(cudaq::opt::createQuakeSimplify());
    pm.addNestedPass<func::FuncOp>(cudaq::opt::createDeadQuantumElimination());
  }
  pm.addNestedPass<func::FuncOp>(
      cudaq::opt::createEraseCompilerGeneratedEvince());

  cudaq::opt::addPhaseLifecycle(pm);
  // `LowerPhase` can leave negative controls on the R1/Rz it creates, so we
  // need to run this pass again to expand those negations.
  if (!supportNegatedControls)
    pm.addNestedPass<func::FuncOp>(cudaq::opt::createExpandControlNegations());

  cudaq::opt::addLowerToCFG(pm);
  // Merge the trivial blocks left behind by lowering.
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  ::addQIRConversionPipeline(pm, options.target);
  // QIR conversion may introduce cc.loop, lower to cf.
  cudaq::opt::addLowerToCFG(pm);
  cudaq::opt::ReturnToOutputLogOptions opts;
  // Only allow dynamic results with full QIR (local simulator targets).
  opts.allowDynamicResult = fullQIR;
  pm.addPass(cudaq::opt::createReturnToOutputLog(opts));
  pm.addPass(createConvertMathToFuncs());
  pm.addPass(createSymbolDCEPass());
  pm.addPass(cudaq::opt::createCCToLLVM());
}

static void createTargetCodegenPipeline(OpPassManager &pm,
                                        cudaq::opt::CodegenMode mode,
                                        StringRef convertTo) {
  auto convertFields = convertTo.split(':');
  TargetCodegenPipelineOptions opts;
  opts.allowBreaksInLoops = convertFields.first == "qir-adaptive";
  opts.target = convertTo.str();
  createTargetCodegenPipeline(pm, opts, mode);
}

void cudaq::opt::addAOTPipelineConvertToQIR(PassManager &pm,
                                            StringRef convertTo,
                                            cudaq::opt::CodegenMode mode) {
  if (convertTo.empty())
    convertTo = "qir";
  ::createTargetCodegenPipeline(pm, mode, convertTo);
}

namespace {
struct CodegenForQIRPipelineOptions
    : public PassPipelineOptions<CodegenForQIRPipelineOptions> {
  PassOptions::Option<std::string> convertTo{
      *this, "convert-to",
      llvm::cl::desc("option to specify what QIR profile to convert to."),
      llvm::cl::init("qir")};
  PassOptions::Option<cudaq::opt::CodegenMode> mode{
      *this, "mode",
      llvm::cl::desc("Which of normalization and optimization the pipeline "
                     "runs before it emits."),
      llvm::cl::init(cudaq::opt::CodegenMode::normalize),
      llvm::cl::values(
          clEnumValN(cudaq::opt::CodegenMode::emit_only, "emit-only",
                     "Only emit. The kernel is already normalized."),
          clEnumValN(cudaq::opt::CodegenMode::normalize, "normalize",
                     "Normalize the kernel, then emit."),
          clEnumValN(cudaq::opt::CodegenMode::normalize_and_optimize,
                     "normalize-and-optimize",
                     "Normalize and optimize the kernel, then emit."))};
};
} // namespace

void cudaq::opt::registerCodegenForQIRPipeline() {
  PassPipelineRegistration<CodegenForQIRPipelineOptions>(
      "codegen-for-qir", "Convert quake to one of the QIR APIs.",
      [](OpPassManager &pm, const CodegenForQIRPipelineOptions &opt) {
        ::createTargetCodegenPipeline(pm, opt.mode, opt.convertTo);
      });
}

void cudaq::opt::addKernelBuilderJITPrepPipeline(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(createUnwindLowering());
  pm.addPass(createVerifyAtomicQuantumRegions());
  addAggressiveInlining(pm);
  pm.addPass(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createLoopNormalize());
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createLoopInductionFusion());
  pm.addPass(createApplySpecialization());
  pm.addNestedPass<func::FuncOp>(createClassicalMemToReg());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addPass(createExpandMeasurementsPass());
  pm.addNestedPass<func::FuncOp>(createLoopUnroll());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createAddDeallocs());
  pm.addNestedPass<func::FuncOp>(createQuakeAddMetadata());
  pm.addPass(createQuakePropagateMetadata());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createCSEPass());
  pm.addPass(createGenerateDeviceCodeLoader({.jitTime = true}));
  pm.addPass(createGenerateKernelExecution());
  pm.addPass(createSymbolDCEPass());
}

void cudaq::opt::addKernelBuilderJITLoweringPipeline(
    OpPassManager &pm, bool combineQuantumAllocations) {
  addLowerToCFG(pm);
  if (combineQuantumAllocations)
    pm.addNestedPass<func::FuncOp>(createCombineQuantumAllocations());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createCSEPass());
  addConvertToQIRAPIPipeline(pm, "full");
  pm.addPass(createCCToLLVM());
  pm.addPass(createCanonicalizerPass());
}

void cudaq::opt::createPipelineTransformsForPythonToOpenQASM(
    OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(
      cudaq::opt::createEraseCompilerGeneratedEvince());
  pm.addPass(createLambdaLifting());
  // Run most of the passes from hardware pipelines.
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createCSEPass());
  pm.addNestedPass<func::FuncOp>(createClassicalMemToReg());
  pm.addNestedPass<func::FuncOp>(createLoopNormalize());
  pm.addNestedPass<func::FuncOp>(createLoopUnroll());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createLiftArrayAlloc());
  pm.addPass(createGlobalizeArrayValues());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addPass(createGetConcreteMatrix());
  // Synthesis creates ApplyOps, which activate only when every control is |1>.
  // Expand negated controls into X conjugation before creating those calls.
  pm.addNestedPass<func::FuncOp>(createExpandControlNegations());
  pm.addPass(createUnitarySynthesis());
  cudaq::opt::ApplySpecializationOptions aso{.legacyClassical = true};
  pm.addPass(createApplySpecialization(aso));
  addAggressiveInlining(pm);
  pm.addPass(createSymbolDCEPass());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createCSEPass());
  pm.addNestedPass<func::FuncOp>(createMultiControlDecomposition());
  pm.addPass(createDecomposition(
      {.basis = {"h", "s", "t", "rx", "ry", "rz", "x", "y", "z", "x(1)"},
       .disabledPatterns = {},
       .enabledPatterns = {}}));
  pm.addPass(createQuakeToCCPrep());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createExpandControlVeqs());
  pm.addNestedPass<func::FuncOp>(createCombineQuantumAllocations());
  pm.addPass(createSymbolDCEPass());
}

void cudaq::opt::addPipelineTranslateToOpenQASM(PassManager &pm) {
  pm.addNestedPass<func::FuncOp>(
      cudaq::opt::createEraseCompilerGeneratedEvince());
  pm.addNestedPass<func::FuncOp>(createClassicalMemToReg());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createDeadStoreRemoval());
  pm.addPass(createSymbolDCEPass());
  cudaq::opt::addPhaseLifecycle(pm);
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createExpandControlNegations());
  cudaq::opt::addLowerToCFG(pm);
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createStackFramePrealloc());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
}

void cudaq::opt::addPipelineTranslateToIQMJson(PassManager &pm) {
  pm.addNestedPass<func::FuncOp>(
      cudaq::opt::createEraseCompilerGeneratedEvince());
  pm.addNestedPass<func::FuncOp>(createExpandMeasurementsPass());
  pm.addNestedPass<func::FuncOp>(createCSEPass());
  pm.addNestedPass<func::FuncOp>(createLoopNormalize());
  LoopUnrollOptions luo;
  pm.addNestedPass<func::FuncOp>(createLoopUnroll(luo));
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  addLowerToCFG(pm);
  pm.addNestedPass<func::FuncOp>(createStackFramePrealloc());
  pm.addNestedPass<func::FuncOp>(createCombineQuantumAllocations());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addPass(createSymbolDCEPass());
  // Lower phase bookkeeping, then map the resulting R1/Rz operations back to
  // IQM's native gate set.
  cudaq::opt::addPhaseLifecycle(pm);
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createExpandControlNegations());
  cudaq::opt::addDecomposition(pm, {"R1ToPhasedRx", "RzToPhasedRx"});
  // The first IQM mapping can create new phase bookkeeping from lowered
  // R1/Rz operations, so repeat the lifecycle before enforcing the invariant.
  cudaq::opt::addPhaseLifecycle(pm);
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createExpandControlNegations());
  cudaq::opt::addDecomposition(pm, {"R1ToPhasedRx", "RzToPhasedRx"});
}

void cudaq::opt::addPipelineTranslateToLQCloudJson(PassManager &pm) {
  pm.addNestedPass<func::FuncOp>(
      cudaq::opt::createEraseCompilerGeneratedEvince());
  pm.addNestedPass<func::FuncOp>(createExpandMeasurementsPass());
  pm.addNestedPass<func::FuncOp>(createCSEPass());
  pm.addNestedPass<func::FuncOp>(createLoopNormalize());
  LoopUnrollOptions luo;
  pm.addNestedPass<func::FuncOp>(createLoopUnroll(luo));
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  cudaq::opt::addPhaseLifecycle(pm);
  addLowerToCFG(pm);
  pm.addNestedPass<func::FuncOp>(createStackFramePrealloc());
  pm.addNestedPass<func::FuncOp>(createCombineQuantumAllocations());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createSROA());
  pm.addNestedPass<func::FuncOp>(createClassicalMemToReg());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createDeadStoreRemoval());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addPass(createSymbolDCEPass());
}
