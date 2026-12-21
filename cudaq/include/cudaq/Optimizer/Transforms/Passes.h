/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

// The OptTransforms library includes passes that transform MLIR in some way.
// These transforms can generally be thought of as "optimizations" or "rewrites"
// on the IR.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include <functional>
#include <optional>

namespace cudaq::config {
struct U3SynthesisFn;
} // namespace cudaq::config

namespace cudaq::opt {

/// Lower unwind control flow and convert calls between kernels to direct calls
/// that do not go through the runtime layers. Does not inline anything.
void addDirectCallLowering(mlir::OpPassManager &pm);

/// Inline all calls between kernels. If \p fatalCheck is set, also detect if
/// calls to kernels remain after inlining.
void addKernelInlining(mlir::OpPassManager &pm, bool fatalCheck = false);

/// Clean up after inlining. This is also safe to run when nothing was inlined.
void addInliningCleanup(mlir::OpPassManager &pm);

/// Add a pass pipeline to transform call between kernels to direct calls that
/// do not go through the runtime layers, inline all calls, and detect if calls
/// to kernels remain in the fully inlined into entry point kernel. This is
/// `addDirectCallLowering`, `addKernelInlining` and `addInliningCleanup` in
/// that order. To keep calls between kernels, run the first and the last, and
/// leave out the middle one.
void addAggressiveInlining(mlir::OpPassManager &pm, bool fatalCheck = false);

/// Make the calls between kernels direct calls, and inline them if
/// \p inlineCalls is set. Otherwise, the calls are still made direct, but they
/// are left in place.
void addKernelCallLowering(mlir::OpPassManager &pm, bool inlineCalls);
void registerAggressiveInliningPipeline();

void registerUnrollingPipeline();
void registerClassicalOptimizationPipeline();
void registerToCFGPipeline();

/// Convert supported Quake IR to explicit linear values. This splits
/// fixed-size allocations, expands vector controls, and threads reusable
/// controls through their uses.
void addConvertToLinearValues(mlir::OpPassManager &pm);
void registerConvertToLinearValuesPipeline();

/// This pipeline is run on every kernel decorator immediately after its
/// definition has been processed by the Python bridge. It converts the
/// `ModuleOp` to a target agnostic form which is amenable to further lowering,
/// etc. by the Python interpreter.
void createPythonAOTPipeline(mlir::OpPassManager &pm, bool autoGenRunStack,
                             bool disableInlining = false);

/// Create and append the common target finalization pipeline. This pipeline is
/// run just prior to code generation for all targets and for both AOT and JIT
/// compilation. Primarily, it does a final round of IR canonicalization and
/// cleanup.
void createTargetFinalizePipeline(mlir::OpPassManager &pm);

/// Helper function for adding the `decompositon` pass as pass options of type
/// ListOption may not always be initialized properly resulting in mystery
/// crashes.
void addDecomposition(mlir::OpPassManager &pm,
                      mlir::ArrayRef<std::string> enabledPats,
                      mlir::ArrayRef<std::string> disabledPats = {});

/// Append the common pipeline that expands, normalizes, and lowers
/// `quake.phase` operations before final code generation.
void addPhaseLifecycle(mlir::OpPassManager &pm);

void registerAOTPipelines();

/// Add a pass pipeline to apply the requisite passes to optimize classical
/// code. When converting to a quantum circuit, the static control program is
/// fully expanded to eliminate control flow.
/// Default values are threshold = 1024, allow break = true, and allow closed
/// interval = true. If loop unrolling is disabled (`disableLoopUnrolling` =
/// true), the pipeline keeps cc.loop operations. The two selective unrolling
/// options mirror the cc-loop-unroll options of the same name. Unless
/// `uniqueRegisterNames` is false, the pipeline ends with
/// `update-register-names`, which gives each measurement that shares a
/// register name a unique name.
void createClassicalOptimizationPipeline(
    mlir::OpPassManager &pm, std::optional<unsigned> threshold = std::nullopt,
    std::optional<bool> allowBreak = std::nullopt,
    std::optional<bool> allowClosedInterval = std::nullopt,
    std::optional<bool> disableLoopUnrolling = std::nullopt,
    std::optional<bool> unrollOnlyAliasingQuantumAccessLoops = std::nullopt,
    std::optional<bool> unrollOnlyIndexUseLoops = std::nullopt,
    std::optional<bool> uniqueRegisterNames = std::nullopt);

std::unique_ptr<mlir::Pass> createExpandMeasurementsPass();
void addLowerToCFG(mlir::OpPassManager &pm);
std::unique_ptr<mlir::Pass> createObserveAnsatzPass(const std::vector<bool> &);
std::unique_ptr<mlir::Pass> createQuakeAddMetadata();
std::unique_ptr<mlir::Pass> createQuakeSynthesizer();
std::unique_ptr<mlir::Pass>
createQuakeSynthesizer(std::string_view, const void *,
                       std::size_t startingArgIdx = 0,
                       bool sameAddressSpace = false);

std::unique_ptr<mlir::Pass>
createPySynthCallableBlockArgs(const llvm::SmallVector<llvm::StringRef> &,
                               bool removeBlockArg = false);

/// Helper function to build an argument synthesis pass. The names of the
/// functions and the substitutions text can be built as an unzipped pair of
/// lists. \p changeSemantics ought to be `false`, but defaults to `true` for
/// legacy reasons. When set to true, the function's original calling semantics
/// are erased, breaking any and all calls to that function.
std::unique_ptr<mlir::Pass>
createArgumentSynthesisPass(mlir::ArrayRef<mlir::StringRef> funcNames,
                            mlir::ArrayRef<mlir::StringRef> substitutions,
                            bool changeSemantics = true);

// declarative passes
#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "cudaq/Optimizer/Transforms/Passes.h.inc"

/// Create `u3-synthesis`, a pass that replaces each uncontrolled
/// constant-angle `u3` by the Clifford+T decomposition returned by \p fn.
/// This decomposition (and thus the pass as a whole) may not preserve global
/// phase. \p fn is called once per distinct angle triple. \p epsilon sets the
/// approximation precision.
std::unique_ptr<mlir::Pass>
createU3Synthesis(double epsilon, const cudaq::config::U3SynthesisFn &fn);

/// Helper to run the memory to register pass on classical values. Does not
/// convert the quantum code to register (wire) form.
inline std::unique_ptr<mlir::Pass> createClassicalMemToReg() {
  MemToRegOptions m2rOpt = {/*classical=*/true, /*quantum=*/false};
  return createMemToReg(m2rOpt);
}

/// Helper to run the memory to register pass on quantum wires. Does not convert
/// classical code to register form.
inline std::unique_ptr<mlir::Pass> createQuantumMemToReg() {
  MemToRegOptions m2rOpt = {/*classical=*/false, /*quantum=*/true};
  return createMemToReg(m2rOpt);
}

//======================== Standard JIT pipelines ========================

/// Register `hw-jit-prep-pipeline`, `emul-jit-prep-pipeline`,
/// `jit-deploy-pipeline`, and `jit-finalize-pipeline`.
void registerJITPipelines();

/// Options for `hw-jit-prep-pipeline` and `emul-jit-prep-pipeline`.
// This type mirrors the options defined in `TargetPrepPipelineOptions` of
// `Pipelines.cpp`. We don't use the native MLIR PassOptions type because
// it does not support move or copy, which is inconvenient.
struct JITPrepPipelineOptions {
  bool eraseNoise = true;
  bool rejectNoise = false;
  bool eraseQEC = true;
  bool applyConstProp = true;
  bool allowEarlyExit = false;
  bool disableLoopUnrolling = false;
  /// Rewrite custom unitaries and state initialization as gates. A target
  /// turns this off when it applies both directly.
  bool lowerGates = true;
  /// Optimize the classical code. A target turns this off when its stages
  /// normalize the kernel.
  bool normalize = true;
  /// Leave calls between kernels in place instead of inlining them.
  bool disableInlining = false;
};
/// Append the prep pipeline that every JIT target runs.
void addJITPrepPipeline(mlir::OpPassManager &pm,
                        const JITPrepPipelineOptions &options);

/// Options for `jit-deploy-pipeline`.
struct JITDeployPipelineOptions {
  bool disableLoopUnrolling = false;
};
/// Append the deploy pipeline that every JIT target runs.
void addJITDeployPipeline(mlir::OpPassManager &pm,
                          const JITDeployPipelineOptions &options);

/// Options for `jit-finalize-pipeline`.
struct JITFinalizePipelineOptions {
  bool lowerDeviceCalls = true;
  bool normalize = true;
  /// Leave calls between kernels in place instead of inlining them.
  bool disableInlining = false;
};
/// Append the finalize pipeline that every JIT target runs.
void addJITFinalizePipeline(mlir::OpPassManager &pm,
                            const JITFinalizePipelineOptions &options);

//==================== Clifford+T optimization pipelines ====================

/// Register `clifford-t-optimization-pipeline` and
/// `clifford-t-synthesis-pipeline`.
void registerCliffordTPipelines();

/// Append `clifford-t-optimization-pipeline`, which reduces the T count and
/// the non-Clifford rotations at optimization level \p level, erasing no
/// rotation larger than \p approximationTolerance.
void addCliffordTOptimizationPipeline(mlir::OpPassManager &pm, unsigned level,
                                      double approximationTolerance);

/// Append `clifford-t-synthesis-pipeline`, which rewrites the constant-angle
/// rotations that \p basis cannot express exactly as Clifford+T gates within
/// \p approximationTolerance, using random seed \p seed. From \p level 2, it
/// also cleans up the Clifford+T words it emits.
///
/// If `u3Synthesis` is passed, uses it to decompose `u3` gates into Clifford+T,
/// otherwise uses CUDA-Q's built-in rotation synthesis.
void addCliffordTSynthesisPipeline(
    mlir::OpPassManager &pm, mlir::ArrayRef<std::string> basis, unsigned level,
    double approximationTolerance, std::uint64_t seed,
    std::optional<std::reference_wrapper<const cudaq::config::U3SynthesisFn>>
        u3Synthesis = std::nullopt);

//===================== CX optimization pipelines =======================

/// Register `two-qubit-gate-count-optimization-pipeline`.
void registerTwoQubitGateCountOptimizationPipeline();

/// Append `two-qubit-gate-count-optimization-pipeline`, which reduces the
/// two-qubit gate count at optimization level \p level.
void addTwoQubitGateCountOptimizationPipeline(mlir::OpPassManager &pm,
                                              unsigned level);

/// Whether a stage with output basis \p basis can run
/// `two-qubit-gate-count-optimization-pipeline`. The pipeline works on
/// controlled `x` gates, so the basis has to be able to express one. An empty
/// basis allows any gate.
bool canOptimizeTwoQubitGateCount(mlir::ArrayRef<std::string> basis);

/// Whether `fuse-1q-to-u3` should run for a target with basis \p basis. Each
/// fused sequence becomes a `u3`, so CUDA-Q has to be able to decompose `u3`s
/// back into basis gates.
///
/// If `basis` is empty, it is assumed that any gate is allowed.
bool canFuseToU3(mlir::ArrayRef<std::string> basis);

//====================== Mapping pipelines ===============================

/// Register `qubit-mapping`.
void registerMappingPipeline();

/// Append the `qubit-mapping` pipeline: `qubit-mapping-prep` with the
/// `device` and `nonComposable` (`raise-fatal-errors`) fields of \p options,
/// then `qubit-mapping-func` with all of them.
void addMappingPipeline(mlir::OpPassManager &pm,
                        const MappingFuncOptions &options);

/// Name of `quake.wire_set` generated prior to mapping
static constexpr const char topologyAgnosticWiresetName[] = "wires";

} // namespace cudaq::opt
