/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// \file
/// The OptCodeGen library includes passes that lower the MLIR module for some
/// particular quantum target representation. There is a bevy of such targets
/// that provide platforms on which the quantum code can be run.

#include "cudaq/Optimizer/CodeGen/CodegenMode.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

namespace mlir {
class LLVMTypeConverter;
class MLIRContext;
class Pass;
class PassManager;
namespace LLVM {
class LLVMStructType;
}
} // namespace mlir

namespace llvm {
class Module;
}

namespace cudaq::opt {

/// Record on \p module the QIR module flags that a base or adaptive profile
/// program requires, as the `QIRModuleFlagsAttrName` attribute. \p transport
/// is the profile specification, `<name>[:<version>[:<options>]]`, where the
/// name is `qir-base`, `qir-adaptive` or one of the QIR API names
/// `base-profile` and `adaptive-profile`. Other names are ignored.
///
/// The flags follow from the profile, its version and options, and from the
/// code. An adaptive profile program that calls a kernel defined in the module
/// is not a flat circuit, so it gets the `user_functions` (QIR 0.1) or
/// `ir_functions` (QIR 1.0) flag without the user asking for it.
void setQIRProfileModuleFlags(mlir::ModuleOp module, llvm::StringRef transport);

/// Add the flags recorded by `setQIRProfileModuleFlags` on \p module to
/// \p llvmModule, which was translated from it. Does nothing when there are
/// none.
void applyQIRModuleFlags(mlir::Operation *module, llvm::Module &llvmModule);

/// Convert (generic) QIR to the profile-specific QIR for a specific target.
/// @param pm Pass Manager to add QIR passes to
/// @param convertTo Expected to be `qir-base` or `qir-adaptive` (comes from the
/// cudaq-translate command line `--convert-to` parameter)
/// \deprecated Replaced by the convert to QIR API pipeline.
void addQIRProfilePipeline(mlir::OpPassManager &pm, llvm::StringRef convertTo);

void addLowerToCCPipeline(mlir::OpPassManager &pm);
void addWiresetToProfileQIRPipeline(mlir::OpPassManager &pm,
                                    llvm::StringRef profile);

// Use the addQIRProfilePipeline() for the following passes.
std::unique_ptr<mlir::Pass>
createQIRToQIRProfilePass(llvm::StringRef convertTo);
std::unique_ptr<mlir::Pass> createQIRProfilePreparationPass();
std::unique_ptr<mlir::Pass>
createConvertToQIRFuncPass(llvm::StringRef convertTo);

/// Register target pipelines.
void registerTargetPipelines();

/// Register CodeGenDialect with the provided DialectRegistry.
void registerCodeGenDialect(mlir::DialectRegistry &registry);

mlir::LLVM::LLVMStructType lambdaAsPairOfPointers(mlir::MLIRContext *context);

/// The pipeline for lowering Quake code to the QIR API. There will be three
/// distinct flavors of QIR that can be generated with this pipeline. These
/// are `"qir"`, `"qir-base"`, and `"qir-adaptive"`. This pipeline should be run
/// before conversion to the LLVM-IR dialect.
void registerToQIRAPIPipeline();

/// Add the convert to QIR API pipeline to \p pm. With the move to LLVM 22, we
/// now use opaque pointers.
void addConvertToQIRAPIPipeline(mlir::OpPassManager &pm, mlir::StringRef api,
                                bool opaquePtr = true);

/// Whether the QIR API \p api, as passed to `addConvertToQIRAPIPipeline`,
/// lowers negated controls. If not, `expand-control-negations` must run first.
bool qirAPISupportsNegatedControls(mlir::StringRef api);

/// The pipeline for lowering Quake code to the execution manager API. This
/// pipeline should be run before conversion to the LLVM-IR dialect.
void registerToExecutionManagerCCPipeline();

/// Register the pipeline to lower the `IR` through the code generation for
/// `QIR` steps.
/// Note: this pipeline \e includes the convert to `QIR API`pipeline.
void registerCodegenForQIRPipeline();

/// Register the pipeline that prepares supported Quake IR for wire-set
/// conversion.
void registerPrepareForWiresetPipeline();

struct LoopUnrollOptions;
/// Append the `prepare-for-wireset` pipeline: unroll loops as
/// \p loopUnrollOptions allows and convert to linear values. With
/// \p addWireset, also borrow every qubit from a new wire set. With
/// \p decomposeExpPauli, decompose each `exp_pauli` whose Pauli word is
/// known. With \p eraseImplicitOutput, erase the implicit output, so that
/// qubits the kernel never measures can be dropped. With
/// \p uniqueRegisterNames, give each measurement that shares a register
/// name a unique name. With \p disableInlining, leave calls between kernels in
/// place.
void addPrepareForWiresetPipeline(mlir::OpPassManager &pm,
                                  const LoopUnrollOptions &loopUnrollOptions,
                                  bool addWireset, bool decomposeExpPauli,
                                  bool eraseImplicitOutput,
                                  bool uniqueRegisterNames,
                                  bool disableInlining = false);

void registerWireSetToProfileQIRPipeline();
void populateCCTypeConversions(mlir::LLVMTypeConverter *converter);
void addLowerToCCPipeline(mlir::OpPassManager &pm);

//===----------------------------------------------------------------------===//
// Final code generation: converting to a transport layer
//===----------------------------------------------------------------------===//

/// Pipeline builder to convert Quake to QIR at AOT compilation.
///
/// The driver always uses full QIR, but it can support other profiles if
/// necessary. An empty \p convertTo means full QIR. \p mode says which of
/// normalization and optimization the pipeline runs before it emits. If
/// \p disableInlining is set, the pipeline does not inline calls between
/// kernels.
void addAOTPipelineConvertToQIR(mlir::PassManager &pm,
                                mlir::StringRef convertTo,
                                cudaq::opt::CodegenMode mode,
                                bool disableInlining = false);

/// Stage 1 of the C++ `kernel_builder` JIT path. Unlike the AOT driver, the
/// builder JITs in-process and so must generate its own device code loader and
/// kernel execution (thunk / `argsCreator`) stubs. Must run to completion
/// before stage 2: loop unrolling needs `cc.loop`, which kernel execution
/// generation can reintroduce.
void addKernelBuilderJITPrepPipeline(mlir::OpPassManager &pm,
                                     bool disableInlining = false);

/// Stage 2: lower to CFG, then to the QIR API and the LLVM-IR dialect. Pass
/// false for combineQuantumAllocations to leave quantum allocations in
/// place, as required when simulating with user-provided state vectors.
void addKernelBuilderJITLoweringPipeline(mlir::OpPassManager &pm,
                                         bool combineQuantumAllocations = true);

/// Pipeline builder to convert Quake to Open QASM 2.0
void addPipelineTranslateToOpenQASM(mlir::PassManager &pm);

/// Pipeline builder to convert Quake to IQM `Json`.
void addPipelineTranslateToIQMJson(mlir::PassManager &pm);

/// This pipeline specifies some extra bonus passes that are needed to lower
/// Python kernel decorators to `Open QASM` format. While this pipeline is
/// almost exclusively Quake transformations, there is one pass
/// (`createQaukeToCCPrep`) that uses patterns from here in `codegen`. Therefore
/// this pipeline is defined in `codegen` to avoid circular dependences. (Note:
/// this pipeline is not registered.)
void createPipelineTransformsForPythonToOpenQASM(mlir::OpPassManager &pm);

// declarative passes
#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "cudaq/Optimizer/CodeGen/Passes.h.inc"

} // namespace cudaq::opt
