/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq_internal/compiler/LoweringHandler.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "cudaq/Target/CompileTarget.h"
#include "mlir/Pass/PassManager.h"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cudaq {
struct CompileOptions;
}

namespace cudaq_internal::compiler {

struct PassPipelinePlan;
struct PassPipeline;

/// Build the pass pipeline for the given compile target and options.
///
/// On failure, returns `nullopt` and sets \p diagnostic with the error message.
///
/// Each stage can add passes before deploy, after deploy, and after finalize
/// (see `StagePasses`). Passes that different stages add at the same place run
/// in stage order. For example, if the first stage adds `A` before deploy and
/// `B` after deploy, and the second stage adds `C` after deploy and `D` after
/// finalize, the pipeline is
/// `canonicalize, prep, A, deploy, B, C, finalize, D`.
///
/// A stage's lowering decides its passes:
///  - An inferred lowering uses the first handler in \p handlers that can
///    lower the previous stage's output profile (`unchecked` for the first
///    stage) to this stage's output profile.
///  - A custom lowering puts its high-, mid-, and low-level pipelines before
///    deploy, after deploy, and after finalize.
///  - An override pipeline replaces the whole pipeline, so it must be the
///    target's only stage.
///
/// The emission format and `CompileOptions::emulate` set the options of prep,
/// deploy, and finalize. When no stage needs gate lowering, prep leaves the
/// gates that hardware lacks in the kernel and deploy does not run. When every
/// stage also normalizes the kernel, prep and finalize skip the work that the
/// stages' `prepare-for-wireset` repeats. If the target
/// sets `disable_qubit_mapping`, mapping routes onto the `bypass` device: an
/// inferred `quake-mapped` stage maps to it, and every `qubit-mapping` in
/// custom text gets `device=bypass`.
///
/// Custom pipeline text from the target configuration is parsed here.
std::optional<PassPipeline>
getPassPipeline(const cudaq::CompileTarget &target,
                const cudaq::CompileOptions &options,
                const std::vector<std::unique_ptr<LoweringHandler>> &handlers,
                std::string &diagnostic);

/// Collect the inferred pipelines from the compilation stages of \p target.
///
/// All pipelines are parsed and checked. If successful, returns a
/// `PassPipelinePlan` that describes the full pipeline to execute. Returns
/// `std::nullopt` in case of failure and populates `diagnostic`.
std::optional<PassPipelinePlan> getPassPipelinePlan(
    const cudaq::CompileTarget &target, const cudaq::CompileOptions &options,
    const std::vector<std::unique_ptr<LoweringHandler>> &handlers,
    std::string &diagnostic);

/// The full pass pipeline for a compile target, as built by `getPassPipeline`.
struct PassPipeline {
  /// The passes to run, anchored on `builtin.module`.
  mlir::OpPassManager passes{"builtin.module"};

  /// Whether `combine-measurements` should be run after building the JIT code.
  ///
  /// Set when the target's custom pipelines request the pass and the compiler
  /// chose to defer it (either to emulate or until observe splits the kernel
  /// into terms)
  bool deferCombineMeasurements = false;

  /// Whether every stage has `StagePasses::normalizesKernel` set, so that
  /// `codegen` only emits. A pipeline that ran no stage does not count.
  bool everyStageNormalizesKernel = false;
};

/// The collected pipelines and options, ready to be converted into the final
/// pass pipeline.
///
/// Useful for inspection and testing before converting into the final pass
/// pipeline.
struct PassPipelinePlan {
  cudaq::opt::JITPrepPipelineOptions prep;
  cudaq::opt::JITDeployPipelineOptions deploy;
  cudaq::opt::JITFinalizePipelineOptions finalize;

  /// What each stage adds before deploy, after deploy, and after finalize, in
  /// stage order (see `StagePasses`).
  std::vector<StagePasses> stages;

  /// An override pipeline, which replaces prep, deploy, finalize, and the
  /// stages' passes.
  AddPassesFn overridePasses;

  /// As in `PassPipeline`.
  bool deferCombineMeasurements = false;

  /// Whether to insert measurements on every qubit of the kernel. Used
  /// for `sample` (when using implicit measurements) and for `observe` (as
  /// placeholder until the real term measurements are introduced).
  bool addMeasurements = false;

  /// The Hamiltonian that `observe` measure, broken down into individual
  /// Pauli terms, expressed as Pauli words.
  ///
  /// The pipeline will split each entry point into one kernel per term
  /// (see `split-spin-terms`).
  std::vector<std::string> splitSpinTerms;

  /// Custom passes to run after `split-spin-terms`.
  AddPassesFn postSplitSpinTermsPasses;

  /// Whether any stage has `StagePasses::needsGateLowering` set, so that the
  /// target does not apply custom unitaries and state initialization
  /// directly and prep and deploy lower the gates that hardware lacks.
  bool anyStageNeedsGateLowering = false;
  /// Whether every stage has `StagePasses::normalizesKernel` set, so that prep
  /// and finalize skip the normalization that the stages repeat.
  bool everyStageNormalizesKernel = false;

  /// Create a pass manager rooted in `builtin.module` that runs passes
  /// according to the plan, as follows:
  ///
  ///  1. `add-measurements`, if `addMeasurements` is set,
  ///  2. `canonicalize` and prep,
  ///  3. the stages' passes before deploy,
  ///  4. deploy,
  ///  5. the stages' passes after deploy,
  ///  6. finalize,
  ///  7. the stages' passes after finalize,
  ///  8. the split into `observeTerms`, if any: `split-spin-terms`, then
  ///     `gateSetPasses` for the basis changes it adds.
  ///
  /// Deploy only lowers gates and cleans up after that, so it is left out when
  /// no stage needs gate lowering. `overridePasses`, when set, replace steps 2
  /// to 7. A plan with no stages and no override runs only steps 1 and 8.
  mlir::OpPassManager instantiate() const;

  /// Append the passes for the \p place phase to \p pm, gathered over all
  /// compilation stages.
  void addStagePasses(mlir::OpPassManager &pm,
                      AddPassesFn StagePasses::*place) const;

private:
  /// Record in `this` what measurements must be added to the kernel.
  ///
  /// Used for 'sample' (when replacing implicit measurements with explicit
  /// ones) and 'observe'. In the case of 'observe', the inserted measurements
  /// are placeholders to keep every qubit, in qubit order, through lowering and
  /// optimization.
  void configureMeasurementPasses(const cudaq::CompileTarget &target,
                                  const cudaq::CompileOptions &options);

  friend std::optional<PassPipelinePlan>
  cudaq_internal::compiler::getPassPipelinePlan(
      const cudaq::CompileTarget &target, const cudaq::CompileOptions &options,
      const std::vector<std::unique_ptr<LoweringHandler>> &handlers,
      std::string &diagnostic);

  friend std::optional<PassPipeline>
  getPassPipeline(const cudaq::CompileTarget &target,
                  const cudaq::CompileOptions &options,
                  const std::vector<std::unique_ptr<LoweringHandler>> &handlers,
                  std::string &diagnostic);
};

} // namespace cudaq_internal::compiler
