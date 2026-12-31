/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq_internal/compiler/PassPipeline.h"
#include "cudaq_internal/compiler/Compiler.h"
#include "cudaq_internal/compiler/LoweringHandler.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "cudaq/Target/CompilationStage.h"
#include "cudaq/runtime/logger/logger.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"
#include <algorithm>
#include <optional>
#include <regex>
#include <variant>
#include <vector>

using cudaq_internal::compiler::PassPipeline;
using cudaq_internal::compiler::PassPipelinePlan;
using cudaq_internal::compiler::StagePasses;

/// Apply the target's `disable_qubit_mapping` runtime option, which sets
/// `device=bypass` on every `qubit-mapping` pass in \p pipeline.
static std::string
applyDisableQubitMapping(std::string pipeline,
                         const cudaq::CompileTarget &target) {
  if (!target.disableQubitMapping)
    return pipeline;
  std::regex qubitMappingDevice(
      R"re((qubit-mapping\{(?:[^}]*\s)?device=)(?:'[^'}]*'|"[^"}]*"|[^\s{}])+)re");
  auto updated = std::regex_replace(pipeline, qubitMappingDevice, "$1bypass");
  if (updated != pipeline)
    CUDAQ_INFO("disable_qubit_mapping option found, so updated custom lowering "
               "pipeline to {}",
               updated);
  return updated;
}

/// Remove `combine-measurements` from \p pipeline, to defer it (see
/// `PassPipeline::deferCombineMeasurements`).
static std::string removeCombineMeasurements(const std::string &pipeline) {
  static const std::regex combine(
      R"re(\s*,\s*combine-measurements(\{[^}]*\})?|combine-measurements(\{[^}]*\})?\s*,?\s*)re");
  return std::regex_replace(pipeline, combine, "");
}

/// Create a function that appends pipeline \p text to a pass manager.
static cudaq_internal::compiler::AddPassesFn
createAddPassesFn(std::string text) {
  return [text = std::move(text)](mlir::OpPassManager &pm) {
    (void)mlir::parsePassPipeline(text, pm);
  };
}

/// Prepare (and adjust) the string pipeline \p text for MLIR parsing.
///
/// Records metadata into \p plan, defers `combine-measurements` if required
/// and verifies that the pipeline is valid.
///
/// Returns the validated pipeline text, or `nullopt` and a \p diagnostic.
static std::optional<std::string>
preprocessTextPipeline(const std::string &text,
                       const cudaq::CompileTarget &target,
                       const cudaq::CompileOptions &options,
                       PassPipelinePlan &plan, std::string &diagnostic) {
  // 1. Amend pipeline if target disables qubit mapping
  auto pipeline = applyDisableQubitMapping(text, target);

  // 2. Defer combine-measurements (if present) when emulate=true or computing
  // observables
  if ((options.emulate || options.measureObservable) &&
      pipeline.find("combine-measurements") != std::string::npos) {
    plan.deferCombineMeasurements = true;
    pipeline = removeCombineMeasurements(pipeline);
    CUDAQ_INFO("Deferring combine-measurements pass. Updating custom lowering "
               "pipeline to {}",
               pipeline);
  }

  llvm::raw_string_ostream errors(diagnostic);
  const auto fail = [&] {
    diagnostic = "invalid custom pipeline '" + pipeline + "': " + diagnostic;
    return std::nullopt;
  };

  // 3. Look for a gate mapping pass and save it separately
  llvm::SmallVector<llvm::StringRef> elements;
  llvm::StringRef(pipeline).split(elements, ',');
  for (auto element : elements) {
    element = element.trim();
    if (element.ends_with("-gate-set-mapping")) {
      plan.postSplitSpinTermsPasses = createAddPassesFn(element.str());
      break;
    }
  }

  // 4. Check that the pipeline parses, so that adding it later cannot fail
  mlir::OpPassManager check(mlir::ModuleOp::getOperationName());
  if (mlir::failed(mlir::parsePassPipeline(pipeline, check, errors)))
    return fail();
  return pipeline;
}

/// A pass converting to the output gate basis of \p profile, if specified.
static cudaq_internal::compiler::AddPassesFn
getTargetBasisConversionPass(const cudaq::config::Profile &profile) {
  cudaq_internal::compiler::AddPassesFn basisChange;
  std::visit(
      [&](const auto &profile) {
        if constexpr (requires { profile.basisGates; })
          if (!profile.basisGates.empty())
            basisChange = [basis =
                               profile.basisGates](mlir::OpPassManager &pm) {
              cudaq::opt::BasisConversionOptions basisOptions;
              basisOptions.basis.assign(basis.begin(), basis.end());
              pm.addPass(cudaq::opt::createBasisConversion(basisOptions));
            };
      },
      profile);
  return basisChange;
}

/// Name of the profile kind, for diagnostics.
static std::string_view getProfileName(const cudaq::config::Profile &profile) {
  return std::visit(
      [](const auto &profile) { return std::string_view(profile.name); },
      profile);
}

/// The output profile that an inferred stage lowers to.
///
/// Overrides the `output` profile if the target disables qubit mapping and
/// output is a mapped profile. Otherwise, returns `output`
static cudaq::config::Profile
getInferredOutputProfile(const cudaq::config::Profile &output,
                         const cudaq::CompileTarget &target) {
  const auto *mapped = std::get_if<cudaq::config::QuakeMappedProfile>(&output);
  if (!mapped || !target.disableQubitMapping || !mapped->device)
    return output;
  auto bypass = *mapped;
  bypass.device = "bypass";
  CUDAQ_INFO("disable_qubit_mapping option found, so mapping to the bypass "
             "device");
  return bypass;
}

/// Infer the passes for every compilation stage of \p target and collect the
/// overall compilation plan into \p plan.
///
/// Returns whether it succeeded. If `false`, populates `diagnostic` with the
/// error message.
///
/// Only the first stage may add passes before deploy and only the last stage
/// may add passes after finalize.
static bool collectStages(
    const cudaq::CompileTarget &target, const cudaq::CompileOptions &options,
    const std::vector<
        std::unique_ptr<cudaq_internal::compiler::LoweringHandler>> &handlers,
    PassPipelinePlan &plan, std::string &diagnostic) {
  cudaq::config::Profile inputProfile = cudaq::config::UncheckedProfile{};
  for (std::size_t i = 0; i < target.stages.size(); ++i) {
    const auto &stage = target.stages[i];
    const auto failStage = [&](std::string reason) {
      diagnostic = "compile target stage " + std::to_string(i + 1) + ": ";
      diagnostic += reason;
      return false;
    };

    StagePasses passes;
    if (const auto *custom = std::get_if<cudaq::config::CustomPipelineLowering>(
            &stage.lowering)) {
      if (!custom->overridePassPipeline.empty())
        return failStage(
            "an override pipeline must be the target's only stage");

      // Add custom pipelines to their corresponding stage. Nothing says what
      // the pipelines do, so the stage keeps the conservative defaults.
      auto passToStage = {
          std::pair{&custom->highLevelPipeline, &StagePasses::preDeployPasses},
          {&custom->midLevelPipeline, &StagePasses::postDeployPasses},
          {&custom->lowLevelPipeline, &StagePasses::postFinalizePasses}};
      for (auto [text, place] : passToStage) {
        if (text->empty())
          continue;
        auto pipeline =
            preprocessTextPipeline(*text, target, options, plan, diagnostic);
        if (!pipeline)
          return failStage(diagnostic);
        passes.*place = createAddPassesFn(std::move(*pipeline));
      }
    } else {
      const auto *handler =
          selectLoweringHandler(handlers, inputProfile, stage.irOutputProfile);
      std::optional<StagePasses> inferredPasses;
      const auto outputProfile =
          getInferredOutputProfile(stage.irOutputProfile, target);
      if (handler)
        inferredPasses =
            handler->getStagePasses(inputProfile, outputProfile, options);
      if (!inferredPasses)
        return failStage(
            std::string(handler ? "the selected lowering handler failed to "
                                  "construct a pipeline from "
                                : "no lowering handler supports lowering "
                                  "from ") +
            std::string(getProfileName(inputProfile)) + " to " +
            std::string(getProfileName(stage.irOutputProfile)));
      passes = std::move(*inferredPasses);
      plan.postSplitSpinTermsPasses =
          getTargetBasisConversionPass(outputProfile);
    }

    // A later stage's passes before deploy would run before the earlier
    // stages' passes, and an earlier stage's passes after finalize would run
    // after the later stages' passes, so either would break stage order.
    if (i > 0 && passes.preDeployPasses)
      return failStage(
          "only the first stage may add passes before jit-deploy-pipeline");
    if (i + 1 < target.stages.size() && passes.postFinalizePasses)
      return failStage(
          "only the last stage may add passes after jit-finalize-pipeline");
    plan.anyStageNeedsGateLowering |= passes.needsGateLowering;
    plan.everyStageNormalizesKernel =
        passes.normalizesKernel && (i == 0 || plan.everyStageNormalizesKernel);
    plan.stages.push_back(std::move(passes));
    inputProfile = stage.irOutputProfile;
  }
  return true;
}

void PassPipelinePlan::addStagePasses(
    mlir::OpPassManager &pm,
    cudaq_internal::compiler::AddPassesFn StagePasses::*place) const {
  for (const auto &stage : stages)
    if (const auto &addPasses = stage.*place)
      addPasses(pm);
}

mlir::OpPassManager PassPipelinePlan::instantiate() const {
  mlir::OpPassManager pm{mlir::ModuleOp::getOperationName()};

  if (addMeasurements)
    pm.addNestedPass<mlir::func::FuncOp>(
        cudaq::opt::createAddMeasurements({.useEvince = true}));

  if (overridePasses) {
    overridePasses(pm);
  } else if (!stages.empty()) {
    pm.addPass(mlir::createCanonicalizerPass());
    cudaq::opt::addJITPrepPipeline(pm, prep);
    addStagePasses(pm, &StagePasses::preDeployPasses);
    if (anyStageNeedsGateLowering)
      cudaq::opt::addJITDeployPipeline(pm, deploy);
    addStagePasses(pm, &StagePasses::postDeployPasses);
    cudaq::opt::addJITFinalizePipeline(pm, finalize);
    addStagePasses(pm, &StagePasses::postFinalizePasses);
  }

  if (!splitSpinTerms.empty()) {
    // `split-spin-terms` needs each register's size in its type.
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
    pm.addPass(cudaq::opt::createSplitSpinTermsPass(splitSpinTerms));
    // The basis changes of the terms may use gates that the target lacks.
    if (postSplitSpinTermsPasses)
      postSplitSpinTermsPasses(pm);
  }

  return pm;
}

/// Whether a stage of \p target may erase or move qubits, so that `sample` has
/// to measure every qubit before the pipeline instead of letting the simulator
/// read out whatever qubits are left at the end. A cost model's optimization
/// runs `dqe` from level 1, which erases a qubit that no gate uses, and mapping
/// moves qubits to device positions. The mapper uses the measurements to
/// record how to put results back in the kernel's qubit order. The `gate-count`
/// cost model is the exception: its stage keeps the implicit output, so `dqe`
/// erases no qubit, and the stage does not map qubits.
// TODO: NVIDIA/cuda-quantum#5875 adds `sample`'s measurements after the
// pipeline. When it lands, this check can go, and the reorder index can come
// from the compiler.
static bool mayMoveQubits(const cudaq::CompileTarget &target) {
  return llvm::any_of(target.stages, [](const auto &stage) {
    const auto &profile = stage.irOutputProfile;
    const auto *unmapped =
        std::get_if<cudaq::config::QuakeUnmappedProfile>(&profile);
    return std::holds_alternative<cudaq::config::QuakeMappedProfile>(profile) ||
           (unmapped && unmapped->costModel &&
            !cudaq_internal::compiler::compilesForSimulator(*unmapped));
  });
}

void PassPipelinePlan::configureMeasurementPasses(
    const cudaq::CompileTarget &target, const cudaq::CompileOptions &options) {
  splitSpinTerms.clear();
  if (!target.supportObservableMeasurements && options.measureObservable)
    for (const auto &term : *options.measureObservable)
      if (!term.is_identity()) {
        // Pad the word to the largest qubit, so that character i is qubit i.
        const auto degrees = term.degrees();
        splitSpinTerms.push_back(
            term.get_pauli_word(*llvm::max_element(degrees) + 1));
      }
  // `sample` needs no measurements only to remove them eventually, unless a
  // stage may erase idle qubits. The measurements then keep every qubit, so
  // the result keeps the kernel's width.
  const bool sampleMeasurements =
      options.addSampleMeasurements &&
      (!target.supportSampleWithoutMeasurements || mayMoveQubits(target)) &&
      (mayMoveQubits(target) ||
       target.codegen.postCodegenPasses.find("remove-measurements") ==
           std::string::npos);
  addMeasurements = sampleMeasurements || !splitSpinTerms.empty();
}

std::optional<PassPipelinePlan> cudaq_internal::compiler::getPassPipelinePlan(
    const cudaq::CompileTarget &target, const cudaq::CompileOptions &options,
    const std::vector<std::unique_ptr<LoweringHandler>> &handlers,
    std::string &diagnostic) {
  if (target.stages.empty()) {
    diagnostic = "the target has no stages, so its pipeline is empty";
    return std::nullopt;
  }
  if (target.getOverridePassPipeline()) {
    diagnostic = "an override pipeline replaces the whole pipeline";
    return std::nullopt;
  }

  // The emission format, `emulate`, and the target's loop, noise, and QEC
  // settings set the options of prep, deploy, and finalize.
  PassPipelinePlan plan;
  const auto &emissionFormat = target.codegen.emissionFormat;
  const bool unrollLoops = !target.preserveLoops && emissionFormat != "nop";
  // A simulator applies noise and QEC operations itself, so when every stage
  // compiles for a simulator, prep keeps them.
  const bool forSimulator = std::all_of(
      target.stages.begin(), target.stages.end(),
      [](const cudaq::config::CompilationStage &s) {
        const auto *profile = std::get_if<cudaq::config::QuakeUnmappedProfile>(
            &s.irOutputProfile);
        return profile &&
               cudaq_internal::compiler::compilesForSimulator(*profile);
      });
  const auto noiseSupport =
      forSimulator ? cudaq::NoiseSupport::supported : target.noiseSupport;
  plan.prep = {.eraseNoise = noiseSupport == cudaq::NoiseSupport::erase,
               .rejectNoise = noiseSupport == cudaq::NoiseSupport::unsupported,
               .eraseQEC = target.eraseQEC && !forSimulator,
               .allowEarlyExit = emissionFormat.starts_with("qir-adaptive"),
               .disableLoopUnrolling = !unrollLoops};
  plan.deploy = {.disableLoopUnrolling = !unrollLoops};
  plan.finalize = {.lowerDeviceCalls =
                       emissionFormat != "nop" || options.emulate};

  if (!collectStages(target, options, handlers, plan, diagnostic))
    return std::nullopt;
  plan.configureMeasurementPasses(target, options);

  // When no stage needs gates lowered, the target applies custom unitaries
  // and state initialization directly, so prep does not rewrite them as
  // gates.
  plan.prep.lowerGates = plan.anyStageNeedsGateLowering;
  // A stage that normalizes the kernel ran `prepare-for-wireset`. That
  // pipeline optimizes the classical code itself, and it leaves the kernel
  // inlined and canonical, so the normalization in prep and finalize would
  // repeat its work. Prep can only skip it when it also skips gate lowering,
  // because gate lowering runs on the optimized code.
  // TODO: Remove these switches once prep and finalize are composed from
  // separately scheduled steps.
  plan.prep.normalize =
      !(plan.everyStageNormalizesKernel && !plan.anyStageNeedsGateLowering);
  plan.finalize.normalize = plan.prep.normalize;
  return plan;
}

std::optional<PassPipeline> cudaq_internal::compiler::getPassPipeline(
    const cudaq::CompileTarget &target, const cudaq::CompileOptions &options,
    const std::vector<std::unique_ptr<LoweringHandler>> &handlers,
    std::string &diagnostic) {
  PassPipelinePlan plan;
  if (target.hasPassPipeline() && !options.skipTargetLoweringPipeline) {
    if (const auto *override = target.getOverridePassPipeline()) {
      // An override pipeline replaces the whole pipeline, so it must be the
      // target's only stage.
      auto pipeline =
          preprocessTextPipeline(*override, target, options, plan, diagnostic);
      if (!pipeline) {
        diagnostic = "compile target stage 1: " + diagnostic;
        return std::nullopt;
      }
      plan.overridePasses = createAddPassesFn(std::move(*pipeline));
      plan.configureMeasurementPasses(target, options);
    } else {
      auto inferred =
          getPassPipelinePlan(target, options, handlers, diagnostic);
      if (!inferred)
        return std::nullopt;
      plan = std::move(*inferred);
    }
  } else {
    plan.configureMeasurementPasses(target, options);
  }

  PassPipeline result;
  result.passes = plan.instantiate();
  result.deferCombineMeasurements = plan.deferCombineMeasurements;
  result.everyStageNormalizesKernel = plan.everyStageNormalizesKernel;
  return result;
}

bool cudaq_internal::compiler::specializesArguments(
    const cudaq::CompileTarget &target,
    const std::vector<std::unique_ptr<LoweringHandler>> &handlers) {
  if (target.fullySpecialize)
    return true;
  cudaq::config::Profile inputProfile = cudaq::config::UncheckedProfile{};
  for (const auto &stage : target.stages) {
    if (std::holds_alternative<cudaq::config::InferredLowering>(
            stage.lowering)) {
      const auto *handler =
          selectLoweringHandler(handlers, inputProfile, stage.irOutputProfile);
      if (handler &&
          handler->requiresArgumentValues(inputProfile, stage.irOutputProfile))
        return true;
    }
    inputProfile = stage.irOutputProfile;
  }
  return false;
}

bool cudaq_internal::compiler::specializesArguments(
    const cudaq::CompileTarget &target) {
  static const auto builtinHandlers = makeBuiltinLoweringHandlers();
  return specializesArguments(target, builtinHandlers);
}
