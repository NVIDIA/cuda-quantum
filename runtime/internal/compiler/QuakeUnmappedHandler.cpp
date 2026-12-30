/*****************************************************************- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "common/CompileOptions.h"
#include "cudaq_internal/compiler/LoweringHandler.h"
#include "cudaq/Optimizer/Transforms/CliffordTPipelines.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "cudaq/runtime/logger/logger.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include <llvm/ADT/ArrayRef.h>
#include <optional>

/// Whether a stage lowering to \p profile schedules
/// `clifford-t-synthesis-pipeline`.
static bool schedulesCliffordTSynthesis(
    const cudaq::config::QuakeUnmappedProfile &profile) {
  if (profile.basisGates.empty() ||
      profile.costModel != cudaq::config::CostModel::t_count)
    return false;
  return cudaq::opt::needsCliffordTSynthesis(profile.basisGates);
}

static void extendBasis(std::vector<std::string> &basis,
                        llvm::ArrayRef<std::string> gates) {
  for (llvm::StringRef g : gates)
    if (!llvm::is_contained(basis, g))
      basis.emplace_back(g);
}
static void extendBasisWithRotations(std::vector<std::string> &basis) {
  extendBasis(basis, cudaq::opt::cliffordTRotations);
}
static void extendBasisWithU3(std::vector<std::string> &basis) {
  extendBasis(basis, {"u3"});
}

/// The valid basis set for the profile, before (possibly) running T-count
/// synthesis. Extends the basis with gate types that are decomposed by
/// T-synthesis.
static std::vector<std::string>
preSynthesisBasis(const cudaq::config::QuakeUnmappedProfile &profile) {
  std::vector<std::string> basis = profile.basisGates;
  // An empty basis already allows all gates.
  if (basis.empty())
    return basis;
  const bool tCount = profile.costModel == cudaq::config::CostModel::t_count;
  // Admit rotations/u3 when gate synthesis is scheduled to run later
  if (tCount && schedulesCliffordTSynthesis(profile)) {
    if (profile.u3Synthesis)
      extendBasisWithU3(basis);
    else
      extendBasisWithRotations(basis);
  }
  return basis;
}

/// Add the passes that fuse each one-qubit gate sequence into a single `u3`.
/// A sequence is replaced only when that is cheaper, or when it contains a
/// gate outside of the profile basis.
///
/// If `u3` cannot be decomposed into the provided basis, no pass is added and
/// a warning stating that single-qubits cannot be fused for the provided
/// basis is emitted.
static bool addFusePasses(mlir::OpPassManager &pm,
                          const cudaq::config::QuakeUnmappedProfile &profile) {
  const bool tCount = profile.costModel == cudaq::config::CostModel::t_count;

  // Define the set of allowed gates.
  auto basis = preSynthesisBasis(profile);
  if (!cudaq::opt::canFuseToU3(basis)) {
    CUDAQ_WARN("Single-qubit gate fusion skipped: no known decomposition "
               "lowers u3 to the basis gates [{}]. Is the basis complete? "
               "Add u3, or a rotation gate, or register the required gate "
               "decomposition to solve this.",
               llvm::join(profile.basisGates, ", "));
    return false;
  }

  // The cost function to minimize: either the number of gates or only the
  // rotations that need approximate synthesis.
  cudaq::opt::Fuse1QToU3Options fuseOptions;
  if (tCount) {
    fuseOptions.cost = "clifford-t-free";
    fuseOptions.epsilon = profile.approximationTolerance;
  } else {
    fuseOptions.cost = "gate-count";
  }
  fuseOptions.basis.assign(basis.begin(), basis.end());

  auto &funcPM = pm.nest<mlir::func::FuncOp>();
  funcPM.addPass(cudaq::opt::createFuse1QToU3(fuseOptions));
  funcPM.addPass(mlir::createCanonicalizerPass());
  return true;
}

/// Add the passes that optimize for the profile's cost model.
///
/// When the profile has a basis, the kernel is first decomposed to that basis
/// plus the gates the optimizer needs to work with. For `t-count` those are
/// the rotations it merges and snaps before synthesis. For
/// `two-qubit-gate-count` it is the controlled `x`, because `phase-folding`
/// folds rotations across it. The handler's closing `basis-conversion` removes
/// the extra gates again.
///
/// `gate-count` adds no gates. From level 1 it cancels and merges gates.
static void
addCostModelPasses(mlir::OpPassManager &pm,
                   const cudaq::config::QuakeUnmappedProfile &profile,
                   unsigned level, std::uint64_t seed) {
  const bool tCount = profile.costModel == cudaq::config::CostModel::t_count;
  const bool gateCount =
      cudaq_internal::compiler::compilesForSimulator(profile);
  const double tolerance = profile.approximationTolerance;
  if (!profile.basisGates.empty()) {
    auto basis = preSynthesisBasis(profile);
    if (!tCount && !gateCount && !llvm::is_contained(basis, "x(1)"))
      basis.emplace_back("x(1)");
    cudaq::opt::DecompositionOptions decompositionOptions;
    decompositionOptions.basis.assign(basis.begin(), basis.end());
    pm.addPass(cudaq::opt::createDecomposition(decompositionOptions));
  }
  // A profile without a basis accepts any gate, so it keeps `exp_pauli`.
  const bool acceptsExpPauli =
      profile.basisGates.empty() ||
      llvm::is_contained(profile.basisGates, "exp_pauli");
  cudaq_internal::compiler::addConvertToWires(
      pm, profile, /*addWireSet=*/false,
      /*decomposeExpPauli=*/!acceptsExpPauli);
  // Handle any new phases the t-count decomposition may have introduced.
  if (tCount) {
    auto &funcPM = pm.nest<mlir::func::FuncOp>();
    funcPM.addPass(cudaq::opt::createNormalizePhasePlacement());
    funcPM.addPass(cudaq::opt::createLowerPhase());
  }
  bool fused = false;
  if (level >= 1 && gateCount) {
    // Like `two-qubit-gate-count`, `gate-count` only removes a rotation that is
    // exactly the identity. `quake-simplify` adds two constant angles exactly,
    // so a merged pair that cancels already gives 0, and a nonzero threshold
    // would only erase small rotations the kernel asked for. A simulator
    // applies noise by gate name, so `gate-count` does not fuse gates into
    // `u3`.
    auto &funcPM = pm.nest<mlir::func::FuncOp>();
    cudaq::opt::QuakeSimplifyOptions simplify;
    simplify.threshold = 0;
    funcPM.addPass(cudaq::opt::createQuakeSimplify(simplify));
    funcPM.addPass(cudaq::opt::createDeadQuantumElimination());
  } else if (level >= 1) {
    if (tCount)
      cudaq::opt::addCliffordTOptimizationPipeline(pm, level, tolerance);
    else
      cudaq::opt::addTwoQubitGateCountOptimizationPipeline(pm, level);
    fused = addFusePasses(pm, profile);
  }
  // The synthesis pipeline adds no passes when the basis can express one of
  // the rotations it synthesizes exactly. Otherwise it needs the rotations
  // that each fused `u3` stands for, unless a u3 synthesizer takes the u3s.
  if (schedulesCliffordTSynthesis(profile)) {
    if (fused && !profile.u3Synthesis)
      cudaq::opt::addDecomposition(pm, {"U3ToRotations"});
    cudaq::opt::addCliffordTSynthesisPipeline(
        pm, profile.basisGates, level, tolerance, seed, profile.u3Synthesis);
  }
}

/// Whether \p profile needs single-qubit measurements. A reset after a
/// measurement needs one too.
static bool
expandsMeasurements(const cudaq::config::QuakeUnmappedProfile &profile) {
  return profile.measurementType ==
             cudaq::config::MeasurementForm::single_qubit ||
         profile.resetAfterMeasure;
}

/// Add the passes that reset each measured qubit before its reuse. Must run
/// before any conversion to wires, because `qubit-reset-before-reuse` finds
/// reuses of measured qubits through references.
static void addResetPasses(mlir::OpPassManager &pm) {
  auto &funcPM = pm.nest<mlir::func::FuncOp>();
  funcPM.addPass(cudaq::opt::createCombineQuantumAllocations());
  funcPM.addPass(cudaq::opt::createQubitResetBeforeReuse());
}

namespace {

/// The built-in handler for the quake-unmapped profile. It picks passes from
/// the profile's options and the level and seed in `CompileOptions`, and runs
/// them all between deploy and finalize.
// TODO: `expand-measurements` currently runs before deploy, which unrolls the
// loop that it creates for each register. This means that quake-unmapped is
// currently only supported in the first compilation stage.
class QuakeUnmappedHandler : public cudaq_internal::compiler::LoweringHandler {
public:
  bool supports(const cudaq::config::Profile &input,
                const cudaq::config::Profile &output) const override {
    return std::holds_alternative<cudaq::config::UncheckedProfile>(input) &&
           std::holds_alternative<cudaq::config::QuakeUnmappedProfile>(output);
  }

  std::optional<cudaq_internal::compiler::StagePasses>
  getStagePasses(const cudaq::config::Profile &input,
                 const cudaq::config::Profile &output,
                 const cudaq::CompileOptions &options) const override {
    if (!supports(input, output))
      return std::nullopt;
    const auto &profile = std::get<cudaq::config::QuakeUnmappedProfile>(output);
    const auto &basis = profile.basisGates;
    // The two-qubit-gate-count optimization works on controlled `x` gates, so
    // fail here rather than in the closing `basis-conversion` when the basis
    // can't express one.
    if (profile.costModel == cudaq::config::CostModel::two_qubit_gate_count &&
        !cudaq::opt::canOptimizeTwoQubitGateCount(basis))
      return std::nullopt;
    // u3 synthesis is only supported for `t-count` optimization.
    if (profile.u3Synthesis &&
        profile.costModel != cudaq::config::CostModel::t_count) {
      CUDAQ_WARN("'u3_synthesis' argument only supported for the profile "
                 "cost model 't_count'");
      return std::nullopt;
    }
    cudaq_internal::compiler::StagePasses stagePasses;
    stagePasses.normalizesKernel = static_cast<bool>(profile.costModel);
    stagePasses.needsGateLowering = !basis.empty();
    if (expandsMeasurements(profile))
      stagePasses.preDeployPasses = [](mlir::OpPassManager &pm) {
        pm.addNestedPass<mlir::func::FuncOp>(
            cudaq::opt::createExpandMeasurementsPass());
      };
    // Every cost model converts to wires and applies the level.
    stagePasses.postDeployPasses =
        [profile, level = static_cast<unsigned>(options.optimizationLevel),
         seed = options.seed.value_or(0)](mlir::OpPassManager &pm) {
          if (profile.resetAfterMeasure)
            addResetPasses(pm);
          if (profile.costModel)
            addCostModelPasses(pm, profile, level, seed);
          if (!profile.basisGates.empty()) {
            cudaq::opt::BasisConversionOptions basisOptions;
            basisOptions.basis.assign(profile.basisGates.begin(),
                                      profile.basisGates.end());
            pm.addPass(cudaq::opt::createBasisConversion(basisOptions));
          }
        };
    return stagePasses;
  }

  /// Synthesis needs the value of every rotation angle, and angles often
  /// depend on an argument, as in a QFT whose width is an argument. This asks
  /// the synthesis pipeline's own question, for the stages where
  /// `addCostModelPasses` schedules it.
  bool
  requiresArgumentValues(const cudaq::config::Profile &input,
                         const cudaq::config::Profile &output) const override {
    const auto *profile =
        std::get_if<cudaq::config::QuakeUnmappedProfile>(&output);
    return profile && schedulesCliffordTSynthesis(*profile);
  }
};

} // namespace

std::unique_ptr<cudaq_internal::compiler::LoweringHandler>
cudaq_internal::compiler::makeQuakeUnmappedHandler() {
  return std::make_unique<QuakeUnmappedHandler>();
}
