/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq_internal/compiler/Compiler.h"
#include "common/DeviceCodeRegistry.h"
#include "common/Environment.h"
#include "common/ExecutionContext.h"
#include "common/FmtCore.h"
#include "common/KernelExecution.h"
#include "common/Resources.h"
#include "common/Timing.h"
#include "cudaq_internal/compiler/ArgumentConversion.h"
#include "cudaq_internal/compiler/JIT.h"
#include "cudaq_internal/compiler/PassPipeline.h"
#include "cudaq_internal/compiler/ResourceCount.h"
#include "cudaq_internal/compiler/RuntimeMLIR.h"
#include "nlohmann/json.hpp"
#include "cudaq/Frontend/nvqpp/AttributeNames.h"
#include "cudaq/Optimizer/Analysis/OutputProvenanceAnalysis.h"
#include "cudaq/Optimizer/Builder/OptimizationLevel.h"
#include "cudaq/Optimizer/Builder/Runtime.h"
#include "cudaq/Optimizer/CodeGen/QIRAttributeNames.h"
#include "cudaq/Optimizer/Dialect/CC/CCOps.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeInterfaces.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Optimizer/Transforms/AddMetadata.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "cudaq/runtime/logger/logger.h"
#include "cudaq/utils/cudaq_utils.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Support/Base64.h"
#include "llvm/Support/MemoryBuffer.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"
#include <memory>
#include <mlir/IR/OwningOpRef.h>
#include <optional>

using namespace mlir;

namespace {
/// Conditionally form an output_names JSON object if this was for QIR
nlohmann::json formOutputNames(const std::string &codegenTranslation,
                               mlir::ModuleOp moduleOp,
                               const std::string &codeStr) {
  // Form an output_names mapping from codeStr
  nlohmann::json output_names;
  std::vector<char> bitcode;
  if (codegenTranslation.starts_with("qir")) {
    // decodeBase64 will throw a runtime exception if it fails
    if (llvm::decodeBase64(codeStr, bitcode)) {
      CUDAQ_INFO("Could not decode codeStr {}", codeStr);
    } else {
      llvm::LLVMContext llvmContext;
      auto buffer = llvm::MemoryBuffer::getMemBufferCopy(
          llvm::StringRef(bitcode.data(), bitcode.size()));
      auto moduleOrError =
          llvm::parseBitcodeFile(buffer->getMemBufferRef(), llvmContext);
      if (moduleOrError.takeError())
        throw std::runtime_error("Could not parse bitcode file");
      auto module = std::move(moduleOrError.get());
      for (llvm::Function &func : *module) {
        if (func.hasFnAttribute("entry_point") &&
            func.hasFnAttribute("output_names")) {
          output_names = nlohmann::json::parse(
              func.getFnAttribute("output_names").getValueAsString());
          break;
        }
      }
    }
  } else if (codegenTranslation.starts_with("qasm2")) {
    for (auto &op : moduleOp) {
      if (op.hasAttr(cudaq::entryPointAttrName) && op.hasAttr("output_names")) {
        if (auto strAttr = mlir::dyn_cast_if_present<mlir::StringAttr>(
                op.getAttr(cudaq::opt::QIROutputNamesAttrName))) {
          output_names = nlohmann::json::parse(strAttr.getValue());
          break;
        }
      }
    }
  }
  return output_names;
}
/// Extract qubit-mapping reorder indices from the entry-point attributes.
std::vector<std::size_t> extractMappingReorderIdx(mlir::ModuleOp moduleOp,
                                                  mlir::func::FuncOp epFunc) {
  assert(moduleOp.template lookupSymbol<mlir::func::FuncOp>(epFunc.getName()) &&
         "Entry point function must survive the lowering pipeline.");
  std::vector<std::size_t> mapping_reorder_idx;
  if (auto mappingAttr = dyn_cast_if_present<mlir::ArrayAttr>(
          epFunc->getAttr("mapping_reorder_idx"))) {
    mapping_reorder_idx.resize(mappingAttr.size());
    std::transform(mappingAttr.begin(), mappingAttr.end(),
                   mapping_reorder_idx.begin(), [](mlir::Attribute attr) {
                     return mlir::cast<mlir::IntegerAttr>(attr).getInt();
                   });
  }
  return mapping_reorder_idx;
}
} // namespace

std::pair<const void *, std::shared_ptr<mlir::MLIRContext>>
cudaq_internal::compiler::Compiler::loadQuakeCodeByName(
    const std::string &kernelName) {
  std::shared_ptr<mlir::MLIRContext> context(
      cudaq_internal::compiler::getOwningMLIRContext().release());

  // Get the quake representation of the kernel
  auto quakeCode = cudaq::get_quake_by_name(kernelName);
  auto m_module = parseSourceString<mlir::ModuleOp>(quakeCode, context.get());
  if (!m_module)
    throw std::runtime_error("module cannot be parsed");

  return std::make_pair(m_module.release().getAsOpaquePointer(), context);
}

cudaq_internal::compiler::Compiler::Compiler(
    const cudaq::CompileTarget &target_, const cudaq::CompileOptions &options_)
    : Compiler(target_, options_, makeBuiltinLoweringHandlers()) {}

cudaq_internal::compiler::Compiler::Compiler(
    const cudaq::CompileTarget &target_, const cudaq::CompileOptions &options_,
    std::vector<std::unique_ptr<LoweringHandler>> handlers_)
    : target(target_), options(options_), handlers(std::move(handlers_)) {
  emulate = options.emulate;

  cudaq_internal::compiler::initializeMLIR();

  // Print the IR if requested
  printIR = cudaq::getEnvBool("CUDAQ_DUMP_JIT_IR", printIR);

  // Get additional debug values
  disableMLIRthreading =
      cudaq::getEnvBool("CUDAQ_MLIR_DISABLE_THREADING", disableMLIRthreading);
  printEachPass = cudaq::getEnvPrintEachPassMode("CUDAQ_MLIR_PRINT_EACH_PASS");
  enablePassStatistics =
      cudaq::getEnvBool("CUDAQ_MLIR_PASS_STATISTICS", enablePassStatistics);

  // Ensure pass debug output is ordered and readable.
  if (printEachPass != cudaq::PrintEachPassMode::None) {
    disableMLIRthreading = true;
  }
}

cudaq_internal::compiler::Compiler::~Compiler() = default;

// =============================================================================
// Common helpers for policy-specific compile overloads
// =============================================================================

void cudaq_internal::compiler::Compiler::applyPipeline(
    const mlir::OpPassManager &pipeline, mlir::ModuleOp moduleOp,
    const std::string &kernelName) {
  mlir::PassManager pm(moduleOp.getContext(), pipeline.getOpAnchorName());
  static_cast<mlir::OpPassManager &>(pm) = pipeline;
  if (cudaq::detail::should_log(cudaq::detail::LogLevel::info)) {
    std::string text;
    llvm::raw_string_ostream os(text);
    pipeline.printAsTextualPipeline(os);
    CUDAQ_INFO("Pass pipeline for {} = {}", kernelName, text);
  }
  if (failed(cudaq_internal::compiler::runPassManager(pm,
                                                      moduleOp.getOperation())))
    throw std::runtime_error("Quake lowering failed.");
}

std::tuple<mlir::ModuleOp, mlir::func::FuncOp, bool>
cudaq_internal::compiler::Compiler::prepareModule(const std::string &kernelName,
                                                  mlir::ModuleOp m_module,
                                                  cudaq::KernelArgs args,
                                                  bool isEntryPoint) {
  auto *contextPtr = m_module.getContext();

  auto origFn = m_module.template lookupSymbol<mlir::func::FuncOp>(
      std::string(cudaq::runtime::cudaqGenPrefixName) + kernelName);

  auto moduleOp =
      lowerQuakeCodeBuildModule(kernelName, m_module, contextPtr, origFn);

  auto epFunc =
      moduleOp.template lookupSymbol<mlir::func::FuncOp>(origFn.getName());
  const bool isPython = moduleOp->hasAttr(cudaq::runtime::pythonUniqueAttrName);
  bool isFullySpecialized = true;
  auto rawArgs = args.getTypeErased();
  auto packed = args.getPacked();
  mlir::PassManager pm(contextPtr);
  if (!args.empty()) {
    if (printEachPass != cudaq::PrintEachPassMode::None)
      moduleOp.dump();
    if (isPython && rawArgs)
      cudaq_internal::compiler::mergeAllCallableClosures(moduleOp, kernelName,
                                                         *rawArgs);

    // Mark all newly merged kernels private, and leave the entry point alone.
    for (auto &op : moduleOp)
      if (auto f = dyn_cast<mlir::func::FuncOp>(op))
        if (f != epFunc)
          f.setPrivate();

    if (rawArgs) {
      CUDAQ_INFO("Run Argument Synth.\n");
      // For quantum devices, we generate a collection of `init` and
      // `num_qubits` functions and their substitutions created
      // from a kernel and arguments that generated a state argument.
      cudaq_internal::compiler::ArgumentConverter argCon(kernelName, moduleOp);
      // Argument conversion never reads a std::vector<bool>. The C++ entry
      // function and Python both pass it as a vector of bytes.
      // Must stay in scope as `retainCallableArguments` may populate it
      std::vector<void *> closureArgs;
      if (cudaq::opt::factory::isFullySynthesized(epFunc)) {
        // Already fully specialized, nothing to do.
        isFullySpecialized = true;
      } else if (isEntryPoint && !specializesArguments(target, handlers)) {
        // We disable specialization by erasing args that should not be inlined
        isFullySpecialized = cudaq_internal::compiler::retainCallableArguments(
            *rawArgs, closureArgs, epFunc);
      }
      argCon.gen(*rawArgs);

      // Store kernel and substitution strings on the stack.
      // We pass string references to the `createArgumentSynthesisPass`.
      mlir::SmallVector<std::string> kernels;
      mlir::SmallVector<std::string> substs;
      for (auto *kInfo : argCon.getKernelSubstitutions()) {
        std::string kernName =
            cudaq::runtime::cudaqGenPrefixName + kInfo->getKernelName().str();
        kernels.emplace_back(kernName);
        std::string substBuff;
        llvm::raw_string_ostream ss(substBuff);
        ss << kInfo->getSubstitutionModule();
        substs.emplace_back(substBuff);
      }

      // Collect references for the argument synthesis.
      mlir::SmallVector<mlir::StringRef> kernelRefs{kernels.begin(),
                                                    kernels.end()};
      mlir::SmallVector<mlir::StringRef> substRefs{substs.begin(),
                                                   substs.end()};
      pm.addPass(cudaq::opt::createArgumentSynthesisPass(
          kernelRefs, substRefs, target.argumentSynthChangeSemantics));
      pm.addNestedPass<mlir::func::FuncOp>(mlir::createCanonicalizerPass());
      pm.addPass(
          cudaq::opt::createLambdaLifting({.constantPropagation = true}));
      // We must inline these lambda calls before apply specialization as it
      // does not perform control/adjoint specialization across function call
      // boundary.
      cudaq::opt::addAggressiveInlining(pm);
      pm.addPass(
          cudaq::opt::createApplySpecialization({.constantPropagation = true}));
      cudaq::opt::addAggressiveInlining(pm);

      // Lower cc.device_calls
      if (target.supportDeviceCalls) {
        pm.addPass(cudaq::opt::createQIRDeviceCall());
        pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
      }

      if (target.replaceStateWithKernel) {
        pm.addNestedPass<mlir::func::FuncOp>(
            cudaq::opt::createReplaceStateWithKernel());
        cudaq::opt::addAggressiveInlining(pm);
      }
    } else if (packed) {
      CUDAQ_INFO("Run Quake Synth.\n");
      pm.addPass(
          cudaq::opt::createQuakeSynthesizer(kernelName, packed->data.data()));
    }
    pm.addPass(mlir::createCanonicalizerPass());
    if (printEachPass != cudaq::PrintEachPassMode::None)
      moduleOp.dump();
    // For ArgSynthesis mode, enable per-pass IR printing on this pipeline only.
    // The ::All variant is handled by configurePassManagerFromEnv (called by
    // runPassManager).
    if (printEachPass == cudaq::PrintEachPassMode::ArgSynthesis)
      pm.enableIRPrinting();
  }

  // Check atomic quantum regions once, here. Callables are merged by now, and
  // this runs on every route into the target pipeline, with or without
  // arguments. It runs before the private symbols are erased so that the
  // callees of a marked region are still there to be checked.
  pm.addPass(cudaq::opt::createVerifyAtomicQuantumRegions());
  // The target pipeline starts without unused private symbols, so that no
  // stage spends time on declarations and kernels that the entry point does
  // not reach. Passes that need an intrinsic declare it again on demand.
  pm.addPass(mlir::createSymbolDCEPass());
  if (failed(cudaq_internal::compiler::runPassManager(pm,
                                                      moduleOp.getOperation())))
    throw std::runtime_error(
        "Could not successfully apply kernel specialization.");

  return {moduleOp, epFunc, isFullySpecialized};
}

void cudaq_internal::compiler::Compiler::generateHostFunctions(
    mlir::ModuleOp moduleOp, bool isFullySpecialized) {
  mlir::PassManager pm(moduleOp.getContext());
  pm.addPass(cudaq::opt::createGenerateKernelExecution(
      {.positNullary = isFullySpecialized, .ignoreHostFunction = true}));
  if (failed(cudaq_internal::compiler::runPassManager(pm,
                                                      moduleOp.getOperation())))
    throw std::runtime_error("Could not generate kernel execution code.");
}

cudaq_internal::compiler::PassPipeline
cudaq_internal::compiler::Compiler::executeMainPipeline(
    mlir::ModuleOp moduleOp, const std::string &kernelName,
    const cudaq::CompileOptions &resolvedOptions) {
  if (resolvedOptions.skipTargetLoweringPipeline || !target.hasPassPipeline())
    return {};
  std::string diagnostic;
  auto pipeline =
      getPassPipeline(target, resolvedOptions, handlers, diagnostic);
  if (!pipeline)
    throw std::runtime_error(diagnostic);
  applyPipeline(pipeline->passes, moduleOp, kernelName);
  return std::move(*pipeline);
}

/// A pass manager that runs `combine-measurements` on every function.
static mlir::OpPassManager combineMeasurementsPassManager() {
  mlir::OpPassManager pm(mlir::ModuleOp::getOperationName());
  pm.addNestedPass<mlir::func::FuncOp>(cudaq::opt::createCombineMeasurements());
  return pm;
}

cudaq::opt::CodegenMode cudaq_internal::compiler::codegenMode(
    const cudaq::CompiledModule::CompilationMetadata &metadata) {
  if (metadata.everyStageNormalizedKernel)
    return cudaq::opt::CodegenMode::emit_only;
  // The optimization in codegen erases the gates on a qubit that nothing logs.
  if (metadata.optimizationLevel == cudaq::OptimizationLevel::O0 ||
      metadata.keepUnusedQubits)
    return cudaq::opt::CodegenMode::normalize;
  return cudaq::opt::CodegenMode::normalize_and_optimize;
}

cudaq::CompiledModule
cudaq_internal::compiler::Compiler::assembleCompiledModule(
    const std::string &kernelName,
    std::vector<std::pair<std::string, mlir::ModuleOp>> &modules,
    const AssemblyRequest &request,
    std::optional<cudaq::Resources> resourceCounts,
    cudaq::CompiledModule::CompilationMetadata metadata,
    std::shared_ptr<mlir::MLIRContext> context) {
  const auto mode = codegenMode(metadata);
  std::vector<
      cudaq_internal::compiler::CompiledModuleHelper::NamedCompiledArtifact>
      artifacts;
  cudaq::ResultInfo resultInfo;
  if (request.needsJit) {
    for (auto &[name, module] : modules) {
      auto clonedModule = module.clone();
      // The host functions that marshal the kernel's arguments and result are
      // only called through the JIT, so they are generated on the module that
      // the JIT compiles. No kernel pass runs on them, and the emitted target
      // code and the MLIR artifact do not carry them.
      if (request.needsHostFunctions)
        generateHostFunctions(clonedModule, request.isFullySpecialized);
      std::string fullName = cudaq::runtime::cudaqGenPrefixName + kernelName;
      auto funcOp =
          clonedModule.template lookupSymbol<mlir::func::FuncOp>(fullName);
      mlir::Type resultTy = cudaq::runtime::getReturnType(funcOp);
      resultInfo =
          cudaq_internal::compiler::CompiledModuleHelper::createResultInfo(
              resultTy, request.isEntryPoint, clonedModule);
      auto jitArtifacts =
          cudaq_internal::compiler::CompiledModuleHelper::createJitArtifacts(
              kernelName,
              cudaq_internal::compiler::createJITEngine(
                  clonedModule, target.codegen.emissionFormat,
                  request.isEntryPoint, mode),
              resultInfo, request.needsHostFunctions,
              request.isFullySpecialized);
      // The first artifact is the kernel entry point; rename it to the
      // per-module name (relevant for the multi-module observe path where the
      // module name is a Pauli term id)
      assert(!jitArtifacts.empty());
      assert(jitArtifacts[0].first == kernelName);
      jitArtifacts[0].first = name;
      for (auto &jitArtifact : jitArtifacts)
        artifacts.push_back(std::move(jitArtifact));
      if (resourceCounts)
        artifacts.push_back(
            cudaq_internal::compiler::CompiledModuleHelper::
                createResourcesArtifact(name, std::move(*resourceCounts)));
    }
  }

  if (request.combineMeasurements)
    for (auto &[name, module] : modules)
      applyPipeline(combineMeasurementsPassManager(), module, kernelName);

  const bool emitCode =
      options.emitTargetCode && !target.codegen.emissionFormat.empty();
  for (auto &[name, module] : modules) {
    if (emitCode) {
      auto [code, outputNames] = emitTargetCode(module, mode);
      artifacts.push_back(
          cudaq_internal::compiler::CompiledModuleHelper::createCodegenArtifact(
              name, std::move(code), std::move(outputNames)));
    }
    artifacts.push_back(
        cudaq_internal::compiler::CompiledModuleHelper::createMlirArtifact(
            name, module, context));
  }

  return cudaq_internal::compiler::CompiledModuleHelper::createCompiledModule(
      kernelName, std::move(resultInfo), std::move(artifacts),
      std::move(metadata));
}

/// Resolve the quantum optimization level for a given kernel entry point.
///
/// An explicit optimization level attribute on the kernel entry point takes
/// precedence over the level in \p options.
static cudaq::OptimizationLevel
resolveOptimizationLevel(mlir::func::FuncOp epFunc,
                         const cudaq::CompileOptions &options) {
  if (auto level = cudaq::runtime::getOptimizationLevel(epFunc))
    return static_cast<cudaq::OptimizationLevel>(*level);
  return options.optimizationLevel;
}

/// Mark each function so that passes also skip quantum optimization.
///
/// Passes such as `quake-simplify`, `phase-folding`, and `dqe` check the
/// attribute on the function they run on.
static void disableQuantumOptimization(mlir::ModuleOp moduleOp) {
  for (auto func : moduleOp.getOps<mlir::func::FuncOp>())
    cudaq::runtime::setOptimizationLevel(func, 0);
}

/// Whether a stage of \p target may erase or move qubits, so that `sample` has
/// to measure every qubit before the pipeline instead of letting the simulator
/// read out whatever qubits are left at the end. A cost model's optimization
/// runs `dqe` from level 1, which erases a qubit that no gate uses, and mapping
/// moves qubits to device positions. The mapper uses the measurements to
/// record how to put results back in the kernel's qubit order. The `gate-count`
/// cost model is the exception: its stage does not map qubits. It may still
/// erase a qubit that no gate uses, which is allowed, since a kernel only
/// keeps the qubits that its output names.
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

static bool hasConditionalsOnMeasureResults(mlir::ModuleOp moduleOp) {
  return std::any_of(moduleOp.begin(), moduleOp.end(), [](auto &innerOp) {
    cudaq::quake::detail::QuakeFunctionAnalysis analysis{&innerOp};
    auto info = analysis.getAnalysisInfo();
    if (info.empty())
      return false;
    auto result = info[&innerOp];
    return result.hasConditionalsOnMeasure;
  });
}

/// Describe the type of a logged value, or of a record, as an output slot.
static cudaq::OutputSlot outputSlotOf(mlir::Type type) {
  cudaq::OutputSlot slot;
  if (auto seq = dyn_cast<cudaq::cc::SequenceType>(type)) {
    slot = outputSlotOf(seq.getElementType());
    slot.isVector = true;
  } else if (auto intTy = dyn_cast<mlir::IntegerType>(type)) {
    slot.value = intTy.getWidth() == 1 ? cudaq::OutputSlot::Value::Bit
                                       : cudaq::OutputSlot::Value::Integer;
    slot.width = intTy.getWidth();
  } else if (auto floatTy = dyn_cast<mlir::FloatType>(type)) {
    slot.value = cudaq::OutputSlot::Value::Float;
    slot.width = floatTy.getWidth();
  }
  return slot;
}

/// The ordered output of the entry-point kernel \p entry: what its
/// `quake.evince` operations make observable, in the order they are written.
/// The analysis reads the kernel as it is, so a kernel that has been inlined
/// and has its classical memory promoted to registers (as it is by the target
/// pipelines) gives the most precise answer.
static cudaq::OutputInfo createOutputInfo(mlir::ModuleOp moduleOp,
                                          mlir::func::FuncOp entry) {
  using cudaq::opt::OutputPosition;
  cudaq::OutputInfo info;
  switch (cudaq::opt::outputPresence(moduleOp, entry)) {
  case cudaq::opt::OutputPresence::Yes:
    info.presence = cudaq::OutputInfo::Presence::Yes;
    break;
  case cudaq::opt::OutputPresence::No:
    info.presence = cudaq::OutputInfo::Presence::No;
    break;
  case cudaq::opt::OutputPresence::Unknown:
    info.presence = cudaq::OutputInfo::Presence::Unknown;
    break;
  }

  // The type the kernel declares for its output. The calls of `log_output`, in
  // aggregate, construct it. The check is below, once the positions are known.
  mlir::Type declared;
  if (auto attr =
          entry->getAttrOfType<mlir::TypeAttr>(cudaq::outputTypeAttrName)) {
    declared = attr.getValue();
    info.record = outputSlotOf(declared);
  }

  cudaq::opt::OutputProvenanceAnalysis analysis(entry);
  info.isStatic = analysis.isStatic();
  info.isComplete = analysis.isComplete();
  for (const OutputPosition &pos : analysis.getPositions()) {
    cudaq::OutputSlot slot = outputSlotOf(pos.type);
    switch (pos.kind) {
    case OutputPosition::Kind::Direct:
      slot.source = cudaq::OutputSlot::Source::Measurement;
      break;
    case OutputPosition::Kind::Derived:
      slot.source = cudaq::OutputSlot::Source::Computed;
      break;
    case OutputPosition::Kind::Other:
      slot.source = cudaq::OutputSlot::Source::Other;
      break;
    }
    slot.terminal = pos.terminal;
    info.slots.push_back(slot);
  }
  if (declared && info.isComplete)
    if (auto message = cudaq::opt::checkOutputConstruction(entry, analysis))
      throw std::runtime_error(*message);

  // A kernel that is called and logs an output of its own, and that has not
  // been inlined, has output that is not among the slots above: where in the
  // order it falls depends on the call.
  if (info.isComplete)
    entry.walk([&](mlir::Operation *op) {
      mlir::Operation *callee = nullptr;
      if (auto call = dyn_cast<mlir::func::CallOp>(op))
        callee = moduleOp.lookupSymbol(call.getCallee());
      else if (auto apply = dyn_cast<cudaq::quake::ApplyOp>(op))
        if (apply.getCallee())
          callee = moduleOp.lookupSymbol(apply.getCallee()->getRootReference());
      if (auto func = dyn_cast_or_null<mlir::func::FuncOp>(callee))
        if (cudaq::opt::outputPresence(moduleOp, func) ==
            cudaq::opt::OutputPresence::Yes)
          info.isComplete = false;
    });
  return info;
}

cudaq::CompiledModule cudaq_internal::compiler::Compiler::compile(
    const std::string &kernelName, const void *modulePtr,
    cudaq::KernelArgs args, bool isEntryPoint,
    std::shared_ptr<mlir::MLIRContext> context) {
  ScopedTraceWithContext(cudaq::TIMING_LAUNCH, "Compiler::compile");
  mlir::ModuleOp m_module = mlir::ModuleOp::getFromOpaquePointer(modulePtr);
  assert(!context || context.get() == m_module.getContext());
  auto [moduleOp, epFunc, isFullySpecialized] =
      prepareModule(kernelName, m_module, args, isEntryPoint);
  // An entry point launched with type-erased arguments needs `.thunk` and
  // `.argsCreator` when it has a result or any unspecialized argument.
  const bool hasResult = !!cudaq::runtime::getReturnType(epFunc);
  const bool needsHostFunctions = isEntryPoint && args.hasTypeErased() &&
                                  (hasResult || !isFullySpecialized);

  // `options` holds what the caller requested. The compile path below reads
  // `resolvedOptions`, which carries the values resolved for this kernel.
  auto resolvedOptions = options;
  resolvedOptions.optimizationLevel = resolveOptimizationLevel(epFunc, options);
  // If compiling with -O0, propagate optimization level to callees
  if (resolvedOptions.optimizationLevel == cudaq::OptimizationLevel::O0)
    disableQuantumOptimization(moduleOp);

  bool hasConditionalsOnMeasRes = hasConditionalsOnMeasureResults(moduleOp);

  // Throw an error if unsupported conditionals have been detected.
  if (hasConditionalsOnMeasRes) {
    if (options.failOnConditionalsOnMeasureResults) {
      CUDAQ_ERROR("`cudaq::sample` and `cudaq::sample_async` no longer support "
                  "kernels "
                  "that branch on measurement results. Kernel '" +
                  kernelName +
                  "' uses conditional feedback. Use `cudaq::run` or "
                  "`cudaq::run_async` "
                  "instead. See CUDA-Q documentation for migration guide.");
    } else if (!target.supportConditionalsOnMeasureResults) {
      CUDAQ_ERROR(
          "Kernel '" + kernelName +
          "' uses conditional feedback on measurement results, but the target "
          "does not support it.");
    }
  }

  if (options.addSampleMeasurements &&
      (!target.supportSampleWithoutMeasurements || mayMoveQubits(target))) {
    // No need to add measurements only to remove them eventually
    if (target.codegen.postCodegenPasses.find("remove-measurements") ==
        std::string::npos) {
      mlir::OpPassManager addMeasurements(mlir::ModuleOp::getOperationName());
      addMeasurements.addNestedPass<mlir::func::FuncOp>(
          cudaq::opt::createAddMeasurements({.useEvince = true}));
      applyPipeline(addMeasurements, moduleOp, kernelName);
    }
  }

  const auto executedPipeline =
      executeMainPipeline(moduleOp, kernelName, resolvedOptions);

  // We need to run resource counting preprocessing after the pass pipeline as
  // the pre-processing might change the IR structure (may interfere with
  // other passes).
  std::optional<cudaq::Resources> resourceCounts;
  bool emitResourceCounts =
      options.emitResourceCounts && target.supportResourceCounts;
  if (emitResourceCounts) {
    auto result = cudaq::opt::countResourcesFromIR(moduleOp);
    if (succeeded(result))
      resourceCounts = std::move(*result);
  } else if (options.emitResourceCounts) {
    CUDAQ_INFO(
        "Skipping counting resources from IR as target does not support it.");
  }

  std::vector<std::size_t> mapping_reorder_idx;
  if (options.storeReorderIdx)
    mapping_reorder_idx = extractMappingReorderIdx(moduleOp, epFunc);

  // Warn if kernel has named measurement registers (sub-registers).
  if (options.warnNamedMeasurements) {
    auto funcOp = moduleOp.template lookupSymbol<mlir::func::FuncOp>(
        std::string(cudaq::runtime::cudaqGenPrefixName) + kernelName);
    if (funcOp) {
      bool hasNamedMeasurements = false;
      funcOp.walk([&](cudaq::quake::MeasurementInterface meas) {
        if (meas.getOptionalRegisterName().has_value()) {
          hasNamedMeasurements = true;
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      });
      if (hasNamedMeasurements) {
        std::cerr << "WARNING: Kernel \"" << kernelName
                  << "\" uses named measurement results "
                  << "but is invoked in sampling mode. Support for "
                  << "sub-registers in `sample_result` is deprecated and will "
                  << "be removed in a future release. Use `run` to retrieve "
                  << "individual measurement results." << std::endl;
      }
    }
  }

  // Apply observations if necessary
  std::vector<std::pair<std::string, mlir::ModuleOp>> modules;
  if (!target.supportObservableMeasurements && options.measureObservable) {
    mlir::OpPassManager cleanup(mlir::ModuleOp::getOperationName());
    cleanup.addPass(mlir::createCanonicalizerPass());
    cleanup.addPass(mlir::createCSEPass());
    applyPipeline(cleanup, moduleOp, kernelName);
    for (const auto &term : *options.measureObservable) {
      if (term.is_identity())
        continue;

      // Get the ansatz
      [[maybe_unused]] auto ansatz =
          moduleOp.template lookupSymbol<mlir::func::FuncOp>(
              cudaq::runtime::cudaqGenPrefixName + kernelName);
      assert(ansatz && "could not find the ansatz kernel");

      // Create a new Module to clone the ansatz into it
      auto tmpModuleOp = moduleOp.clone();

      // Create the pass manager, add the quake observe ansatz pass and run it
      // followed by the canonicalizer
      auto *contextPtr = moduleOp.getContext();
      mlir::PassManager pm(contextPtr);
      pm.addNestedPass<mlir::func::FuncOp>(cudaq::opt::createObserveAnsatzPass(
          term.get_binary_symplectic_form()));
      if (failed(cudaq_internal::compiler::runPassManager(
              pm, tmpModuleOp.getOperation())))
        throw std::runtime_error("Could not apply measurements to ansatz.");
      // The full pass pipeline was run above, but the ansatz pass can
      // introduce gates that aren't supported by the backend, so we need to
      // re-run the gate set mapping if that existed in the original pass
      // pipeline.
      if (executedPipeline.gateSetMappingPasses.size() > 0)
        applyPipeline(executedPipeline.gateSetMappingPasses, tmpModuleOp,
                      kernelName);
      modules.emplace_back(term.get_term_id(), tmpModuleOp);
    }
  } else {
    modules.emplace_back(kernelName, moduleOp);
  }

  // The output of the kernel is what a launcher adapts. Record it now, while
  // the `quake.evince` operations that make it observable are still in the
  // module: codegen lowers them away.
  cudaq::OutputInfo outputs;
  if (auto outputEntry = moduleOp.template lookupSymbol<mlir::func::FuncOp>(
          std::string(cudaq::runtime::cudaqGenPrefixName) + kernelName))
    outputs = createOutputInfo(moduleOp, outputEntry);

  return assembleCompiledModule(
      kernelName, modules,
      {.needsJit = emulate || emitResourceCounts || options.emitJit,
       .needsHostFunctions = needsHostFunctions,
       .isFullySpecialized = isFullySpecialized,
       .isEntryPoint = isEntryPoint,
       .combineMeasurements = executedPipeline.deferCombineMeasurements},
      std::move(resourceCounts),
      {.reorderIdx = mapping_reorder_idx,
       .hasConditionalsOnMeasureResults = hasConditionalsOnMeasRes,
       .optimizationLevel = resolvedOptions.optimizationLevel,
       .keepUnusedQubits = resolvedOptions.keepUnusedQubits,
       .everyStageNormalizedKernel =
           executedPipeline.everyStageNormalizesKernel,
       .outputs = std::move(outputs)},
      context);
}

std::pair<std::string, std::string>
cudaq_internal::compiler::Compiler::emitTargetCode(
    mlir::ModuleOp module, cudaq::opt::CodegenMode codegenMode) {
  const auto &codegenTranslation = target.codegen.emissionFormat;
  const auto &postCodegenPasses = target.codegen.postCodegenPasses;
  mlir::OwningOpRef<ModuleOp> compiled_module = module.clone();

  std::string codeStr;
  auto translation =
      cudaq_internal::compiler::getTranslation(codegenTranslation);
  llvm::raw_string_ostream outStr(codeStr);
  if (disableMLIRthreading)
    compiled_module->getContext()->disableMultithreading();
  if (codegenTranslation.starts_with("qir")) {
    if (failed(translation(*compiled_module, codegenTranslation, outStr,
                           postCodegenPasses, printIR,
                           printEachPass == cudaq::PrintEachPassMode::All,
                           enablePassStatistics, codegenMode)))
      throw std::runtime_error("Could not successfully translate to " +
                               codegenTranslation + ".");
  } else {
    if (failed(translation(*compiled_module, outStr, postCodegenPasses, printIR,
                           printEachPass == cudaq::PrintEachPassMode::All,
                           enablePassStatistics)))
      throw std::runtime_error("Could not successfully translate to " +
                               codegenTranslation + ".");
  }
  outStr.flush();

  auto outputNames =
      formOutputNames(codegenTranslation, *compiled_module, codeStr).dump();
  return {std::move(codeStr), std::move(outputNames)};
}

mlir::ModuleOp cudaq_internal::compiler::Compiler::lowerQuakeCodeBuildModule(
    const std::string &kernelName, mlir::ModuleOp m_module,
    mlir::MLIRContext *contextPtr, mlir::func::FuncOp func) {
  llvm::SmallVector<mlir::func::FuncOp> newFuncOpsWithDefinitions;
  llvm::SmallSet<std::string, 4> deviceCallCallees;
  // For every declaration without a definition, we need to try to find the
  // function in the Quake registry and copy the functions into this module.
  m_module.walk([&](mlir::func::FuncOp funcOp) {
    if (!funcOp.isDeclaration()) {
      // Skipping function because it already has a definition.
      return mlir::WalkResult::advance();
    }
    // Definition doesn't exist, so we need to find it in the Quake
    // registry.
    mlir::StringRef fullFuncName = funcOp.getName();
    mlir::StringRef kernelName = [fullFuncName]() {
      mlir::StringRef retVal = fullFuncName;
      // TODO - clean this up to not have to do this. Considering the
      // module's map, or cudaq::detail::getKernelName(). But make sure it
      // works for standard C++ functions.

      // Only get the portion before the first ".".
      if (auto ix = fullFuncName.find("."); ix != mlir::StringRef::npos)
        retVal = fullFuncName.substr(0, ix);
      // Also strip out __nvqpp_mlirgen__function_ from the beginning of the
      // function name.
      if (retVal.starts_with(cudaq::runtime::cudaqGenPrefixName)) {
        retVal = retVal.substr(cudaq::runtime::cudaqGenPrefixLength);
      }
      return retVal;
    }();
    std::string quakeCode =
        kernelName.empty() ? ""
                           : cudaq::get_quake_by_name(kernelName.str(),
                                                      /*throwException=*/false);
    if (quakeCode.empty()) {
      // Skipping function because it does not have a quake code.
      return mlir::WalkResult::advance();
    }
    auto tmp_module = parseSourceString<mlir::ModuleOp>(quakeCode, contextPtr);
    auto tmpFuncOpWithDefinition =
        tmp_module->lookupSymbol<mlir::func::FuncOp>(fullFuncName);
    auto newNameAttr = mlir::StringAttr::get(m_module.getContext(),
                                             fullFuncName.str() + ".stitch");
    auto clonedFunc = tmpFuncOpWithDefinition.clone();
    clonedFunc.setName(newNameAttr);
    mlir::SymbolTable symTable(m_module);
    symTable.insert(clonedFunc);
    newFuncOpsWithDefinitions.push_back(clonedFunc);

    if (failed(mlir::SymbolTable::replaceAllSymbolUses(
            funcOp.getOperation(), newNameAttr, m_module.getOperation()))) {
      throw std::runtime_error(fmt::format(
          "Failed to replace symbol uses for function {}", fullFuncName.str()));
    }
    return mlir::WalkResult::advance();
  });

  // For each one of the added functions, we need to traverse them to find
  // device calls (in order to create declarations for them)
  for (auto &funcOp : newFuncOpsWithDefinitions) {
    mlir::OpBuilder builder(m_module);
    builder.setInsertionPointToStart(m_module.getBody());
    funcOp.walk([&](cudaq::cc::DeviceCallOp deviceCall) {
      auto calleeName = deviceCall.getCallee();
      // If the callee is already in the symbol table, nothing to do.
      if (m_module.lookupSymbol<mlir::func::FuncOp>(calleeName))
        return;

      // Otherwise, we need to create a declaration for the callback
      // function.
      auto argTypes = deviceCall.getArgs().getTypes();
      auto resTypes = deviceCall.getResultTypes();
      auto funcType = builder.getFunctionType(argTypes, resTypes);

      // Create a *declaration* (no body) for the callback function.
      [[maybe_unused]] auto decl = mlir::func::FuncOp::create(
          builder, deviceCall.getLoc(), calleeName, funcType);
      decl.setPrivate();
      deviceCallCallees.insert(calleeName.str());
    });
  }

  // Create a new Module to clone the function into
  auto location = mlir::FileLineColLoc::get(contextPtr, "<builder>", 1, 1);
  mlir::ImplicitLocOpBuilder builder(location, contextPtr);

  if (!func)
    throw std::runtime_error(
        "lowerQuakeCodeBuildModule: could not find entry function '" +
        kernelName +
        "' in the module. This code looks up the entry function by "
        "kernel name, but the caller may have passed an artifact key "
        "(e.g. a Pauli term id) instead of the module's actual kernel "
        "name.");

  // FIXME this should be added to the builder.
  if (!func->hasAttr(cudaq::entryPointAttrName))
    func->setAttr(cudaq::entryPointAttrName, builder.getUnitAttr());
  auto moduleOp = mlir::ModuleOp::create(builder);
  moduleOp->setAttrs(m_module->getAttrDictionary());
  auto mangledNameMap = m_module->getAttrOfType<mlir::DictionaryAttr>(
      cudaq::runtime::mangledNameMap);

  for (auto &op : m_module.getOps()) {
    // Add any global symbols, including global constant arrays. Global
    // constant arrays can be created during compilation,
    // `lift-array-alloc`, `argument-synthesis`, `quake-synthesizer`, and
    // `get-concrete-matrix` passes.
    if (auto lfunc = dyn_cast<mlir::func::FuncOp>(op)) {
      bool skip = lfunc.getName().ends_with(".thunk");
      if (!skip && mangledNameMap &&
          !deviceCallCallees.contains(lfunc.getName().str()))
        for (auto &entry : mangledNameMap)
          if (lfunc.getName() ==
              cast<mlir::StringAttr>(entry.getValue()).getValue()) {
            skip = true;
            break;
          }
      if (!skip) {
        auto clonedFunc = lfunc.clone();
        if (clonedFunc.getName() != func.getName())
          clonedFunc.setPrivate();
        moduleOp.push_back(std::move(clonedFunc));
      }
    } else {
      moduleOp.push_back(op.clone());
    }
  }
  return moduleOp;
}

cudaq::CompiledModule cudaq_internal::compiler::compileModule(
    cudaq::CompileTarget target, cudaq::CompileOptions options,
    const cudaq::SourceModule &src, cudaq::KernelArgs args, bool isEntryPoint) {
  if (!target.overrideAOTCompilation && src.getFunctionPtr()) {
    // We are allowed to use the AOT-compiled module as-is, so nothing to do.
    CUDAQ_INFO("No JIT compilation required. Using AOT-compiled module as-is.");
    return cudaq::CompiledModule{src};
  }

  const auto &kernelName = src.getName();
  auto mlirArt = src.getMlir();
  if (!mlirArt.has_value()) {
    mlirArt = CompiledModuleHelper::loadMlirArtifact(src);
  }

  assert(mlirArt.has_value() &&
         "Compiler::compileModule requires an MLIR artifact");

  Compiler compiler(std::move(target), std::move(options));
  auto compiled = compiler.compile(kernelName, mlirArt->getOpaqueModulePtr(),
                                   args, isEntryPoint, mlirArt->getContext());

  return compiled;
}
