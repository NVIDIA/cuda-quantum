/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq_internal/compiler/JIT.h"
#include "common/CodeGenConfig.h"
#include "common/CommandLineOptions.h"
#include "common/CompiledModule.h"
#include "common/Environment.h"
#include "common/Timing.h"
#include "cudaq_internal/compiler/ExecutionEngine.h"
#include "cudaq_internal/compiler/RuntimeMLIR.h"
#include "cudaq/Frontend/nvqpp/AttributeNames.h"
#include "cudaq/Optimizer/Builder/CompilerNames.h"
#include "cudaq/Optimizer/Builder/Runtime.h"
#include "cudaq/Optimizer/Builder/RuntimeNames.h"
#include "cudaq/Optimizer/CodeGen/Passes.h"
#include "cudaq/Optimizer/CodeGen/QIRAttributeNames.h"
#include "cudaq/Optimizer/CodeGen/QIRFunctionNames.h"
#include "cudaq/Optimizer/CodeGen/QIROpaqueStructTypes.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Verifier/QIRLLVMIRDialect.h"
#include "cudaq/runtime/logger/logger.h"
#include "cudaq/utils/cudaq_utils.h"
#include "llvm/ExecutionEngine/Orc/ExecutionUtils.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h"
#include "llvm/ExecutionEngine/SectionMemoryManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Export.h"
#include <cassert>
#include <cxxabi.h>
#include <dlfcn.h>
#include <filesystem>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <tuple>

#define DEBUG_TYPE "cudaq-qpud"

using namespace mlir;

llvm::Expected<std::unique_ptr<mlir::ExecutionEngine>>
cudaq_internal::compiler::createExecutionEngine(
    mlir::ModuleOp module, mlir::ExecutionEngineOptions options) {
  // Resolve runtime symbols through local handles. sharedLibPaths would load
  // the library RTLD_GLOBAL and expose its LLVM/MLIR dependencies.
  auto openRuntimeLibrary = [](const char *name) {
    auto directory =
        std::filesystem::path(cudaq::getCUDAQLibraryPath()).parent_path();
#ifdef __APPLE__
    auto path = directory / (std::string(name) + ".dylib");
#else
    auto path = directory / (std::string(name) + ".so");
#endif
    auto *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle)
      throw std::runtime_error("Could not load CUDA-Q JIT runtime: " +
                               std::string(dlerror()));
    return handle;
  };
  static void *runtimeHandle = openRuntimeLibrary("libcudaq-em-default");
  // The C API that generated code calls into (see runtime/nvqpp-capi).
  static void *capiHandle = openRuntimeLibrary("libcudaq-nvqpp-capi");

  llvm::StringMap<void *> runtimeSymbols;
  auto originalTransformer = options.transformer;
  auto transformer = [&](llvm::Module *llvmModule) -> llvm::Error {
    if (originalTransformer)
      if (auto error = originalTransformer(llvmModule))
        return error;
    for (auto &symbol : llvmModule->global_values()) {
      if (!symbol.isDeclaration())
        continue;
      auto name = symbol.getName().str();
      if (auto *address = dlsym(runtimeHandle, name.c_str()))
        runtimeSymbols[name] = address;
      else if (auto *address = dlsym(capiHandle, name.c_str()))
        runtimeSymbols[name] = address;
    }
    return llvm::Error::success();
  };
  options.transformer = transformer;
  auto engine = mlir::ExecutionEngine::create(module, options);
  if (!engine)
    return engine.takeError();
  (*engine)->registerSymbols([&](llvm::orc::MangleAndInterner interner) {
    llvm::orc::SymbolMap symbols;
    for (auto &symbol : runtimeSymbols)
      symbols[interner(symbol.getKey())] = {
          llvm::orc::ExecutorAddr::fromPtr(symbol.getValue()),
          llvm::JITSymbolFlags::Exported};
    return symbols;
  });
  return engine;
}

std::unique_ptr<mlir::ExecutionEngine>
cudaq_internal::compiler::takeEngineOrThrow(
    llvm::Expected<std::unique_ptr<mlir::ExecutionEngine>> engine) {
  if (!engine)
    throw std::runtime_error("Could not create the JIT engine: " +
                             llvm::toString(engine.takeError()));
  return std::move(*engine);
}

void *cudaq_internal::compiler::lookupOrThrow(
    const mlir::ExecutionEngine &engine, llvm::StringRef name,
    llvm::ArrayRef<std::string> declaredExternals) {
  auto address = engine.lookup(name);
  if (address)
    return *address;
  auto reason = llvm::toString(address.takeError());
  // Ask about each function that the module calls without defining. The ones
  // that cannot be found are the cause.
  std::vector<std::string> unresolved;
  for (const auto &external : declaredExternals) {
    auto probe = engine.lookup(external);
    if (probe)
      continue;
    // Converting the error to text consumes it, which is all that is needed.
    (void)llvm::toString(probe.takeError());
    unresolved.push_back(external);
  }
  if (unresolved.empty())
    throw std::runtime_error("JIT could not resolve '" + name.str() +
                             "': " + reason);
  std::string names;
  for (const auto &u : unresolved)
    names += (names.empty() ? "" : ", ") + u;
  throw std::runtime_error(
      "The program calls " +
      std::string(unresolved.size() == 1 ? "a function" : "functions") +
      " that " + (unresolved.size() == 1 ? "has" : "have") +
      " no definition, so it cannot be compiled to run: " + names);
}

static SmallVector<LLVM::LLVMFuncOp>
collectEntryPointFunctions(Operation *module) {
  SmallVector<LLVM::LLVMFuncOp> funcs;
  module->walk([&](LLVM::LLVMFuncOp func) {
    if (func->hasAttr(cudaq::entryPointAttrName))
      funcs.push_back(func);
  });
  return funcs;
}

static void insertWireSetSetupAndCleanupOperations(
    Operation *module, const SmallVector<LLVM::LLVMFuncOp> &funcs) {
  OpBuilder modBuilder(module);
  auto *context = module->getContext();
  auto arrayQubitTy = cudaq::cg::getLLVMArrayType(context);
  auto voidTy = LLVM::LLVMVoidType::get(context);
  auto boolTy = modBuilder.getI1Type();
  FlatSymbolRefAttr allocateSymbol =
      cudaq::opt::factory::createLLVMFunctionSymbol(
          cudaq::opt::QIRArrayQubitAllocateArray, arrayQubitTy,
          {modBuilder.getI64Type()}, dyn_cast<ModuleOp>(module));
  FlatSymbolRefAttr releaseSymbol =
      cudaq::opt::factory::createLLVMFunctionSymbol(
          cudaq::opt::QIRArrayQubitReleaseArray, {voidTy}, {arrayQubitTy},
          dyn_cast<ModuleOp>(module));
  FlatSymbolRefAttr isDynamicSymbol =
      cudaq::opt::factory::createLLVMFunctionSymbol(
          cudaq::opt::QIRisDynamicQubitManagement, {boolTy}, {},
          dyn_cast<ModuleOp>(module));
  FlatSymbolRefAttr setDynamicSymbol =
      cudaq::opt::factory::createLLVMFunctionSymbol(
          cudaq::opt::QIRsetDynamicQubitManagement, {voidTy}, {boolTy},
          dyn_cast<ModuleOp>(module));
  for (auto func : funcs) {
    std::int64_t num_qubits = -1;
    if (auto requiredQubits = func->getAttrOfType<StringAttr>(
            cudaq::opt::qir0_1::RequiredQubitsAttrName))
      requiredQubits.strref().getAsInteger(10, num_qubits);
    else if (auto requiredQubits = func->getAttrOfType<StringAttr>(
                 cudaq::opt::qir1_0::RequiredQubitsAttrName))
      requiredQubits.strref().getAsInteger(10, num_qubits);

    auto &blocks = func.getBlocks();
    if (blocks.size() < 1 || num_qubits < 0)
      continue;

    Block &block = *blocks.begin();
    OpBuilder builder(&block, block.begin());
    auto loc = builder.getUnknownLoc();

    auto origMode =
        mlir::LLVM::CallOp::create(builder, loc, mlir::TypeRange{boolTy},
                                   isDynamicSymbol, mlir::ValueRange{});

    auto numQubitsVal =
        cudaq::opt::factory::genLlvmI64Constant(loc, builder, num_qubits);
    auto falseVal = mlir::LLVM::ConstantOp::create(
        builder, loc, boolTy, builder.getI16IntegerAttr(false));

    auto qubitAlloc = mlir::LLVM::CallOp::create(
        builder, loc, mlir::TypeRange{arrayQubitTy}, allocateSymbol,
        mlir::ValueRange{numQubitsVal.getResult()});
    mlir::LLVM::CallOp::create(builder, loc, mlir::TypeRange{voidTy},
                               setDynamicSymbol,
                               mlir::ValueRange{falseVal.getResult()});

    // At the end of the function, deallocate the qubits and restore the
    // simulator state.
    builder.setInsertionPoint(std::prev(blocks.end())->getTerminator());
    mlir::LLVM::CallOp::create(builder, loc, mlir::TypeRange{voidTy},
                               releaseSymbol,
                               mlir::ValueRange{qubitAlloc.getResult()});
    mlir::LLVM::CallOp::create(builder, loc, mlir::TypeRange{voidTy},
                               setDynamicSymbol,
                               mlir::ValueRange{origMode.getResult()});
  }
}

static void
insertResultMapCleanupOperations(Operation *module,
                                 const SmallVector<LLVM::LLVMFuncOp> &funcs) {
  OpBuilder modBuilder(module);
  auto *context = module->getContext();
  auto voidTy = LLVM::LLVMVoidType::get(context);
  FlatSymbolRefAttr clearResultMapsSymbol =
      cudaq::opt::factory::createLLVMFunctionSymbol(
          cudaq::opt::QIRClearResultMaps, {voidTy}, {},
          dyn_cast<ModuleOp>(module));

  for (auto func : funcs) {
    auto &blocks = func.getBlocks();
    if (blocks.empty())
      continue;
    // Clear on entry so each execution starts from a clean slate regardless of
    // how a prior execution exited.
    {
      OpBuilder builder(&*blocks.begin(), blocks.begin()->begin());
      auto loc = builder.getUnknownLoc();
      mlir::LLVM::CallOp::create(builder, loc, mlir::TypeRange{voidTy},
                                 clearResultMapsSymbol, mlir::ValueRange{});
    }
    // Clear before every return, not just the last block's terminator, so the
    // maps are reset on all exit paths of a multi-block function.
    for (Block &block : blocks) {
      auto *terminator = block.getTerminator();
      if (!isa<LLVM::ReturnOp>(terminator))
        continue;
      OpBuilder builder(terminator);
      auto loc = builder.getUnknownLoc();
      mlir::LLVM::CallOp::create(builder, loc, mlir::TypeRange{voidTy},
                                 clearResultMapsSymbol, mlir::ValueRange{});
    }
  }
}

cudaq::JitEngine cudaq_internal::compiler::createJITEngine(
    ModuleOp &moduleOp, llvm::StringRef convertTo, bool isEntryPoint,
    cudaq::opt::CodegenMode codegenMode) {
  // The "fast" instruction selection compilation algorithm is actually very
  // slow for large quantum circuits. Disable that here.
  ScopedTraceWithContext(cudaq::TIMING_JIT, "createJITEngine");
  const char *argv[] = {"", "-fast-isel=0", nullptr};
  llvm::cl::ParseCommandLineOptions(2, argv);

  ExecutionEngineOptions opts;
  auto transformerTemp = [](llvm::Module *m) { return llvm::ErrorSuccess(); };
  opts.transformer = std::move(transformerTemp);
  opts.jitCodeGenOptLevel = llvm::CodeGenOptLevel::None;
  // `-O` sets the level of the machine code generation, the same as it does
  // for `llc`. Without it, the level stays `None`.
  if (auto level = cudaq::getCodeGenOptLevel())
    if (auto codeGenLevel = llvm::CodeGenOpt::getLevel(*level))
      opts.jitCodeGenOptLevel = *codeGenLevel;
  // Filled in when the LLVM module is built. See `lookupOrThrow`.
  auto declaredExternals = std::make_shared<std::vector<std::string>>();
  auto llvmModuleBuilderTemp =
      [convertTo = convertTo.str(), isEntryPoint, codegenMode,
       declaredExternals](
          Operation *module,
          llvm::LLVMContext &llvmContext) -> std::unique_ptr<llvm::Module> {
    ScopedTraceWithContext(cudaq::TIMING_JIT,
                           "createJITEngine::llvmModuleBuilder");

    auto *context = module->getContext();
    PassManager pm(context);

    // Profile QIR lowers wire sets with its own pipeline. Full QIR, which
    // simulators run, turns borrowed wires into null wires in its pipeline.
    const auto codegen = cudaq::parseCodeGenTranslation(convertTo);
    bool useWireSetPipeline =
        (codegen.isBaseProfile || codegen.isAdaptiveProfile) &&
        module
            ->walk<WalkOrder::PreOrder>([](cudaq::quake::WireSetOp wireSetOp) {
              return WalkResult::interrupt();
            })
            .wasInterrupted();

    // Even though we're not lowering all the way to a real QIR profile for
    // this emulated path, we need to pass in `convertTo` to mimic the
    // non-emulated path.
    std::string profileName;
    if (useWireSetPipeline) {
      profileName = convertTo;
      cudaq::opt::addWiresetToProfileQIRPipeline(pm, profileName);
    } else {
      cudaq::opt::addAOTPipelineConvertToQIR(pm, {}, codegenMode,
                                             cudaq::isInliningDisabled());
    }

    std::string error_msg;
    DiagnosticEngine &engine = context->getDiagEngine();
    auto handlerId =
        engine.registerHandler([&error_msg](Diagnostic &diag) -> LogicalResult {
          if (diag.getSeverity() == DiagnosticSeverity::Error) {
            error_msg += diag.str();
            return failure(false);
          }
          return failure();
        });

    DefaultTimingManager tm;
    tm.setEnabled(cudaq::isTimingTagEnabled(cudaq::TIMING_JIT_PASSES));
    auto timingScope = tm.getRootScope(); // starts the timer
    pm.enableTiming(timingScope);         // do this right before pm.run
    if (failed(cudaq_internal::compiler::runPassManager(pm, module))) {
      engine.eraseHandler(handlerId);
      throw std::runtime_error("[createJITEngine] Lowering to QIR for "
                               "remote emulation failed.\n" +
                               error_msg);
    }
    if (auto mod = dyn_cast<ModuleOp>(module))
      if (failed(cudaq::verifier::checkQIRLLVMIRDialect(mod, profileName)))
        throw std::runtime_error(
            "[createJITEngine] QIR verification failed.\n");

    timingScope.stop();
    engine.eraseHandler(handlerId);

    // Insert necessary calls to qubit allocations and qubit releases if the
    // original module contained WireSetOp's.
    const auto entryPointFuncs = collectEntryPointFunctions(module);
    if (useWireSetPipeline)
      insertWireSetSetupAndCleanupOperations(module, entryPointFuncs);
    // Direct-callable JIT modules also carry `cudaq-entrypoint` because the
    // lowering pipeline needs a code-generation root. They can nevertheless
    // execute inside another kernel, whose measurement handles must remain
    // valid until the outer execution completes.
    if (isEntryPoint)
      insertResultMapCleanupOperations(module, entryPointFuncs);

    auto llvmModule = translateModuleToLLVMIR(module, llvmContext);
    if (!llvmModule)
      throw std::runtime_error("[createJITEngine] Lowering to LLVM IR failed.");

    auto tmBuilderOrError = llvm::orc::JITTargetMachineBuilder::detectHost();
    if (tmBuilderOrError) {
      auto tmOrError = tmBuilderOrError->createTargetMachine();
      if (tmOrError)
        mlir::ExecutionEngine::setupTargetTripleAndDataLayout(
            llvmModule.get(), tmOrError.get().get());
    }
    // Remember what the program calls but does not define.
    for (auto &function : llvmModule->functions())
      if (function.isDeclaration() && !function.isIntrinsic())
        declaredExternals->push_back(function.getName().str());
    return llvmModule;
  };
  opts.llvmModuleBuilder = std::move(llvmModuleBuilderTemp);

  auto engine = takeEngineOrThrow(createExecutionEngine(moduleOp, opts));
  return cudaq::JitEngine(std::move(engine), std::move(*declaredExternals));
}

class cudaq::JitEngine::Impl : public cudaq::JitEngine::Base {
public:
  Impl(std::unique_ptr<ExecutionEngine> jitEngine,
       std::vector<std::string> declaredExternals)
      : jitEngine(std::move(jitEngine)),
        declaredExternals(std::move(declaredExternals)) {
    lookupFn = [this](const std::string &name) -> RawFnPtr {
      return reinterpret_cast<RawFnPtr>(cudaq_internal::compiler::lookupOrThrow(
          *this->jitEngine, name, this->declaredExternals));
    };
    runFn = [this](const std::string &kernelName) {
      auto funcPtr = lookupFn(std::string(cudaq::runtime::cudaqGenPrefixName) +
                              kernelName);
      funcPtr();
    };
  }

  std::size_t getKey() const {
    return reinterpret_cast<std::size_t>(jitEngine.get());
  }

private:
  std::unique_ptr<ExecutionEngine> jitEngine;
  std::vector<std::string> declaredExternals;
};

cudaq::JitEngine::JitEngine(std::unique_ptr<ExecutionEngine> jitEngine,
                            std::vector<std::string> declaredExternals)
    : impl(std::make_shared<cudaq::JitEngine::Impl>(
          std::move(jitEngine), std::move(declaredExternals))) {}

std::size_t cudaq::JitEngine::getKey() const {
  return static_cast<const Impl *>(impl.get())->getKey();
}
