/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq_internal/compiler/RuntimeMLIR.h"
#include "common/CodeGenConfig.h"
#include "common/Environment.h"
#include "common/Timing.h"
#include "cudaq_internal/compiler/TracePassInstrumentation.h"
#include "cudaq/Optimizer/Builder/CompilerNames.h"
#include "cudaq/Optimizer/Builder/Intrinsics.h"
#include "cudaq/Optimizer/Builder/RuntimeNames.h"
#include "cudaq/Optimizer/CodeGen/IQMJsonEmitter.h"
#include "cudaq/Optimizer/CodeGen/OpenQASMEmitter.h"
#include "cudaq/Optimizer/CodeGen/OptUtils.h"
#include "cudaq/Optimizer/CodeGen/Passes.h"
#include "cudaq/Optimizer/CodeGen/QIRAttributeNames.h"
#include "cudaq/Optimizer/CodeGen/QIRFunctionNames.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Optimizer/InitAllDialects.h"
#include "cudaq/Optimizer/InitAllPasses.h"
#include "cudaq/Verifier/QIRLLVMIRDialect.h"
#include "cudaq/Verifier/QIRSpec.h"
#include "cudaq/runtime/logger/cudaq_fmt.h"
#include "cudaq/runtime/logger/logger.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Base64.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/SubtargetFeature.h"
#include "llvm/Transforms/Utils/LowerSwitch.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/Verifier.h"
#include "mlir/InitAllTranslations.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Tools/ParseUtilities.h"
#include <algorithm>
#include <cassert>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <vector>

using namespace mlir;

static llvm::StringMap<cudaq_internal::compiler::Translation> &
getTranslationRegistry() {
  static llvm::StringMap<cudaq_internal::compiler::Translation>
      translationBundle;
  return translationBundle;
}

static void registerTranslation(
    StringRef name, StringRef description,
    const cudaq_internal::compiler::TranslateFromMLIRFunction &function) {
  assert(!name.contains(':') && "name and profile only");
  auto &registry = getTranslationRegistry();
  if (registry.count(name))
    return;
  assert(function &&
         "Attempting to register an empty translate <file-to-file> function");
  registry[name] = cudaq_internal::compiler::Translation(function, description);
}

static void registerTranslation(
    StringRef name, StringRef description,
    const cudaq_internal::compiler::TranslateFromMLIRFunctionExtended &f) {
  assert(!name.contains(':') && "name and profile only");
  auto &registry = getTranslationRegistry();
  if (registry.count(name))
    return;
  assert(f &&
         "Attempting to register an empty translate <file-to-file> function");
  registry[name] = cudaq_internal::compiler::Translation(f, description);
}

cudaq_internal::compiler::Translation &
cudaq_internal::compiler::getTranslation(StringRef name) {
  auto namePair = name.split(':');
  auto &registry = getTranslationRegistry();
  if (!registry.count(namePair.first))
    throw std::runtime_error("Invalid IR Translation (" + namePair.first.str() +
                             ").");
  return registry[namePair.first];
}

cudaq_internal::compiler::TranslateFromMLIRRegistration::
    TranslateFromMLIRRegistration(
        StringRef name, StringRef description,
        const cudaq_internal::compiler::TranslateFromMLIRFunction &function) {
  registerTranslation(name, description, function);
}

cudaq_internal::compiler::TranslateFromMLIRRegistration::
    TranslateFromMLIRRegistration(
        StringRef name, StringRef description,
        const cudaq_internal::compiler::TranslateFromMLIRFunctionExtended
            &function) {
  registerTranslation(name, description, function);
}

static bool setupTargetTriple(llvm::Module *llvmModule) {
  // Setup the machine properties from the current architecture.
  llvm::Triple targetTriple(llvm::sys::getDefaultTargetTriple());
  std::string errorMessage;
  const auto *target =
      llvm::TargetRegistry::lookupTarget(targetTriple, errorMessage);
  if (!target)
    return false;

  std::string cpu(llvm::sys::getHostCPUName());
  llvm::SubtargetFeatures features;
  llvm::StringMap<bool> hostFeatures = llvm::sys::getHostCPUFeatures();

  for (auto &f : hostFeatures)
    features.AddFeature(f.first(), f.second);

  std::unique_ptr<llvm::TargetMachine> machine(target->createTargetMachine(
      targetTriple, cpu, features.getString(), {}, {}));
  if (!machine)
    return false;

  llvmModule->setDataLayout(machine->createDataLayout());
  llvmModule->setTargetTriple(targetTriple);

  return true;
}

static void optimizeLLVM(llvm::Module *module) {
  auto optPipeline = cudaq::makeOptimizingTransformer(
      /*optLevel=*/3, /*sizeLevel=*/0,
      /*targetMachine=*/nullptr);
  if (auto err = optPipeline(module))
    throw std::runtime_error("Failed to optimize LLVM IR ");

  // Remove memory attributes from entry_point functions because the optimizer
  // sometimes applies it to degenerate cases (empty programs), and IonQ cannot
  // support that.
  for (llvm::Function &func : *module)
    if (func.hasFnAttribute("entry_point"))
      func.removeFnAttr(llvm::Attribute::Memory);
}

// O3 folds chains of integer compares into a `switch`, which the adaptive
// profile does not allow. Lower each one back to compares and branches.
static void lowerSwitchInstructions(llvm::Module *module) {
  // PassBuilder is only used to register the analyses LowerSwitchPass needs;
  // the pass is added by hand. Recheck when upgrading LLVM.
  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;
  llvm::PassBuilder pb;
  pb.registerModuleAnalyses(mam);
  pb.registerFunctionAnalyses(fam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);

  llvm::FunctionPassManager fpm;
  fpm.addPass(llvm::LowerSwitchPass());
  llvm::ModulePassManager mpm;
  mpm.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(fpm)));
  mpm.run(*module, mam);
}

static void applyWriteOnlyAttributes(llvm::Module *llvmModule) {
  // Note that we only need to inspect QIRMeasureBody because MeasureCallConv
  // and MeasureToRegisterCallConv have already been called, so only
  // QIRMeasureBody remains.
  const unsigned int arg_num = 1;

  // Apply attribute to measurement function declaration
  if (auto func = llvmModule->getFunction(cudaq::opt::QIRMeasureBody)) {
    func->addParamAttr(arg_num, llvm::Attribute::WriteOnly);
  }

  // Apply to measurement function calls
  for (llvm::Function &func : *llvmModule)
    for (llvm::BasicBlock &block : func)
      for (llvm::Instruction &inst : block) {
        auto callInst = llvm::dyn_cast_or_null<llvm::CallBase>(&inst);
        if (callInst && callInst->getCalledFunction()) {
          auto calledFunc = callInst->getCalledFunction();
          auto funcName = calledFunc->getName();
          if (funcName == cudaq::opt::QIRMeasureBody)
            callInst->addParamAttr(arg_num, llvm::Attribute::WriteOnly);
        }
      }
}

// LLVM 22 no longer infers the nonnull attribute on GEP arguments pointing to
// global constant strings during O3 optimization. The QIR profile verification
// expects nonnull on pointer parameters of __quantum__rt__result_record_output
// calls, so we explicitly add it here after optimization.
void applyNonNullAttributes(llvm::Module *llvmModule) {
  for (llvm::Function &func : *llvmModule)
    for (llvm::BasicBlock &block : func)
      for (llvm::Instruction &inst : block) {
        auto callInst = llvm::dyn_cast_or_null<llvm::CallBase>(&inst);
        if (callInst && callInst->getCalledFunction()) {
          auto funcName = callInst->getCalledFunction()->getName();
          if (funcName == cudaq::opt::QIRRecordOutput ||
              funcName == cudaq::opt::QIRArrayRecordOutput) {
            for (unsigned i = 0; i < callInst->arg_size(); ++i) {
              if (callInst->getArgOperand(i)->getType()->isPointerTy())
                callInst->addParamAttr(i, llvm::Attribute::NonNull);
            }
          }
        }
      }
}

// Once a call to a function with irreversible attribute is seen, no more calls
// to reversible functions are allowed.
static LogicalResult
verifyBaseProfileMeasurementOrdering(llvm::Module *llvmModule) {
  bool irreversibleSeenYet = false;
  for (llvm::Function &func : *llvmModule)
    for (llvm::BasicBlock &block : func)
      for (llvm::Instruction &inst : block) {
        auto callInst = llvm::dyn_cast_or_null<llvm::CallBase>(&inst);

        if (callInst && callInst->getCalledFunction()) {
          auto calledFunc = callInst->getCalledFunction();
          auto funcName = calledFunc->getName();
          bool isIrreversible = calledFunc->hasFnAttribute("irreversible");
          bool isReversible = !isIrreversible;
          bool isOutputFunction =
              (funcName == cudaq::opt::QIRRecordOutput ||
               funcName == cudaq::opt::QIRArrayRecordOutput);
          if (isReversible && !isOutputFunction && irreversibleSeenYet) {
            llvm::errs() << "error: reversible function " << funcName
                         << " came after irreversible function\n";
            return failure();
          }
          if (isIrreversible)
            irreversibleSeenYet = true;
        }
      }
  return success();
}

// Verify that output recording calls
// 1) Have the nonnull attribute on any i8* parameters
// 2) Have unique names
static LogicalResult verifyOutputCalls(llvm::CallBase *callInst,
                                       std::set<std::string> &outputList) {
  int iArg = 0;
  for (auto &arg : callInst->args()) {
    auto myArg = arg->getType();
    auto ptrTy = dyn_cast_if_present<llvm::PointerType>(myArg);
    // If we're dealing with pointer parameters (opaque pointers)
    if (ptrTy != nullptr) {
      // Verify that it has the nonnull attribute
      if (!callInst->paramHasAttr(iArg, llvm::Attribute::NonNull)) {
        llvm::errs() << "error - nonnull attribute is missing from i8* "
                        "parameter of "
                     << cudaq::opt::QIRRecordOutput << " function\n";
        return failure();
      }

      // Lookup the string value from IR that looks like this:
      // clang-format off
      // i8* nonnull getelementptr inbounds ([3 x i8], [3 x i8]* @cstr.723000, i64 0, i64 0))
      // clang-format on
      auto constExpr = llvm::dyn_cast_or_null<llvm::ConstantExpr>(arg);
      if (constExpr &&
          constExpr->getOpcode() == llvm::Instruction::GetElementPtr) {
        llvm::Value *globalValue = constExpr->getOperand(0);
        auto globalVar =
            llvm::dyn_cast_or_null<llvm::GlobalVariable>(globalValue);

        // Get the string value of the output name and compare it against
        // the previously identified names in outputList[].
        if (globalVar && globalVar->hasInitializer()) {
          auto constDataArray = llvm::dyn_cast_or_null<llvm::ConstantDataArray>(
              globalVar->getInitializer());
          if (constDataArray) {
            std::string strValue = constDataArray->getAsCString().str();
            if (outputList.find(strValue) != outputList.end()) {
              llvm::errs() << "error - duplicate output name (" << strValue
                           << ") found!\n";
              return failure();
            }
          }
        }
      }
    }

    iArg++;
  }
  return success();
}

// Loop through the arguments in a call and verify that they are all constants
static LogicalResult verifyConstArguments(llvm::CallBase *callInst) {
  int iArg = 0;
  auto func = callInst ? callInst->getCalledFunction() : nullptr;
  auto funcName = func ? func->getName() : "N/A";
  for (auto &arg : callInst->args()) {
    // Try casting to Constant Type. Fail if it's not a constant.
    if (!llvm::dyn_cast_or_null<llvm::Constant>(arg)) {
      llvm::errs() << "error: argument #" << iArg << " ('" << *arg
                   << "') in call " << funcName << " is not a constant\n";
      return failure();
    }
    iArg++;
  }
  return success();
}

// Loop over the recording output functions and verify their characteristics
static LogicalResult verifyOutputRecordingFunctions(llvm::Module *llvmModule,
                                                    bool isBaseProfile) {
  for (llvm::Function &func : *llvmModule) {
    std::set<std::string> outputList;
    for (llvm::BasicBlock &block : func)
      for (llvm::Instruction &inst : block) {
        auto callInst = llvm::dyn_cast_or_null<llvm::CallBase>(&inst);
        auto func = callInst ? callInst->getCalledFunction() : nullptr;
        // All call arguments must be constants if this is a base profile
        if (isBaseProfile && func && failed(verifyConstArguments(callInst)))
          return failure();
        // If it's an output function, do additional verification
        if (func && func->getName() == cudaq::opt::QIRRecordOutput)
          if (failed(verifyOutputCalls(callInst, outputList)))
            return failure();
      }
  }
  return success();
}

// Convert a `nullptr` or `inttoptr (i64 1 to Ptr)` into an integer
static std::size_t getArgAsInteger(llvm::Value *arg) {
  std::size_t ret = 0; // handles the nullptr case
  // Now handle the `inttoptr (i64 1 to Ptr)` case
  auto constValue = llvm::dyn_cast<llvm::Constant>(arg);
  if (auto constExpr =
          llvm::dyn_cast_if_present<llvm::ConstantExpr>(constValue))
    if (constExpr->getOpcode() == llvm::Instruction::IntToPtr)
      if (auto constInt = llvm::dyn_cast_if_present<llvm::ConstantInt>(
              constExpr->getOperand(0)))
        ret = constInt->getZExtValue();
  return ret;
}

#define CHECK_RANGE(_check_var, _limit_var)                                    \
  do {                                                                         \
    if (_check_var >= _limit_var) {                                            \
      llvm::errs() << #_check_var << " [" << _check_var                        \
                   << "] is >= " << #_limit_var << " [" << _limit_var          \
                   << "]\n";                                                   \
      return failure();                                                        \
    }                                                                          \
  } while (0)

// Perform range checking on qubit and result values.
static LogicalResult verifyQubitAndResultRanges(llvm::Module *llvmModule) {
  std::size_t required_num_qubits = 0;
  std::size_t required_num_results = 0;
  for (llvm::Function &func : *llvmModule) {
    if (func.hasFnAttribute("entry_point")) {
      constexpr auto NotFound = std::numeric_limits<std::uint64_t>::max();
      required_num_qubits = func.getFnAttributeAsParsedInteger(
          cudaq::opt::qir0_1::RequiredQubitsAttrName, NotFound);
      if (required_num_qubits == NotFound)
        required_num_qubits = func.getFnAttributeAsParsedInteger(
            cudaq::opt::qir1_0::RequiredQubitsAttrName, 0);
      required_num_results = func.getFnAttributeAsParsedInteger(
          cudaq::opt::qir0_1::RequiredResultsAttrName, NotFound);
      if (required_num_results == NotFound)
        required_num_results = func.getFnAttributeAsParsedInteger(
            cudaq::opt::qir1_0::RequiredResultsAttrName, 0);
      break; // no need to keep looking
    }
  }
  for (llvm::Function &func : *llvmModule) {
    for (llvm::BasicBlock &block : func) {
      for (llvm::Instruction &inst : block) {
        if (auto callInst = llvm::dyn_cast_or_null<llvm::CallBase>(&inst)) {
          if (auto func = callInst->getCalledFunction()) {
            // All results must be in range for output recording functions
            if (func->getName() == cudaq::opt::QIRRecordOutput) {
              auto result = getArgAsInteger(callInst->getArgOperand(0));
              CHECK_RANGE(result, required_num_results);
            }
            // All qubits and results must be in range for measurements
            else if (func->getName() == cudaq::opt::QIRMeasureBody) {
              auto qubit = getArgAsInteger(callInst->getArgOperand(0));
              auto result = getArgAsInteger(callInst->getArgOperand(1));
              CHECK_RANGE(qubit, required_num_qubits);
              CHECK_RANGE(result, required_num_results);
            }
          }
        }
      }
    }
  }
  return success();
}

/// Filter out code patterns that do not meet the accepted QIR specification.
static LogicalResult filterSpecificCodePatterns(llvm::Module *llvmModule,
                                                cudaq::CodeGenConfig &config) {
  bool erasePatterns = config.outputLog;
  bool eraseStackBounding = config.eraseStackBounding;
  bool eraseResultRecordCalls = config.eraseRecordCalls;

  if (erasePatterns || eraseStackBounding || eraseResultRecordCalls) {
    llvm::SmallVector<llvm::Instruction *> eraseInst;
    for (llvm::Function &func : *llvmModule)
      for (llvm::BasicBlock &block : func)
        for (llvm::Instruction &inst : block)
          if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
            auto *calledFunc = call->getCalledFunction();
            auto name = calledFunc->getName();
            if (eraseStackBounding && calledFunc->isIntrinsic() &&
                (name == cudaq::llvmStackSave ||
                 name == cudaq::llvmStackRestore))
              eraseInst.push_back(&inst);
            if (eraseResultRecordCalls && name == cudaq::opt::QIRRecordOutput)
              eraseInst.push_back(&inst);
          }
    for (auto *insn : eraseInst) {
      if (insn->hasNUsesOrMore(1))
        insn->replaceAllUsesWith(llvm::UndefValue::get(insn->getType()));
      insn->eraseFromParent();
    }
  }
  return success();
}

static LogicalResult
qirProfileTranslationFunction(const std::string &qirProfile, Operation *op,
                              llvm::raw_string_ostream &output,
                              const std::string &additionalPasses, bool printIR,
                              bool printIntermediateMLIR, bool printStats,
                              cudaq::opt::CodegenMode codegenMode) {
  ScopedTraceWithContext(cudaq::TIMING_JIT, "qirProfileTranslationFunction");

  auto config = cudaq::parseCodeGenTranslation(qirProfile);
  if (!config.isQIRProfile)
    throw std::runtime_error(cudaq_fmt::format(
        "Unexpected codegen profile while translating to QIR: {}",
        config.profile));

  auto context = op->getContext();
  PassManager pm(context);
  if (printIntermediateMLIR)
    pm.enableIRPrinting();
  if (printStats)
    pm.enableStatistics();
  std::string errMsg;
  llvm::raw_string_ostream errOs(errMsg);
  bool containsWireSet =
      op->walk<WalkOrder::PreOrder>([](cudaq::quake::WireSetOp wireSetOp) {
          return WalkResult::interrupt();
        }).wasInterrupted();

  std::string profileName;
  if (containsWireSet) {
    profileName = config.profile;
    cudaq::opt::addWiresetToProfileQIRPipeline(pm, profileName);
  } else {
    profileName = qirProfile;
    cudaq::opt::addAOTPipelineConvertToQIR(pm, profileName, codegenMode);
  }

  if (!additionalPasses.empty() &&
      failed(parsePassPipeline(additionalPasses, pm, errOs)))
    return failure();
  DefaultTimingManager tm;
  tm.setEnabled(cudaq::isTimingTagEnabled(cudaq::TIMING_JIT_PASSES));
  auto timingScope = tm.getRootScope(); // starts the timer
  pm.enableTiming(timingScope);         // do this right before pm.run
  if (failed(cudaq_internal::compiler::runPassManager(pm, op)))
    return failure();
  if (auto mod = dyn_cast<ModuleOp>(op))
    if (failed(cudaq::verifier::checkQIRLLVMIRDialect(mod, profileName)))
      return failure();
  timingScope.stop();

  auto llvmContext = std::make_unique<llvm::LLVMContext>();
  auto llvmModule = translateModuleToLLVMIR(op, *llvmContext);

  // Apply required attributes for the Base Profile
  applyWriteOnlyAttributes(llvmModule.get());

  // Add required module flags for the Base Profile
  llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                            cudaq::opt::QIRMajorVersionFlagName,
                            config.qir_major_version);
  llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Max,
                            cudaq::opt::QIRMinorVersionFlagName,
                            config.qir_minor_version);
  auto falseValue =
      llvm::ConstantInt::getFalse(llvm::Type::getInt1Ty(*llvmContext));
  llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                            cudaq::opt::QIRDynamicQubitsManagementFlagName,
                            falseValue);
  llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                            cudaq::opt::QIRDynamicResultManagementFlagName,
                            falseValue);
  if (config.isAdaptiveProfile) {
    auto trueValue =
        llvm::ConstantInt::getTrue(llvm::Type::getInt1Ty(*llvmContext));
    if (config.version == cudaq::QirVersion::version_0_1) {
      llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                                cudaq::opt::qir0_1::QubitResettingFlagName,
                                trueValue);
      llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                                cudaq::opt::qir0_1::ClassicalIntsFlagName,
                                falseValue);
      llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                                cudaq::opt::qir0_1::ClassicalFloatsFlagName,
                                falseValue);
      llvmModule->addModuleFlag(
          llvm::Module::ModFlagBehavior::Error,
          cudaq::opt::qir0_1::ClassicalFixedPointsFlagName, falseValue);
      llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                                cudaq::opt::qir0_1::UserFunctionsFlagName,
                                config.irProfile ? trueValue : falseValue);
      llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                                cudaq::opt::qir0_1::DynamicFloatArgsFlagName,
                                falseValue);
      llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                                cudaq::opt::qir0_1::ExternFunctionsFlagName,
                                falseValue);
      llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                                cudaq::opt::qir0_1::BackwardsBranchingFlagName,
                                falseValue);
    } else {
      // Note: hopefully all QIR versions after 0.1 will start to converge on
      // using the same sets of flags and flag names.
      if (config.integerComputations) {
        llvm::Constant *intPrecisionValue =
            llvm::ConstantDataArray::getString(*llvmContext, "i64", false);
        llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                                  cudaq::opt::qir1_0::IntComputationsFlagName,
                                  intPrecisionValue);
      }
      if (config.floatComputations) {
        llvm::Constant *floatPrecisionValue =
            llvm::ConstantDataArray::getString(*llvmContext, "f64", false);
        llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                                  cudaq::opt::qir1_0::FloatComputationsFlagName,
                                  floatPrecisionValue);
      }
      if (config.irProfile)
        llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                                  cudaq::opt::qir1_0::IrFunctionsFlagName,
                                  trueValue);
      auto backwardsBranchingValue = llvm::ConstantInt::getIntegerValue(
          llvm::Type::getIntNTy(*llvmContext, 2), llvm::APInt(2, 0, false));
      llvmModule->addModuleFlag(llvm::Module::ModFlagBehavior::Error,
                                cudaq::opt::qir1_0::BackwardsBranchingFlagName,
                                backwardsBranchingValue);
    }
  }

  // There are certain function calls that may be produced that we want to drop
  // on the floor instead of passing to the QIR consumer.
  if (failed(filterSpecificCodePatterns(llvmModule.get(), config)))
    return failure();

  // Note: LLVM 22 no longer infers nonnull attributes on GEP arguments to
  // @__quantum__rt__result_record_output during O3 optimization, so we
  // explicitly add them after optimization.
  optimizeLLVM(llvmModule.get());
  applyNonNullAttributes(llvmModule.get());
  if (config.isAdaptiveProfile && !config.allowAllInstructions)
    lowerSwitchInstructions(llvmModule.get());
  if (!setupTargetTriple(llvmModule.get()))
    throw std::runtime_error("Failed to setup the llvm module target triple.");

  // PyQIR currently requires named blocks.
  int blockCounter = 0;
  for (llvm::Function &func : *llvmModule)
    for (llvm::BasicBlock &block : func)
      if (!block.hasName())
        block.setName(std::to_string(blockCounter++));

  if (printIR)
    llvm::errs() << *llvmModule;

  if (failed(verifyOutputRecordingFunctions(llvmModule.get(),
                                            config.isBaseProfile)))
    return failure();

  if (config.isBaseProfile &&
      failed(verifyBaseProfileMeasurementOrdering(llvmModule.get())))
    return failure();

  if (failed(verifyQubitAndResultRanges(llvmModule.get())))
    return failure();

  cudaq::verifier::LLVMVerifierOptions options{
      .isBaseProfile = config.isBaseProfile,
      .isAdaptiveProfile = config.isAdaptiveProfile,
      .allowAllInstructions = config.allowAllInstructions,
      .irProfile = config.irProfile,
      .integerComputations = config.integerComputations,
      .floatComputations = config.floatComputations};
  if (failed(
          cudaq::verifier::verifyLLVMInstructions(llvmModule.get(), options)))
    return failure();

  // Map the LLVM Module to Bitcode that can be submitted
  llvm::SmallString<1024> bitCodeMem;
  llvm::raw_svector_ostream os(bitCodeMem);
  llvm::WriteBitcodeToFile(*llvmModule, os);
  output << llvm::encodeBase64(bitCodeMem.str());
  return success();
}

// A codegen translation that simply dumps the CUDA-Q MLIR
static void registerToQuakeTranslation() {
  cudaq_internal::compiler::TranslateFromMLIRRegistration reg(
      "nop", "dump raw CUDA-Q MLIR string",
      [](mlir::Operation *op, llvm::raw_string_ostream &output,
         const std::string &additionalPasses, bool printIR,
         bool printIntermediateMLIR, bool printStats) {
        std::string codeStr;
        llvm::raw_string_ostream outStr(codeStr);
        mlir::OpPrintingFlags opf;
        opf.enableDebugInfo(/*enable=*/false,
                            /*pretty=*/true);
        op->print(outStr, opf);
        outStr << '\n';
        outStr.flush();
        output << llvm::encodeBase64(codeStr);
        if (printIR)
          llvm::errs() << codeStr;
        return mlir::success();
      });
}

static void registerToQIRTranslation() {
#define CREATE_QIR_REGISTRATION(_regName, _profile)                            \
  cudaq_internal::compiler::TranslateFromMLIRRegistration _regName(            \
      _profile, "translate from quake to " _profile,                           \
      [](Operation *op, const std::string &transportTriple,                    \
         llvm::raw_string_ostream &output,                                     \
         const std::string &additionalPasses, bool printIR,                    \
         bool printIntermediateMLIR, bool printStats,                          \
         cudaq::opt::CodegenMode codegenMode) {                                \
        return qirProfileTranslationFunction(                                  \
            transportTriple, op, output, additionalPasses, printIR,            \
            printIntermediateMLIR, printStats, codegenMode);                   \
      })

  CREATE_QIR_REGISTRATION(regBase, "qir-base");
  CREATE_QIR_REGISTRATION(regAdaptive, "qir-adaptive");
}

static void registerToOpenQASMTranslation() {
  cudaq_internal::compiler::TranslateFromMLIRRegistration reg(
      "qasm2", "translate from quake to openQASM 2.0",
      [](Operation *op, llvm::raw_string_ostream &output,
         const std::string &additionalPasses, bool printIR,
         bool printIntermediateMLIR, bool printStats) {
        ScopedTraceWithContext(cudaq::TIMING_JIT, "qasm2 translation");
        PassManager pm(op->getContext());
        if (printIntermediateMLIR)
          pm.enableIRPrinting();
        if (printStats)
          pm.enableStatistics();
        cudaq::opt::addPipelineTranslateToOpenQASM(pm);
        DefaultTimingManager tm;
        tm.setEnabled(cudaq::isTimingTagEnabled(cudaq::TIMING_JIT_PASSES));
        auto timingScope = tm.getRootScope(); // starts the timer
        pm.enableTiming(timingScope);         // do this right before pm.run
        if (failed(cudaq_internal::compiler::runPassManager(pm, op)))
          throw std::runtime_error("code generation failed.");
        timingScope.stop();
        auto passed = cudaq::translateToOpenQASM(op, output);
        if (printIR) {
          if (succeeded(passed))
            llvm::errs() << output.str();
          else
            llvm::errs() << "failed to create OpenQASM file.";
        }
        return passed;
      });
}

static void registerToIQMJsonTranslation() {
  cudaq_internal::compiler::TranslateFromMLIRRegistration reg(
      "iqm", "translate from quake to IQM's json format",
      [](Operation *op, llvm::raw_string_ostream &output,
         const std::string &additionalPasses, bool printIR,
         bool printIntermediateMLIR, bool printStats) {
        ScopedTraceWithContext(cudaq::TIMING_JIT, "iqm translation");
        PassManager pm(op->getContext());
        if (printIntermediateMLIR)
          pm.enableIRPrinting();
        if (printStats)
          pm.enableStatistics();
        cudaq::opt::addPipelineTranslateToIQMJson(pm);
        DefaultTimingManager tm;
        tm.setEnabled(cudaq::isTimingTagEnabled(cudaq::TIMING_JIT_PASSES));
        auto timingScope = tm.getRootScope(); // starts the timer
        pm.enableTiming(timingScope);         // do this right before pm.run
        if (failed(cudaq_internal::compiler::runPassManager(pm, op)))
          throw std::runtime_error("code generation failed.");
        timingScope.stop();
        auto passed = cudaq::translateToIQMJson(op, output);
        if (printIR) {
          if (succeeded(passed))
            llvm::errs() << output.str();
          else
            llvm::errs() << "failed to create IQM json file.";
        }
        return passed;
      });
}

static std::once_flag mlir_init_flag;
static MLIRContext *mlirContext;

/// MLIR thread pool, configured by the `CUDAQ_MLIR_NUM_THREADS` env variable:
///
/// - 0 (the default) uses the MLIR default: a pool with one worker per CPU the
///   process may run on, for each context,
/// - 1 runs pass pipelines on the calling thread; see InlineExecutor.cpp,
/// - n > 1 shares a pool of n workers across all contexts (at most the number
///   of CPUs the process may run on).
static llvm::ThreadPoolInterface *getCompilerThreadPool() {
  // Never destroyed: it must outlive every context that borrows it, including
  // ones deliberately leaked at a longer lifetime than this file's statics.
  static llvm::ThreadPoolInterface *pool = []() -> llvm::ThreadPoolInterface * {
    unsigned threads = 0;
    if (const char *value = std::getenv("CUDAQ_MLIR_NUM_THREADS"))
      if (StringRef(value).trim().getAsInteger(10, threads))
        throw std::invalid_argument("Invalid CUDAQ_MLIR_NUM_THREADS value: '" +
                                    std::string(value) +
                                    "'. Expected a non-negative integer.");
    if (threads == 0)
      return nullptr;
    if (threads == 1)
      return &cudaq_internal::compiler::getInlineExecutor();
    return new llvm::DefaultThreadPool(llvm::optimal_concurrency(threads));
  }();
  return pool;
}

void cudaq_internal::compiler::configureContextThreading(MLIRContext &context) {
  // setThreadPool insists threading be off first and turns it back on itself.
  // MLIR forbids changing that while any thread is inside a parallel region on
  // the context, so this must run before the context is shared.
  if (auto *pool = getCompilerThreadPool()) {
    context.disableMultithreading();
    context.setThreadPool(*pool);
  }
}

static std::unique_ptr<MLIRContext> createMLIRContext() {
  // Per-context initialization
  DialectRegistry registry;
  cudaq::opt::registerCodeGenDialect(registry);
  cudaq::registerAllDialects(registry);
  mlir::func::registerInlinerExtension(registry);
  mlir::LLVM::registerInlinerInterface(registry);
  registerBuiltinDialectTranslation(registry);
  registerLLVMDialectTranslation(registry);
  auto context = std::make_unique<MLIRContext>(registry);
  cudaq_internal::compiler::configureContextThreading(*context);
  context->loadAllAvailableDialects();
  return context;
}

void cudaq_internal::compiler::initializeMLIR() {
  // One-time initialization of LLVM/MLIR components
  std::call_once(mlir_init_flag, []() {
    initializeLangMLIR();
    registerToQIRTranslation();
    registerToOpenQASMTranslation();
    registerToIQMJsonTranslation();
    registerToQuakeTranslation();

    mlirContext = createMLIRContext().release();
  });
}

MLIRContext *cudaq_internal::compiler::getMLIRContext() {
  // One-time initialization of LLVM/MLIR components
  initializeMLIR();
  return mlirContext;
}

std::unique_ptr<MLIRContext> cudaq_internal::compiler::getOwningMLIRContext(
    llvm::ArrayRef<Dialect *> dialectsToLoad) {
  // One-time initialization of LLVM/MLIR components
  initializeMLIR();
  auto context = createMLIRContext();
  if (dialectsToLoad.empty())
    return context;

  // Merge in any dialect registrations from the source context
  context->appendDialectRegistry(
      dialectsToLoad.front()->getContext()->getDialectRegistry());

  for (Dialect *dialect : dialectsToLoad)
    context->getOrLoadDialect(dialect->getNamespace());

  return context;
}

std::optional<std::string>
cudaq_internal::compiler::getEntryPointName(OwningOpRef<ModuleOp> &module) {
  for (auto &a : *module) {
    if (auto op = dyn_cast<func::FuncOp>(a)) {
      // Note: the .thunk function is where unmarshalling happens. It is *not*
      // an entry point.
      if (op.getName().ends_with(".thunk"))
        return {op.getName().str()};
    }
  }
  return std::nullopt;
}

void cudaq_internal::compiler::configurePassManagerFromEnv(PassManager &pm) {
  auto *ctx = pm.getContext();
  // Verifying after every pass walks the whole module each time, which
  // dominates the no-op passes of a pipeline on large kernels. `runPassManager`
  // verifies once per pipeline instead.
  pm.enableVerifier(false);
  auto printEachPass =
      cudaq::getEnvPrintEachPassMode("CUDAQ_MLIR_PRINT_EACH_PASS");
  auto disableThreading =
      cudaq::getEnvBool("CUDAQ_MLIR_DISABLE_THREADING", false);
  if (printEachPass != cudaq::PrintEachPassMode::None || disableThreading)
    ctx->disableMultithreading();
  // Enable IR printing indiscriminately. ::ArgSynthesis variant is handled in
  // Compiler::prepareModule.
  if (printEachPass == cudaq::PrintEachPassMode::All)
    pm.enableIRPrinting();
  auto enableStats = cudaq::getEnvBool("CUDAQ_MLIR_PASS_STATISTICS", false);
  if (enableStats)
    pm.enableStatistics(PassDisplayMode::Pipeline);
  auto enableTimes = cudaq::getEnvBool("CUDAQ_MLIR_ENABLE_TIMING", false);
  if (enableTimes)
    pm.enableTiming();
}

static mlir::LogicalResult defaultRunPassManager(mlir::PassManager &pm,
                                                 mlir::Operation *op) {
  pm.addInstrumentation(std::make_unique<cudaq::TracePassInstrumentation>());
  cudaq_internal::compiler::configurePassManagerFromEnv(pm);
  return pm.run(op);
}

static cudaq_internal::compiler::RunPassManagerHook g_runPassManagerHook =
    &defaultRunPassManager;

void cudaq_internal::compiler::setRunPassManagerHook(RunPassManagerHook hook) {
  g_runPassManagerHook = hook ? hook : &defaultRunPassManager;
}

void cudaq_internal::compiler::initializeLangMLIR() {
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  cudaq::registerAllPasses();
}

mlir::LogicalResult
cudaq_internal::compiler::runPassManager(mlir::PassManager &pm,
                                         mlir::Operation *op) {
  if (failed(g_runPassManagerHook(pm, op)))
    return mlir::failure();
  return mlir::verify(op);
}
