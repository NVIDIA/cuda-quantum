/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PassDetails.h"
#include "cudaq/Optimizer/Builder/Runtime.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Debug.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_CONVERTTODIRECTCALLS
#define GEN_PASS_DEF_CHECKKERNELCALLS
#define GEN_PASS_DEF_VERIFYATOMICQUANTUMREGIONS
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "aggressive-inlining"

using namespace mlir;

static bool isIndirectFunc(StringRef funcName,
                           const llvm::StringMap<StringRef> &indirectMap) {
  return indirectMap.find(funcName) != indirectMap.end();
}

// Return the inverted mangled name map.
static std::optional<llvm::StringMap<StringRef>>
getConversionMap(ModuleOp module) {
  llvm::StringMap<StringRef> result;
  if (auto mangledNameMap = module->getAttrOfType<DictionaryAttr>(
          cudaq::runtime::mangledNameMap)) {
    for (auto namedAttr : mangledNameMap) {
      auto key = namedAttr.getName();
      auto val = cast<StringAttr>(namedAttr.getValue()).getValue();
      result.insert({val, key});
    }
    return result;
  }
  return {};
}

namespace {

/// Translate indirect calls to direct calls.
class ConvertToDirectCalls
    : public cudaq::opt::impl::ConvertToDirectCallsBase<ConvertToDirectCalls> {
public:
  using ConvertToDirectCallsBase::ConvertToDirectCallsBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    auto indirectMap = [&]() -> llvm::StringMap<StringRef> {
      auto indirectMapOpt = getConversionMap(mod);
      if (indirectMapOpt)
        return *indirectMapOpt;
      return {};
    }();
    // Build each symbol table once and reuse it for every call.
    SymbolTableCollection symbolTables;
    LLVM_DEBUG(llvm::dbgs() << "Processing: " << mod << '\n');
    mod.walk([&](Operation *op) {
      auto call = dyn_cast<CallOpInterface>(op);
      if (!call)
        return;

      if (!isa<SymbolUserOpInterface>(op))
        return;

      // Check that no one misguidedly attempts to add SymbolUserOpInterface to
      // these Ops.
      if (isa<cudaq::quake::ApplyOp, cudaq::cc::CallCallableOp,
              cudaq::cc::CallIndirectCallableOp>(op)) {
        op->emitOpError("Internal bug was introduced.");
        return;
      }

      auto calleeAttr = cast<SymbolRefAttr>(call.getCallableForCallee());
      StringRef callee = calleeAttr.getRootReference().getValue();
      OpBuilder rewriter(op);
      // If this is an indirect call, convert it to a direct call in place.
      if (isIndirectFunc(callee, indirectMap)) {
        StringRef directName = indirectMap[callee];
        auto *ctx = rewriter.getContext();
        auto loc = call.getLoc();
        auto indirectFn = symbolTables.lookupNearestSymbolFrom<func::FuncOp>(
            call, calleeAttr);
        auto funcTy = indirectFn.getFunctionType();
        auto &moduleSymbols = symbolTables.getSymbolTable(mod);
        if (!moduleSymbols.lookup<func::FuncOp>(directName)) {
          auto func = func::FuncOp::create(loc, directName, funcTy);
          func.setPrivate();
          // Register the new declaration so later lookups find it.
          moduleSymbols.insert(func, mod.getBody()->end());
        }
        auto directAttr = FlatSymbolRefAttr::get(ctx, directName);
        call.setCalleeFromCallable(directAttr);
        calleeAttr = directAttr;
        LLVM_DEBUG(llvm::dbgs() << "Rewriting " << directName << '\n');
      }

      auto isNoInlineCall = [&]() {
        auto funcCall = dyn_cast<func::CallOp>(op);
        return funcCall && funcCall.getNoInline();
      };
      if (!isa<cudaq::cc::DeviceCallOp>(op) && !isNoInlineCall()) {
        auto calleeFunc = symbolTables.lookupNearestSymbolFrom<func::FuncOp>(
            call, calleeAttr);
        const bool isAtomicQuantumRegion =
            calleeFunc &&
            calleeFunc->hasAttr(cudaq::cc::atomicQuantumRegionAttrName);
        // Move the call into a scope so as to preserve any live-ranges for
        // allocated resources.
        auto loc = call.getLoc();
        auto scope = cudaq::cc::ScopeOp::create(
            rewriter, loc, call->getResultTypes(),
            [&](OpBuilder &builder, Location loc) {
              auto *clone = call->clone();
              builder.insert(clone);
              cudaq::cc::ContinueOp::create(builder, loc, clone->getResults());
            });
        if (isAtomicQuantumRegion)
          scope.setAtomicQuantumRegionAttr(rewriter.getUnitAttr());
        LLVM_DEBUG(llvm::dbgs() << "Call moved into scope " << scope << '\n');
        op->replaceAllUsesWith(scope);
        op->erase();
      }
      return;
    });
    LLVM_DEBUG(llvm::dbgs() << "Finished: " << mod << '\n');
  }
};

/// Check that all calls to quantum kernels have been inlined. This pass is
/// deprecated.
class CheckKernelCalls
    : public cudaq::opt::impl::CheckKernelCallsBase<CheckKernelCalls> {
public:
  using CheckKernelCallsBase::CheckKernelCallsBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (func.empty() || !func->hasAttr(cudaq::kernelAttrName))
      return;

    auto mod = func->template getParentOfType<ModuleOp>();
    bool passFailed = false;
    func.walk([&](func::CallOp call) {
      auto callee = call.getCallee();
      if (auto *decl = mod.lookupSymbol(callee))
        if (decl->hasAttr(cudaq::kernelAttrName)) {
          call.emitOpError("kernel call was not inlined, "
                           "possible recursion in call tree");
          passFailed = true;
        }
    });

    if (passFailed)
      signalPassFailure();
  }
};

/// Reject qubit allocations and measurements in an atomic quantum region.
/// A region is entered in two shapes and both are checked.
/// `ConvertToDirectCalls` materializes a marked `cc.scope` at each call site of
/// a marked kernel. A marked kernel launched directly as the entry point has no
/// call site, so only the attribute on its `func.func` identifies it.
class AtomicQuantumRegionVerifier {
public:
  AtomicQuantumRegionVerifier(ModuleOp module, bool warnUnknownCallees)
      : module(module), warnUnknownCallees(warnUnknownCallees) {
    if (auto hostToKernel = getConversionMap(module))
      kernelOfHostSymbol = std::move(*hostToKernel);
  }

  void verify() { verifyOperation(module, /*insideAtomicRegion=*/false); }

  bool hasViolations() const { return passFailed; }

private:
  static bool startsAtomicRegion(Operation *op) {
    if (auto function = dyn_cast<func::FuncOp>(op))
      return function->hasAttr(cudaq::cc::atomicQuantumRegionAttrName);
    if (auto scope = dyn_cast<cudaq::cc::ScopeOp>(op))
      return scope.getAtomicQuantumRegionAttr() != nullptr;
    return false;
  }

  /// Report an operation at most once, and report at most one operation per
  /// source location. Inlining copies a violating callee into every marked
  /// caller and leaves the original definition in place, so a single line of
  /// user source becomes several violating operations.
  bool shouldReport(Operation *op,
                    llvm::SmallDenseSet<Location> &reportedSourceLocations) {
    if (!reportedOperations.insert(op).second)
      return false;
    if (auto sourceLoc = op->getLoc()->findInstanceOf<FileLineColLoc>())
      return reportedSourceLocations.insert(sourceLoc).second;
    return true;
  }

  void verifyForbiddenOperation(Operation *op) {
    if (isa<cudaq::quake::MeasurementInterface>(op)) {
      if (!shouldReport(op, reportedMeasurementLocations))
        return;
      op->emitOpError(
          "measurement operations are not supported inside an atomic quantum "
          "region; measure outside the region");
      passFailed = true;
      return;
    }

    // Note: `quake.alloca` is the only qubit allocation form reachable here.
    // This pass runs on reference semantics, before the conversion that turns
    // allocations into `quake.null_wire` and `quake.borrow_wire`.
    auto allocation = dyn_cast<cudaq::quake::AllocaOp>(op);
    if (!allocation || !shouldReport(op, reportedAllocationLocations))
      return;
    allocation.emitOpError(
        "qubit allocations are not supported inside an atomic quantum region; "
        "allocate in the caller and pass the qubits as arguments");
    passFailed = true;
  }

  /// Warn that a call inside an atomic quantum region has a callee that cannot
  /// be examined. Such a callee may measure or allocate qubits, so the region
  /// cannot be verified. This is silent unless asked for.
  void warnUnknownCallee(Operation *op) {
    if (!warnUnknownCallees || !shouldReport(op, reportedUnknownCallees))
      return;
    op->emitWarning(
        "cannot verify this call inside an atomic quantum region: the callee "
        "is not known, so it may measure or allocate qubits");
  }

  /// The function with a body that a call names, or null if the call names no
  /// symbol, the symbol is not a function, or the function has no body. A
  /// function with no body may be defined in another translation unit.
  ///
  /// A kernel called from C++ may be named by the symbol of its host function.
  /// The module's mangled name map says which kernel that is, and
  /// `ConvertToDirectCalls` rewrites such a call to name the kernel. This
  /// resolves it the same way so the answer does not depend on whether that
  /// pass has run.
  func::FuncOp definedCallee(Operation *call, SymbolRefAttr calleeAttr) {
    if (!calleeAttr)
      return {};
    auto kernel = kernelOfHostSymbol.find(calleeAttr.getRootReference());
    if (kernel != kernelOfHostSymbol.end())
      calleeAttr = FlatSymbolRefAttr::get(call->getContext(), kernel->second);
    auto callee =
        SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, calleeAttr);
    if (!callee || callee.isDeclaration())
      return {};
    return callee;
  }

  /// Descend into a callee so that a marked kernel cannot hide a violation in
  /// an ordinary helper. `verifiedCallees` bounds the traversal: a recursive or
  /// mutually recursive call chain would not terminate otherwise.
  void verifyCallee(func::FuncOp callee) {
    if (verifiedCallees.insert(callee.getOperation()).second)
      verifyOperation(callee, /*insideAtomicRegion=*/true);
  }

  /// Follow a call-like operation when the function it calls is known and its
  /// definition is in the module. Otherwise the callee cannot be examined: say
  /// nothing, unless asked to warn. A `quake.apply` calls a kernel, possibly
  /// with controls or as the adjoint, so what the kernel does is what the apply
  /// does. `cc.device_call` is deliberately not a call in this sense: it names
  /// a function that runs on a device, not quantum code in this module.
  void verifyCall(Operation *op) {
    SymbolRefAttr symbol;
    if (auto call = dyn_cast<func::CallOp>(op))
      symbol = call.getCalleeAttr();
    else if (auto apply = dyn_cast<cudaq::quake::ApplyOp>(op))
      symbol = apply.getCalleeAttr();
    else if (!isa<func::CallIndirectOp, cudaq::cc::CallCallableOp,
                  cudaq::cc::CallIndirectCallableOp>(op))
      return;

    if (auto callee = definedCallee(op, symbol))
      verifyCallee(callee);
    else
      warnUnknownCallee(op);
  }

  /// Regions nest but never reopen, so `insideAtomicRegion` only ever gets set.
  void verifyOperation(Operation *op, bool insideAtomicRegion) {
    insideAtomicRegion |= startsAtomicRegion(op);
    if (insideAtomicRegion) {
      verifyForbiddenOperation(op);
      verifyCall(op);
    }

    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Operation &nested : block)
          verifyOperation(&nested, insideAtomicRegion);
  }

  ModuleOp module;
  bool warnUnknownCallees;
  /// Host function symbol to the kernel it stands for.
  llvm::StringMap<StringRef> kernelOfHostSymbol;
  bool passFailed = false;
  llvm::DenseSet<Operation *> reportedOperations;
  llvm::DenseSet<Operation *> verifiedCallees;
  llvm::SmallDenseSet<Location> reportedAllocationLocations;
  llvm::SmallDenseSet<Location> reportedUnknownCallees;
  llvm::SmallDenseSet<Location> reportedMeasurementLocations;
};

class VerifyAtomicQuantumRegions
    : public cudaq::opt::impl::VerifyAtomicQuantumRegionsBase<
          VerifyAtomicQuantumRegions> {
public:
  using VerifyAtomicQuantumRegionsBase::VerifyAtomicQuantumRegionsBase;

  void runOnOperation() override {
    AtomicQuantumRegionVerifier verifier(getOperation(), warnUnknownCallees);
    verifier.verify();
    if (verifier.hasViolations())
      signalPassFailure();
  }
};

} // namespace

static void defaultInlinerOptPipeline(OpPassManager &pm) {}

/// Lower unwind control flow before creating call-site scopes, then convert
/// calls between kernels to direct calls (on the QPU).
void cudaq::opt::addDirectCallLowering(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createUnwindLowering());
  pm.addPass(cudaq::opt::createConvertToDirectCalls());
}

/// Aggressively inline all calls. Optionally, detect if kernel inlining has
/// failed and left behind calls to kernels. Such a failure is most likely a
/// sign that there is a cycle in the call graph. [This check is a bad idea:
/// this should be deferred to final codegen when translating the final Quake
/// IR.]
void cudaq::opt::addKernelInlining(OpPassManager &pm, bool fatalChecks) {
  llvm::StringMap<OpPassManager> opPipelines;
  pm.addPass(createInlinerPass(opPipelines, defaultInlinerOptPipeline));
  if (fatalChecks)
    pm.addNestedPass<func::FuncOp>(cudaq::opt::createCheckKernelCalls());
}

/// Cleanup after inlining. We want to remove any copies between buffers for
/// the original called function returning a span to the calling function as
/// they are now the same function.
void cudaq::opt::addInliningCleanup(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<LLVM::LLVMFuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(cudaq::opt::createEraseVectorCopyCtor());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
}

/// Run the passes in the correct order.
///
/// This bundle does not verify atomic quantum regions. That check is
/// independent of inlining: it follows calls, so it holds whether or not the
/// callee has been inlined. `VerifyAtomicQuantumRegions` is scheduled
/// explicitly, once, where the whole module is first available.
void cudaq::opt::addAggressiveInlining(OpPassManager &pm, bool fatalChecks) {
  addDirectCallLowering(pm);
  addKernelInlining(pm, fatalChecks);
  addInliningCleanup(pm);
}

void cudaq::opt::addKernelCallLowering(OpPassManager &pm, bool inlineCalls) {
  if (inlineCalls) {
    addAggressiveInlining(pm);
  } else {
    addDirectCallLowering(pm);
    addInliningCleanup(pm);
  }
}

namespace {
struct AggressiveInliningPipelineOptions
    : public PassPipelineOptions<AggressiveInliningPipelineOptions> {
  // Running the inlining checks here defeats the compiler engineering principle
  // of having composable passes. It is therefore highly discouraged.
  PassOptions::Option<bool> runFatalChecker{
      *this, "fatal-check",
      llvm::cl::desc("run checker and produce fatal errors immediately"),
      llvm::cl::init(false)};
  PassOptions::Option<bool> disableInlining{
      *this, "disable-inlining",
      llvm::cl::desc("do not inline calls between kernels"),
      llvm::cl::init(false)};
};
} // namespace

void cudaq::opt::registerAggressiveInliningPipeline() {
  PassPipelineRegistration<AggressiveInliningPipelineOptions>(
      "aggressive-inlining",
      "Convert calls between kernels to direct calls and inline functions.",
      [](OpPassManager &pm, const AggressiveInliningPipelineOptions &opt) {
        if (opt.disableInlining)
          addKernelCallLowering(pm, /*inlineCalls=*/false);
        else
          addAggressiveInlining(pm, opt.runFatalChecker);
      });
}
