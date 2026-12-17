/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PassDetails.h"
#include "cudaq/Frontend/nvqpp/AttributeNames.h"
#include "cudaq/Optimizer/Builder/Intrinsics.h"
#include "cudaq/Optimizer/Builder/Runtime.h"
#include "cudaq/Optimizer/Dialect/CC/CCOps.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/ToolOutputFile.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Transforms/Passes.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_GENERATEDEVICECODELOADER
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "device-code-loader"

using namespace mlir;

namespace {
/// Collect all functions in \p symbols that `root` transitively
/// depends on (including `root` itself), in depth-first pre-order over call
/// sites as they appear in each function's body (matching the traversal
/// order `mlir::CallGraph`'s `df_iterator` used to produce, which some tests
/// depend on for the order functions are printed in). A dependency edge
/// exists for any `CallOpInterface` op (e.g. `func.call`, `quake.apply`) as
/// well as for `cc.instantiate_callable`, whose `callee` symbol is *not*
/// visible to `mlir::CallGraph` since the op does not implement
/// `CallOpInterface` (the callable it builds is invoked indirectly, not
/// called directly at the instantiation site). Missing that edge here would
/// cause a kernel's self-contained embedded Quake IR to omit a function
/// referenced only via an instantiated callable, e.g. a control-variant
/// closure wrapper synthesized by ApplyOpSpecialization, producing IR that
/// fails to parse (`must refer to a valid function`) when reloaded
/// standalone.
static void
collectDependentFunctions(mlir::SymbolTable &symbols, mlir::func::FuncOp f,
                          llvm::SetVector<mlir::func::FuncOp> &deps) {
  if (f.isExternal() || !deps.insert(f))
    return;
  f.walk([&](Operation *op) {
    FlatSymbolRefAttr calleeAttr;
    if (auto call = dyn_cast<CallOpInterface>(op)) {
      if (auto sym =
              dyn_cast_if_present<SymbolRefAttr>(call.getCallableForCallee()))
        calleeAttr = dyn_cast<FlatSymbolRefAttr>(sym);
    } else if (auto inst = dyn_cast<cudaq::cc::InstantiateCallableOp>(op)) {
      calleeAttr = dyn_cast<FlatSymbolRefAttr>(inst.getCallee());
    }
    if (calleeAttr)
      if (auto callee =
              symbols.lookup<mlir::func::FuncOp>(calleeAttr.getValue()))
        collectDependentFunctions(symbols, callee, deps);
  });
}

class GenerateDeviceCodeLoaderPass
    : public cudaq::opt::impl::GenerateDeviceCodeLoaderBase<
          GenerateDeviceCodeLoaderPass> {
public:
  using GenerateDeviceCodeLoaderBase::GenerateDeviceCodeLoaderBase;

  void runOnOperation() override {
    auto module = getOperation();
    auto *ctx = module.getContext();
    assert(ctx && "must have a context");
    auto loc = module->getLoc();
    std::error_code ec;
    llvm::ToolOutputFile out(outputFilename, ec, llvm::sys::fs::OF_None);
    if (ec) {
      llvm::errs() << "Failed to open output file '" << outputFilename << "'\n";
      std::exit(ec.value());
    }
    auto builder = OpBuilder::atBlockEnd(module.getBody());
    if (generateAsQuake) {
      // Add declaration of deviceCodeHolderAdd
      cudaq::IRBuilder irBuilder(builder);
      if (failed(irBuilder.loadIntrinsic(
              module, cudaq::runtime::deviceCodeHolderAdd))) {
        signalPassFailure();
      }
    }

    auto mangledNameMap =
        module->getAttrOfType<DictionaryAttr>(cudaq::runtime::mangledNameMap);
    {
      cudaq::IRBuilder irBuilder(builder);
      if (failed(irBuilder.loadIntrinsic(
              module, cudaq::runtime::registerLinkableKernel))) {
        signalPassFailure();
      }
      if (failed(irBuilder.loadIntrinsic(
              module, cudaq::runtime::registerRunnableKernel))) {
        signalPassFailure();
      }
    }

    // Collect all function declarations to forward as part of each Module.
    // These are thrown in so the Module's CallOps are complete. Unused
    // declarations are just thrown away when the code is JIT compiled.
    // Also look for any global symbols associated with custom operations
    SmallVector<Operation *> declarations;
    for (auto &op : *module.getBody()) {
      if (auto funcOp = dyn_cast<func::FuncOp>(op)) {
        if (funcOp.empty()) {
          LLVM_DEBUG(llvm::dbgs() << "adding declaration: " << op);
          declarations.push_back(&op);
        }
      } else if (auto funcOp = dyn_cast<LLVM::LLVMFuncOp>(op)) {
        if (funcOp.empty()) {
          LLVM_DEBUG(llvm::dbgs() << "adding declaration: " << op);
          declarations.push_back(&op);
        }
      } else if (auto ccGlobalOp = dyn_cast<cudaq::cc::GlobalOp>(op)) {
        LLVM_DEBUG(llvm::dbgs() << "adding global constants: " << op);
        declarations.push_back(&op);
      }
    }

    // Build the symbol table once, before the registration stubs are added.
    SymbolTable dependencySymbols(module);

    // Func ops with no body. A dummy body is added to them at the end, after
    // all funcs have been processed.
    llvm::SetVector<func::FuncOp> emptyFuncOps;

    for (auto &op : *module.getBody()) {
      auto funcOp = dyn_cast<func::FuncOp>(op);
      if (!funcOp)
        continue;
      if (!funcOp.getName().starts_with(cudaq::runtime::cudaqGenPrefixName))
        continue;
      if (funcOp->hasAttr(cudaq::generatorAnnotation) || funcOp.empty())
        continue;
      if (funcOp.getName().ends_with(".entry"))
        continue;
      auto className =
          funcOp.getName().drop_front(cudaq::runtime::cudaqGenPrefixLength);
      LLVM_DEBUG(llvm::dbgs() << "processing function " << className << '\n');
      // Generate LLVM-IR dialect to register the device code loading.
      std::string thunkName = className.str() + ".thunk";
      std::string funcCode;
      llvm::raw_string_ostream strOut(funcCode);
      OpPrintingFlags opf;
      // Print each function on its own rather than re-processing the module.
      opf.useLocalScope();
      opf.enableDebugInfo(/*enable=*/true,
                          /*pretty=*/false);
      // We'll also need any non-inlined functions that are
      // called by our cudaq kernel
      // Set of dependent kernels that we've included.
      // Note: `deps` does include 'this' function.
      llvm::SetVector<mlir::func::FuncOp> deps;
      collectDependentFunctions(dependencySymbols, funcOp, deps);

      strOut << "module attributes " << module->getAttrDictionary() << " { ";

      for (mlir::func::FuncOp parentFuncOp : deps) {
        LLVM_DEBUG(llvm::dbgs() << "  Adding dependent function "
                                << parentFuncOp->getName() << '\n');
        parentFuncOp.print(strOut, opf);
        strOut << '\n';
      }

      // Include the generated kernel thunk if present since it is on the
      // callee side of the launchKernel() callback.
      if (auto *thunkFunc = module.lookupSymbol(thunkName)) {
        LLVM_DEBUG(llvm::dbgs() << "found thunk function\n");
        strOut << *thunkFunc << '\n';
      }
      if (auto *zeroDynRes = module.lookupSymbol("__nvqpp_zeroDynamicResult")) {
        LLVM_DEBUG(llvm::dbgs() << "found zero dyn result function\n");
        strOut << *zeroDynRes << '\n';
      }
      if (auto *createDynRes =
              module.lookupSymbol("__nvqpp_createDynamicResult")) {
        LLVM_DEBUG(llvm::dbgs() << "found create dyn result function\n");
        strOut << *createDynRes << '\n';
      }

      // Conservatively, include all declarations. (Unreferenced ones can be
      // erased with a symbol DCE.)
      for (auto *op : declarations)
        strOut << *op << '\n';
      strOut << "\n}\n" << '\0';

      cudaq::IRBuilder irBuilder(builder);
      auto devCode = irBuilder.genStringGlobal(
          loc, className.str() + "CodeHolder.extract_device_code", funcCode,
          /*isPublic=*/false);
      auto devName = irBuilder.genStringGlobal(
          loc, className.str() + "CodeHolder.extract_device_name",
          className.str() + '\0', /*isPublic=*/false);
      auto initFun = LLVM::LLVMFuncOp::create(
          builder, loc, className.str() + ".init_func",
          LLVM::LLVMFunctionType::get(cudaq::opt::factory::getVoidType(ctx),
                                      {}));
      // The `cudaq::run` adaptor is shared by every translation unit that
      // runs a kernel of the same signature, so its constructor must be
      // discardable. (A `.run` kernel is unique, so it keeps strong linkage.)
      if (funcOp->hasAttr(cudaq::runtime::enableCudaqRun) &&
          !funcOp.getName().ends_with(".run"))
        initFun.setLinkage(LLVM::Linkage::LinkonceODR);
      auto insPt = builder.saveInsertionPoint();
      auto *initFunEntry = initFun.addEntryBlock(builder);
      builder.setInsertionPointToStart(initFunEntry);
      auto devRef = cudaq::cc::AddressOfOp::create(
          builder, loc, devName.getType(), devName.getSymName());
      auto codeRef = cudaq::cc::AddressOfOp::create(
          builder, loc, devCode.getType(), devCode.getSymName());
      // The callee is an `llvm.func`, so its operands are `!llvm.ptr`.
      auto castDevRef = cudaq::cc::CastOp::create(
          builder, loc, cudaq::opt::factory::getPointerType(ctx), devRef);
      auto castCodeRef = cudaq::cc::CastOp::create(
          builder, loc, cudaq::opt::factory::getPointerType(ctx), codeRef);
      LLVM::CallOp::create(builder, loc, TypeRange{},
                           cudaq::runtime::deviceCodeHolderAdd,
                           ValueRange{castDevRef, castCodeRef});

      auto kernName = funcOp.getSymName().str();
      if (!jitTime && mangledNameMap && !mangledNameMap.empty() &&
          mangledNameMap.contains(kernName)) {
        auto ptrTy = cudaq::cc::PointerType::get(builder.getI8Type());
        auto getEntryRef = [&](auto kernName) -> Value {
          auto hostFuncNameAttr = mangledNameMap.getAs<StringAttr>(kernName);
          auto hostFuncName = hostFuncNameAttr.getValue();
          if (hostFuncName.ends_with("_PyKernelEntryPointRewrite")) {
            // This is a Python module, so there is no kernel host entry point.
            auto zero = arith::ConstantIntOp::create(
                builder, loc, builder.getIntegerType(64), 0);
            return cudaq::cc::CastOp::create(builder, loc, ptrTy, zero);
          }
          auto hostFuncOp = module.lookupSymbol<func::FuncOp>(hostFuncName);
          if (!hostFuncOp) {
            // Using a fake type. We just want a symbol whose address is the
            // kernel's registration key. We're not calling this function.
            hostFuncOp = cudaq::opt::factory::createFunction(hostFuncName, {},
                                                             {}, module);
            hostFuncOp.setPrivate();
          }
          if (hostFuncOp.empty()) {
            assert(!funcOp->hasAttr(cudaq::entryPointAttrName) &&
                   "declaration-only kernel cannot be marked as entry point");
            emptyFuncOps.insert(hostFuncOp);
          }
          auto entryRef = func::ConstantOp::create(builder, loc,
                                                   hostFuncOp.getFunctionType(),
                                                   hostFuncOp.getSymName());
          return cudaq::cc::FuncToPtrOp::create(builder, loc, ptrTy, entryRef);
        };
        auto castEntryRef = getEntryRef(kernName);

        if (kernName.ends_with(".run")) {
          kernName = className.str();
          kernName.resize(kernName.size() - 4);
          // The original kernel's name was already created.
          auto devRef = cudaq::cc::AddressOfOp::create(
              builder, loc,
              cudaq::cc::PointerType::get(cudaq::cc::ArrayType::get(
                  ctx, builder.getI8Type(), kernName.size() + 1)),
              kernName + "CodeHolder.extract_device_name");
          auto ccPtr = cudaq::cc::CastOp::create(builder, loc, ptrTy, devRef);
          func::CallOp::create(builder, loc, TypeRange{},
                               cudaq::runtime::registerRunnableKernel,
                               ValueRange{ccPtr, castEntryRef});
        } else {
          auto deviceRef = func::ConstantOp::create(
              builder, loc, funcOp.getFunctionType(), funcOp.getSymName());
          auto castDeviceRef =
              cudaq::cc::FuncToPtrOp::create(builder, loc, ptrTy, deviceRef);
          auto castKernNameRef =
              cudaq::cc::CastOp::create(builder, loc, ptrTy, devRef);
          func::CallOp::create(
              builder, loc, TypeRange{}, cudaq::runtime::registerLinkableKernel,
              ValueRange{castEntryRef, castKernNameRef, castDeviceRef});
        }
      }

      LLVM::ReturnOp::create(builder, loc, ValueRange{});
      builder.restoreInsertionPoint(insPt);
      cudaq::opt::factory::createGlobalCtorCall(
          module, mlir::FlatSymbolRefAttr::get(ctx, initFun.getName()));
    }

    // Give forward declared `func`s a body that shadows the host definition
    // of the same name (see fixup-linkage). These are never called as they are
    // not valid entrypoints.
    for (auto stub : emptyFuncOps) {
      stub.setPublic();
      auto stubBuilder = OpBuilder::atBlockEnd(stub.addEntryBlock());
      LLVM::Trap::create(stubBuilder, stub.getLoc());
      LLVM::UnreachableOp::create(stubBuilder, stub.getLoc());
    }
    out.keep();
  }
};
} // namespace
