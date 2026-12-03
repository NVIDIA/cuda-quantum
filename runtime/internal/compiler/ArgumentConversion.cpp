/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq_internal/compiler/ArgumentConversion.h"
#include "common/ArgumentWrapper.h"
#include "common/DeviceCodeRegistry.h"
#include "cudaq.h"
#include "cudaq/Optimizer/Builder/Intrinsics.h"
#include "cudaq/Optimizer/Builder/Runtime.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Todo.h"
#include "cudaq/qis/pauli_word.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/IR/DataLayout.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Parser/Parser.h"
#include <cstdint>

using namespace mlir;

template <typename A>
Value genIntegerConstant(OpBuilder &builder, A v, unsigned bits) {
  return arith::ConstantIntOp::create(builder, builder.getUnknownLoc(),
                                      builder.getIntegerType(bits),
                                      static_cast<std::int64_t>(v));
}

static Value genConstant(OpBuilder &builder, bool v) {
  return genIntegerConstant(builder, v, 1);
}
static Value genConstant(OpBuilder &builder, char v) {
  return genIntegerConstant(builder, v, 8);
}
static Value genConstant(OpBuilder &builder, std::int16_t v) {
  return genIntegerConstant(builder, v, 16);
}
static Value genConstant(OpBuilder &builder, std::int32_t v) {
  return genIntegerConstant(builder, v, 32);
}
static Value genConstant(OpBuilder &builder, std::int64_t v) {
  return genIntegerConstant(builder, v, 64);
}

static Value genConstant(OpBuilder &builder, float v) {
  return arith::ConstantFloatOp::create(builder, builder.getUnknownLoc(),
                                        builder.getF32Type(), APFloat{v});
}
static Value genConstant(OpBuilder &builder, double v) {
  return arith::ConstantFloatOp::create(builder, builder.getUnknownLoc(),
                                        builder.getF64Type(), APFloat{v});
}

template <typename A>
Value genComplexConstant(OpBuilder &builder, const std::complex<A> &v,
                         FloatType fTy) {
  auto rePart = builder.getFloatAttr(fTy, APFloat{v.real()});
  auto imPart = builder.getFloatAttr(fTy, APFloat{v.imag()});
  auto complexAttr = builder.getArrayAttr({rePart, imPart});
  auto loc = builder.getUnknownLoc();
  auto ty = ComplexType::get(fTy);
  return complex::ConstantOp::create(builder, loc, ty, complexAttr).getResult();
}

static Value genConstant(OpBuilder &builder, std::complex<float> v) {
  return genComplexConstant(builder, v, builder.getF32Type());
}
static Value genConstant(OpBuilder &builder, std::complex<double> v) {
  return genComplexConstant(builder, v, builder.getF64Type());
}
static Value genConstant(OpBuilder &builder, FloatType fltTy, long double *v) {
  return arith::ConstantFloatOp::create(
      builder, builder.getUnknownLoc(), fltTy,
      APFloat{fltTy.getFloatSemantics(), std::to_string(*v)});
}

static Value genConstant(OpBuilder &builder, const std::string &v,
                         ModuleOp substMod) {
  auto loc = builder.getUnknownLoc();
  auto *ctx = builder.getContext();
  auto i8Ty = builder.getI8Type();
  auto strLitTy = cudaq::cc::PointerType::get(
      cudaq::cc::ArrayType::get(ctx, i8Ty, v.size() + 1));
  auto strLit =
      cudaq::cc::CreateStringLiteralOp::create(builder, loc, strLitTy, v);
  auto i8PtrTy = cudaq::cc::PointerType::get(i8Ty);
  auto cast = cudaq::cc::CastOp::create(builder, loc, i8PtrTy, strLit);
  auto size = arith::ConstantIntOp::create(builder, loc, v.size(), 64);
  auto chSpanTy = cudaq::cc::CharspanType::get(ctx);
  return cudaq::cc::SequenceInitOp::create(builder, loc, chSpanTy, cast, size);
}

// Forward declare aggregate type builder as they can be recursive.
static Value genRecursiveSpan(OpBuilder &, cudaq::cc::SequenceType, void *,
                              ModuleOp, llvm::DataLayout &);
static Value genConstant(OpBuilder &, cudaq::cc::SequenceType, void *, ModuleOp,
                         llvm::DataLayout &, bool hostStructs);
static Value genConstant(OpBuilder &, cudaq::cc::StructType, void *, ModuleOp,
                         llvm::DataLayout &, bool hostStructs);
static Value genConstant(OpBuilder &, cudaq::cc::ArrayType, void *, ModuleOp,
                         llvm::DataLayout &, bool hostStructs);
static Value genConstant(OpBuilder &, cudaq::cc::CallableType, void *, ModuleOp,
                         llvm::DataLayout &, bool hostStructs);

/// Create callee.init_N that initializes the state
///
// clang-format off
/// Callee (the kernel captured by state):
/// func.func @callee(%arg0: i64) {
///   %2 = quake.alloca !quake.veq<?>[%arg0 : i64]
///   %3 = quake.extract_ref %2[1] : (!quake.veq<?>) -> !quake.ref
///   quake.x %3 : (!quake.ref) -> ()
///   return
/// }
///
/// callee.init_N:
/// func.func private @callee.init_0(%arg0: !quake.veq<?>, %arg0: i64) ->
/// !!quake.veq<?> {
///   %1 = quake.extract_ref %arg0[1] : (!quake.veq<2>) -> !quake.ref
///   quake.x %1 : (f64, !quake.ref) -> ()
///   return %arg0: !quake.veq<?>
/// }
// clang-format on
[[maybe_unused]] static void createInitFunc(OpBuilder &builder,
                                            ModuleOp moduleOp,
                                            func::FuncOp calleeFunc,
                                            StringRef initKernelName) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  auto ctx = builder.getContext();
  auto initFunc = cast<func::FuncOp>(builder.clone(*calleeFunc));
  auto loc = initFunc.getLoc();

  auto argTypes = calleeFunc.getArgumentTypes();
  auto retTy = cudaq::quake::VeqType::getUnsized(ctx);
  auto funcTy = FunctionType::get(ctx, argTypes, TypeRange{retTy});

  initFunc.setName(initKernelName);
  initFunc.setType(funcTy);
  initFunc.setPrivate();

  OpBuilder newBuilder(ctx);

  auto *entryBlock = &initFunc.getRegion().front();
  newBuilder.setInsertionPointToStart(entryBlock);
  Value zero = arith::ConstantIntOp::create(newBuilder, loc, 0, 64);
  Value one = arith::ConstantIntOp::create(newBuilder, loc, 1, 64);
  Value begin = zero;

  auto argPos = initFunc.getArguments().size();

  // Detect errors in kernel passed to get_state.
  std::function<void(Block &)> processInner = [&](Block &block) {
    for (auto &op : block) {
      for (auto &region : op.getRegions())
        for (auto &b : region)
          processInner(b);

      // Don't allow returns in inner scopes
      if (auto retOp = dyn_cast<func::ReturnOp>(&op))
        calleeFunc.emitError("Encountered return in inner scope in a kernel "
                             "passed to get_state");
    }
  };

  for (auto &op : calleeFunc.getRegion().front())
    for (auto &region : op.getRegions())
      for (auto &b : region)
        processInner(b);

  // Process outer block to initialize the allocation passed as an argument.
  std::function<void(Block &)> process = [&](Block &block) {
    SmallVector<Operation *> cleanUps;
    Operation *replacedReturn = nullptr;

    Value arg;
    Value subArg;
    Value blockBegin = begin;
    Value blockAllocSize = zero;
    for (auto &op : block) {
      if (auto alloc = dyn_cast<cudaq::quake::AllocaOp>(&op)) {
        newBuilder.setInsertionPointAfter(alloc);

        if (!arg) {
          (void)initFunc.insertArgument(argPos, retTy, {}, loc);
          arg = initFunc.getArgument(argPos);
        }

        Value allocSize = alloc.getSize();
        if (!allocSize)
          allocSize = arith::ConstantIntOp::create(
              newBuilder, loc, newBuilder.getI64Type(),
              cudaq::quake::getAllocationSize(alloc.getType()));

        auto offset = arith::SubIOp::create(newBuilder, loc, allocSize, one);
        subArg = cudaq::quake::SubVeqOp::create(newBuilder, loc, retTy, arg,
                                                begin, offset);
        alloc.replaceAllUsesWith(subArg);
        cleanUps.push_back(alloc);
        begin = arith::AddIOp::create(newBuilder, loc, begin, allocSize);
        blockAllocSize =
            arith::AddIOp::create(newBuilder, loc, blockAllocSize, allocSize);
      }

      if (auto retOp = dyn_cast<func::ReturnOp>(&op)) {
        if (retOp != replacedReturn) {
          newBuilder.setInsertionPointAfter(retOp);

          auto offset =
              arith::SubIOp::create(newBuilder, loc, blockAllocSize, one);
          Value ret = cudaq::quake::SubVeqOp::create(newBuilder, loc, retTy,
                                                     arg, blockBegin, offset);

          assert(arg && "No veq allocations found");
          replacedReturn = func::ReturnOp::create(newBuilder, loc, ret);
          cleanUps.push_back(retOp);
        }
      }
    }

    for (auto &op : cleanUps) {
      op->dropAllReferences();
      op->dropAllUses();
      op->erase();
    }
  };

  // Process the function body
  process(initFunc.getRegion().front());

  // Trace \p v back through the state and veq view operations to the value it
  // is a view of.
  auto traceToAllocation = [](Value v) {
    while (Operation *def = v.getDefiningOp()) {
      if (auto init = dyn_cast<cudaq::quake::InitializeStateOp>(def))
        v = init.getTargets();
      else if (auto sub = dyn_cast<cudaq::quake::SubVeqOp>(def))
        v = sub.getVeq();
      else if (auto relax = dyn_cast<cudaq::quake::RelaxSizeOp>(def))
        v = relax.getInputVec();
      else
        break;
    }
    return v;
  };

  // The caller owns the qubits, so drop deallocations of the argument.
  initFunc.walk([&](cudaq::quake::DeallocOp dealloc) {
    if (isa<BlockArgument>(traceToAllocation(dealloc.getReference())))
      dealloc.erase();
  });

  // The caller is also responsible for making its own qubits observable. Drop
  // the compiler-generated evince ops on the argument, which would otherwise
  // be observation points in the middle of the caller's circuit.
  initFunc.walk([&](cudaq::quake::EvinceOp evince) {
    if (evince.getCompilerGenerated() &&
        llvm::all_of(evince.getArgs(), [&](Value v) {
          return isa<BlockArgument>(traceToAllocation(v));
        }))
      evince.erase();
  });
}

/// Create callee.num_qubits_N that calculates the number of qubits to
/// initialize the state
///
// clang-format off
/// Callee: (the kernel captured by state):
/// func.func @callee(%arg0: i64) {
///   %2 = quake.alloca !quake.veq<?>[%arg0 : i64]
///   %3 = quake.extract_ref %2[1] : (!quake.veq<?>) -> !quake.ref
///   quake.x %3 : (!quake.ref) -> ()
///   return
/// }
///
/// callee.num_qubits_0:
/// func.func private @callee.num_qubits_0(%arg0: i64) -> i64 {
///   return %arg0 : i64
/// }
// clang-format on
[[maybe_unused]] static void
createNumQubitsFunc(OpBuilder &builder, ModuleOp moduleOp,
                    func::FuncOp calleeFunc, StringRef numQubitsKernelName) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(moduleOp.getBody());

  auto ctx = builder.getContext();
  auto numQubitsFunc = cast<func::FuncOp>(builder.clone(*calleeFunc));
  auto loc = numQubitsFunc.getLoc();

  auto argTypes = calleeFunc.getArgumentTypes();
  auto retType = builder.getI64Type();
  auto funcTy = FunctionType::get(ctx, argTypes, TypeRange{retType});

  numQubitsFunc.setName(numQubitsKernelName);
  numQubitsFunc.setType(funcTy);
  numQubitsFunc.setPrivate();

  OpBuilder newBuilder(ctx);

  auto *entryBlock = &numQubitsFunc.getRegion().front();
  newBuilder.setInsertionPointToStart(entryBlock);
  Value size = arith::ConstantIntOp::create(newBuilder, loc, retType,
                                            static_cast<std::int64_t>(0));

  // Process block recursively to calculate and return allocation size
  // and remove everything else.
  std::function<void(Block &)> process = [&](Block &block) {
    SmallVector<Operation *> used;
    Operation *replacedReturn = nullptr;

    for (auto &op : block) {
      // Calculate allocation size (existing allocation size plus new one)
      if (auto alloc = dyn_cast<cudaq::quake::AllocaOp>(&op)) {
        Value allocSize = alloc.getSize();
        if (!allocSize)
          allocSize = arith::ConstantIntOp::create(
              newBuilder, loc, newBuilder.getI64Type(),
              cudaq::quake::getAllocationSize(alloc.getType()));
        newBuilder.setInsertionPointAfter(alloc);
        size = arith::AddIOp::create(newBuilder, loc, size, allocSize);
      }

      // Return allocation size
      if (auto retOp = dyn_cast<func::ReturnOp>(&op)) {
        if (retOp != replacedReturn) {

          newBuilder.setInsertionPointAfter(retOp);
          auto newRet = func::ReturnOp::create(newBuilder, loc, size);
          replacedReturn = newRet;
          used.push_back(newRet);
        }
      }
    }

    // Collect all ops needed for size calculation
    SmallVector<Operation *> keep;
    while (!used.empty()) {
      auto *op = used.pop_back_val();
      if (std::find(keep.begin(), keep.end(), op) != keep.end())
        continue;

      keep.push_back(op);

      // Collect ops creating operands used in ops we already collected
      for (auto opnd : op->getOperands())
        if (auto defOp = opnd.getDefiningOp())
          used.push_back(defOp);

      // Collect ops that store into memory used in ops we already collected.
      for (auto user : op->getUsers())
        if (auto iface = dyn_cast<MemoryEffectOpInterface>(user))
          if (iface.hasEffect<MemoryEffects::Write>() &&
              !iface.hasEffect<MemoryEffects::Allocate>())
            used.push_back(user);
    }

    // Remove the rest of the ops
    SmallVector<Operation *> toErase;
    for (auto &op : block)
      if (std::find(keep.begin(), keep.end(), &op) == keep.end())
        toErase.push_back(&op);

    for (auto &op : toErase) {
      op->dropAllReferences();
      op->dropAllUses();
      op->erase();
    }
  };

  // Process the function body
  process(numQubitsFunc.getRegion().front());
}

static Value
genConstant(OpBuilder &builder, const cudaq::state *v, llvm::DataLayout &layout,
            StringRef kernelName, ModuleOp substMod,
            cudaq_internal::compiler::ArgumentConverter &converter) {
  auto ctx = builder.getContext();
  auto loc = builder.getUnknownLoc();
  auto simState =
      cudaq::state_helper::getSimulationState(const_cast<cudaq::state *>(v));
  if (!simState)
    throw std::runtime_error(
        "Error: Unable to retrieve simulation state from cudaq::state. The "
        "state contains no simulation state.");
  if (simState->hasData()) {
    // Convert ptr to int
    Value ptrInt =
        genIntegerConstant(builder, reinterpret_cast<std::int64_t>(v), 64);
    // Cast int value to state ptr
    auto statePtrTy =
        cudaq::cc::PointerType::get(cudaq::quake::StateType::get(ctx));
    Value statePtrVal =
        cudaq::cc::CastOp::create(builder, loc, statePtrTy, ptrInt);
    return statePtrVal;
  }

  // Otherwise (ie quantum hardware, where getting the amplitude data is not
  // efficient) we aim at replacing states with calls to kernels (`callees`)
  // that generated them. This is done in three stages:
  //
  // 1) (done here) Generate @callee.num_qubits_0 @callee.init_0` for the callee
  //    function and its arguments stored in a state.

  //    Create two functions:
  //      - callee.num_qubits_N
  //        Calculates the number of qubits needed for the veq allocation
  //      - callee.init_N
  //        Initializes the veq passed as a parameter
  //
  // 2) (done here) Replace the state with
  //   `quake.get_state @callee.num_qubits_0 @callee.init_0`:
  //
  // clang-format off
  // ```
  // func.func @caller(%arg0: !cc.ptr<!quake.state>) {
  //   %1 = quake.get_number_of_qubits %arg0: (!cc.ptr<!quake.state>) -> i64
  //   %2 = quake.alloca !quake.veq<?>[%1 : i64]
  //   %3 = quake.init_state %2, %arg0 : (!quake.veq<?>, !cc.ptr<!quake.state>) -> !quake.veq<?>
  //   return
  // }
  //
  // func.func private @callee(%arg0: i64) {
  //   %0 = quake.alloca !quake.veq<?>[%arg0 : i64]
  //   %1 = quake.extract_ref %0[0] : (!quake.veq<2>) -> !quake.ref
  //   quake.x %1 : (!quake.ref) -> ()
  //   return
  // }
  //
  // Call from the user host code:
  // state = cudaq.get_state(callee, 2)
  // counts = cudaq.sample(caller, state)
  // ```
  // clang-format on
  //
  // => after argument synthesis:
  //
  // clang-format off
  // ```
  // func.func @caller() {
  //   %0 = quake.get_state @callee.num_qubits_0 @callee.init_state_0 : !cc.ptr<!quake.state>
  //   %1 = quake.get_number_of_qubits %0 : (!cc.ptr<!quake.state>) -> i64
  //   %2 = quake.alloca !quake.veq<?>[%1 : i64]
  //   %3 = quake.init_state %2, %0 : (!quake.veq<?>, !cc.ptr<!quake.state>) -> !quake.veq<?>
  //   return
  // }
  //
  // func.func private @callee.num_qubits_0(%arg0: i64) -> i64 {
  //   return %arg0 : i64
  // }
  //
  // func.func private @callee.init_0(%arg0: i64, %arg1: !quake.veq<?>) {
  //   %1 = quake.extract_ref %arg0[0] : (!quake.veq<2>) -> !quake.ref
  //   quake.x %1 : (f64, !quake.ref) -> ()
  //   return
  // }
  // ```
  // clang-format on
  //
  // 3) (done in ReplaceStateWithKernel) Replace the `quake.get_state` and ops
  // that use its state with calls to the generated functions, synthesized with
  // the arguments used to create the original state:
  //
  // After ReplaceStateWithKernel pass:
  //
  // clang-format off
  // ```
  // func.func @caller() {
  //   %1 = call callee.num_qubits_0() : () -> i64
  //   %2 = quake.alloca !quake.veq<?>[%1 : i64]
  //   %3 = call @callee.init_0(%2): (!quake.veq<?>) -> !quake.veq<?>
  // }
  //
  // func.func private @callee.num_qubits_0() -> i64 {
  //   %cst = arith.constant 2 : i64
  //   return %cst : i64
  // }
  //
  // func.func private @callee.init_0(%arg0: !quake.veq<?>): !quake.veq<?> {
  //   %cst = arith.constant 1.5707963267948966 : f64
  //   %1 = quake.extract_ref %arg0[0] : (!quake.veq<2>) -> !quake.ref
  //   quake.ry (%cst) %1 : (f64, !quake.ref) -> ()
  //   return %arg0
  // }
  // ```
  // clang-format on

  if (simState->getKernelInfo().has_value()) {
    auto [calleeName, code, calleeArgs] = simState->getKernelInfo().value();
    std::string calleeKernelName =
        cudaq::runtime::cudaqGenPrefixName + calleeName;

    auto ctx = builder.getContext();
    auto loc = builder.getUnknownLoc();

    if (code.empty())
      throw std::runtime_error(
          "Quake code not found for in cudaq::state kernel information.");
    auto fromModule = parseSourceString<ModuleOp>(code, ctx);

    auto calleeFunc = fromModule->lookupSymbol<func::FuncOp>(calleeKernelName);
    assert(calleeFunc && "callee func is missing");

    // Use the state pointer as hash to look up the function name
    // that was created using the same hash in StateAggregator.
    auto hash = std::to_string(reinterpret_cast<std::size_t>(v));
    auto initName = calleeName + ".init_" + hash;
    auto numQubitsName = calleeName + ".num_qubits_" + hash;
    auto initKernelName = cudaq::runtime::cudaqGenPrefixName + initName;
    auto numQubitsKernelName =
        cudaq::runtime::cudaqGenPrefixName + numQubitsName;

    // Create `callee.init_N` used to replace
    // `quake.materialize_state` in ReplaceStateWithKernel pass
    if (!converter.isRegisteredKernel(initName)) {
      createInitFunc(builder, substMod, calleeFunc, initKernelName);
      // Convert arguments for `callee.init_N`.
      auto registeredInitName = converter.registerKernel(initName);
      converter.gen(registeredInitName, substMod, calleeArgs);
    }

    // Create `callee.num_qubits_N` used to replace
    // `quake.materialize_state` in ReplaceStateWithKernel pass
    if (!converter.isRegisteredKernel(numQubitsName)) {
      createNumQubitsFunc(builder, substMod, calleeFunc, numQubitsKernelName);
      // Convert arguments for `callee.num_qubits_N`.
      auto registeredNumQubitsName = converter.registerKernel(numQubitsName);
      converter.gen(registeredNumQubitsName, substMod, calleeArgs);
    }

    // Create a substitution for the state pointer.
    auto statePtrTy =
        cudaq::cc::PointerType::get(cudaq::quake::StateType::get(ctx));
    return cudaq::quake::MaterializeStateOp::create(
        builder, loc, statePtrTy, builder.getStringAttr(numQubitsKernelName),
        builder.getStringAttr(initKernelName));
  }

  throw std::runtime_error(
      "Invalid cudaq::state* encountered in argument synthesis.");
}

static bool isSupportedRecursiveSpan(cudaq::cc::SequenceType ty) {
  Type eleTy = ty.getElementType();
  while (auto ty = dyn_cast<cudaq::cc::SpanLikeType>(eleTy))
    eleTy = ty.getElementType();
  return isa<IntegerType, FloatType>(eleTy);
}

// Recursive step processing of aggregates.
Value dispatchSubtype(OpBuilder &builder, Type ty, void *p, ModuleOp substMod,
                      llvm::DataLayout &layout, bool hostStructs) {
  auto *ctx = builder.getContext();
  return TypeSwitch<Type, Value>(ty)
      .Case([&](IntegerType intTy) -> Value {
        auto width = intTy.getIntOrFloatBitWidth();
        switch (width) {
        case 1:
          return genConstant(builder, *static_cast<bool *>(p));
        case 8:
          return genConstant(builder, *static_cast<char *>(p));
        case 16:
          return genConstant(builder, *static_cast<std::int16_t *>(p));
        case 32:
          return genConstant(builder, *static_cast<std::int32_t *>(p));
        case 64:
          return genConstant(builder, *static_cast<std::int64_t *>(p));
        default:
          throw std::runtime_error("unsupported integer width " +
                                   std::to_string(width));
        }
      })
      .Case([&](Float32Type fltTy) {
        return genConstant(builder, *static_cast<float *>(p));
      })
      .Case([&](Float64Type fltTy) {
        return genConstant(builder, *static_cast<double *>(p));
      })
      .Case([&](FloatType fltTy) {
        assert(fltTy.getIntOrFloatBitWidth() > 64);
        return genConstant(builder, fltTy, static_cast<long double *>(p));
      })
      .Case([&](ComplexType cmplxTy) -> Value {
        if (cmplxTy.getElementType() == Float32Type::get(ctx))
          return genConstant(builder, *static_cast<std::complex<float> *>(p));
        if (cmplxTy.getElementType() == Float64Type::get(ctx))
          return genConstant(builder, *static_cast<std::complex<double> *>(p));
        return {};
      })
      .Case([&](cudaq::cc::CharspanType strTy) {
        return genConstant(builder, static_cast<cudaq::pauli_word *>(p)->str(),
                           substMod);
      })
      .Case([&](cudaq::cc::SequenceType ty) {
        return genConstant(builder, ty, p, substMod, layout, hostStructs);
      })
      .Case([&](cudaq::cc::StructType ty) {
        return genConstant(builder, ty, p, substMod, layout, hostStructs);
      })
      .Case([&](cudaq::cc::ArrayType ty) {
        return genConstant(builder, ty, p, substMod, layout, hostStructs);
      })
      .Case([&](cudaq::cc::CallableType ty) {
        return genConstant(builder, ty, p, substMod, layout, hostStructs);
      })
      .Default({});
}

/// The type whose layout matches the argument data for ty. A struct from the
/// C++ host holds each vector and string member as the host object, which is
/// larger than its device type, so the members sit at different offsets.
static Type getLayoutType(Type ty, ModuleOp mod, bool hostStructs) {
  if (!hostStructs)
    return ty;
  auto *ctx = ty.getContext();
  if (isa<cudaq::cc::CharspanType>(ty)) {
    // The host side type of a string is a byte array, which has the size of
    // the host object but not its alignment. Use an array of pointers so that
    // the member lands on the same boundary as in the host struct.
    static_assert(alignof(cudaq::pauli_word) == alignof(void *) &&
                  sizeof(cudaq::pauli_word) % sizeof(void *) == 0 &&
                  "pauli_word must be laid out as a whole number of pointers");
    auto ptrTy = cudaq::cc::PointerType::get(IntegerType::get(ctx, 8));
    return cudaq::cc::ArrayType::get(
        ctx, ptrTy, sizeof(cudaq::pauli_word) / sizeof(void *));
  }
  if (auto strTy = dyn_cast<cudaq::cc::StructType>(ty)) {
    SmallVector<Type> members;
    for (auto mem : strTy.getMembers())
      members.push_back(getLayoutType(mem, mod, hostStructs));
    return cudaq::cc::StructType::get(ctx, members, strTy.getPacked());
  }
  if (auto arrTy = dyn_cast<cudaq::cc::ArrayType>(ty)) {
    if (arrTy.isUnknownSize())
      return ty;
    return cudaq::cc::ArrayType::get(
        ctx, getLayoutType(arrTy.getElementType(), mod, hostStructs),
        arrTy.getSize());
  }
  return cudaq::opt::factory::convertToHostSideType(ty, mod);
}

// Get the size of \p eleTy on the host side in bytes.
static std::size_t getHostSideElementSize(Type eleTy, llvm::DataLayout &layout,
                                          ModuleOp mod, bool hostStructs) {
  if (isa<cudaq::cc::SequenceType>(eleTy))
    return sizeof(std::vector<int>);
  if (isa<cudaq::cc::CharspanType>(eleTy)) {
    // char span type is a std::string on host side.
    return sizeof(std::string);
  }
  // Note: we want the size on the host side, but `getDataSize()` returns the
  // size on the device side. This is ok for now since they are the same for
  // most types and the special cases are handled above.
  return cudaq::opt::getDataSize(layout,
                                 getLayoutType(eleTy, mod, hostStructs));
}

/// Recursively builds an `ArrayAttr` containing the constants.
ArrayAttr genRecursiveConstantArray(OpBuilder &builder,
                                    cudaq::cc::SequenceType vecTy, void *p,
                                    llvm::DataLayout &layout) {
  typedef const char *VectorType[3];
  VectorType *vecPtr = static_cast<VectorType *>(p);
  auto delta = (*vecPtr)[1] - (*vecPtr)[0];
  if (!delta)
    return {};
  auto eleTy = vecTy.getElementType();
  unsigned stepBy = 0;
  std::function<Attribute(char *)> genAttr;
  if (auto innerTy = dyn_cast<cudaq::cc::SequenceType>(eleTy)) {
    stepBy = sizeof(VectorType);
    genAttr = [&, innerTy](char *p) -> Attribute {
      return genRecursiveConstantArray(builder, innerTy, p, layout);
    };
  } else if (auto stringTy = dyn_cast<cudaq::cc::CharspanType>(eleTy)) {
    stepBy = sizeof(std::string);
    genAttr = [=](char *p) -> Attribute {
      std::string *s = reinterpret_cast<std::string *>(p);
      return StringAttr::get(eleTy.getContext(), *s);
    };
  } else if (auto intTy = dyn_cast<IntegerType>(eleTy)) {
    unsigned width = intTy.getWidth();
    stepBy = cudaq::opt::convertBitsToBytes(width);
    genAttr = [=](char *p) -> Attribute {
      std::uint64_t val = 0;
      switch (width) {
      case 1:
        val = *p != '\0';
        break;
      case 8:
        val = *(reinterpret_cast<std::uint8_t *>(p));
        break;
      case 16:
        val = *(reinterpret_cast<std::uint16_t *>(p));
        break;
      case 32:
        val = *(reinterpret_cast<std::uint32_t *>(p));
        break;
      case 64:
        val = *(reinterpret_cast<std::uint64_t *>(p));
        break;
      default:
        throw std::runtime_error("unsupported integer width " +
                                 std::to_string(width));
      }
      return IntegerAttr::get(intTy, val);
    };
  } else if (auto fltTy = dyn_cast<FloatType>(eleTy)) {
    unsigned width = fltTy.getWidth();
    stepBy = width / 8;
    genAttr = [=](char *p) -> Attribute {
      switch (width) {
      case 32: {
        float val = *(reinterpret_cast<float *>(p));
        return FloatAttr::get(eleTy, APFloat{val});
      }
      case 64: {
        double val = *(reinterpret_cast<double *>(p));
        return FloatAttr::get(eleTy, APFloat{val});
      }
      default:
        throw std::runtime_error("unsupported floating point width " +
                                 std::to_string(width));
      }
    };
  } else {
    return {};
  }
  SmallVector<Attribute> members;
  for (char *item = const_cast<char *>((*vecPtr)[0]); item < (*vecPtr)[1];
       item += stepBy)
    members.push_back(genAttr(item));
  return ArrayAttr::get(builder.getContext(), members);
}

static Type convertRecursiveSpanType(Type ty) {
  if (auto vecTy = dyn_cast<cudaq::cc::SequenceType>(ty))
    return cudaq::cc::ArrayType::get(
        convertRecursiveSpanType(vecTy.getElementType()));
  if (auto cspanTy = dyn_cast<cudaq::cc::CharspanType>(ty))
    return cudaq::cc::ArrayType::get(IntegerType::get(ty.getContext(), 8));
  return ty;
}

/// This generates a constant array to be used as an initializer for a
/// `cc.reify_span` operation. This higher level semantics helps facilitate
/// constant propagation through the recursive span structure. The reify
/// operation will be lowered to more primitive ops on an as-needed basis.
static Value genSpan(OpBuilder &builder, cudaq::cc::SequenceType ty,
                     ArrayAttr constants) {
  auto loc = builder.getUnknownLoc();
  if (!constants) {
    // Empty vector. Not much to contemplate here.
    auto zero = arith::ConstantIntOp::create(builder, loc, 0, 64);
    auto ptr = cudaq::cc::CastOp::create(
        builder, loc, cudaq::cc::PointerType::get(ty.getElementType()), zero);
    return cudaq::cc::SequenceInitOp::create(builder, loc, ty, ptr, zero);
  }
  auto arrTy = convertRecursiveSpanType(ty);
  auto conArr =
      cudaq::cc::ConstantArrayOp::create(builder, loc, arrTy, constants);
  return cudaq::cc::ReifySpanOp::create(builder, loc, ty, conArr);
}

Value genRecursiveSpan(OpBuilder &builder, cudaq::cc::SequenceType ty, void *p,
                       ModuleOp substMod, llvm::DataLayout &layout) {
  return genSpan(builder, ty,
                 genRecursiveConstantArray(builder, ty, p, layout));
}

/// A pointer to a C++ host `std::vector<bool>`, which stores bits, or to a
/// vector of vectors that ends in one.
struct HostBoolVector {
  void *ptr;
};

static bool holdsBoolVector(Type ty) {
  auto seqTy = dyn_cast<cudaq::cc::SequenceType>(ty);
  if (!seqTy)
    return false;
  Type eleTy = seqTy.getElementType();
  return eleTy.isInteger(1) || holdsBoolVector(eleTy);
}

static ArrayAttr genHostBoolVectorArray(OpBuilder &builder,
                                        cudaq::cc::SequenceType ty,
                                        const void *p) {
  SmallVector<Attribute> members;
  Type eleTy = ty.getElementType();
  if (eleTy.isInteger(1)) {
    for (bool bit : *static_cast<const std::vector<bool> *>(p))
      members.push_back(IntegerAttr::get(eleTy, bit));
  } else {
    // A std::vector<bool> is larger than other vectors, so the step between
    // elements depends on their type.
    auto innerTy = cast<cudaq::cc::SequenceType>(eleTy);
    const std::size_t step = innerTy.getElementType().isInteger(1)
                                 ? sizeof(std::vector<bool>)
                                 : sizeof(std::vector<char>);
    typedef const char *VectorType[3];
    const VectorType *vecPtr = static_cast<const VectorType *>(p);
    for (const char *item = (*vecPtr)[0]; item != (*vecPtr)[1]; item += step)
      members.push_back(genHostBoolVectorArray(builder, innerTy, item));
  }
  return ArrayAttr::get(builder.getContext(), members);
}

static Value genConstant(OpBuilder &builder, cudaq::cc::SequenceType ty,
                         HostBoolVector vec) {
  ArrayAttr constants = genHostBoolVectorArray(builder, ty, vec.ptr);
  return genSpan(builder, ty, constants.empty() ? ArrayAttr{} : constants);
}

Value genConstant(OpBuilder &builder, cudaq::cc::SequenceType vecTy, void *p,
                  ModuleOp substMod, llvm::DataLayout &layout,
                  bool hostStructs) {
  if (isSupportedRecursiveSpan(vecTy))
    return genRecursiveSpan(builder, vecTy, p, substMod, layout);
  typedef const char *VectorType[3];
  VectorType *vecPtr = static_cast<VectorType *>(p);
  auto delta = (*vecPtr)[1] - (*vecPtr)[0];
  if (!delta)
    return {};
  auto eleTy = vecTy.getElementType();
  auto elePtrTy = cudaq::cc::PointerType::get(eleTy);
  auto eleSize = getHostSideElementSize(eleTy, layout, substMod, hostStructs);

  assert(eleSize && "element must have a size");
  auto loc = builder.getUnknownLoc();
  std::int32_t vecSize = delta / eleSize;
  auto eleArrTy =
      cudaq::cc::ArrayType::get(builder.getContext(), eleTy, vecSize);
  auto buffer = cudaq::cc::AllocaOp::create(builder, loc, eleArrTy);
  const char *cursor = (*vecPtr)[0];
  for (std::int32_t i = 0; i < vecSize; ++i) {
    if (Value val = dispatchSubtype(
            builder, eleTy, static_cast<void *>(const_cast<char *>(cursor)),
            substMod, layout, hostStructs)) {
      auto atLoc = cudaq::cc::ComputePtrOp::create(
          builder, loc, elePtrTy, buffer,
          ArrayRef<cudaq::cc::ComputePtrArg>{i});
      cudaq::cc::StoreOp::create(builder, loc, val, atLoc);
    }
    cursor += eleSize;
  }
  auto size = arith::ConstantIntOp::create(builder, loc, vecSize, 64);
  return cudaq::cc::SequenceInitOp::create(builder, loc, vecTy, buffer, size);
}

Value genConstant(OpBuilder &builder, cudaq::cc::StructType strTy, void *p,
                  ModuleOp substMod, llvm::DataLayout &layout,
                  bool hostStructs) {
  if (strTy.getMembers().empty())
    return {};
  Type layoutTy = getLayoutType(strTy, substMod, hostStructs);
  const char *cursor = static_cast<const char *>(p);
  auto loc = builder.getUnknownLoc();
  Value aggie = cudaq::cc::UndefOp::create(builder, loc, strTy);
  for (auto iter : llvm::enumerate(strTy.getMembers())) {
    auto i = iter.index();
    if (Value v = dispatchSubtype(
            builder, iter.value(),
            static_cast<void *>(const_cast<char *>(
                cursor + cudaq::opt::getDataOffset(layout, layoutTy, i))),
            substMod, layout, hostStructs))
      aggie =
          cudaq::cc::InsertValueOp::create(builder, loc, strTy, aggie, v, i);
  }
  return aggie;
}

Value genConstant(OpBuilder &builder, cudaq::cc::CallableType callTy, void *p,
                  ModuleOp substMod, llvm::DataLayout &layout,
                  bool hostStructs) {
  if (!p)
    return {};
  auto loc = builder.getUnknownLoc();
  auto *closure =
      reinterpret_cast<cudaq::runtime::CallableClosureArgument *>(p);
  auto resTy = callTy.getSignature().getResults();
  auto inpTys = callTy.getSignature().getInputs();
  auto closureArgs = closure->getArgs();
  unsigned liftedArity = inpTys.size() + closureArgs.size();
  auto longName = cudaq::runtime::cudaqGenPrefixName + closure->getShortName();
  auto calleeFn = closure->getModule().lookupSymbol<func::FuncOp>(longName);
  assert(calleeFn && "function must be present");
  auto calleeTy = calleeFn.getFunctionType();
  auto calleeInpTys = calleeTy.getInputs();
  bool hasLiftedArgs = closure->getStartLiftedPos().has_value();
  unsigned liftedPos =
      hasLiftedArgs ? *closure->getStartLiftedPos() : inpTys.size();
  assert(liftedPos == inpTys.size() && "formal arity must be equal");
  Value lamb = cudaq::cc::CreateLambdaOp::create(
      builder, loc, callTy, [&](OpBuilder &builder, Location loc) {
        Block *entryBlock = builder.getInsertionBlock();
        SmallVector<Value> args{entryBlock->getArguments().begin(),
                                entryBlock->getArguments().end()};
        if (hasLiftedArgs) {
          for (unsigned i = liftedPos, j = 0; i < liftedArity; ++i, ++j) {
            Value v = dispatchSubtype(builder, calleeInpTys[i], closureArgs[j],
                                      substMod, layout, hostStructs);
            assert(v && "lifted argument must be handled");
            args.push_back(v);
          }
        }
        auto result = func::CallOp::create(builder, loc, resTy, longName, args);
        cudaq::cc::ReturnOp::create(builder, loc, result.getResults());
      });
  auto decl = substMod.lookupSymbol<func::FuncOp>(longName);
  if (!decl) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(substMod.getBody());
    auto fd = func::FuncOp::create(builder, loc, longName, calleeTy);
    fd.setPrivate();
  }
  return lamb;
}

Value genConstant(OpBuilder &builder, cudaq::cc::ArrayType arrTy, void *p,
                  ModuleOp substMod, llvm::DataLayout &layout,
                  bool hostStructs) {
  if (arrTy.isUnknownSize())
    return {};
  auto eleTy = arrTy.getElementType();
  auto loc = builder.getUnknownLoc();
  auto eleSize = cudaq::opt::getDataSize(
      layout, getLayoutType(eleTy, substMod, hostStructs));
  Value aggie = cudaq::cc::UndefOp::create(builder, loc, arrTy);
  std::size_t arrSize = arrTy.getSize();
  const char *cursor = static_cast<const char *>(p);
  for (std::size_t i = 0; i < arrSize; ++i) {
    if (Value v = dispatchSubtype(
            builder, eleTy, static_cast<void *>(const_cast<char *>(cursor)),
            substMod, layout, hostStructs))
      aggie =
          cudaq::cc::InsertValueOp::create(builder, loc, arrTy, aggie, v, i);
    cursor += eleSize;
  }
  return aggie;
}

Value genConstant(OpBuilder &builder, cudaq::cc::IndirectCallableType indCallTy,
                  void *p, ModuleOp substMod, llvm::DataLayout &layout) {
  auto key = cudaq::registry::getLinkableKernelKey(p);
  auto *name = cudaq::registry::getLinkableKernelNameOrNull(key);
  if (!name)
    return {};
  auto code = cudaq::get_quake_by_name(name, /*throwException=*/false);
  auto *ctx = builder.getContext();
  auto fromModule = parseSourceString<ModuleOp>(code, ctx);
  OpBuilder cloneBuilder(ctx);
  cloneBuilder.setInsertionPointToStart(substMod.getBody());
  for (auto &i : *fromModule->getBody()) {
    auto s = dyn_cast_if_present<SymbolOpInterface>(i);
    if (!s || substMod.lookupSymbol(s.getNameAttr()))
      continue;
    auto clone = cloneBuilder.clone(i);
    cast<SymbolOpInterface>(clone).setPrivate();
  }
  auto loc = builder.getUnknownLoc();
  auto func = func::ConstantOp::create(
      builder, loc, indCallTy.getSignature(),
      std::string{cudaq::runtime::cudaqGenPrefixName} + name);
  return cudaq::cc::CastOp::create(builder, loc, indCallTy, func);
}

//===----------------------------------------------------------------------===//

cudaq_internal::compiler::ArgumentConverter::ArgumentConverter(
    StringRef kernelName, ModuleOp sourceModule)
    : sourceModule(sourceModule), kernelName(kernelName) {}

void cudaq_internal::compiler::ArgumentConverter::gen(
    std::span<void *const> arguments) {
  gen(kernelName, sourceModule, arguments);
}

void cudaq_internal::compiler::ArgumentConverter::gen(
    StringRef kernelName, ModuleOp sourceModule,
    std::span<void *const> arguments) {
  auto *ctx = sourceModule.getContext();
  OpBuilder builder(ctx);
  ModuleOp substModule =
      mlir::ModuleOp::create(builder, builder.getUnknownLoc());
  auto *kernelInfo = addKernelInfo(kernelName, substModule);

  // Find the kernel in the module.
  auto fun = sourceModule.lookupSymbol<func::FuncOp>(
      cudaq::runtime::cudaqGenPrefixName + kernelName.str());
  if (!fun)
    throw std::runtime_error("missing fun in argument conversion: " +
                             kernelName.str());

  // Look up the kernel's type signature.
  FunctionType fromFuncTy = fun.getFunctionType();
  for (auto iter :
       llvm::enumerate(llvm::zip(fromFuncTy.getInputs(), arguments))) {
    void *argPtr = std::get<1>(iter.value());
    if (!argPtr)
      continue;
    Type argTy = std::get<0>(iter.value());
    unsigned i = iter.index();
    auto buildSubst = [&, i = i]<typename... Ts>(Ts &&...ts) {
      builder.setInsertionPointToEnd(substModule.getBody());
      auto loc = builder.getUnknownLoc();
      auto result = cudaq::cc::ArgumentSubstitutionOp::create(builder, loc, i);
      auto *block = new Block();
      result.getBody().push_back(block);
      builder.setInsertionPointToEnd(block);
      [[maybe_unused]] auto val = genConstant(builder, std::forward<Ts>(ts)...);
      return result;
    };

    StringRef dataLayoutSpec = "";
    if (auto attr = sourceModule->getAttr(
            cudaq::opt::factory::targetDataLayoutAttrName))
      dataLayoutSpec = cast<StringAttr>(attr);
    llvm::DataLayout dataLayout{dataLayoutSpec};

    auto subst =
        TypeSwitch<Type, cudaq::cc::ArgumentSubstitutionOp>(argTy)
            .Case([&](IntegerType intTy) -> cudaq::cc::ArgumentSubstitutionOp {
              auto width = intTy.getIntOrFloatBitWidth();
              switch (width) {
              case 1:
                return buildSubst(*static_cast<bool *>(argPtr));
              case 8:
                return buildSubst(*static_cast<char *>(argPtr));
              case 16:
                return buildSubst(*static_cast<std::int16_t *>(argPtr));
              case 32:
                return buildSubst(*static_cast<std::int32_t *>(argPtr));
              case 64:
                return buildSubst(*static_cast<std::int64_t *>(argPtr));
              default:
                throw std::runtime_error("unsupported integer width " +
                                         std::to_string(width));
              }
            })
            .Case([&](Float32Type fltTy) {
              return buildSubst(*static_cast<float *>(argPtr));
            })
            .Case([&](Float64Type fltTy) {
              return buildSubst(*static_cast<double *>(argPtr));
            })
            .Case([&](FloatType fltTy) {
              assert(fltTy.getIntOrFloatBitWidth() > 64);
              return buildSubst(fltTy, static_cast<long double *>(argPtr));
            })
            .Case([&](ComplexType cmplxTy)
                      -> cudaq::cc::ArgumentSubstitutionOp {
              if (cmplxTy.getElementType() == Float32Type::get(ctx))
                return buildSubst(*static_cast<std::complex<float> *>(argPtr));
              if (cmplxTy.getElementType() == Float64Type::get(ctx))
                return buildSubst(*static_cast<std::complex<double> *>(argPtr));
              return {};
            })
            .Case([&](cudaq::cc::CharspanType strTy) {
              return buildSubst(static_cast<cudaq::pauli_word *>(argPtr)->str(),
                                substModule);
            })
            .Case([&](cudaq::cc::PointerType ptrTy)
                      -> cudaq::cc::ArgumentSubstitutionOp {
              if (ptrTy.getElementType() == cudaq::quake::StateType::get(ctx))
                return buildSubst(static_cast<const cudaq::state *>(argPtr),
                                  dataLayout, kernelName, substModule, *this);
              return {};
            })
            .Case([&](cudaq::cc::SequenceType ty) {
              if (hostBoolVectors && holdsBoolVector(ty))
                return buildSubst(ty, HostBoolVector{argPtr});
              return buildSubst(ty, argPtr, substModule, dataLayout,
                                hostStructs);
            })
            .Case([&](cudaq::cc::StructType ty) {
              return buildSubst(ty, argPtr, substModule, dataLayout,
                                hostStructs);
            })
            .Case([&](cudaq::cc::ArrayType ty) {
              return buildSubst(ty, argPtr, substModule, dataLayout,
                                hostStructs);
            })
            .Case([&](cudaq::cc::IndirectCallableType ty) {
              return buildSubst(ty, argPtr, substModule, dataLayout);
            })
            .Case([&](cudaq::cc::CallableType ty) {
              return buildSubst(ty, argPtr, substModule, dataLayout,
                                hostStructs);
            })
            .Default({});
    if (subst)
      kernelInfo->getSubstitutions().emplace_back(std::move(subst));
  }
}

void cudaq_internal::compiler::ArgumentConverter::gen(
    std::span<void *const> arguments,
    const std::unordered_set<unsigned> &exclusions) {
  std::vector<void *> partialArgs;
  for (auto iter : llvm::enumerate(arguments)) {
    if (exclusions.contains(iter.index())) {
      partialArgs.push_back(nullptr);
      continue;
    }
    partialArgs.push_back(iter.value());
  }
  gen(partialArgs);
}

void cudaq_internal::compiler::ArgumentConverter::gen_drop_front(
    std::span<void *const> arguments, unsigned numDrop) {
  // If we're dropping all the arguments, we're done.
  if (numDrop >= arguments.size())
    return;
  std::vector<void *> partialArgs;
  int drop = numDrop;
  for (void *arg : arguments) {
    if (drop > 0) {
      drop--;
      partialArgs.push_back(nullptr);
      continue;
    }
    partialArgs.push_back(arg);
  }
  gen(partialArgs);
}

bool cudaq_internal::compiler::mergeAllCallableClosures(
    ModuleOp intoModule, const std::string &shortName,
    std::span<void *const> rawArgs, std::optional<unsigned> betaRedux) {
  if (rawArgs.empty())
    return false;
  auto fullName = cudaq::runtime::cudaqGenPrefixName + shortName;
  auto entryPoint = intoModule.lookupSymbol<func::FuncOp>(fullName);
  if (!entryPoint)
    throw std::runtime_error("entry point for " + shortName +
                             " was not found in the module");

  auto entryPointTy = entryPoint.getFunctionType();
  auto arity = entryPointTy.getInputs().size();
  auto coarity = entryPointTy.getResults().size();
  // rawArgs may have a "bonus" argument for the result value(s).
  if (!betaRedux && (arity + coarity != rawArgs.size()))
    throw std::runtime_error("arity of kernel " + shortName + " (" +
                             std::to_string(arity) +
                             ") does not match number of arguments provided (" +
                             std::to_string(rawArgs.size()) + ")");

  // Scan the type signature and arguments. Determine if the type signature
  // has any Callables and if the raw arguments have any `nullptr`s. If there
  // are no Callable arguments, we have nothing to do. Otherwise, if we don't
  // have a CallableClosureArgument for each Callable argument, then we can't
  // generally proceed because the Callable is unknowable at this point. The
  // exception is if the argument is never used in the kernel.
  bool hasCallableArg = false;
  unsigned offset = betaRedux ? *betaRedux : 0;
  for (auto [i, ty] :
       llvm::enumerate(entryPointTy.getInputs().drop_front(offset))) {
    if (isa<cudaq::cc::CallableType>(ty)) {
      hasCallableArg = true;
      if (!rawArgs[i]) {
        Value arg = entryPoint.getBody().front().getArgument(i);
        if (!arg.getUsers().empty()) {
          throw std::runtime_error("argument " + std::to_string(i) +
                                   " of kernel " + shortName +
                                   " is a used callable, but no closure was "
                                   "provided. The runtime cannot proceed.");
        }
      }
    }
  }
  if (!hasCallableArg)
    return false;

  // OK, everything looks good, so let's merge the modules. This *only* merges
  // modules. The closure argument substitutions are generated by the argument
  // converter above.
  for (auto [i, ty] :
       llvm::enumerate(entryPointTy.getInputs().drop_front(offset))) {
    if (isa<cudaq::cc::CallableType>(ty)) {
      auto &closure =
          *reinterpret_cast<cudaq::runtime::CallableClosureArgument *>(
              rawArgs[i]);
      auto dup = intoModule.lookupSymbol<func::FuncOp>(
          cudaq::runtime::cudaqGenPrefixName + closure.getShortName());
      if (dup) {
        // Skip the merge, if it was already performed.
        if (!dup.getBody().empty())
          continue;
        // But erase any declaration so we can merge the definition cleanly.
        dup.erase();
      }
      cudaq::opt::factory::mergeModules(intoModule, closure.getModule());
      // recursive step.
      [[maybe_unused]] bool mergeResult = mergeAllCallableClosures(
          intoModule, closure.getShortName(), closure.getArgs(),
          closure.getStartLiftedPos());
    }
  }
  return true;
}

bool cudaq_internal::compiler::retainCallableArguments(
    std::span<void *const> &rawArgs, std::vector<void *> &closureArgs,
    mlir::func::FuncOp funcOp) {
  bool isFullySpecialized = true;

  FunctionType fromFuncTy = funcOp.getFunctionType();
  closureArgs = std::vector(rawArgs.begin(), rawArgs.end());
  for (auto [i, ty] : llvm::enumerate(fromFuncTy.getInputs())) {
    if (!isa<cudaq::cc::CallableType>(ty)) {
      isFullySpecialized = false;
      closureArgs[i] = nullptr;
    }
  }
  rawArgs = closureArgs;
  return isFullySpecialized;
}
