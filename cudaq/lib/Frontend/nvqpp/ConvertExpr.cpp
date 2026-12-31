/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/Frontend/nvqpp/ASTBridge.h"
#include "cudaq/Frontend/nvqpp/QisBuilder.h"
#include "cudaq/Optimizer/Builder/CompilerNames.h"
#include "cudaq/Optimizer/Builder/Intrinsics.h"
#include "cudaq/Optimizer/Builder/Marshal.h"
#include "cudaq/Optimizer/Dialect/QEC/QECOps.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#define DEBUG_TYPE "lower-ast-expr"

using namespace mlir;

// Get the result type if \p ty is a function type or just return \p ty.
static Type getResultType(Type ty) {
  assert(ty && "Type cannot be null");
  if (auto funcTy = dyn_cast<FunctionType>(ty)) {
    assert(funcTy.getNumResults() == 1);
    return funcTy.getResult(0);
  }
  return ty;
}

// Same intent as `isInNamespace`, but only matches when the immediate
// enclosing namespace is `nsName`. `isInNamespace` drills through nested
// namespaces, so it would silently "hijack" a user-defined
// `cudaq::qec::detector` or `cudaq::foo::detector` that happens to
// share a name with a bridge-intercepted call.
static bool isInDirectNamespace(const clang::Decl *x, StringRef nsName) {
  assert(x && "decl is null");
  auto *ctx = x->getDeclContext();
  // Walk past transparent contexts (linkage specs, etc.) but not through
  // regular namespaces.
  while (ctx && ctx->isTransparentContext())
    ctx = ctx->getParent();
  if (auto *ns = dyn_cast_or_null<clang::NamespaceDecl>(ctx))
    if (const auto *ident = ns->getIdentifier())
      return ident->getName() == nsName;
  return false;
}

// Operands of `&&`, `||`, and `?:` lower into the orphan regions that
// `cc::IfOp::create`'s region-builder lambdas populate before the op is
// attached to its parent block. A function-rooted `mlir::DominanceInfo` cannot
// see ops in that subtree, so the unbound-handle check needs a structural
// ancestor walk instead. Return true iff the store's block lexically dominates
// the load's insertion point, treating yet-unattached parent regions as
// post-store by construction (the bridge always emits the store at the outer
// level before opening the inner `cc.if`).
static bool storeDominatesLoad(cudaq::cc::StoreOp store,
                               cudaq::cc::LoadOp load) {
  Block *storeBlock = store.getOperation()->getBlock();
  if (!storeBlock)
    return false;
  Operation *anchor = load.getOperation();
  while (anchor && anchor->getBlock() != storeBlock) {
    Block *anchorBlock = anchor->getBlock();
    if (!anchorBlock)
      return false;
    anchor = anchorBlock->getParentOp();
    if (!anchor)
      return true;
  }
  if (!anchor)
    return false;
  return anchor == store.getOperation() ||
         store.getOperation()->isBeforeInBlock(anchor);
}

// Follow a pointer back to the `cc.alloca` that owns its storage.  Returns null
// if the chain does not bottom out at a local alloca (e.g. a function argument
// or heap pointer).
static cudaq::cc::AllocaOp getOwningAlloca(Value ptr) {
  while (true) {
    if (auto cp = ptr.getDefiningOp<cudaq::cc::ComputePtrOp>()) {
      ptr = cp.getBase();
      continue;
    }
    if (auto cs = ptr.getDefiningOp<cudaq::cc::CastOp>()) {
      ptr = cs.getValue();
      continue;
    }
    break;
  }
  return ptr.getDefiningOp<cudaq::cc::AllocaOp>();
}

// True if any `cc.store` into `alloca` satisfies `pred`. The bridge addresses a
// slot's storage with a single indexing/retyping step before the store, so it
// suffices to check stores directly on the alloca plus stores one hop away
// through a `cc.compute_ptr` / `cc.cast` of it (e.g. brace-init writes elem 0
// via a decay `cc.cast` and elem 1 via a `cc.compute_ptr`).
static bool anyStoreInto(cudaq::cc::AllocaOp alloca,
                         function_ref<bool(cudaq::cc::StoreOp)> pred) {
  for (Operation *allocaUser : alloca->getUsers()) {
    if (auto store = dyn_cast<cudaq::cc::StoreOp>(allocaUser)) {
      if (pred(store))
        return true;
      continue;
    }
    if (isa<cudaq::cc::ComputePtrOp, cudaq::cc::CastOp>(allocaUser))
      for (Operation *uu : allocaUser->getUsers())
        if (auto store = dyn_cast<cudaq::cc::StoreOp>(uu))
          if (store.getPtrvalue() == allocaUser->getResult(0) && pred(store))
            return true;
  }
  return false;
}

// Walks the use-def chain back to the originating `mz`/`mx`/`my` so the bridge
// can statically diagnose `bool b = h;` when `h` was default-constructed.
//
// On the scalar-handle alloca path, every store reaching the alloca must
// dominate the load (`storeDominatesLoad`); the aggregate / array path stays
// coarse because per-element/per-member tracking would need reasoning about
// SSA `cc.compute_ptr` indices, deferred to a follow-up
// (NVIDIA/cuda-quantum#4479). Recursive because the source of a binding store
// may itself be the result of another load through copy/move stores between
// local allocas. The `visited` set prevents cycles when handles flow through
// multiple allocas.
static bool isBoundHandle(Value v, SmallPtrSetImpl<Value> &visited) {
  if (!visited.insert(v).second)
    return false;
  if (v.getDefiningOp<cudaq::quake::MeasurementInterface>())
    return true;
  auto load = v.getDefiningOp<cudaq::cc::LoadOp>();
  if (!load)
    return true;
  Value ptr = load.getPtrvalue();
  auto alloca = getOwningAlloca(ptr);
  if (!alloca)
    return true;
  auto eleTy = alloca.getElementType();
  bool isScalarHandleAlloca = isa<cudaq::quake::MeasureType>(eleTy);
  if (!isScalarHandleAlloca && !cudaq::cc::containsMeasureType(eleTy))
    return true;
  // Bound iff at least one store reaches this alloca with a value that is
  // itself bound.
  auto checkStore = [&](cudaq::cc::StoreOp store) {
    if (!isScalarHandleAlloca)
      return true;
    if (!storeDominatesLoad(store, load))
      return false;
    return isBoundHandle(store.getValue(), visited);
  };
  if (anyStoreInto(alloca, checkStore))
    return true;
  return false;
}

/// Convert a name, value pair into a symbol name allocated in `allocator`.
static StringRef createQubitSymbolTableName(StringRef qregName, Value idxVal,
                                            llvm::BumpPtrAllocator &allocator) {
  std::string name;
  if (auto idxIntVal = idxVal.getDefiningOp<arith::ConstantIntOp>())
    name = qregName.str() + "%" + std::to_string(idxIntVal.value());
  else if (auto idxIdxVal = idxVal.getDefiningOp<arith::ConstantIndexOp>())
    name = qregName.str() + "%" + std::to_string(idxIdxVal.value());
  else {
    // idxVal is a general value, like a loop idx
    std::stringstream ss;
    ss << qregName.str() << "%" << idxVal.getAsOpaquePointer();
    name = ss.str();
  }

  // move `name` to heap memory allocated by the allocator
  char *namePtr = allocator.Allocate<char>(name.size());
  std::memcpy(namePtr, name.data(), name.size());
  return StringRef(namePtr, name.size());
}

/// Helper to get the declaration of a decl-ref expression.
/// Precondition: \p expr must be a pointer to a DeclRefExpr.
static clang::NamedDecl *getNamedDecl(clang::Expr *expr) {
  auto *call = cast<clang::DeclRefExpr>(expr);
  return call->getDecl()->getUnderlyingDecl();
}

static std::pair<SmallVector<Value>, SmallVector<Value>>
maybeUnpackOperands(OpBuilder &builder, Location loc, ValueRange operands,
                    bool isControl = false, size_t targetCount = 1) {
  // If this is not a controlled op, then we just keep all operands as targets.
  if (!isControl)
    return std::make_pair(operands, SmallVector<Value>{});

  if (operands.size() > 1)
    return std::make_pair(SmallVector<Value>{operands.take_back(targetCount)},
                          SmallVector<Value>{operands.drop_back(targetCount)});

  SmallVector<Value> targets = operands.take_back(targetCount);
  Value last_target = operands.back();

  if (isa<cudaq::quake::VeqType>(last_target.getType())) {
    // Split the vector. Last `targetCount` are targets, front `N-targetCount`
    // are controls.
    auto vecSize = cudaq::quake::VeqSizeOp::create(
        builder, loc, builder.getIntegerType(64), targets);
    auto size =
        cudaq::cc::CastOp::create(builder, loc, builder.getI64Type(), vecSize,
                                  cudaq::cc::CastOpMode::Unsigned);

    auto numTargets = arith::ConstantIntOp::create(
        builder, loc, builder.getI64Type(), targetCount);
    auto offset = arith::SubIOp::create(builder, loc, size, numTargets);
    auto zero =
        arith::ConstantIntOp::create(builder, loc, builder.getI64Type(), 0);
    auto last = arith::SubIOp::create(builder, loc, offset, numTargets);
    // The canonicalizer will compute a constant size, if possible.
    auto unsizedVeqTy = cudaq::quake::VeqType::getUnsized(builder.getContext());

    // Get the subvector of all targets
    Value targetSubveq = cudaq::quake::SubVeqOp::create(
        builder, loc, unsizedVeqTy, last_target, zero, offset);
    // Get the subvector of all qubits excluding the last one: controls.
    Value ctrlSubveq = cudaq::quake::SubVeqOp::create(
        builder, loc, unsizedVeqTy, last_target, zero, last);
    return std::make_pair(SmallVector<Value>{targetSubveq},
                          SmallVector<Value>{ctrlSubveq});
  }
  return std::make_pair(targets, SmallVector<Value>{});
}

namespace {
// Type used to specialize the buildOp function. This extends the cases below by
// prefixing a single parameter value to the list of arguments for cases 1
// and 2. A Param does not have a case 3 defined.
class Param {};
} // namespace

/// Create a negated controls attribute from a range of controls, \p ctrls, and
/// a list of which ones should be negated, \p negations.
static DenseBoolArrayAttr
negatedControlsAttribute(MLIRContext *ctx, ValueRange ctrls,
                         SmallVector<Value> &negations) {
  if (negations.empty())
    return {};
  SmallVector<bool> negatedControls(ctrls.size());
  for (auto v : llvm::enumerate(ctrls))
    negatedControls[v.index()] = std::find(negations.begin(), negations.end(),
                                           v.value()) != negations.end();
  auto boolVecAttr = DenseBoolArrayAttr::get(ctx, negatedControls);
  negations.clear();
  return {boolVecAttr};
}

// There are three basic overloads of the "single target" CUDA-Q ops.
//
// 1. op(qubit...)
//    This form takes the last qubit as the target and all qubits to
//    the left as controls.
// 2. op(qurange, qubit)
//    Similar to above except the control qubits are packed in a
//    range container.
// 3. op(qurange)
//    This is not like the other 2. This is syntactic sugar for
//    invoking the op elementally across the entire range container.
//    There are no controls.
//
// In the future, it may be decided to add more overloads to this family (e.g.,
// adding controls to case 3).
template <typename A, typename P = void>
bool buildOp(OpBuilder &builder, Location loc, ValueRange operands,
             SmallVector<Value> &negations,
             function_ref<void()> reportNegateError, bool isAdjoint = false,
             bool isControl = false, size_t paramCount = 1) {
  if constexpr (std::is_same_v<P, Param>) {
    assert(operands.size() >= 2 && "must be at least 2 operands");
    auto params = operands.take_front(paramCount);
    auto [target, ctrls] = maybeUnpackOperands(
        builder, loc, operands.drop_front(paramCount), isControl);
    for (auto v : target)
      if (std::find(negations.begin(), negations.end(), v) != negations.end())
        reportNegateError();
    auto negs =
        negatedControlsAttribute(builder.getContext(), ctrls, negations);
    if (ctrls.empty())
      for (auto t : target)
        A::create(builder, loc, isAdjoint, params, ctrls, t, negs);
    else {
      assert(target.size() == 1 &&
             "can only have a single target with control qubits.");
      A::create(builder, loc, isAdjoint, params, ctrls, target, negs);
    }
  } else {
    assert(operands.size() >= 1 && "must be at least 1 operand");
    if ((operands.size() == 1) &&
        isa<cudaq::quake::VeqType>(operands[0].getType())) {
      auto target = operands[0];
      if (!negations.empty())
        reportNegateError();
      Type i64Ty = builder.getI64Type();
      auto size = cudaq::quake::VeqSizeOp::create(
          builder, loc, builder.getIntegerType(64), target);
      Value rank = cudaq::cc::CastOp::create(builder, loc, i64Ty, size,
                                             cudaq::cc::CastOpMode::Unsigned);
      auto bodyBuilder = [&](OpBuilder &builder, Location loc, Region &,
                             Block &block) {
        Value ref = cudaq::quake::ExtractRefOp::create(builder, loc, target,
                                                       block.getArgument(0));
        A::create(builder, loc, ValueRange(), ref);
      };
      cudaq::opt::factory::createInvariantLoop(builder, loc, rank, bodyBuilder);
    } else {
      auto [target, ctrls] =
          maybeUnpackOperands(builder, loc, operands, isControl);
      for (auto v : target)
        if (std::find(negations.begin(), negations.end(), v) != negations.end())
          reportNegateError();
      auto negs =
          negatedControlsAttribute(builder.getContext(), ctrls, negations);
      if (ctrls.empty())
        // May have multiple targets, but no controls, op(q, r, s, ...)
        for (auto t : target)
          A::create(builder, loc, isAdjoint, ValueRange(), ValueRange(), t,
                    negs);
      else {
        assert(target.size() == 1 &&
               "can only have a single target with control qubits.");
        A::create(builder, loc, isAdjoint, ValueRange(), ctrls, target, negs);
      }
    }
  }
  return true;
}

static Value getConstantInt(OpBuilder &builder, Location loc,
                            const std::uint64_t value, const int bitwidth) {
  return arith::ConstantIntOp::create(builder, loc,
                                      builder.getIntegerType(bitwidth), value);
}

static Value getConstantInt(OpBuilder &builder, Location loc,
                            const std::uint64_t value, Type intTy) {
  assert(isa<IntegerType>(intTy));
  return arith::ConstantIntOp::create(builder, loc, intTy, value);
}

template <auto KindConst, typename T,
          typename = std::enable_if_t<std::is_same_v<decltype(KindConst), T>>>
bool isOperatorKind(T kindValue) {
  return kindValue == KindConst;
}

/// Is \p kind the `operator[]` function?
static bool isSubscriptOperator(clang::OverloadedOperatorKind kind) {
  return isOperatorKind<clang::OverloadedOperatorKind::OO_Subscript>(kind);
}

/// Is \p kind the `operator==` function?
static bool isCompareEqualOperator(clang::OverloadedOperatorKind kind) {
  return isOperatorKind<clang::OverloadedOperatorKind::OO_EqualEqual>(kind);
}

/// Is \p kind the `operator=` function?
static bool isAssignmentOperator(clang::OverloadedOperatorKind kind) {
  return isOperatorKind<clang::OverloadedOperatorKind::OO_Equal>(kind);
}

/// Is \p kind the `operator!` function?
static bool isExclaimOperator(clang::OverloadedOperatorKind kind) {
  return isOperatorKind<clang::OverloadedOperatorKind::OO_Exclaim>(kind);
}

// Perform the standard type coercions when the syntactic expression from the
// AST has arguments of different types.
static void castToSameType(OpBuilder builder, Location loc,
                           const clang::Type *lhsType, Value &lhs,
                           const clang::Type *rhsType, Value &rhs) {
  if (lhsType == rhsType)
    return;
  auto lhsTy = lhs.getType();
  auto rhsTy = rhs.getType();
  if (lhsTy == rhsTy)
    return;
  if (isa<ComplexType>(lhsTy) || isa<ComplexType>(rhsTy)) {
    auto widenComplex = [&](const clang::Type *lEleTy,
                            const clang::Type *rEleTy) {
      Value lre = complex::ReOp::create(builder, loc, lhs);
      Value lim = complex::ImOp::create(builder, loc, lhs);
      Value rre = complex::ReOp::create(builder, loc, rhs);
      Value rim = complex::ImOp::create(builder, loc, rhs);
      castToSameType(builder, loc, lEleTy, lre, rEleTy, rre);
      castToSameType(builder, loc, lEleTy, lim, rEleTy, rim);
      auto cmplxTy = ComplexType::get(lre.getType());
      lhs = complex::CreateOp::create(builder, loc, cmplxTy, lre, lim);
      rhs = complex::CreateOp::create(builder, loc, cmplxTy, rre, rim);
    };
    auto promoteToComplex = [&](const clang::Type *cmplxTy, Value cmplx,
                                const clang::Type *otherTy, Value &other) {
      Value dummy = complex::ReOp::create(builder, loc, cmplx);
      Value otherDummy = other;
      castToSameType(builder, loc, cmplxTy, dummy, otherTy, otherDummy);
      auto newTy = ComplexType::get(dummy.getType());
      Value zero = arith::getZeroConstant(builder, loc, dummy.getType());
      other = complex::CreateOp::create(builder, loc, newTy, otherDummy, zero);
    };
    if (isa<ComplexType>(lhsTy) && isa<ComplexType>(rhsTy)) {
      widenComplex(
          cast<clang::ComplexType>(lhsType)->getElementType().getTypePtr(),
          cast<clang::ComplexType>(rhsType)->getElementType().getTypePtr());
      return;
    }
    if (isa<ComplexType>(lhsTy)) {
      promoteToComplex(
          cast<clang::ComplexType>(lhsType)->getElementType().getTypePtr(), lhs,
          rhsType, rhs);
      return;
    }
    promoteToComplex(
        cast<clang::ComplexType>(rhsType)->getElementType().getTypePtr(), rhs,
        lhsType, lhs);
    return;
  }
  if (isa<IntegerType>(lhsTy) && isa<IntegerType>(rhsTy)) {
    if (lhsTy.getIntOrFloatBitWidth() < rhsTy.getIntOrFloatBitWidth()) {
      auto mode = (lhsType && lhsType->isUnsignedIntegerOrEnumerationType())
                      ? cudaq::cc::CastOpMode::Unsigned
                      : cudaq::cc::CastOpMode::Signed;
      lhs = cudaq::cc::CastOp::create(builder, loc, rhs.getType(), lhs, mode);
      return;
    }
    auto mode = (rhsType && rhsType->isUnsignedIntegerOrEnumerationType())
                    ? cudaq::cc::CastOpMode::Unsigned
                    : cudaq::cc::CastOpMode::Signed;
    rhs = cudaq::cc::CastOp::create(builder, loc, lhs.getType(), rhs, mode);
    return;
  }
  if (isa<FloatType>(lhsTy) && isa<FloatType>(rhsTy)) {
    if (lhsTy.getIntOrFloatBitWidth() < rhsTy.getIntOrFloatBitWidth()) {
      lhs = cudaq::cc::CastOp::create(builder, loc, rhs.getType(), lhs);
      return;
    }
    rhs = cudaq::cc::CastOp::create(builder, loc, lhs.getType(), rhs);
    return;
  }
  if (isa<FloatType>(lhsTy) && isa<IntegerType>(rhsTy)) {
    auto mode = (rhsType && rhsType->isUnsignedIntegerOrEnumerationType())
                    ? cudaq::cc::CastOpMode::Unsigned
                    : cudaq::cc::CastOpMode::Signed;
    rhs = cudaq::cc::CastOp::create(builder, loc, lhs.getType(), rhs, mode);
    return;
  }
  if (isa<IntegerType>(lhsTy) && isa<FloatType>(rhsTy)) {
    auto mode = (lhsType && lhsType->isUnsignedIntegerOrEnumerationType())
                    ? cudaq::cc::CastOpMode::Unsigned
                    : cudaq::cc::CastOpMode::Signed;
    lhs = cudaq::cc::CastOp::create(builder, loc, rhs.getType(), lhs, mode);
    return;
  }
  TODO_loc(loc, "conversion of operands in binary expression");
}

static clang::CXXRecordDecl *
classDeclFromTemplateArgument(clang::FunctionDecl &func,
                              std::size_t argumentPosition,
                              clang::ASTContext &astContext) {
  if (auto *paramDecl = func.getParamDecl(argumentPosition))
    if (auto *defn = paramDecl->getDefinition(astContext)) {
      // Check `auto &&` case.
      if (auto *rvalueRefTy = dyn_cast<clang::RValueReferenceType>(
              defn->getType().getTypePtr()))
        if (auto *substTmpl = dyn_cast<clang::SubstTemplateTypeParmType>(
                rvalueRefTy->getPointeeType().getTypePtr())) {
          auto qualTy = substTmpl->getReplacementType();
          return qualTy.getTypePtr()->getAsCXXRecordDecl();
        }
      // Check `class-name &` case.
      if (auto *lvalueRefTy = dyn_cast<clang::LValueReferenceType>(
              defn->getType().getTypePtr()))
        return lvalueRefTy->getPointeeType().getTypePtr()->getAsCXXRecordDecl();
    }
  return nullptr;
}

static bool isSequenceType(clang::QualType type) {
  const auto canonicalType = type.getCanonicalType();
  const auto *recordDecl = canonicalType.getTypePtr()->getAsCXXRecordDecl();
  return recordDecl && recordDecl->getName() == "vector" &&
         cudaq::isInNamespace(recordDecl, "std");
}

static const clang::FunctionProtoType *
functionProtoTypeFromDeviceCallTarget(clang::QualType type) {
  auto canonicalType = type.getCanonicalType();
  if (auto *pointerType = canonicalType->getAs<clang::PointerType>())
    canonicalType = pointerType->getPointeeType().getCanonicalType();
  if (auto *referenceType = canonicalType->getAs<clang::ReferenceType>())
    canonicalType = referenceType->getPointeeType().getCanonicalType();
  return canonicalType->getAs<clang::FunctionProtoType>();
}

static DenseI64ArrayAttr
buildByRefVecArgIndicesAttr(OpBuilder &builder, clang::CallExpr *call,
                            std::size_t targetArgIndex) {
  const auto *prototype = functionProtoTypeFromDeviceCallTarget(
      call->getArg(targetArgIndex)->IgnoreParenImpCasts()->getType());
  if (!prototype)
    return {};

  SmallVector<std::int64_t> indices;
  for (unsigned i = 0, e = prototype->getNumParams(); i < e; ++i) {
    const auto paramType = prototype->getParamType(i);
    const auto *refType = paramType->getAs<clang::LValueReferenceType>();
    if (!refType)
      continue;

    const clang::QualType pointeeType = refType->getPointeeType();
    if (pointeeType.isConstQualified() || !isSequenceType(pointeeType))
      continue;

    indices.push_back(i);
  }

  if (indices.empty())
    return {};
  return builder.getDenseI64ArrayAttr(indices);
}

/// Is this type name one of the `cudaq` types that map to a VeqType?
static bool isCudaQType(StringRef tn) {
  return tn == "qreg" || tn == "qspan" || tn == "qarray" || tn == "qview" ||
         tn == "qvector";
}

namespace cudaq::detail {
/// Is \p x the `operator()` function?
static bool isCallOperator(clang::CXXOperatorCallExpr *x) {
  return cudaq::isCallOperator(x->getOperator());
}

FunctionType QuakeBridgeVisitor::peelPointerFromFunction(Type ty) {
  if (auto ptrTy = dyn_cast<cudaq::cc::PointerType>(ty))
    ty = ptrTy.getElementType();
  return cast<FunctionType>(ty);
}

QuakeBridgeVisitor::Result
QuakeBridgeVisitor::visit(clang::ArraySubscriptExpr *x, Children &kids) {
  auto loc = toLocation(x->getSourceRange());
  auto operands = childValues(kids);
  if (!operands)
    return std::nullopt;
  auto lhs = (*operands)[0];
  auto rhs = (*operands)[1];
  Type eleTy = [&]() {
    // NB: Check both arguments as expression may be inverted.
    if (auto ptrTy = dyn_cast<cc::PointerType>(lhs.getType()))
      return ptrTy.getElementType();
    return cast<cc::PointerType>(rhs.getType()).getElementType();
  }();
  Type arrEleTy = [&]() {
    // FIXME: The following dyn_cast should never fail.
    if (auto arrTy = dyn_cast<cc::ArrayType>(eleTy))
      return arrTy.getElementType();
    return eleTy;
  }();
  auto elePtrTy = cc::PointerType::get(arrEleTy);
  return value(cc::ComputePtrOp::create(builder, loc, elePtrTy, lhs, rhs));
}

QuakeBridgeVisitor::Result
QuakeBridgeVisitor::visit(clang::FloatingLiteral *x) {
  // The type of a literal is a builtin type.
  auto loc = toLocation(x->getSourceRange());
  auto bltTy = cast<clang::BuiltinType>(x->getType().getTypePtr());
  auto fltTy = cast<FloatType>(builtinTypeToType(bltTy));
  auto fltVal = x->getValue();
  return value(opt::factory::createFloatConstant(loc, builder, fltVal, fltTy));
}

QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::ImaginaryLiteral *x,
                                                     Children &kids) {
  auto loc = toLocation(x->getSourceRange());
  auto *subExpr = x->getSubExpr();
  auto *fltLit = cast<clang::FloatingLiteral>(subExpr);
  auto bltTy = cast<clang::BuiltinType>(fltLit->getType().getTypePtr());
  auto fltTy = cast<FloatType>(builtinTypeToType(bltTy));
  auto cmplxTy = ComplexType::get(fltTy);
  auto operands = childValues(kids);
  if (!operands)
    return std::nullopt;
  auto imag = (*operands)[0];
  auto zero = arith::getZeroConstant(builder, loc, imag.getType());
  return value(complex::CreateOp::create(builder, loc, cmplxTy, zero, imag));
}

QuakeBridgeVisitor::Result
QuakeBridgeVisitor::visit(clang::CXXBoolLiteralExpr *x) {
  auto loc = toLocation(x->getSourceRange());
  auto intTy =
      builtinTypeToType(cast<clang::BuiltinType>(x->getType().getTypePtr()));
  auto intVal = x->getValue();
  return value(getConstantInt(builder, loc, intVal ? 1 : 0, intTy));
}

QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::IntegerLiteral *x) {
  auto loc = toLocation(x->getSourceRange());
  auto intTy =
      builtinTypeToType(cast<clang::BuiltinType>(x->getType().getTypePtr()));
  auto intVal = x->getValue().getLimitedValue();
  return value(getConstantInt(builder, loc, intVal, intTy));
}

QuakeBridgeVisitor::Result
QuakeBridgeVisitor::visit(clang::CharacterLiteral *x) {
  auto loc = toLocation(x->getSourceRange());
  auto intTy =
      builtinTypeToType(cast<clang::BuiltinType>(x->getType().getTypePtr()));
  auto intVal = x->getValue();
  return value(arith::ConstantIntOp::create(builder, loc, intTy, intVal));
}

QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::UnaryOperator *x,
                                                     Children &kids) {
  auto loc = toLocation(x->getSourceRange());
  auto operands = childValues(kids);
  if (!operands)
    return std::nullopt;
  Value operand = (*operands)[0];
  switch (x->getOpcode()) {
  case clang::UnaryOperatorKind::UO_PostInc: {
    auto var = operand;
    auto loaded = cc::LoadOp::create(builder, loc, var);
    auto incremented = arith::AddIOp::create(
        builder, loc, loaded,
        getConstantInt(builder, loc, 1,
                       loaded.getType().getIntOrFloatBitWidth()));
    cc::StoreOp::create(builder, loc, incremented, var);
    return value(loaded);
  }
  case clang::UnaryOperatorKind::UO_PreInc: {
    auto var = operand;
    auto loaded = cc::LoadOp::create(builder, loc, var);
    auto incremented = arith::AddIOp::create(
        builder, loc, loaded,
        getConstantInt(builder, loc, 1,
                       loaded.getType().getIntOrFloatBitWidth()));
    cc::StoreOp::create(builder, loc, incremented, var);
    return value(incremented);
  }
  case clang::UnaryOperatorKind::UO_PostDec: {
    auto var = operand;
    auto loaded = cc::LoadOp::create(builder, loc, var);
    auto decremented = arith::SubIOp::create(
        builder, loc, loaded,
        getConstantInt(builder, loc, 1,
                       loaded.getType().getIntOrFloatBitWidth()));
    cc::StoreOp::create(builder, loc, decremented, var);
    return value(loaded);
  }
  case clang::UnaryOperatorKind::UO_PreDec: {
    auto var = operand;
    auto loaded = cc::LoadOp::create(builder, loc, var);
    auto decremented = arith::SubIOp::create(
        builder, loc, loaded,
        getConstantInt(builder, loc, 1,
                       loaded.getType().getIntOrFloatBitWidth()));
    cc::StoreOp::create(builder, loc, decremented, var);
    return value(decremented);
  }
  case clang::UnaryOperatorKind::UO_LNot: {
    auto var = operand;
    auto zero = arith::ConstantIntOp::create(builder, loc, var.getType(), 0);
    Value unaryNot = arith::CmpIOp::create(builder, loc,
                                           arith::CmpIPredicate::eq, var, zero);
    return value(unaryNot);
  }
  case clang::UnaryOperatorKind::UO_Minus: {
    auto subExpr = operand;
    auto resTy = subExpr.getType();
    if (isa<IntegerType>(resTy))
      return value(arith::MulIOp::create(
          builder, loc, subExpr,
          getConstantInt(builder, loc, -1, resTy.getIntOrFloatBitWidth())));

    if (isa<FloatType>(resTy)) {
      auto neg_one = opt::factory::createFloatConstant(loc, builder, -1.0,
                                                       cast<FloatType>(resTy));
      return value(arith::MulFOp::create(builder, loc, subExpr, neg_one));
    }
    TODO_x(loc, x, mangler, "unknown type for unary minus");
    return fail();
  }
  case clang::UnaryOperatorKind::UO_Deref: {
    // `*p` is an lvalue: the object that is pointed to. The value of the
    // operand is that object's address. The value of the object is loaded by
    // the lvalue-to-rvalue cast, if that is what is needed, and the address is
    // what `(*p)++`, `*p = v`, and a reference to `*p` need.
    auto subExpr = operand;
    if (!isa<cc::PointerType>(subExpr.getType())) {
      TODO_x(loc, x, mangler, "dereference of a value that is not a pointer");
      return fail();
    }
    return value(subExpr);
  }
  case clang::UnaryOperatorKind::UO_AddrOf: {
    auto subExpr = operand;
    assert(isa<cc::PointerType>(subExpr.getType()));
    return value(subExpr);
  }
  case clang::UnaryOperatorKind::UO_Extension: {
    TODO_x(loc, x, mangler, "__extension__ operator");
    return fail();
  }
  case clang::UnaryOperatorKind::UO_Coawait: {
    TODO_x(loc, x, mangler, "co_await operator");
    return fail();
  }
  }
  TODO_x(loc, x, mangler, "unprocessed unary operator");
  return fail();
}

Value QuakeBridgeVisitor::floatingPointCoercion(Location loc, Type toType,
                                                Value value) {
  auto fromType = value.getType();
  if (toType == fromType)
    return value;
  assert(isa<FloatType>(fromType) && isa<FloatType>(toType));
  return cudaq::cc::CastOp::create(builder, loc, toType, value);
}

Value QuakeBridgeVisitor::integerCoercion(Location loc,
                                          const clang::QualType &clangTy,
                                          Type dstTy, Value srcVal) {
  auto fromTy = getResultType(srcVal.getType());
  if (dstTy == fromTy)
    return srcVal;

  assert(isa<IntegerType>(fromTy) && isa<IntegerType>(dstTy));
  if (fromTy.getIntOrFloatBitWidth() < dstTy.getIntOrFloatBitWidth()) {
    auto mode = (clangTy->isUnsignedIntegerOrEnumerationType())
                    ? cudaq::cc::CastOpMode::Unsigned
                    : cudaq::cc::CastOpMode::Signed;
    return cudaq::cc::CastOp::create(builder, loc, dstTy, srcVal, mode);
  }
  assert(fromTy.getIntOrFloatBitWidth() > dstTy.getIntOrFloatBitWidth());
  return cudaq::cc::CastOp::create(builder, loc, dstTy, srcVal);
}

/// Generalized kernel argument morphing. When traversing the AST, the calling
/// context's argument values that have already been created may be similar to
/// but not identical to the callee's signature types. This function deals with
/// adding the glue code to make the call strongly (exactly) type conforming.
SmallVector<Value> QuakeBridgeVisitor::convertKernelArgs(
    Location loc, std::size_t dropFrontNum, const SmallVector<Value> &args,
    ArrayRef<Type> kernelArgTys, clang::CallExpr *x) {
  SmallVector<Value> result;
  if (args.size() - dropFrontNum != kernelArgTys.size()) {
    // The values of the data members of a kernel class are leading arguments
    // of its call operator that a call from another kernel cannot supply.
    reportClangError(x, mangler,
                     "the call does not match the arguments of the kernel; a "
                     "kernel class with data members cannot be called from a "
                     "kernel");
    fail();
    return result;
  }
  for (auto i = dropFrontNum, end = args.size(); i < end; ++i) {
    auto v = args[i];
    auto vTy = v.getType();
    auto kTy = kernelArgTys[i - dropFrontNum];
    if (vTy == kTy) {
      result.push_back(v);
      continue;
    }
    if (auto ptrTy = dyn_cast<cudaq::cc::PointerType>(vTy)) {
      auto eleTy = ptrTy.getElementType();
      if (eleTy == kTy) {
        // Promote pass-by-reference to pass-by-value.
        auto load = cudaq::cc::LoadOp::create(builder, loc, v);
        result.push_back(load);
        continue;
      }

      // We've passed clang++'s semantics checks but the types are distinct.
      if (isa<cudaq::cc::PointerType>(kTy)) {
        result.push_back(cudaq::cc::CastOp::create(builder, loc, kTy, v));
        continue;
      }
      auto load = cudaq::cc::LoadOp::create(builder, loc, v);
      auto loadTy = load.getType();
      Value castTo;
      if (isa<IntegerType>(loadTy) && isa<IntegerType>(kTy)) {
        castTo = integerCoercion(loc, x->getArg(i)->getType(), kTy, load);
      } else if (isa<FloatType>(loadTy) && isa<FloatType>(kTy)) {
        castTo = floatingPointCoercion(loc, kTy, load);
      } else if (isa<FloatType>(loadTy) && isa<IntegerType>(kTy)) {
        TODO_loc(loc, "implicit argument type conversion (fp to integral)");
      } else if (isa<IntegerType>(loadTy) && isa<FloatType>(kTy)) {
        TODO_loc(loc, "implicit argument type conversion (integral to fp)");
      }
      result.push_back(castTo);
      continue;
    }
    if (auto vVecTy = dyn_cast<cudaq::quake::VeqType>(vTy))
      if (auto kVecTy = dyn_cast<cudaq::quake::VeqType>(kTy)) {
        // Both are Veq but the Veq are not identical. If the callee has a
        // dynamic size, we can relax the size from the calling context.
        if (vVecTy.hasSpecifiedSize() && !kVecTy.hasSpecifiedSize()) {
          auto relax =
              cudaq::quake::RelaxSizeOp::create(builder, loc, kVecTy, v);
          result.push_back(relax);
          continue;
        }
      }

    LLVM_DEBUG(llvm::dbgs() << "convert: " << v << "\nto:" << kTy << '\n');
    TODO_loc(loc, "argument type conversion");
  }
  return result;
}

// The handlers of these classes are used for the classes that derive from them.
// This fails to compile if clang adds a class under one of them, so that it is
// looked at.
static_assert(derivedStmtsAreKnown<
              clang::CastExpr, clang::ImplicitCastExpr, clang::ExplicitCastExpr,
              clang::CStyleCastExpr, clang::CXXFunctionalCastExpr,
              clang::CXXNamedCastExpr, clang::CXXStaticCastExpr,
              clang::CXXDynamicCastExpr, clang::CXXReinterpretCastExpr,
              clang::CXXConstCastExpr, clang::CXXAddrspaceCastExpr,
              clang::BuiltinBitCastExpr, clang::ObjCBridgedCastExpr>());
static_assert(
    derivedStmtsAreKnown<clang::CallExpr, clang::CXXMemberCallExpr,
                         clang::CXXOperatorCallExpr, clang::CUDAKernelCallExpr,
                         clang::UserDefinedLiteral>());
static_assert(derivedStmtsAreKnown<clang::CXXConstructExpr,
                                   clang::CXXTemporaryObjectExpr>());
static_assert(derivedStmtsAreKnown<clang::BinaryOperator,
                                   clang::CompoundAssignOperator>());

QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::CastExpr *x) {
  LLVM_DEBUG(llvm::dbgs() << "%% "; x->dump());
  // The type to cast to.
  auto castTy = convertType(x->getType());
  if (!castTy)
    return fail();
  Children kids;
  for (auto *sub : x->children()) {
    kids.push_back(traverse(sub));
    if (hasFailed())
      return std::nullopt;
  }
  return lowerCast(x, kids, *castTy);
}

QuakeBridgeVisitor::Result QuakeBridgeVisitor::lowerCast(clang::CastExpr *x,
                                                         Children &kids,
                                                         Type castToTy) {
  // The type to cast the expression into is pushed during the traversal of the
  // ImplicitCastExpr in non-error cases.
  auto loc = toLocation(x);
  // The value of the expression that is cast, if it has one.
  std::optional<Value> operand =
      kids.size() == 1 ? kids.get<Value>(0) : std::nullopt;
  switch (x->getCastKind()) {
  case clang::CastKind::CK_FunctionToPointerDecay:
  case clang::CastKind::CK_ArrayToPointerDecay:
  case clang::CastKind::CK_NoOp:
  case clang::CastKind::CK_ToVoid:
  case clang::CastKind::CK_BuiltinFnToFnPtr:
    // These casts pass along the value of the operand, if there is one.
    return operand ? value(*operand) : std::nullopt;
  default:
    // Every other cast needs the value of its operand.
    if (!operand)
      return fail();
    break;
  }
  Value sub = *operand;
  auto intToIntCast = [&](Location locSub, Value mlirVal) -> Value {
    clang::QualType srcTy = x->getSubExpr()->getType();
    // Check for and handle reference to integer cases.
    if (isa<cudaq::cc::PointerType>(mlirVal.getType()))
      mlirVal = cudaq::cc::LoadOp::create(builder, loc, mlirVal);
    return integerCoercion(locSub, srcTy, castToTy, mlirVal);
  };

  switch (x->getCastKind()) {
  case clang::CastKind::CK_LValueToRValue: {
    auto subValue = loadLValue(sub);
    return value(subValue);
  }
  case clang::CastKind::CK_BitCast: {
    return value(cudaq::cc::CastOp::create(builder, loc, castToTy, sub));
  }
  case clang::CastKind::CK_FloatingCast: {
    [[maybe_unused]] auto dstType = x->getType();
    [[maybe_unused]] auto val = x->getSubExpr();
    assert(val->getType()->isFloatingType() && dstType->isFloatingType());
    auto toType = cast<FloatType>(castToTy);
    auto fromType = cast<FloatType>(sub.getType());
    assert(toType && fromType);
    if (toType == fromType)
      return value(sub);
    return value(cudaq::cc::CastOp::create(builder, loc, toType, sub));
  }
  case clang::CastKind::CK_IntegralCast: {
    auto locSub = toLocation(x->getSubExpr());
    auto result = intToIntCast(locSub, sub);
    assert(result && "integer conversion failed");
    return value(result);
  }
  case clang::CastKind::CK_FloatingToIntegral: {
    auto qualTy = x->getType();
    auto mode = qualTy->isUnsignedIntegerOrEnumerationType()
                    ? cudaq::cc::CastOpMode::Unsigned
                    : cudaq::cc::CastOpMode::Signed;
    return value(cudaq::cc::CastOp::create(builder, loc, castToTy, sub, mode));
  }
  case clang::CastKind::CK_IntegralToFloating: {
    auto mode =
        (x->getSubExpr()->getType()->isUnsignedIntegerOrEnumerationType())
            ? cudaq::cc::CastOpMode::Unsigned
            : cudaq::cc::CastOpMode::Signed;
    return value(cudaq::cc::CastOp::create(builder, loc, castToTy, sub, mode));
  }
  case clang::CastKind::CK_IntegralToBoolean: {
    auto last = sub;
    Value zero = arith::ConstantIntOp::create(builder, loc, last.getType(), 0);
    return value(arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne,
                                       last, zero));
  }
  case clang::CastKind::CK_FloatingToBoolean: {
    auto last = sub;
    Value zero = opt::factory::createFloatConstant(
        loc, builder, 0.0, cast<FloatType>(last.getType()));
    return value(arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::UNE,
                                       last, zero));
  }
  case clang::CastKind::CK_UserDefinedConversion: {
    // castToTy is the destination type of the user-defined conversion.
    if (isa<IntegerType>(castToTy) && isa<IntegerType>(sub.getType())) {
      auto locSub = toLocation(x->getSubExpr());
      auto result = intToIntCast(locSub, sub);
      assert(result && "integer conversion failed");
      return value(result);
    }
    // `cudaq::measure_handle::operator bool()` is the single sanctioned
    // coercion surface on `measure_handle`. Every bool-coercion context lowers
    // through this call site. We emit the single required `quake.discriminate`
    // here so the inserted op's location is the coercion site. The
    // unbound-handle check catches the `measure_handle h; bool b = h;`
    // pattern, including chains routed through copy/move stores between
    // local `alloca`s.
    if (auto intTy = dyn_cast<IntegerType>(castToTy);
        intTy && intTy.getWidth() == 1) {
      Value handleVal = loadHandleIfPointer(builder, loc, sub);
      if (isa<quake::MeasureType>(handleVal.getType())) {
        SmallPtrSet<Value, 4> visited;
        if (!isBoundHandle(handleVal, visited)) {
          reportClangError(x, mangler,
                           "discriminating an unbound measure_handle");
          // Produce a placeholder `i1` so the enclosing statement has a
          // value. Returning `false` here would cause the enclosing
          // compound statement to emit a second, generic "statement not
          // supported" diagnostic.
          return value(arith::ConstantIntOp::create(
              builder, loc, builder.getI1Type(), /*value=*/0));
        }
        return value(cudaq::quake::DiscriminateOp::create(
            builder, loc, builder.getI1Type(), handleVal));
      }
    }
    TODO_loc(loc, "unhandled user-defined implicit conversion");
  }
  case clang::CastKind::CK_ConstructorConversion: {
    // Enable implicit conversion of surface types, which both map to VeqType.
    if (isa<cudaq::quake::VeqType>(castToTy))
      if (auto cxxExpr = dyn_cast<clang::CXXConstructExpr>(x->getSubExpr()))
        if (cxxExpr->getNumArgs() == 1 &&
            isa<cudaq::quake::VeqType>(sub.getType()))
          return value(sub);
    // ... or which both map to RefType.
    if (isa<cudaq::quake::RefType>(castToTy))
      if (auto cxxExpr = dyn_cast<clang::CXXConstructExpr>(x->getSubExpr()))
        if (cxxExpr->getNumArgs() == 1 &&
            isa<cudaq::quake::RefType>(sub.getType()))
          return value(sub);

    // Enable implicit conversion of lambda -> std::function, which are both
    // cc::CallableType.
    if (isa<cc::CallableType>(castToTy)) {
      // Enable implicit conversion of callable -> std::function.
      if (auto cxxExpr = dyn_cast<clang::CXXConstructExpr>(x->getSubExpr()))
        if (cxxExpr->getNumArgs() == 1)
          return value(sub);
    }
    if (isa<ComplexType>(castToTy) && isa<ComplexType>(sub.getType()))
      return value(sub);
    if (isa<cudaq::quake::StateType>(castToTy))
      if (auto ptrTy = dyn_cast<cudaq::cc::PointerType>(sub.getType()))
        if (isa<cudaq::quake::StateType>(ptrTy.getElementType()))
          return value(cudaq::cc::LoadOp::create(builder, loc, sub));
    if (auto funcTy = peelPointerFromFunction(castToTy))
      if (auto fromTy = dyn_cast<cc::CallableType>(sub.getType())) {
        auto inputs = funcTy.getInputs();
        if (!inputs.empty() && inputs[0] == fromTy)
          return value(sub);
      }

    TODO_loc(loc, "unhandled implicit cast expression: constructor conversion");
  }
  }

  TODO_loc(loc, "unhandled implicit cast expression");
}

QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::BinaryOperator *x) {
  bool shortCircuitWhenTrue =
      x->getOpcode() == clang::BinaryOperatorKind::BO_LOr;

  // The && and || operators are semantically if statements. Traverse them
  // differently than other expressions since both sides of the expression are
  // not always evaluated.
  switch (x->getOpcode()) {
  case clang::BinaryOperatorKind::BO_Comma: {
    // The lhs is evaluated for its effects. Either side may be void, as in
    // `(x(a), x(b))`, which is what a fold over the comma operator expands to.
    if (!traverseStmt(x->getLHS()))
      return std::nullopt;
    if (x->getType()->isVoidType()) {
      traverseStmt(x->getRHS());
      return std::nullopt;
    }
    auto rhsValue = traverseValue(x->getRHS());
    if (!rhsValue)
      return std::nullopt;
    Value rhs = *rhsValue;
    // A comma expression is an lvalue exactly when its rhs is one.
    if (!x->isGLValue() && isa<cc::PointerType>(rhs.getType()))
      rhs = cc::LoadOp::create(builder, toLocation(x->getSourceRange()), rhs);
    return value(rhs);
  }
  case clang::BinaryOperatorKind::BO_LAnd:
  case clang::BinaryOperatorKind::BO_LOr: {
    auto lhsValue = traverseValue(x->getLHS());
    if (!lhsValue)
      return std::nullopt;
    auto lhsVal = *lhsValue;
    auto loc = toLocation(x->getSourceRange());
    auto zero = arith::ConstantIntOp::create(builder, loc, lhsVal.getType(), 0);
    Value cond =
        arith::CmpIOp::create(builder, loc,
                              shortCircuitWhenTrue ? arith::CmpIPredicate::ne
                                                   : arith::CmpIPredicate::eq,
                              lhsVal, zero);
    bool result = true;
    auto ifOp = cc::IfOp::create(
        builder, loc, TypeRange{cond.getType()}, cond,
        // Value if `cond` is true
        // For `BO_LAnd`, that means Value if lhs is     zero (i.e. false)
        // For `BO_LOr`,  that means Value if lhs is non-zero (i.e. true)
        [=](OpBuilder &builder, Location loc, Region &region) {
          // Short-circuit taken: return the result of the lhs and do not
          // evaluate the rhs at all.
          region.push_back(new Block{});
          auto &bodyBlock = region.front();
          OpBuilder::InsertionGuard guad(builder);
          builder.setInsertionPointToStart(&bodyBlock);
          if (x->getOpcode() == clang::BinaryOperatorKind::BO_LAnd) {
            // Return false out of this block in order to avoid evaluating rhs
            auto constantFalse = arith::ConstantOp::create(
                                     builder, loc, builder.getBoolAttr(false))
                                     .getResult();
            cc::ContinueOp::create(builder, loc, TypeRange{}, constantFalse);
          } else {
            cc::ContinueOp::create(builder, loc, TypeRange{}, cond);
          }
        },
        // Value if `cond` is false
        // For `BO_LAnd`, that means Value if lhs is non-zero (i.e. true)
        // For `BO_LOr`,  that means Value if lhs is     zero (i.e. false)
        [&result, this, rhs = x->getRHS()](OpBuilder &builder, Location loc,
                                           Region &region) {
          // Short-circuit not taken: evaluate the rhs and return that value.
          region.push_back(new Block{});
          auto &bodyBlock = region.front();
          OpBuilder::InsertionGuard guad(builder);
          builder.setInsertionPointToStart(&bodyBlock);
          auto rhsVal = traverseValue(rhs);
          if (!rhsVal) {
            result = false;
            return;
          }
          cc::ContinueOp::create(builder, loc, TypeRange{}, *rhsVal);
        });
    if (!result)
      return std::nullopt;
    return value(ifOp.getResult(0));
  }
  default:
    break;
  }
  // Every other operator evaluates both of its operands.
  auto lhsValue = traverseValue(x->getLHS());
  if (!lhsValue)
    return std::nullopt;
  auto rhsValue = traverseValue(x->getRHS());
  if (!rhsValue)
    return std::nullopt;
  auto lhs = *lhsValue;
  auto rhs = *rhsValue;

  auto loc = toLocation(x->getSourceRange());
  auto maybeLoadValue = [&](Value v) -> Value {
    if (isa<cc::PointerType>(v.getType()))
      return cc::LoadOp::create(builder, loc, v);
    return v;
  };

  if (x->isRelationalOp() ||
      x->getOpcode() == clang::BinaryOperatorKind::BO_EQ ||
      x->getOpcode() == clang::BinaryOperatorKind::BO_NE) {
    rhs = maybeLoadValue(rhs);
    lhs = maybeLoadValue(lhs);
    // Floating point comparison?
    if (isa<FloatType>(lhs.getType())) {
      arith::CmpFPredicate pred;
      switch (x->getOpcode()) {
      case clang::BinaryOperatorKind::BO_LT:
        pred = arith::CmpFPredicate::OLT;
        break;
      case clang::BinaryOperatorKind::BO_LE:
        pred = arith::CmpFPredicate::OLE;
        break;
      case clang::BinaryOperatorKind::BO_EQ:
        pred = arith::CmpFPredicate::OEQ;
        break;
      case clang::BinaryOperatorKind::BO_GT:
        pred = arith::CmpFPredicate::OGT;
        break;
      case clang::BinaryOperatorKind::BO_GE:
        pred = arith::CmpFPredicate::OGE;
        break;
      case clang::BinaryOperatorKind::BO_NE:
        pred = arith::CmpFPredicate::ONE;
        break;
      default:
        TODO_loc(loc, "floating-point comparison");
      }
      return value(arith::CmpFOp::create(builder, loc, pred, lhs, rhs));
    }
    arith::CmpIPredicate pred;
    auto lhsTy = x->getLHS()->getType();
    auto rhsTy = x->getRHS()->getType();
    // Favor unsigned comparisons via implicit conversion.
    bool isUnsigned = lhsTy->isUnsignedIntegerOrEnumerationType() ||
                      rhsTy->isUnsignedIntegerOrEnumerationType();
    switch (x->getOpcode()) {
    case clang::BinaryOperatorKind::BO_LT:
      pred = isUnsigned ? arith::CmpIPredicate::ult : arith::CmpIPredicate::slt;
      break;
    case clang::BinaryOperatorKind::BO_LE:
      pred = isUnsigned ? arith::CmpIPredicate::ule : arith::CmpIPredicate::sle;
      break;
    case clang::BinaryOperatorKind::BO_EQ:
      pred = arith::CmpIPredicate::eq;
      break;
    case clang::BinaryOperatorKind::BO_GT:
      pred = isUnsigned ? arith::CmpIPredicate::ugt : arith::CmpIPredicate::sgt;
      break;
    case clang::BinaryOperatorKind::BO_GE:
      pred = isUnsigned ? arith::CmpIPredicate::uge : arith::CmpIPredicate::sge;
      break;
    case clang::BinaryOperatorKind::BO_NE:
      pred = arith::CmpIPredicate::ne;
      break;
    default:
      TODO_loc(loc, "integer comparison");
    }
    return value(arith::CmpIOp::create(builder, loc, pred, lhs, rhs));
  }

  switch (x->getOpcode()) {
  case clang::BinaryOperatorKind::BO_Assign: {
    cc::StoreOp::create(builder, loc, rhs, lhs);
    return value(lhs);
  }
  case clang::BinaryOperatorKind::BO_AddAssign:
  case clang::BinaryOperatorKind::BO_SubAssign:
  case clang::BinaryOperatorKind::BO_MulAssign:
  case clang::BinaryOperatorKind::BO_DivAssign:
  case clang::BinaryOperatorKind::BO_ShlAssign:
  case clang::BinaryOperatorKind::BO_ShrAssign:
  case clang::BinaryOperatorKind::BO_OrAssign:
  case clang::BinaryOperatorKind::BO_XorAssign:
  case clang::BinaryOperatorKind::BO_AndAssign:
    return std::nullopt; // see CompoundAssignOperator
  default:
    break;
  }
  rhs = maybeLoadValue(rhs);
  lhs = maybeLoadValue(lhs);
  castToSameType(builder, loc, x->getLHS()->getType().getTypePtrOrNull(), lhs,
                 x->getRHS()->getType().getTypePtrOrNull(), rhs);
  switch (x->getOpcode()) {
  case clang::BinaryOperatorKind::BO_Add: {
    if (x->getType()->isAnyComplexType())
      return value(complex::AddOp::create(builder, loc, lhs, rhs));
    if (x->getType()->isIntegerType())
      return value(arith::AddIOp::create(builder, loc, lhs, rhs));
    if (x->getType()->isFloatingType())
      return value(arith::AddFOp::create(builder, loc, lhs, rhs));
    TODO_loc(loc, "error in bo_add binary op");
  }
  case clang::BinaryOperatorKind::BO_Rem: {
    if (x->getType()->isIntegerType()) {
      if (x->getType()->isUnsignedIntegerOrEnumerationType())
        return value(arith::RemUIOp::create(builder, loc, lhs, rhs));
      return value(arith::RemSIOp::create(builder, loc, lhs, rhs));
    }
    if (x->getType()->isFloatingType())
      return value(arith::RemFOp::create(builder, loc, lhs, rhs));
    TODO_loc(loc, "error in bo_rem binary op");
  }
  case clang::BinaryOperatorKind::BO_Sub: {
    if (x->getType()->isAnyComplexType())
      return value(complex::SubOp::create(builder, loc, lhs, rhs));
    if (x->getType()->isIntegerType())
      return value(arith::SubIOp::create(builder, loc, lhs, rhs));
    if (x->getType()->isFloatingType())
      return value(arith::SubFOp::create(builder, loc, lhs, rhs));
    TODO_loc(loc, "error in bo_add binary op");
  }

  case clang::BinaryOperatorKind::BO_Mul: {
    if (x->getType()->isAnyComplexType())
      return value(complex::MulOp::create(builder, loc, lhs, rhs));
    if (x->getType()->isIntegerType())
      return value(arith::MulIOp::create(builder, loc, lhs, rhs));
    if (x->getType()->isFloatingType())
      return value(arith::MulFOp::create(builder, loc, lhs, rhs));
    TODO_loc(loc, "error in bo_mul binary op");
  }

  case clang::BinaryOperatorKind::BO_Div: {
    if (x->getType()->isAnyComplexType())
      return value(complex::DivOp::create(builder, loc, lhs, rhs));
    if (x->getType()->isIntegerType()) {
      if (x->getType()->isUnsignedIntegerOrEnumerationType())
        return value(arith::DivUIOp::create(builder, loc, lhs, rhs));
      return value(arith::DivSIOp::create(builder, loc, lhs, rhs));
    }
    if (x->getType()->isFloatingType())
      return value(arith::DivFOp::create(builder, loc, lhs, rhs));
    TODO_loc(loc, "error in bo_div binary op");
  }

  case clang::BinaryOperatorKind::BO_Shl:
    return value(arith::ShLIOp::create(builder, loc, lhs, rhs));
  case clang::BinaryOperatorKind::BO_Shr:
    if (x->getLHS()->getType()->isUnsignedIntegerOrEnumerationType())
      return value(arith::ShRUIOp::create(builder, loc, lhs, rhs));
    return value(arith::ShRSIOp::create(builder, loc, lhs, rhs));
  case clang::BinaryOperatorKind::BO_Or:
    return value(arith::OrIOp::create(builder, loc, lhs, rhs));
  case clang::BinaryOperatorKind::BO_Xor:
    return value(arith::XOrIOp::create(builder, loc, lhs, rhs));
  case clang::BinaryOperatorKind::BO_And:
    return value(arith::AndIOp::create(builder, loc, lhs, rhs));
  case clang::BinaryOperatorKind::BO_LAnd:
  case clang::BinaryOperatorKind::BO_LOr:
    emitFatalError(loc, "&& and || ops are handled elsewhere.");
  }
  TODO_loc(loc, "unknown binary kind operator");
}

std::string QuakeBridgeVisitor::genLoweredName(clang::FunctionDecl *x,
                                               FunctionType funcTy) {
  auto loc = toLocation(x->getSourceRange());
  std::string result = [&]() {
    for (auto &pair : functionsToEmit)
      if (x == pair.second)
        return generateCudaqKernelName(pair);
    return cxxMangledDeclName(x);
  }();
  // Add the called function to the module as needed.
  getOrAddFunc(loc, result, funcTy);
  return result;
}

QuakeBridgeVisitor::Result
QuakeBridgeVisitor::visit(clang::ConditionalOperator *x) {
  bool result = true;
  auto loc = toLocation(x->getSourceRange());
  auto cond = traverseValue(x->getCond());
  if (!cond)
    return std::nullopt;
  auto condVal = *cond;
  Type resultTy = builder.getI64Type();

  // Create shared lambda for the x->getTrueExpr() and x->getFalseExpr()
  // expressions
  auto thenElseLambda = [&](clang::Expr *thenOrElse) {
    return [&, thenOrElse](OpBuilder &builder, Location loc, Region &region) {
      region.push_back(new Block{});
      auto &bodyBlock = region.front();
      OpBuilder::InsertionGuard guad(builder);
      builder.setInsertionPointToStart(&bodyBlock);
      auto resultVal = traverseValue(thenOrElse);
      if (!resultVal) {
        result = false;
        return;
      }
      cc::ContinueOp::create(builder, loc, TypeRange{}, *resultVal);
      resultTy = resultVal->getType();
    };
  };

  auto ifOp = cc::IfOp::create(builder, loc, TypeRange{resultTy}, condVal,
                               thenElseLambda(x->getTrueExpr()),
                               thenElseLambda(x->getFalseExpr()));

  if (!result)
    return std::nullopt;
  ifOp.getResult(0).setType(resultTy);
  return value(ifOp.getResult(0));
}

QuakeBridgeVisitor::Result
QuakeBridgeVisitor::visit(clang::MaterializeTemporaryExpr *x) {
  auto loc = toLocation(x->getSourceRange());
  auto subValue = traverseValue(x->getSubExpr());
  if (!subValue)
    return std::nullopt;
  auto ty = subValue->getType();

  // The following cases are λ expressions, quantum data, or a std::vector view.
  // In those cases, there is nothing to materialize, so we can just pass the
  // Value along.
  if (isa<cc::CallableType, cudaq::quake::VeqType, cudaq::quake::RefType,
          cc::SpanLikeType, cudaq::quake::StateType>(ty))
    return value(*subValue);

  // If not one of the above special cases, then materialize the value to a
  // temporary memory location and pass on the address.

  // Is it already materialized in memory?
  if (isa<cc::PointerType>(ty))
    return value(*subValue);

  // Materialize the value into a glvalue location in memory.
  auto materialize = cc::AllocaOp::create(builder, loc, ty);
  cc::StoreOp::create(builder, loc, *subValue, materialize);
  return value(materialize);
}

QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::LambdaExpr *x) {
  auto loc = toLocation(x->getSourceRange());
  bool result = true;
  if (!x->explicit_captures().empty()) {
    // Lambda expression with explicit capture list is not supported yet.
    TODO_x(loc, x, mangler, "lambda expression with explicit captures");
  }
  auto lambdaTy = typeVisitor.traverse(x->getType());
  if (typeVisitor.hasFailed()) {
    typeVisitor.clearFailure();
    return fail();
  }
  assert(lambdaTy && "lambda must have a type");
  auto callableTy = cast<cc::CallableType>(*lambdaTy);
  auto lambdaInstance = cc::CreateLambdaOp::create(
      builder, loc, callableTy, [&](OpBuilder &builder, Location loc) {
        // FIXME: the capture list, etc. should be visited in an appropriate
        // context here, not as part of lowering the body of the lambda.
        auto *entryBlock = builder.getInsertionBlock();
        SymbolTableScope argsScope(symbolTable);
        addArgumentSymbols(entryBlock, x->getCallOperator()->parameters());
        traverse(x->getBody());
        if (hasFailed()) {
          result = false;
          return;
        }
        cc::ReturnOp::create(builder, loc);
      });
  if (!result)
    return fail();
  return value(lambdaInstance);
}

QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::MemberExpr *x) {
  // A data member of the kernel class is a stack slot. There is no object.
  if (auto *member = dyn_cast<clang::FieldDecl>(x->getMemberDecl()))
    if (isa<clang::CXXThisExpr>(x->getBase()->IgnoreParenImpCasts())) {
      auto iter = memberSlots.find(member);
      if (iter == memberSlots.end()) {
        reportClangError(x, mangler,
                         "data member is not available in this function");
        return fail();
      }
      return value(iter->second);
    }
  // Converting the type of a method diagnoses the types of its signature that
  // a kernel cannot have.
  if (auto *methodDecl = dyn_cast<clang::CXXMethodDecl>(x->getMemberDecl()))
    if (!convertType(methodDecl->getType()))
      return fail();
  // The type of a field is the type of the member that is accessed.
  std::optional<Type> fieldTy;
  if (auto *field = dyn_cast<clang::FieldDecl>(x->getMemberDecl())) {
    fieldTy = convertType(field->getType());
    if (!fieldTy)
      return fail();
  }
  // The object that has the member.
  Result base = traverse(x->getBase());
  if (hasFailed())
    return std::nullopt;

  auto *field = dyn_cast<clang::FieldDecl>(x->getMemberDecl());
  if (!field)
    // The value of the object is passed along for any other kind of member.
    return base;
  auto *object = base ? std::get_if<Value>(&*base) : nullptr;
  if (!object)
    return fail();
  auto loc = toLocation(x->getSourceRange());
  auto ty = *fieldTy;
  std::int32_t offset = field->getFieldIndex();
  if (isa<cudaq::quake::StruqType>(object->getType())) {
    return value(
        cudaq::quake::GetMemberOp::create(builder, loc, ty, *object, offset));
  }
  if (!isa<cc::PointerType>(object->getType())) {
    reportClangError(x, mangler,
                     "internal error: struct must be an object in memory");
    return fail();
  }
  auto eleTy = cast<cc::PointerType>(object->getType()).getElementType();
  SmallVector<cc::ComputePtrArg> offsets;
  if (auto arrTy = dyn_cast<cc::ArrayType>(eleTy))
    if (arrTy.isUnknownSize())
      offsets.push_back(0);
  offsets.push_back(offset);
  return value(cc::ComputePtrOp::create(builder, loc, cc::PointerType::get(ty),
                                        *object, offsets));
}

QuakeBridgeVisitor::Result
QuakeBridgeVisitor::visit(clang::UnaryExprOrTypeTraitExpr *x) {
  auto loc = toLocation(x->getSourceRange());
  auto i64Ty = builder.getI64Type();
  switch (x->getKind()) {
  case clang::UnaryExprOrTypeTrait::UETT_SizeOf: {
    // The operand of `sizeof` is not evaluated. Only its type matters.
    auto operandTy = typeVisitor.traverse(x->getTypeOfArgument());
    if (typeVisitor.hasFailed()) {
      typeVisitor.clearFailure();
      return fail();
    }
    if (!operandTy)
      return fail();
    return value(cudaq::cc::SizeOfOp::create(builder, loc, i64Ty, *operandTy));
  }
  default:
    break;
  }
  return unhandled(static_cast<clang::Stmt *>(x));
}

/// `sizeof...(Pack)`. Kernels are only translated for specializations of
/// templates, where the length of the pack is known.
QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::SizeOfPackExpr *x) {
  auto loc = toLocation(x->getSourceRange());
  if (x->isValueDependent()) {
    reportClangError(x, mangler, "sizeof... of an unexpanded pack");
    return fail();
  }
  // The type is `size_t`, a typedef, so look through it to the builtin type.
  auto intTy = builtinTypeToType(
      cast<clang::BuiltinType>(x->getType().getCanonicalType().getTypePtr()));
  return value(getConstantInt(builder, loc, x->getPackLength(), intTy));
}

bool QuakeBridgeVisitor::visitMathLibFunc(clang::CallExpr *x,
                                          clang::FunctionDecl *func,
                                          Location loc, StringRef funcName,
                                          OperandStack &stack) {
  // Handle any std::pow(N,M)
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "pow" || funcName == "powf")) {
    auto funcArity = func->getNumParams();
    SmallVector<Value> args = stack.last(funcArity);
    auto powFun = stack.pop();

    // Get the values involved
    auto peelIntToFloat = [&](Value v) {
      if (auto op = v.getDefiningOp<cudaq::cc::CastOp>())
        return op.getOperand();
      return v;
    };
    Value base = peelIntToFloat(args[0]);
    Value power = peelIntToFloat(args[1]);
    Type baseType = base.getType();
    Type powerType = power.getType();

    // Create the power op based on the types of the arguments.
    if (isa<IntegerType>(powerType)) {
      if (isa<IntegerType>(baseType)) {
        auto calleeTy = peelPointerFromFunction(powFun.getType());
        auto resTy = calleeTy.getResult(0);
        castToSameType(builder, loc, x->getArg(0)->getType().getTypePtrOrNull(),
                       base, x->getArg(1)->getType().getTypePtrOrNull(), power);
        auto ipow = math::IPowIOp::create(builder, loc, base, power);
        if (isa<FloatType>(resTy))
          return stack.push(cudaq::cc::CastOp::create(
              builder, loc, resTy, ipow, cudaq::cc::CastOpMode::Signed));
        assert(resTy == ipow.getType());
        return stack.push(ipow);
      }
      return stack.push(math::FPowIOp::create(builder, loc, base, power));
    }
    return stack.push(math::PowFOp::create(builder, loc, base, power));
  }

  // Handle std::fmod(X,Y)
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "fmod" || funcName == "fmodf")) {
    assert(func->getNumParams() == 2 && "must be binary");
    SmallVector<Value> args = stack.last(2);
    [[maybe_unused]] auto funcConst = stack.pop();
    return stack.push(arith::RemFOp::create(builder, loc, args[0], args[1]));
  }

  auto floatOperator = [&]<typename Op>(Op, const char *dblName) -> bool {
    assert(func->getNumParams() == 1 && "must be unary");
    Value arg = stack.pop();
    [[maybe_unused]] auto funcConst = stack.pop();
    if (isa<IntegerType>(arg.getType()))
      arg = cudaq::cc::CastOp::create(
          builder, loc,
          funcName == dblName ? builder.getF64Type() : builder.getF32Type(),
          arg,
          x->getArg(0)->getType()->isUnsignedIntegerOrEnumerationType()
              ? cudaq::cc::CastOpMode::Unsigned
              : cudaq::cc::CastOpMode::Signed);
    return stack.push(Op::create(builder, loc, arg));
  };

  // Handle std::sqrt
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "sqrt" || funcName == "sqrtf"))
    return floatOperator(math::SqrtOp{}, "sqrt");

  // Handle std::round
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "round" || funcName == "roundf"))
    return floatOperator(math::RoundOp{}, "round");

  // Handle std::abs
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "abs" || funcName == "fabs" || funcName == "fabsf")) {
    assert(func->getNumParams() == 1 && "must be unary");
    Value arg = stack.pop();
    [[maybe_unused]] auto funcConst = stack.pop();
    if (isa<IntegerType>(arg.getType()))
      return stack.push(math::AbsIOp::create(builder, loc, arg));
    return stack.push(math::AbsFOp::create(builder, loc, arg));
  }

  // Handle std::sin
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "sin" || funcName == "sinf"))
    return floatOperator(math::SinOp{}, "sin");

  // Handle std::cos
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "cos" || funcName == "cosf"))
    return floatOperator(math::CosOp{}, "cos");

  // Handle std::tan
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "tan" || funcName == "tanf"))
    return floatOperator(math::TanOp{}, "tan");

  // Handle std::asin
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "asin" || funcName == "asinf"))
    return floatOperator(math::AsinOp{}, "asin");

  // Handle std::acos
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "acos" || funcName == "acosf"))
    return floatOperator(math::AcosOp{}, "acos");

  // Handle std::atan
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "atan" || funcName == "atanf"))
    return floatOperator(math::AtanOp{}, "atan");

  // Handle std::exp
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "exp" || funcName == "expf"))
    return floatOperator(math::ExpOp{}, "exp");

  // Handle std::log
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "log" || funcName == "logf"))
    return floatOperator(math::LogOp{}, "log");

  // Handle std::ceil
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "ceil" || funcName == "ceilf"))
    return floatOperator(math::CeilOp{}, "ceil");

  // Handle std::floor
  if ((isInNamespace(func, "std") || isNotInANamespace(func)) &&
      (funcName == "floor" || funcName == "floorf"))
    return floatOperator(math::FloorOp{}, "floor");

  return false;
}

bool QuakeBridgeVisitor::lowerCall(clang::CallExpr *x, OperandStack &stack) {
  auto loc = toLocation(x->getSourceRange());
  // The called function is reified as a Value in the IR.
  auto *callee = x->getCalleeDecl();
  auto *func = dyn_cast<clang::FunctionDecl>(callee);
  if (!func)
    TODO_loc(loc, "call doesn't have function decl");
  assert(stack.size() >= x->getNumArgs() + 1 &&
         "stack must contain all arguments plus the expression to call");
  StringRef funcName;
  if (auto *id = func->getIdentifier())
    funcName = id->getName();

  if (visitMathLibFunc(x, func, loc, funcName, stack))
    return true;

  // Intercept `cudaq::measure_handle::operator bool()` and the synthesized
  // `operator=` together: both surface as `CXXMethodDecl`s on
  // `cudaq::measure_handle`, both leave the value form on top of the visitor
  // stack, and both are absent from the generic `cudaq::*` call dispatch
  // below (so without this block, `h2 = h;` would fall through to the
  // "unknown function" path and abort `cudaq-quake`).
  if (isInClassInNamespace(func, "measure_handle", "cudaq")) {
    if (isa<clang::CXXConversionDecl>(func)) {
      Value thisVal = loadHandleIfPointer(builder, loc, stack.pop());
      return stack.push(thisVal);
    }
    if (auto *md = dyn_cast<clang::CXXMethodDecl>(func);
        md && md->getOverloadedOperator() == clang::OO_Equal) {
      Value rhs = loadHandleIfPointer(builder, loc, stack.pop());
      Value thisVal = stack.pop();
      // Drop the callee value the visitor pushed for the call.
      [[maybe_unused]] auto calleeOp = stack.pop();
      // The C++ frontend rejects an `operator=` call whose `this` is not an
      // lvalue `measure_handle`, so the type structure here is fixed by the
      // earlier visit; the assertion is a sanity check, not a diagnostic.
      auto thisPtrTy = dyn_cast<cc::PointerType>(thisVal.getType());
      assert(thisPtrTy && isa<quake::MeasureType>(thisPtrTy.getElementType()) &&
             "`measure_handle::operator=` always has a "
             "`!cc.ptr<!quake.measure>` lhs by construction");
      cc::StoreOp::create(builder, loc, rhs, thisVal);
      return stack.push(thisVal);
    }
  }

  // Handle std::complex member functions
  if (isInClassInNamespace(func, "complex", "std")) {
    auto value = stack.pop();
    if (isa<cc::PointerType>(value.getType()))
      value = cc::LoadOp::create(builder, loc, value);
    if (funcName == "real") {
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          return stack.push(complex::ReOp::create(builder, loc, value));
        }
    }
    if (funcName == "imag") {
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          return stack.push(complex::ImOp::create(builder, loc, value));
        }
    }
  }

  // Intercept `std::vector<measure_handle>::operator=` before the generic
  // `vector` member-function dispatch below (which would `popValue` the
  // `this` slot, load it eagerly, and then fall through to the TODO at the
  // bottom). Issue #4601: without this intercept, `prev = curr;` in a kernel
  // crashes `cudaq-quake`.
  //
  // Only the lvalue-RHS form is handled here (`prev = curr;`, the pattern in
  // the issue's loop reproducer). The RHS arrives as a pointer to the slot
  // holding the descriptor; we deep-copy its buffer via
  // `__nvqpp_vectorCopyCtor` and store a fresh descriptor into the LHS slot.
  // The deep copy is required because (per PR #4573 review) the RHS buffer
  // may go out of scope before the LHS does. The rvalue-RHS form
  // (`prev = mz(qv);`) is not supported: clang descends into libstdc++'s
  // `vector::operator=(vector&&)` body and trips on its constexpr
  // `_S_nothrow_move()` dispatch helper, which is a pre-existing limitation
  // of the bridge unrelated to `measure_handle`.
  if (isInClassInNamespace(func, "vector", "std")) {
    if (auto *md = dyn_cast<clang::CXXMethodDecl>(func);
        md && md->getOverloadedOperator() == clang::OO_Equal &&
        stack.size() >= 3) {
      // Stack order is [callee, thisPtr, rhs]. Peek the `this` slot's type
      // without consuming the stack so non-`measure_handle` element types
      // fall through to the generic dispatch.
      Value thisTop = stack[stack.size() - 2];
      auto thisPtrTy = dyn_cast<cc::PointerType>(thisTop.getType());
      auto lhsSequenceTy =
          thisPtrTy ? dyn_cast<cc::SequenceType>(thisPtrTy.getElementType())
                    : cc::SequenceType();
      if (lhsSequenceTy &&
          isa<quake::MeasureType>(lhsSequenceTy.getElementType())) {
        Value rhs = stack.pop();
        Value thisVal = stack.pop();
        [[maybe_unused]] auto calleeOp = stack.pop();
        if (!isa<cc::PointerType>(rhs.getType()))
          TODO_loc(loc,
                   "assignment to std::vector<measure_handle> from an rvalue");
        auto irBuilder = cudaq::IRBuilder::atBlockEnd(module.getBody());
        if (failed(irBuilder.loadIntrinsic(module, "__nvqpp_vectorCopyCtor")))
          module.emitError("failed to load intrinsic");
        Value rhsDescr = cc::LoadOp::create(builder, loc, rhs);
        auto i8PtrTy = cc::PointerType::get(builder.getI8Type());
        Value srcData =
            cc::SequenceDataOp::create(builder, loc, i8PtrTy, rhsDescr);
        Value size = cc::SequenceSizeOp::create(builder, loc,
                                                builder.getI64Type(), rhsDescr);
        IRBuilder irb(builder);
        Value eltSize =
            irb.getByteSizeOfType(loc, lhsSequenceTy.getElementType());
        Value heap = func::CallOp::create(builder, loc, i8PtrTy,
                                          "__nvqpp_vectorCopyCtor",
                                          ValueRange{srcData, size, eltSize})
                         .getResult(0);
        Value newDescr = cc::SequenceInitOp::create(builder, loc, lhsSequenceTy,
                                                    ValueRange{heap, size});
        cc::StoreOp::create(builder, loc, newDescr, thisVal);
        return stack.push(thisVal);
      }
    }
  }

  // Dealing with our std::vector as a view data structures. If we have some θ
  // with the type `std::vector<double/float/int>`, and in the kernel, θ.size()
  // is called, we need to convert that to loading the size field of the pair.
  // For θ.empty(), the size is loaded and compared to zero.
  if (isInClassInNamespace(func, "vector", "std")) {
    // Get the size of the std::vector.
    auto svec = stack.pop();
    if (isa<cc::PointerType>(svec.getType()))
      svec = cc::LoadOp::create(builder, loc, svec);
    auto ext =
        cc::SequenceSizeOp::create(builder, loc, builder.getI64Type(), svec);
    if (funcName == "size")
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          return stack.push(ext);
        }
    if (funcName == "empty")
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          return stack.push(arith::CmpIOp::create(
              builder, ext->getLoc(),
              arith::CmpIPredicate(arith::CmpIPredicate::eq), ext.getResult(),
              getConstantInt(
                  builder, ext->getLoc(), 0,
                  ext.getResult().getType().getIntOrFloatBitWidth())));
        }
    if (funcName == "front" || funcName == "begin")
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          auto eleTy = cast<cc::SpanLikeType>(svec.getType()).getElementType();
          auto elePtrTy = cc::PointerType::get(eleTy);
          return stack.push(
              cc::SequenceDataOp::create(builder, loc, elePtrTy, svec));
        }
    if (funcName == "back" || funcName == "rbegin")
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          auto negativeOneIndex = getConstantInt(builder, loc, -1, 64);
          auto eleTy = cast<cc::SpanLikeType>(svec.getType()).getElementType();
          auto eleArrTy = cc::PointerType::get(cc::ArrayType::get(eleTy));
          auto elePtrTy = cc::PointerType::get(eleTy);
          auto *ctx = eleTy.getContext();
          auto i64Ty = IntegerType::get(ctx, 64);
          auto vecPtr =
              cc::SequenceDataOp::create(builder, loc, eleArrTy, svec);
          auto vecLen = cc::SequenceSizeOp::create(builder, loc, i64Ty, svec);
          Value vecLenMinusOne =
              arith::AddIOp::create(builder, loc, vecLen, negativeOneIndex);
          return stack.push(cc::ComputePtrOp::create(
              builder, loc, elePtrTy, vecPtr, ValueRange{vecLenMinusOne}));
        }
    if (funcName == "end")
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          auto eleTy = cast<cc::SpanLikeType>(svec.getType()).getElementType();
          auto elePtrTy = cc::PointerType::get(eleTy);
          auto eleArrTy = cc::PointerType::get(cc::ArrayType::get(eleTy));
          auto *ctx = eleTy.getContext();
          auto i64Ty = IntegerType::get(ctx, 64);
          auto vecPtr =
              cc::SequenceDataOp::create(builder, loc, eleArrTy, svec);
          Value vecLen = cc::SequenceSizeOp::create(builder, loc, i64Ty, svec);
          return stack.push(cc::ComputePtrOp::create(
              builder, loc, elePtrTy, vecPtr, ValueRange{vecLen}));
        }
    if (funcName == "rend")
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          Value negativeOneIndex = arith::ConstantIntOp::create(
              builder, loc, builder.getI64Type(), -1);
          auto eleTy = cast<cc::SpanLikeType>(svec.getType()).getElementType();
          auto elePtrTy = cc::PointerType::get(eleTy);
          auto eleArrTy = cc::PointerType::get(cc::ArrayType::get(eleTy));
          auto vecPtr =
              cc::SequenceDataOp::create(builder, loc, eleArrTy, svec);
          return stack.push(cc::ComputePtrOp::create(
              builder, loc, elePtrTy, vecPtr, ValueRange{negativeOneIndex}));
        }
    if (funcName == "data")
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          // data() returns a pointer to a sequence of elements.
          auto eleTy = cast<cc::SpanLikeType>(svec.getType()).getElementType();
          auto eleArrTy = cc::PointerType::get(cc::ArrayType::get(eleTy));
          return stack.push(
              cc::SequenceDataOp::create(builder, loc, eleArrTy, svec));
        }

    TODO_loc(loc, "unhandled std::vector member function, " + funcName);
  }

  if (isInClassInNamespace(func, "_Bit_reference", "std") ||
      isInClassInNamespace(func, "__bit_reference", "std") ||
      isInClassInNamespace(func, "__bit_const_reference", "std")) {
    // Calling std::_Bit_reference::method().
    auto loadFromReference = [&](Value ref) -> Value {
      if (auto mrTy = dyn_cast<cc::PointerType>(ref.getType())) {
        auto loadVal = cc::LoadOp::create(builder, loc, ref);
        if (mrTy.getElementType() == builder.getI8Type())
          return cc::CastOp::create(builder, loc, builder.getI1Type(), loadVal);
        return loadVal;
      }
      assert(ref.getType() == builder.getI1Type());
      return ref;
    };
    if (isa<clang::CXXConversionDecl>(func)) {
      assert(isa<cc::PointerType>(stack.peek().getType()));
      return stack.push(cc::LoadOp::create(builder, loc, stack.pop()));
    }
    if (func->isOverloadedOperator()) {
      auto overloadedOperator = func->getOverloadedOperator();
      if (isCompareEqualOperator(overloadedOperator)) {
        auto rhs = loadFromReference(stack.pop());
        auto lhs = loadFromReference(stack.pop());
        stack.pop(); // The compare equal operator address.
        return stack.push(arith::CmpIOp::create(
            builder, loc, arith::CmpIPredicate::eq, lhs, rhs));
      }
      if (isAssignmentOperator(overloadedOperator)) {
        auto rhs = loadFromReference(stack.pop());
        auto lhs = stack.pop();
        stack.pop(); // The assignment operator address.
        if (rhs.getType() == builder.getI1Type()) {
          // If we're storing a bool, we may have to zext the value to a byte.
          auto ptrTy = cast<cc::PointerType>(lhs.getType());
          auto eleTy = ptrTy.getElementType();
          if (auto arrTy = dyn_cast<cc::ArrayType>(eleTy))
            eleTy = arrTy.getElementType();
          if (eleTy != rhs.getType())
            rhs = cc::CastOp::create(builder, loc, eleTy, rhs,
                                     cc::CastOpMode::Unsigned);
        }
        cc::StoreOp::create(builder, loc, rhs, lhs);
        return stack.push(loadFromReference(lhs));
      }
      if (isSubscriptOperator(overloadedOperator)) {
        auto rhs = loadFromReference(stack.pop());
        auto lhs = stack.pop();
        stack.pop(); // The subscript operator address.
        auto bytePtrTy = cc::PointerType::get(builder.getI8Type());
        return stack.push(
            cc::ComputePtrOp::create(builder, loc, bytePtrTy, lhs, rhs));
      }
    }
    TODO_loc(loc, "unhandled std::vector<bool> member function, " + funcName);
  }

  if (isInClassInNamespace(func, "qreg", "cudaq") ||
      isInClassInNamespace(func, "qvector", "cudaq") ||
      isInClassInNamespace(func, "qarray", "cudaq") ||
      isInClassInNamespace(func, "qspan", "cudaq") ||
      isInClassInNamespace(func, "qview", "cudaq")) {
    // This handles conversion of qreg.size()
    if (funcName == "size")
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          auto qregArg = stack.pop();
          auto qrSize = cudaq::quake::VeqSizeOp::create(
              builder, loc, builder.getI64Type(), qregArg);
          return stack.push(qrSize);
        }

    if (funcName == "front")
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          auto actArgs = stack.last(x->getNumArgs());
          auto qregArg = stack.pop();
          auto zero = getConstantInt(builder, loc, 0, 64);
          if (actArgs.size() == 1) {
            // Handle `r.front(n)` case.
            auto qrSize = actArgs.front();
            auto one = getConstantInt(builder, loc, 1, 64);
            auto offset = arith::SubIOp::create(builder, loc, qrSize, one);
            auto unsizedVecTy =
                cudaq::quake::VeqType::getUnsized(builder.getContext());
            return stack.push(cudaq::quake::SubVeqOp::create(
                builder, loc, unsizedVecTy, qregArg, zero, offset));
          }
          assert(actArgs.size() == 0);
          return stack.push(
              cudaq::quake::ExtractRefOp::create(builder, loc, qregArg, zero));
        }

    if (funcName == "back")
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          auto actArgs = stack.last(x->getNumArgs());
          auto qregArg = stack.pop();
          auto qrSize = cudaq::quake::VeqSizeOp::create(
              builder, loc, builder.getI64Type(), qregArg);
          auto one = getConstantInt(builder, loc, 1, 64);
          auto endOff = arith::SubIOp::create(builder, loc, qrSize, one);
          if (actArgs.size() == 1) {
            // Handle `r.back(n)` case.
            auto startOff =
                arith::SubIOp::create(builder, loc, qrSize, actArgs.front());
            auto unsizedVecTy =
                cudaq::quake::VeqType::getUnsized(builder.getContext());
            return stack.push(cudaq::quake::SubVeqOp::create(
                builder, loc, unsizedVecTy, qregArg, startOff, endOff));
          }
          assert(actArgs.size() == 0);
          return stack.push(cudaq::quake::ExtractRefOp::create(
              builder, loc, qregArg, endOff));
        }

    if (funcName == "slice") {
      if (auto memberCall = dyn_cast<clang::CXXMemberCallExpr>(x))
        if (memberCall->getImplicitObjectArgument()) {
          auto actArgs = stack.last(x->getNumArgs());
          auto qregArg = stack.pop();
          auto start = actArgs[0];
          auto count = actArgs[1];

          auto one = getConstantInt(builder, loc, 1, 64);
          Value offset = arith::AddIOp::create(builder, loc, start, count);
          offset = arith::SubIOp::create(builder, loc, offset, one);
          auto unsizedVecTy =
              cudaq::quake::VeqType::getUnsized(builder.getContext());
          return stack.push(cudaq::quake::SubVeqOp::create(
              builder, loc, unsizedVecTy, qregArg, start, offset));
        }
    }

    TODO_loc(loc, "unhandled cudaq member function, " + funcName);
  }

  auto funcArity = func->getNumParams();
  SmallVector<Value> args = stack.last(funcArity);
  if (isa<clang::CXXMethodDecl>(func)) {
    [[maybe_unused]] auto thisPtrValue = stack.pop();
  }
  auto calleeOp = stack.pop();

  if (isInNamespace(func, "cudaq")) {
    // Check and see if this quantum operation is adjoint
    bool isAdjoint = false;
    bool isControl = false;
    auto *functionDecl = x->getCalleeDecl()->getAsFunction();
    if (auto *templateArgs = functionDecl->getTemplateSpecializationArgs())
      if (templateArgs->size() > 0) {
        auto gateModifierArg = templateArgs->asArray()[0];
        if (gateModifierArg.getKind() == clang::TemplateArgument::ArgKind::Type)
          if (auto *structTy =
                  gateModifierArg.getAsType()->getAsStructureType())
            if (auto structTypeAsRecord = structTy->getAsCXXRecordDecl()) {
              isAdjoint = structTypeAsRecord->getName() == "adj";
              isControl = structTypeAsRecord->getName() == "ctrl";
            }
      }

    if (funcName == "exp_pauli") {
      assert(args.size() > 2);
      SmallVector<Value> parameters;
      SmallVector<Value> targets;
      Value pauliWord;
      auto addTheString = [&](Value v) {
        // The C-string argument (char*) may be loaded by an lvalue to rvalue
        // cast. Here, we must pass the pointer and not the first character's
        // value.
        if (isCharPointerType(v.getType())) {
          pauliWord = v;
        } else if (auto load = v.getDefiningOp<cudaq::cc::LoadOp>()) {
          pauliWord = load.getPtrvalue();
        } else if (isCharspanPointerType(v.getType())) {
          // Load the char span, which is a char*
          auto span = cc::LoadOp::create(builder, loc, v);
          pauliWord = span;
        } else if (isa<cudaq::cc::CharspanType>(v.getType())) {
          pauliWord = v;
        } else {
          reportClangError(x, mangler, "could not determine string argument");
        }
      };
      if (args.size() == 3 && isa<cudaq::quake::VeqType>(args[1].getType())) {
        // Have f64, veq, string
        parameters.push_back(args[0]);
        targets.push_back(args[1]);
        addTheString(args[2]);
      } else {
        // should have f64, string, qubits...
        // need f64, veq, string, so process here

        // add f64 value
        parameters.push_back(args[0]);

        // concat the qubits to a veq
        SmallVector<Value> quantumArgs;
        for (std::size_t i = 2; i < args.size(); i++)
          quantumArgs.push_back(args[i]);
        targets.push_back(cudaq::quake::ConcatOp::create(
            builder, loc,
            cudaq::quake::VeqType::get(builder.getContext(),
                                       quantumArgs.size()),
            quantumArgs));
        addTheString(args[1]);
      }

      cudaq::quake::ExpPauliOp::create(builder, loc, parameters, ValueRange{},
                                       targets, pauliWord);
      return true;
    }

    if (funcName == "apply_noise") {
      SmallVector<Value> params;
      SmallVector<Value> qubits;
      bool inParams = true;
      for (auto iter : llvm::enumerate(args)) {
        auto a = iter.value();
        Type aTy = a.getType();
        if (inParams) {
          if (auto ptrTy = dyn_cast<cudaq::cc::PointerType>(aTy))
            if (isa<FloatType>(ptrTy.getElementType())) {
              params.push_back(a);
              continue;
            }
          if (auto sequenceTy = dyn_cast<cudaq::cc::SequenceType>(aTy))
            if (sequenceTy.getElementType() == builder.getF64Type() &&
                iter.index() == 0) {
              params.push_back(a);
              inParams = false;
              continue;
            }
          inParams = false;
        }
        // The first argument that is not floating-point must be a qubit. If
        // the user has interleaved floating-point and qubit arguments, that's
        // an error.
        if (isa<cudaq::quake::RefType, cudaq::quake::VeqType>(aTy)) {
          qubits.push_back(a);
        } else {
          reportClangError(x, mangler,
                           "apply_noise argument types not supported.");
          return false;
        }
      }

      if (auto callee = calleeOp.getDefiningOp<func::ConstantOp>()) {
        StringRef calleeName = callee.getValue();
        cudaq::quake::ApplyNoiseOp::create(builder, loc, calleeName, params,
                                           qubits);

        // Add the declaration of the function to the module.
        SmallVector<Type> argTys;
        for (auto p : params)
          argTys.push_back(p.getType());
        for (auto q : qubits)
          argTys.push_back(q.getType());
        auto calleeTy = FunctionType::get(builder.getContext(), argTys, {});
        cudaq::opt::factory::getOrAddFunc(loc, calleeName, calleeTy, module);
        return true;
      }

      reportClangError(x, mangler,
                       "apply_noise with a vector argument is deprecated.");
      return false;
    }

    if (funcName == "mx" || funcName == "my" || funcName == "mz") {
      // Measurements emit `quake.{mz,mx,my}` producing `!quake.measure`
      // (scalar) or `!cc.sequence<!quake.measure>` (multi-qubit). The
      // bridge does not inline `quake.discriminate` at the call site;
      // discrimination happens later, only when a downstream coercion site
      // demands it.
      bool useSequence =
          (args.size() > 1) ||
          (args.size() == 1 && isa<cudaq::quake::VeqType>(args[0].getType()));
      Type measTy = quake::MeasureType::get(builder.getContext());
      if (useSequence)
        measTy = cc::SequenceType::get(measTy);
      if (funcName == "mx")
        return stack.push(cudaq::quake::MxOp::create(builder, loc, measTy, args)
                              .getMeasOut());
      if (funcName == "my")
        return stack.push(cudaq::quake::MyOp::create(builder, loc, measTy, args)
                              .getMeasOut());
      return stack.push(
          cudaq::quake::MzOp::create(builder, loc, measTy, args).getMeasOut());
    }

    if (funcName == "log_output") {
      // `cudaq::detail::log_output(value)` makes the value observable, as a
      // kernel's returned value is. See `runtime/cudaq/log_output.h`. The
      // callee has no body on the device, so only its argument was evaluated.
      // Only a classical value is output: the bridge does not measure a qubit
      // and does not silently discriminate a measurement handle.
      if (args.size() != 1) {
        reportClangError(x, mangler, "log_output takes exactly one argument");
        return false;
      }
      Value value = loadHandleVectorIfPointer(builder, loc, args[0]);
      if (isa<cc::PointerType>(value.getType()))
        value = cc::LoadOp::create(builder, loc, value);
      auto seqTy = dyn_cast<cc::SequenceType>(value.getType());
      if (isa<quake::RefType, quake::VeqType, quake::MeasureType>(
              value.getType()) ||
          (seqTy && isa<quake::MeasureType>(seqTy.getElementType()))) {
        reportClangError(x, mangler,
                         "`log_output` takes a classical value; measure with "
                         "`mz` and log the resulting bit");
        return false;
      }
      cudaq::quake::EvinceOp::create(builder, loc, ValueRange{value});
      // Mark the enclosing kernel as a run entry, recording the logged type
      // so the QIR passes and the output-log parser see the same layout as
      // for a generated `.run` kernel.
      auto *parent = builder.getInsertionBlock()->getParentOp();
      auto fn = dyn_cast<func::FuncOp>(parent);
      if (!fn)
        fn = parent->getParentOfType<func::FuncOp>();
      if (fn && !fn->hasAttr(cudaq::runtime::enableCudaqRun))
        fn->setAttr(cudaq::runtime::enableCudaqRun,
                    builder.getArrayAttr({TypeAttr::get(value.getType())}));
      return true;
    }

    if (funcName == "to_bools") {
      // `cudaq::to_bools(std::vector<cudaq::measure_handle>)` is the bulk
      // counterpart to `measure_handle::operator bool()`. Lower to a
      // vectorized `quake.discriminate` on the handle vector. The sequence
      // shape is fixed by the C++ overload resolution (clang would reject
      // any other argument type before the bridge sees the call), so the
      // dyn_cast is a sanity check, not a user-facing path.
      Value handleArg = loadHandleVectorIfPointer(builder, loc, args[0]);
      auto sv = dyn_cast<cc::SequenceType>(handleArg.getType());
      assert(sv && isa<quake::MeasureType>(sv.getElementType()) &&
             "`cudaq::to_bools` always sees `!cc.sequence<!quake.measure>` "
             "after C++ overload resolution");
      auto resTy = cc::SequenceType::get(builder.getI1Type());
      return stack.push(
          cudaq::quake::DiscriminateOp::create(builder, loc, resTy, handleArg));
    }

    // Handle the quantum gate set.
    auto reportNegateError = [&]() {
      reportClangError(x, mangler, "target qubit cannot be negated");
    };
    if (funcName == "h")
      return buildOp<cudaq::quake::HOp>(builder, loc, args, negations,
                                        reportNegateError, /*adjoint=*/false,
                                        isControl);
    if (funcName == "ch")
      return buildOp<cudaq::quake::HOp>(builder, loc, args, negations,
                                        reportNegateError, /*adjoint=*/false,
                                        /*control=*/true);
    if (funcName == "x")
      return buildOp<cudaq::quake::XOp>(builder, loc, args, negations,
                                        reportNegateError, /*adjoint=*/false,
                                        isControl);
    if (funcName == "cnot" || funcName == "cx" || funcName == "ccx")
      return buildOp<cudaq::quake::XOp>(builder, loc, args, negations,
                                        reportNegateError, /*adjoint=*/false,
                                        /*control=*/true);
    if (funcName == "y")
      return buildOp<cudaq::quake::YOp>(builder, loc, args, negations,
                                        reportNegateError, /*adjoint=*/false,
                                        isControl);
    if (funcName == "cy")
      return buildOp<cudaq::quake::YOp>(builder, loc, args, negations,
                                        reportNegateError, /*adjoint=*/false,
                                        /*control=*/true);
    if (funcName == "z")
      return buildOp<cudaq::quake::ZOp>(builder, loc, args, negations,
                                        reportNegateError, /*adjoint=*/false,
                                        isControl);
    if (funcName == "cz")
      return buildOp<cudaq::quake::ZOp>(builder, loc, args, negations,
                                        reportNegateError, /*adjoint=*/false,
                                        /*control=*/true);
    if (funcName == "s")
      return buildOp<cudaq::quake::SOp>(builder, loc, args, negations,
                                        reportNegateError, isAdjoint,
                                        isControl);
    if (funcName == "cs")
      return buildOp<cudaq::quake::SOp>(builder, loc, args, negations,
                                        reportNegateError, isAdjoint,
                                        /*control=*/true);
    if (funcName == "sdg")
      return buildOp<cudaq::quake::SOp>(builder, loc, args, negations,
                                        reportNegateError, /*adjoint=*/true,
                                        isControl);
    if (funcName == "t")
      return buildOp<cudaq::quake::TOp>(builder, loc, args, negations,
                                        reportNegateError, isAdjoint,
                                        isControl);
    if (funcName == "ct")
      return buildOp<cudaq::quake::TOp>(builder, loc, args, negations,
                                        reportNegateError, isAdjoint,
                                        /*control=*/true);
    if (funcName == "tdg")
      return buildOp<cudaq::quake::TOp>(builder, loc, args, negations,
                                        reportNegateError, /*adjoint=*/true,
                                        isControl);

    if (funcName == "reset") {
      if (!negations.empty())
        reportNegateError();
      return cudaq::quake::ResetOp::create(builder, loc, TypeRange{}, args[0]);
    }
    if (funcName == "swap") {
      const auto size = args.size();
      assert(size >= 2);
      SmallVector<Value> targets(args.begin() + size - 2, args.end());
      for (auto v : targets)
        if (std::find(negations.begin(), negations.end(), v) != negations.end())
          reportNegateError();
      SmallVector<Value> ctrls(args.begin(), args.begin() + size - 2);
      auto negs =
          negatedControlsAttribute(builder.getContext(), ctrls, negations);
      auto swap = cudaq::quake::SwapOp::create(builder, loc, ctrls, targets);
      if (negs)
        swap->setAttr("negated_qubit_controls", negs);
      return true;
    }
    if (funcName == "p" || funcName == "r1")
      return buildOp<cudaq::quake::R1Op, Param>(builder, loc, args, negations,
                                                reportNegateError, isAdjoint,
                                                isControl);
    if (funcName == "cr1")
      return buildOp<cudaq::quake::R1Op, Param>(builder, loc, args, negations,
                                                reportNegateError, isAdjoint,
                                                /*control=*/true);
    if (funcName == "rx")
      return buildOp<cudaq::quake::RxOp, Param>(builder, loc, args, negations,
                                                reportNegateError, isAdjoint,
                                                isControl);
    if (funcName == "crx")
      return buildOp<cudaq::quake::RxOp, Param>(builder, loc, args, negations,
                                                reportNegateError, isAdjoint,
                                                /*control=*/true);
    if (funcName == "ry")
      return buildOp<cudaq::quake::RyOp, Param>(builder, loc, args, negations,
                                                reportNegateError, isAdjoint,
                                                isControl);
    if (funcName == "cry")
      return buildOp<cudaq::quake::RyOp, Param>(builder, loc, args, negations,
                                                reportNegateError, isAdjoint,
                                                /*control=*/true);
    if (funcName == "rz")
      return buildOp<cudaq::quake::RzOp, Param>(builder, loc, args, negations,
                                                reportNegateError, isAdjoint,
                                                isControl);
    if (funcName == "crz")
      return buildOp<cudaq::quake::RzOp, Param>(builder, loc, args, negations,
                                                reportNegateError, isAdjoint,
                                                /*control=*/true);

    if (funcName == "u3")
      return buildOp<cudaq::quake::U3Op, Param>(builder, loc, args, negations,
                                                reportNegateError, isAdjoint,
                                                isControl, /*paramCount=*/3);

    // See if this is a custom unitary.
    std::string maybeUnitaryGenerator = funcName.str() + "_generator_";
    // Extract number of targets
    std::size_t targetCount = 0;
    std::string genFuncName;
    for (auto name : customOperationNames) {
      if (name.first.find(maybeUnitaryGenerator) != std::string::npos) {
        targetCount =
            std::stoi(name.first.substr(maybeUnitaryGenerator.length()));
        genFuncName = getCudaqKernelName(name.second);
        break;
      }
    }
    if (targetCount > 0) {
      // Extract number of parameters
      std::size_t paramCount = [&]() {
        std::size_t count = 0;
        for (auto arg : args) {
          auto argTy = arg.getType();
          if (isa<FloatType>(argTy)) {
            count++;
          } else if (auto ptrTy = dyn_cast<cc::PointerType>(argTy)) {
            emitFatalError(
                loc,
                "passing parameters by reference or pointer not supported");
          }
        }
        return count;
      }();
      auto srefAttr = SymbolRefAttr::get(
          StringAttr::get(builder.getContext(), genFuncName));
      ValueRange operands(args);
      assert(operands.size() >= 1 && "must be at least 1 operand");
      if ((operands.size() == 1) &&
          isa<cudaq::quake::VeqType>(operands[0].getType())) {
        auto target = operands[0];
        if (!negations.empty())
          reportNegateError();
        Type i64Ty = builder.getI64Type();
        auto size = cudaq::quake::VeqSizeOp::create(
            builder, loc, builder.getIntegerType(64), target);
        Value rank = cudaq::cc::CastOp::create(builder, loc, i64Ty, size,
                                               cudaq::cc::CastOpMode::Unsigned);
        auto bodyBuilder = [&](OpBuilder &builder, Location loc, Region &,
                               Block &block) {
          Value ref = cudaq::quake::ExtractRefOp::create(builder, loc, target,
                                                         block.getArgument(0));
          cudaq::quake::CustomUnitaryCallOp::create(builder, loc, srefAttr,
                                                    ValueRange{}, ref);
        };
        cudaq::opt::factory::createInvariantLoop(builder, loc, rank,
                                                 bodyBuilder);
      } else {
        auto [targets, ctrls] =
            maybeUnpackOperands(builder, loc, operands.drop_front(paramCount),
                                isControl, targetCount);
        for (auto v : targets)
          if (std::find(negations.begin(), negations.end(), v) !=
              negations.end())
            reportNegateError();
        auto negs =
            negatedControlsAttribute(builder.getContext(), ctrls, negations);
        SmallVector<Value> params;
        for (auto p : operands.take_front(paramCount))
          if (isa<cudaq::cc::PointerType>(p.getType()))
            params.push_back(cudaq::cc::LoadOp::create(builder, loc, p));
        cudaq::quake::CustomUnitaryCallOp::create(
            builder, loc, srefAttr, isAdjoint, params, ctrls, targets, negs);
      }
      return true;
    }

    if (funcName == "control") {
      // Expect the first argument to be an instance of a Callable. Need to
      // construct the name of the operator() call to make here.
      Value calleeValue = args[0];
      Value ctrlValues = args[1];
      SymbolRefAttr calleeSymbol;
      auto *ctx = builder.getContext();

      // Expand the negations inline around the quake.apply. This will result in
      // less duplication of code than threading the negated sense of the
      // control recursively through the callable.
      auto inlinedStartControlNegations = [&]() {
        if (!negations.empty()) {
          // Loop over the ctrlValues and negate (apply an XOp) those in the
          // negations list.
          if (auto concat =
                  ctrlValues.getDefiningOp<cudaq::quake::ConcatOp>()) {
            for (auto v : concat.getTargets())
              if (std::find(negations.begin(), negations.end(), v) !=
                  negations.end()) {
                if (isa<cudaq::quake::VeqType>(v.getType())) {
                  reportClangError(
                      x, mangler, "cannot negate an entire register of qubits");
                } else {
                  SmallVector<Value> dummy;
                  buildOp<cudaq::quake::XOp>(builder, loc, v, dummy, []() {});
                }
              }
          } else if (isa<cudaq::quake::VeqType>(ctrlValues.getType())) {
            assert(negations.size() == 1 && negations[0] == ctrlValues);
            reportClangError(x, mangler,
                             "cannot negate an entire register of qubits");
          } else {
            assert(isa<cudaq::quake::RefType>(ctrlValues.getType()));
            assert(negations.size() == 1 && negations[0] == ctrlValues);
            SmallVector<Value> dummy;
            buildOp<cudaq::quake::XOp>(builder, loc, ctrlValues, dummy,
                                       []() {});
          }
        }
      };

      // Finish (uncompute) the inlined control negations. Generates the same
      // code pattern as the starting negations. Specifically, we invoke an XOp
      // on each negated control.
      auto inlinedFinishControlNegations = [&]() {
        inlinedStartControlNegations();
        negations.clear();
        return true;
      };
      auto callableObjectStructType = [&](Value v) {
        Type ty = v.getType();
        if (auto ptrTy = dyn_cast<cc::PointerType>(ty))
          ty = ptrTy.getElementType();
        return dyn_cast<cc::StructType>(ty);
      };

      if (auto ty = callableObjectStructType(calleeValue)) {
        auto *classDecl = classDeclFromTemplateArgument(*func, 0, *astContext);
        if (!classDecl) {
          // This shouldn't happen if the cudaq headers are used, but add a
          // check here just in case.
          auto &de = mangler->getASTContext().getDiagnostics();
          auto id = de.getCustomDiagID(
              clang::DiagnosticsEngine::Error,
              "expected cudaq::control to be a specific template");
          de.Report(x->getBeginLoc(), id);
          return false;
        }
        auto *kernelCallOper = findCallOperator(classDecl);
        if (!kernelCallOper) {
          // This should be caught by the concepts used in the header file, but
          // add a check here just in case.
          auto &de = mangler->getASTContext().getDiagnostics();
          auto id = de.getCustomDiagID(
              clang::DiagnosticsEngine::Error,
              "first argument to cudaq::control must be a callable");
          de.Report(x->getBeginLoc(), id);
          return false;
        }
        auto calleeName = generateCudaqKernelName(kernelCallOper);
        calleeSymbol = SymbolRefAttr::get(ctx, calleeName);
        auto kernelFunc = module.lookupSymbol<func::FuncOp>(calleeName);
        assert(kernelFunc && "kernel call operator must be present");
        auto kernelTy = kernelFunc.getFunctionType();
        auto kernelArgs =
            convertKernelArgs(loc, 2, args, kernelTy.getInputs(), x);
        inlinedStartControlNegations();
        cudaq::quake::ApplyOp::create(builder, loc, TypeRange{}, calleeSymbol,
                                      /*isAdjoint=*/false, ctrlValues,
                                      kernelArgs);
        return inlinedFinishControlNegations();
      }
      if (auto func = calleeValue.getDefiningOp<func::ConstantOp>()) {
        auto funcTy = cast<FunctionType>(func.getType());
        auto callableSym = func.getValueAttr();
        inlinedStartControlNegations();
        auto kernelArgs =
            convertKernelArgs(loc, 2, args, funcTy.getInputs(), x);
        cudaq::quake::ApplyOp::create(
            builder, loc, funcTy.getResults(), callableSym,
            /*isAdjoint=*/false, ctrlValues, kernelArgs);
        return inlinedFinishControlNegations();
      }
      if (auto ty = dyn_cast<cc::CallableType>(calleeValue.getType())) {
        // In order to autogenerate the control form of the called kernel, we
        // have to be able to determine precisely which kernel is being called
        // at this point. If this is a local lambda expression, it is handled
        // elsewhere. If this is a lambda expression argument, then we have to
        // recover it or give a compilation error.
        auto *tyPtr = x->getArg(0)->getType().getTypePtr();
        auto *recTy = dyn_cast<clang::RecordType>(tyPtr);
        if (!recTy && isa<clang::AutoType>(tyPtr)) {
          recTy = dyn_cast_or_null<clang::RecordType>(
              cast<clang::AutoType>(tyPtr)->desugar().getTypePtr());
        }
        if (!recTy && isa<clang::SubstTemplateTypeParmType>(tyPtr)) {
          auto *ty = cast<clang::SubstTemplateTypeParmType>(tyPtr);
          recTy = dyn_cast_or_null<clang::RecordType>(
              ty->getReplacementType().getTypePtr());
        }
        if (!recTy) {
          TODO_loc(loc,
                   "control does not appear to be on a user-defined kernel");
        }
        auto *decl = recTy->getDecl();
        if (decl->isLambda()) {
          auto *lambdaClass = cast<clang::CXXRecordDecl>(decl);
          auto *callOperDecl = findCallOperator(lambdaClass);
          if (isKernelEntryPoint(callOperDecl)) {
            // This callable is a kernel that will be lowered. Substitute the
            // name of the kernel.
            auto mangledName = generateCudaqKernelName(callOperDecl);
            calleeSymbol = SymbolRefAttr::get(ctx, mangledName);
          }
          auto funcTy = ty.getSignature();
          inlinedStartControlNegations();
          auto kernelArgs =
              convertKernelArgs(loc, 2, args, funcTy.getInputs(), x);
          if (isKernelEntryPoint(callOperDecl)) {
            cudaq::quake::ApplyOp::create(
                builder, loc, funcTy.getResults(), calleeSymbol,
                /*isAdjoint=*/false, ctrlValues, kernelArgs);
          } else {
            cudaq::quake::ApplyOp::create(
                builder, loc, funcTy.getResults(), calleeValue,
                /*isAdjoint=*/false, ctrlValues, kernelArgs);
          }
          return inlinedFinishControlNegations();
        }
        TODO_loc(loc, "value has !cc.lambda type but decl isn't a lambda");
      }
      TODO_loc(loc, "unexpected callable argument");
    }

    if (funcName == "adjoint") {
      // Expect the following declaration from qubit_qis.h:
      //
      // template <typename QuantumKernel, typename... Args>
      //   requires isCallableVoidKernel<QuantumKernel, Args...>
      // void adjoint(QuantumKernel &&kernel, Args &&...args);
      //
      // The first argument must be an instance of a Callable and a quantum
      // kernel. Traverse the AST here to construct the name of the operator()
      // to be called.
      auto kernelValue = args[0];
      SymbolRefAttr kernelSymbol;
      auto kernelTy = kernelValue.getType();
      if (auto ptrTy = dyn_cast<cc::PointerType>(kernelTy))
        kernelTy = ptrTy.getElementType();
      if (auto ty = dyn_cast<cc::StructType>(kernelTy)) {
        auto *ctx = builder.getContext();
        auto *classDecl = classDeclFromTemplateArgument(*func, 0, *astContext);
        if (!classDecl) {
          // This shouldn't happen if the cudaq headers are used, but add a
          // check here just in case.
          auto &de = mangler->getASTContext().getDiagnostics();
          auto id = de.getCustomDiagID(
              clang::DiagnosticsEngine::Error,
              "expected cudaq::adjoint to be a specific template");
          de.Report(x->getBeginLoc(), id);
          return {};
        }
        auto *kernelCallOper = findCallOperator(classDecl);
        if (!kernelCallOper) {
          // This should be caught by the concepts used in the header file, but
          // add a check here just in case.
          auto &de = mangler->getASTContext().getDiagnostics();
          auto id = de.getCustomDiagID(
              clang::DiagnosticsEngine::Error,
              "first argument to cudaq::adjoint must be a callable");
          de.Report(x->getBeginLoc(), id);
          return {};
        }
        auto kernelName = generateCudaqKernelName(kernelCallOper);
        kernelSymbol = SymbolRefAttr::get(ctx, kernelName);
        auto kernFunc = module.lookupSymbol<func::FuncOp>(kernelName);
        assert(kernFunc && "kernel call operator must be present");
        auto kernTy = kernFunc.getFunctionType();
        auto kernArgs = convertKernelArgs(loc, 1, args, kernTy.getInputs(), x);
        return cudaq::quake::ApplyOp::create(
            builder, loc, TypeRange{}, kernelSymbol,
            /*isAdjoint=*/true, ValueRange{}, kernArgs);
      }
      if (auto func = kernelValue.getDefiningOp<func::ConstantOp>()) {
        auto kernSym = func.getValueAttr();
        auto funcTy = cast<FunctionType>(func.getType());
        auto kernArgs = convertKernelArgs(loc, 1, args, funcTy.getInputs(), x);
        return cudaq::quake::ApplyOp::create(
            builder, loc, funcTy.getResults(), kernSym,
            /*isAdjoint=*/true, ValueRange{}, kernArgs);
      }
      if (auto ty = dyn_cast<cc::CallableType>(kernelTy)) {
        // In order to autogenerate the control form of the called kernel, we
        // have to be able to determine precisely which kernel is being called
        // at this point. If this is a local lambda expression, it is handled
        // elsewhere. If this is a lambda expression argument, then we have to
        // recover it or give a compilation error.
        auto *tyPtr = x->getArg(0)->getType().getTypePtr();
        auto *recTy = dyn_cast<clang::RecordType>(tyPtr);
        if (!recTy && isa<clang::AutoType>(tyPtr)) {
          recTy = dyn_cast_or_null<clang::RecordType>(
              cast<clang::AutoType>(tyPtr)->desugar().getTypePtr());
        }
        if (!recTy && isa<clang::SubstTemplateTypeParmType>(tyPtr)) {
          auto *ty = cast<clang::SubstTemplateTypeParmType>(tyPtr);
          recTy = dyn_cast_or_null<clang::RecordType>(
              ty->getReplacementType().getTypePtr());
        }
        if (!recTy) {
          TODO_loc(loc,
                   "adjoint does not appear to be on a user-defined kernel");
        }
        auto *decl = recTy->getDecl();
        if (decl->isLambda()) {
          auto *lambdaClass = cast<clang::CXXRecordDecl>(decl);
          auto *callOperDecl = findCallOperator(lambdaClass);
          if (isKernelEntryPoint(callOperDecl)) {
            auto mangledName = generateCudaqKernelName(callOperDecl);
            kernelSymbol =
                SymbolRefAttr::get(builder.getContext(), mangledName);
          }
          auto funcTy = ty.getSignature();
          auto kernelArgs =
              convertKernelArgs(loc, 1, args, funcTy.getInputs(), x);
          if (isKernelEntryPoint(callOperDecl)) {
            return cudaq::quake::ApplyOp::create(
                builder, loc, funcTy.getResults(), kernelSymbol,
                /*isAdjoint=*/true, ValueRange{}, kernelArgs);
          }
          return cudaq::quake::ApplyOp::create(
              builder, loc, funcTy.getResults(), kernelValue,
              /*isAdjoint=*/true, ValueRange{}, kernelArgs);
        }
        TODO_loc(loc, "value has !cc.lambda type but decl isn't a lambda");
      }
      TODO_loc(loc, "adjoint does not appear to be on a user-defined kernel");
    }

    if (funcName == "compute_action") {
      cudaq::quake::ComputeActionOp::create(builder, loc, /*is_dagger=*/false,
                                            args[0], args[1]);
      return true;
    }
    if (funcName == "compute_dag_action") {
      cudaq::quake::ComputeActionOp::create(builder, loc, /*is_dagger=*/true,
                                            args[0], args[1]);
      return true;
    }

    if (funcName == "toInteger" || funcName == "to_integer") {
      // `to_integer` packs a `std::vector<bool>` LSB-first into an i64.
      IRBuilder irBuilder(builder.getContext());
      if (failed(irBuilder.loadIntrinsic(module, cudaqConvertToInteger))) {
        reportClangError(x, mangler, "cannot load cudaqConvertToInteger");
        return false;
      }
      // The intrinsic signature is `(!cc.sequence<i1>) -> i64`. Normalize an
      // `!cc.ptr<!cc.sequence<measure_handle>>` lvalue to its value form first
      // so the element-type check below sees the actual sequence.
      args[0] = loadHandleVectorIfPointer(builder, loc, args[0]);
      // The bridge does not silently insert a discriminate.
      if (auto sequenceTy = dyn_cast<cc::SequenceType>(args[0].getType());
          sequenceTy && isa<quake::MeasureType>(sequenceTy.getElementType())) {
        reportClangError(
            x, mangler,
            "`cudaq::to_integer` accepts `std::vector<bool>`; "
            "wrap measurement results with `cudaq::to_bools(...)` first");
        // Produce a placeholder `i64` so the enclosing statement has a value;
        // returning `false` here would cause the enclosing compound statement
        // to emit a second, generic "statement not supported" diagnostic
        return stack.push(arith::ConstantIntOp::create(
            builder, loc, builder.getI64Type(), /*value=*/0));
      }
      auto i64Ty = builder.getI64Type();
      return stack.push(
          func::CallOp::create(builder, loc, i64Ty, cudaqConvertToInteger, args)
              .getResult(0));
    }

    if (funcName == "slice_vector") {
      auto svecTy = dyn_cast<cc::SpanLikeType>(args[0].getType());
      auto eleTy = svecTy.getElementType();
      assert(svecTy && "first argument must be std::vector");
      Value offset = args[1];
      Type ptrTy;
      Value vecPtr;
      if (eleTy == builder.getI1Type()) {
        eleTy = cc::ArrayType::get(builder.getI8Type());
        ptrTy = cc::PointerType::get(eleTy);
        vecPtr = cc::SequenceDataOp::create(builder, loc, ptrTy, args[0]);
        auto bits = svecTy.getElementType().getIntOrFloatBitWidth();
        assert(bits > 0);
        auto scale =
            arith::ConstantIntOp::create(builder, loc, args[1].getType(),
                                         cudaq::opt::convertBitsToBytes(bits));
        offset = arith::MulIOp::create(builder, loc, scale, args[1]);
      } else {
        ptrTy = cc::PointerType::get(eleTy);
        auto arrTy = cc::PointerType::get(cc::ArrayType::get(eleTy));
        vecPtr = cc::SequenceDataOp::create(builder, loc, arrTy, args[0]);
      }
      auto ptr = cc::ComputePtrOp::create(builder, loc, ptrTy, vecPtr,
                                          ArrayRef<Value>{offset});
      return stack.push(
          cc::SequenceInitOp::create(builder, loc, svecTy, ptr, args[2]));
    }

    if (funcName == "range") {
      IRBuilder irBuilder(builder.getContext());
      auto i64Ty = builder.getI64Type(); // element type
      if (funcArity == 1) {
        [[maybe_unused]] auto result =
            irBuilder.loadIntrinsic(module, setCudaqRangeVector);
        assert(succeeded(result) && "loading intrinsic should never fail");
        auto upVal = args[0];
        auto upper = cc::CastOp::create(builder, loc, i64Ty, upVal,
                                        cc::CastOpMode::Unsigned);
        auto buffer = cc::AllocaOp::create(builder, loc, i64Ty, upper);
        auto sequenceTy = cc::SequenceType::get(i64Ty);
        auto call =
            func::CallOp::create(builder, loc, sequenceTy, setCudaqRangeVector,
                                 ValueRange{buffer, upper});
        return stack.push(call.getResult(0));
      }
      assert(funcArity == 3);
      [[maybe_unused]] auto result =
          irBuilder.loadIntrinsic(module, setCudaqRangeVectorTriple);
      assert(succeeded(result) && "loading intrinsic should never fail");
      Value start = cc::CastOp::create(builder, loc, i64Ty, args[0],
                                       cc::CastOpMode::Signed);
      Value stop = cc::CastOp::create(builder, loc, i64Ty, args[1],
                                      cc::CastOpMode::Signed);
      Value step = cc::CastOp::create(builder, loc, i64Ty, args[2],
                                      cc::CastOpMode::Signed);
      auto lengthCall =
          func::CallOp::create(builder, loc, i64Ty, getCudaqSizeFromTriple,
                               ValueRange{start, stop, step});
      Value length = lengthCall.getResult(0);
      auto buffer = cc::AllocaOp::create(builder, loc, i64Ty, length);
      auto sequenceTy = cc::SequenceType::get(i64Ty);
      auto call = func::CallOp::create(builder, loc, sequenceTy,
                                       setCudaqRangeVectorTriple,
                                       ValueRange{buffer, start, stop, step});
      return stack.push(call.getResult(0));
    }

    if (funcName == "device_call") {
      // Generate the high-level DeviceCallOp.
      Value deviceId;
      auto funcConst = args[0].getDefiningOp<func::ConstantOp>();
      std::size_t argsOffset = 1;
      if (!funcConst) {
        deviceId = args[0];
        funcConst = args[1].getDefiningOp<func::ConstantOp>();
        ++argsOffset;
      }
      auto symbol = funcConst.getValue();
      auto devFunc = module.lookupSymbol<func::FuncOp>(symbol);
      devFunc->setAttr(cudaq::deviceCallAttrName, builder.getUnitAttr());
      auto devFuncTy = cast<FunctionType>(funcConst.getType());

      auto maybeGPULaunchParams =
          [&]() -> std::optional<std::pair<std::size_t, std::size_t>> {
        if (!functionDecl->isTemplateInstantiation())
          return std::nullopt;

        auto *tsi = functionDecl->getTemplateSpecializationInfo();
        if (!tsi)
          return std::nullopt;

        const auto *tArgs = tsi->TemplateArguments;
        // Should have 4 TemplateParams here: 2 for the block and thread/block
        // and 2 for the function and variadic pack types.
        if (tArgs->size() != 4)
          return std::nullopt;

        const clang::TemplateArgument &numBlocksArg = tArgs->get(0);
        if (numBlocksArg.getKind() != clang::TemplateArgument::Integral)
          return std::nullopt;
        std::size_t numBlocks = numBlocksArg.getAsIntegral().getLimitedValue();

        // Extract numThreads (second argument)
        const clang::TemplateArgument &numThreadsArg = tArgs->get(1);
        if (numThreadsArg.getKind() != clang::TemplateArgument::Integral)
          return std::nullopt;
        std::size_t numThreads =
            numThreadsArg.getAsIntegral().getLimitedValue();

        return std::make_pair(numBlocks, numThreads);
      }();

      SmallVector<Value> processedArgs;
      for (std::size_t i = 0; i < args.size(); i++) {
        if (i < argsOffset || !cc::isDevicePtr(args[i].getType())) {
          processedArgs.push_back(args[i]);
          continue;
        }
        // Resolve the raw pointer from this device_ptr handle.
        Value result = cc::ResolveDevicePtrOp::create(
            builder, loc, devFuncTy.getInputs()[i - argsOffset], args[i]);
        processedArgs.push_back(result);
      }

      auto callArgs = convertKernelArgs(loc, argsOffset, processedArgs,
                                        devFuncTy.getInputs(), x);
      const auto byRefVecArgIndices =
          buildByRefVecArgIndicesAttr(builder, x, argsOffset - 1);

      auto devCall = [&]() {
        if (maybeGPULaunchParams) {
          const auto [numBlocks, numThreads] = maybeGPULaunchParams.value();
          const Value blocks = arith::ConstantIntOp::create(
              builder, loc, builder.getI64Type(), numBlocks);
          const Value threadsPerBlock = arith::ConstantIntOp::create(
              builder, loc, builder.getI64Type(), numThreads);
          return cc::DeviceCallOp::create(
              builder, loc, devFuncTy.getResults(), symbol, ValueRange{blocks},
              ValueRange{threadsPerBlock}, deviceId, callArgs, ArrayAttr{},
              ArrayAttr{}, byRefVecArgIndices);
        }
        return cc::DeviceCallOp::create(builder, loc, devFuncTy.getResults(),
                                        symbol, ValueRange{}, ValueRange{},
                                        deviceId, callArgs, ArrayAttr{},
                                        ArrayAttr{}, byRefVecArgIndices);
      }();
      if (devFuncTy.getResults().empty())
        return true;
      return stack.push(devCall.getResult(0));
    }

    const bool inCudaqDirect = isInDirectNamespace(func, "cudaq");

    // QEC operations
    if (funcName == "detector" && inCudaqDirect) {
      SmallVector<Value> measurements;
      measurements.reserve(args.size());
      for (auto arg : args) {
        Value v = loadHandleIfPointer(builder, loc, arg);
        measurements.push_back(loadHandleVectorIfPointer(builder, loc, v));
      }
      qec::DetectorOp::create(builder, loc, measurements);
      return true;
    }

    if (funcName == "logical_observable" && inCudaqDirect) {
      std::int64_t obsIndex = 0;
      const bool hasIndexParam =
          func->getNumParams() == 2 &&
          func->getParamDecl(1)->getType()->isIntegerType();
      if (hasIndexParam) {
        const clang::Expr *idxExpr = x->getArg(1);
        auto evaluated = idxExpr->getIntegerConstantExpr(*astContext);
        if (!evaluated) {
          reportClangError(
              x, mangler,
              "`cudaq::logical_observable` requires a compile-time constant "
              "`observable_index`");
          return false;
        }
        if ((evaluated->isSigned() && evaluated->isNegative()) ||
            evaluated->getActiveBits() > 63) {
          reportClangError(x, mangler,
                           "`cudaq::logical_observable` `observable_index` "
                           "must be in the range [0, 2^63 - 1]");
          return false;
        }
        obsIndex = evaluated->getSExtValue();
        args.pop_back();
      }

      SmallVector<Value> measurements;
      measurements.reserve(args.size());
      for (auto arg : args) {
        Value v = loadHandleIfPointer(builder, loc, arg);
        measurements.push_back(loadHandleVectorIfPointer(builder, loc, v));
      }

      // Skip the `observableIndex` attribute for the default 0 so the
      // printed IR matches the spec shape (no `index 0` literal).
      auto idxAttr =
          (obsIndex == 0) ? IntegerAttr{} : builder.getI64IntegerAttr(obsIndex);
      qec::ObservableOp::create(builder, loc, measurements, idxAttr);
      return true;
    }

    if (funcName == "detectors" && inCudaqDirect) {
      Value prev = loadHandleVectorIfPointer(builder, loc, args[0]);
      Value curr = loadHandleVectorIfPointer(builder, loc, args[1]);
      qec::DetectorsOp::create(builder, loc, prev, curr);
      return true;
    }

    // Finally, flag the call as an error except anything in cudaq::solvers or
    // cudaq::qec.
    if (!isInNamespace(func, "solvers") && !isInNamespace(func, "qec")) {
      TODO_loc(loc, "unknown function, " + funcName + ", in cudaq namespace");
    }
  } // end in cudaq namespace

  if (isInNamespace(func, "std")) {
    if (funcName == "reverse") {
      // For a `std::vector<T>`, the arguments will be pointers into the data
      // buffer. Create a loop that interchanges pairs as $(a_0, a_1-1)$,
      // $(a_0+1, a_1-2)$, ... until $a_0 + n \ge a_1 - n - 1$.
      auto i64Ty = builder.getI64Type();
      auto hiInt = cc::CastOp::create(builder, loc, i64Ty, args[1]);
      auto loInt = cc::CastOp::create(builder, loc, i64Ty, args[0]);
      auto ptrTy = cast<cc::PointerType>(args[0].getType());
      auto eleTy = ptrTy.getElementType();
      auto arrTy = dyn_cast<cc::ArrayType>(eleTy);
      if (arrTy) {
        eleTy = arrTy.getElementType();
        ptrTy = cc::PointerType::get(eleTy);
      } else {
        arrTy = cc::ArrayType::get(eleTy);
      }
      auto eleSize = eleTy.getIntOrFloatBitWidth();
      auto adjust = getConstantInt(builder, loc, eleSize / 4, i64Ty);
      auto dist = arith::SubIOp::create(builder, loc, hiInt, loInt);
      Value iters = arith::DivSIOp::create(builder, loc, dist, adjust);
      auto ptrArrTy = cc::PointerType::get(arrTy);
      Value basePtr = cc::CastOp::create(builder, loc, ptrArrTy, args[0]);
      auto bodyBuilder = [&](OpBuilder &builder, Location loc, Region &,
                             Block &block) {
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(&block);
        auto iterIdx = block.getArgument(0);
        auto ptrA =
            cc::ComputePtrOp::create(builder, loc, ptrTy, basePtr, iterIdx);
        auto one = arith::ConstantIntOp::create(builder, loc, i64Ty, 1);
        auto iters1 = arith::SubIOp::create(builder, loc, iters, one);
        Value hiIdx = arith::SubIOp::create(builder, loc, iters1, iterIdx);
        auto ptrB =
            cc::ComputePtrOp::create(builder, loc, ptrTy, basePtr, hiIdx);
        Value loadA = cc::LoadOp::create(builder, loc, ptrA);
        Value loadB = cc::LoadOp::create(builder, loc, ptrB);
        cc::StoreOp::create(builder, loc, loadA, ptrB);
        cc::StoreOp::create(builder, loc, loadB, ptrA);
      };
      auto idxTy = builder.getI64Type();
      auto idxIters = cudaq::cc::CastOp::create(
          builder, loc, idxTy, iters, cudaq::cc::CastOpMode::Unsigned);
      opt::factory::createInvariantLoop(builder, loc, idxIters, bodyBuilder);
      return true;
    }
    if (funcName == "get") {
      auto *stdGetSpec = cast<clang::FunctionDecl>(callee);
      auto &specArgs = *stdGetSpec->getTemplateSpecializationArgs();
      // The result of `std::get` is a reference to the element.
      auto elementTy = convertType(x->getType());
      if (!elementTy)
        return false;
      auto resultTy = cc::PointerType::get(*elementTy);
      auto fixIfTuple = [&](std::int32_t &offset) {
        if (tuplesAreReversed) {
          auto *rd = x->getArg(0)->getType().getTypePtr()->getAsRecordDecl();
          if (rd->getName() == "tuple") {
            auto ptrTy = cast<cc::PointerType>(args[0].getType());
            auto strTy = cast<cc::StructType>(ptrTy.getElementType());
            offset = strTy.getMembers().size() - offset - 1;
          }
        }
      };
      // The first specialization arg is either a type or an integer value.
      if (specArgs[0].getKind() == clang::TemplateArgument::ArgKind::Integral) {
        std::int32_t offset = specArgs[0].getAsIntegral().getExtValue();
        fixIfTuple(offset);
        auto ptr =
            cc::ComputePtrOp::create(builder, loc, resultTy, args[0],
                                     ArrayRef<cc::ComputePtrArg>{offset});
        return stack.push(cc::LoadOp::create(builder, loc, ptr));
      }
      auto *selectTy = specArgs[0].getAsType().getTypePtr();
      assert(specArgs[1].getKind() == clang::TemplateArgument::ArgKind::Pack);
      std::int32_t offset = 0;
      for (auto &templateArg : specArgs[1].pack_elements()) {
        if (templateArg.getAsType().getTypePtr() == selectTy) {
          fixIfTuple(offset);
          auto ptr =
              cc::ComputePtrOp::create(builder, loc, resultTy, args[0],
                                       ArrayRef<cc::ComputePtrArg>{offset});
          return stack.push(cc::LoadOp::create(builder, loc, ptr));
        }
        ++offset;
      }
    }
  }

  if (func->isVariadic()) {
    reportClangError(x, mangler,
                     "cannot call variadic function from quantum kernel");
    return false;
  }

  // If we get here, and the CallExpr takes qubits or qreg and it must be
  // another kernel call.
  auto mlirFuncTy = cast<FunctionType>(calleeOp.getType());
  auto funcResults = mlirFuncTy.getResults();
  auto convertedArgs =
      convertKernelArgs(loc, 0, args, mlirFuncTy.getInputs(), x);
  auto call =
      func::CallIndirectOp::create(builder, loc, funcResults, calleeOp,
                                   convertedArgs, ArrayAttr{}, ArrayAttr{});
  if (call.getNumResults() > 0) {
    if (call.getNumResults() != 1) {
      reportClangError(x, mangler, "expect exactly one return value");
      return false;
    }
    if (cc::isDynamicType(call.getResult(0).getType())) {
      // The callee returns the dynamic parts of its result, a vector or a
      // struct that has a vector member, possibly nested, in heap memory. That
      // is the responsibility of this side, which moves it to its own stack and
      // frees the heap storage.
      auto irBuilder = cudaq::IRBuilder::atBlockEnd(module.getBody());
      if (failed(irBuilder.loadIntrinsic(module, "__nvqpp_vectorCopyToStack")))
        module.emitError("failed to load intrinsic");
      return stack.push(opt::marshal::copyDynamicValueToStack(
          loc, builder, call.getResult(0)));
    }
    return stack.push(call.getResult(0));
  }
  return true;
}

QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::CallExpr *x) {
  OperandStack stack;
  if (!traverseOperands(x->children(), stack))
    return fail();
  return finishOperands(lowerCall(x, stack), stack);
}

std::optional<std::string> QuakeBridgeVisitor::isInterceptedSubscriptOperator(
    clang::CXXOperatorCallExpr *x) {
  if (isSubscriptOperator(x->getOperator())) {
    if (auto decl = dyn_cast<clang::CXXMethodDecl>(x->getCalleeDecl())) {
      auto typeName = decl->getParent()->getNameAsString();
      if (isInNamespace(decl, "cudaq")) {
        if (isCudaQType(typeName))
          return {typeName};
      } else if (isInNamespace(decl, "std")) {
        if (typeName == "vector")
          return {typeName};
      } else if (isInNamespace(decl, "std")) {
        if (typeName == "_Bit_reference" || typeName == "__bit_reference" ||
            typeName == "__bit_const_reference")
          return {typeName};
      }
    }
  }
  return {};
}

QuakeBridgeVisitor::Result
QuakeBridgeVisitor::visit(clang::CXXOperatorCallExpr *x) {
  OperandStack stack;
  if (!traverseOperands(x->children(), stack))
    return fail();
  // Is this an operator[] that we're converting?
  if (isInterceptedSubscriptOperator(x))
    // Yes, so skip lowering it as a call.
    return finishOperands(lowerOperatorCall(x, stack), stack);
  if (auto *func = dyn_cast_or_null<clang::FunctionDecl>(x->getCalleeDecl()))
    if (isCallOperator(x) || (isInClassInNamespace(func, "qudit", "cudaq") &&
                              isExclaimOperator(x->getOperator())))
      return finishOperands(lowerOperatorCall(x, stack), stack);

  // Otherwise, lower it as a call, and then as an operator.
  return finishOperands(lowerCall(x, stack) && lowerOperatorCall(x, stack),
                        stack);
}

bool QuakeBridgeVisitor::hasTOSEntryKernel(OperandStack &stack) {
  if (auto fn = stack.peek().getDefiningOp<func::ConstantOp>()) {
    auto name = fn.getValue().str();
    for (auto fdPair : functionsToEmit)
      if (getCudaqKernelName(fdPair.first) == name)
        return true;
  }
  return false;
}

bool QuakeBridgeVisitor::lowerOperatorCall(clang::CXXOperatorCallExpr *x,
                                           OperandStack &stack) {
  auto loc = toLocation(x->getSourceRange());

  // Helper to replace the operator[] function name with the value, v.
  auto replaceTOSValue = [&](Value v) {
    [[maybe_unused]] auto funcVal = stack.pop();
    assert(funcVal.getDefiningOp<func::ConstantOp>());
    return stack.push(v);
  };
  if (auto typeNameOpt = isInterceptedSubscriptOperator(x)) {
    auto &typeName = *typeNameOpt;
    if (isCudaQType(typeName)) {
      auto idx_var = stack.pop();
      auto qreg_var = stack.pop();
      auto *arg0 = x->getArg(0);
      if (isa<clang::MemberExpr>(arg0)) {
        // This is a subscript operator on a data member and the type is a
        // quantum type (likely a `qview`). This can only happen in a quantum
        // `struct`, which the spec says must be one-level deep at most and must
        // only contain references to qubits explicitly allocated in other
        // variables. `qreg_var` will be a `quake.get_member`. Do not add this
        // extract `Op` to the symbol table, but always generate a new
        // `quake.extract_ref` `Op` to get the exact qubit (reference) value.
        auto address_qubit =
            cudaq::quake::ExtractRefOp::create(builder, loc, qreg_var, idx_var);
        return replaceTOSValue(address_qubit);
      }
      // Get name of the qreg, e.g. qr, and use it to construct a name for the
      // element, which is intended to be qr%n when n is the index of the
      // accessed qubit.
      if (!isa<clang::DeclRefExpr>(arg0))
        reportClangError(x, mangler,
                         "internal error: expected a variable name");
      StringRef qregName = getNamedDecl(arg0)->getName();
      auto name = createQubitSymbolTableName(qregName, idx_var, allocator);

      // If the name exists in the symbol table, return its stored value.
      if (symbolTable.count(name))
        return replaceTOSValue(symbolTable.lookup(name));

      // Otherwise create an operation to access the qubit, store that value
      // in the symbol table, and return the AddressQubit operation's
      // resulting value.
      auto address_qubit =
          cudaq::quake::ExtractRefOp::create(builder, loc, qreg_var, idx_var);

      // NB: varName is built from the variable name *and* the index value. This
      // front-end optimization is likely unnecessary as the compiler can always
      // canonicalize and merge identical quake.extract_ref operations.
      symbolTable.insert(name, address_qubit);
      return replaceTOSValue(address_qubit);
    }
    if (typeName == "vector") {
      // Here we have something like vector<float> theta, and in the kernel, we
      // are accessing it like theta[i].
      auto indexVar = stack.pop();
      auto svec = stack.pop();
      if (isa<cc::PointerType>(svec.getType()))
        svec = cc::LoadOp::create(builder, loc, svec);
      if (!isa<cc::SequenceType>(svec.getType())) {
        TODO_x(loc, x, mangler, "vector dereference");
        return false;
      }
      auto eleTy = cast<cc::SequenceType>(svec.getType()).getElementType();
      if (eleTy == builder.getI1Type())
        eleTy = builder.getI8Type();
      auto elePtrTy = cc::PointerType::get(eleTy);
      auto eleArrTy = cc::PointerType::get(cc::ArrayType::get(eleTy));
      auto vecPtr = cc::SequenceDataOp::create(builder, loc, eleArrTy, svec);
      auto eleAddr = cc::ComputePtrOp::create(builder, loc, elePtrTy, vecPtr,
                                              ValueRange{indexVar});
      return replaceTOSValue(eleAddr);
    }
    if (typeName == "_Bit_reference" || typeName == "__bit_reference" ||
        typeName == "__bit_const_reference") {
      // For vector<bool>, on the kernel side this is represented as a sequence
      // of byte-sized boolean values (true and false). On the host side, C++ is
      // likely going to pack the booleans as bits in words.
      auto indexVar = stack.pop();
      auto svec = stack.pop();
      assert(isa<cc::SequenceType>(svec.getType()));
      auto i8Ty = builder.getI8Type();
      auto elePtrTy = cc::PointerType::get(i8Ty);
      auto eleArrTy = cc::PointerType::get(cc::ArrayType::get(i8Ty));
      auto vecPtr = cc::SequenceDataOp::create(builder, loc, eleArrTy, svec);
      auto eleAddr = cc::ComputePtrOp::create(builder, loc, elePtrTy, vecPtr,
                                              ValueRange{indexVar});
      auto i1PtrTy = cc::PointerType::get(builder.getI1Type());
      auto i1Cast = cudaq::cc::CastOp::create(builder, loc, i1PtrTy, eleAddr);
      return replaceTOSValue(i1Cast);
    }
    TODO_loc(loc, "unhandled operator call for quake conversion");
  }

  if (auto *func = dyn_cast_or_null<clang::FunctionDecl>(x->getCalleeDecl())) {
    // Lower <any>::operator()(...)
    if (isCallOperator(x)) {
      auto funcArity = func->getNumParams();
      SmallVector<Value> args = stack.last(funcArity);
      auto tos = stack.pop();
      auto tosTy = tos.getType();
      auto ptrTy = dyn_cast<cc::PointerType>(tosTy);
      bool isEntryKernel = hasTOSEntryKernel(stack);
      if ((ptrTy && isa<cc::StructType>(ptrTy.getElementType())) ||
          isEntryKernel) {
        // The call operator has an object in the call position, so we want to
        // replace it with an indirect call to the func::ConstantOp.
        auto indirect = stack.pop();
        auto funcTy = cast<FunctionType>(indirect.getType());
        auto convertedArgs =
            convertKernelArgs(loc, 0, args, funcTy.getInputs(), x);
        auto call = func::CallIndirectOp::create(
            builder, loc, funcTy.getResults(), indirect, convertedArgs,
            ArrayAttr{}, ArrayAttr{});
        if (call.getResults().empty())
          return true;
        return stack.push(call.getResult(0));
      }
      auto indCallTy = [&]() -> cc::IndirectCallableType {
        if (ptrTy) {
          auto ty = dyn_cast<cc::IndirectCallableType>(ptrTy.getElementType());
          if (ty)
            return ty;
        }
        return dyn_cast<cc::IndirectCallableType>(tosTy);
      }();
      if (indCallTy) {
        [[maybe_unused]] auto discardedCallOp = stack.pop();
        auto funcTy = cast<FunctionType>(indCallTy.getSignature());
        auto call = cc::CallIndirectCallableOp::create(
            builder, loc, funcTy.getResults(), tos, args);
        if (call.getResults().empty())
          return true;
        return stack.push(call.getResult(0));
      }
      auto callableTy = cast<cc::CallableType>(tosTy);
      auto callInd = cc::CallCallableOp::create(
          builder, loc, callableTy.getSignature().getResults(), tos, args);
      if (callInd.getResults().empty()) {
        stack.pop();
        return true;
      }
      return replaceTOSValue(callInd.getResult(0));
    }

    // Lower cudaq::qudit<>::operator!()
    if (isInClassInNamespace(func, "qudit", "cudaq") &&
        isExclaimOperator(x->getOperator())) {
      auto qubit = stack.pop();
      negations.push_back(qubit);
      return replaceTOSValue(qubit);
    }
  }
  return true;
}

/// When traversing an expression such as `Kernel{}` or `Kernel()`, the object
/// may be passed to a function that needs a special callable object rather than
/// just the object. In order to make sure the call operator is already
/// declared, it is added here if needed to the module.
/// This method must only be called from a Traverse<Foo> method.
void QuakeBridgeVisitor::maybeAddCallOperationSignature(clang::Decl *x) {
  while (x) {
    if (auto *classDecl = dyn_cast<clang::CXXRecordDecl>(x)) {
      auto *callOperDecl = findCallOperator(classDecl);
      if (callOperDecl && isKernelEntryPoint(callOperDecl)) {
        auto loc = toLocation(callOperDecl);
        auto callOperTy = convertType(callOperDecl->getType());
        if (!callOperTy)
          emitFatalError(loc, "expected type for call operator");
        auto kernelName = generateCudaqKernelName(callOperDecl);
        getOrAddFunc(loc, kernelName, peelPointerFromFunction(*callOperTy));
      }
      return;
    }
    if (isa<clang::NamespaceDecl, clang::TranslationUnitDecl>(x))
      return;
    x = cast<clang::Decl>(x->getDeclContext()->getParent());
  }
}

QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::InitListExpr *x) {
  if (x->isSyntacticForm()) {
    // The syntactic form is the surface level syntax as typed by the user. This
    // isn't really all that helpful during the lowering process. We want to
    // deal with the semantic form. See below.
    auto loc = toLocation(x);
    if (x->getNumInits() != 0)
      TODO_loc(loc, "initializer list containing elements");
    return std::nullopt;
  }

  // If the initializer-list is possibly a Callable type, preemptively add the
  // signature of the call operation (`operator()`) to the Module if not
  // present.
  if (auto *ty = x->getType().getTypePtr())
    if (auto *tyDecl = ty->getAsRecordDecl())
      maybeAddCallOperationSignature(tyDecl);

  // Since an initializer-list can be empty (no objects), the type is needed to
  // know what to do when there are no values.
  auto initListTy = convertType(x->getType());
  if (!initListTy)
    return fail();

  // The aggregate is built in memory on the stack. Only the outermost list is
  // checked, as it is sized for the whole aggregate. Nested lists are built in
  // place within it and must not be reported again.
  bool outermost = !insideInitializerList;
  if (outermost && !initializerIsGlobal &&
      isa<cc::StructType, cc::ArrayType>(*initListTy) &&
      countScalarElements(*initListTy) > largeInitializerElements)
    reportClangWarning(x, mangler,
                       "initializing a large aggregate on the stack; consider "
                       "a smaller aggregate");

  // Now visit the elements of the list, if any.
  OperandStack stack;
  bool saveInsideInitializerList = insideInitializerList;
  insideInitializerList = true;
  bool ok = traverseOperands(x->children(), stack);
  insideInitializerList = saveInsideInitializerList;
  if (!ok)
    return fail();

  // And finish the post-order traversal.
  return finishOperands(lowerInitList(x, stack, *initListTy), stack);
}

bool QuakeBridgeVisitor::lowerInitList(clang::InitListExpr *x,
                                       OperandStack &stack, Type initListTy) {
  auto loc = toLocation(x);
  std::int32_t size = x->getNumInits();
  // An array whose list has fewer elements than the array is completed with
  // the array filler. Only zero filling is supported.
  auto *filler = x->getArrayFiller();
  // An aggregate filler is an initializer list whose elements are all implicit
  // zeros.
  auto isZeroFiller = [](auto &self, clang::Expr *e) -> bool {
    if (!e || isa<clang::ImplicitValueInitExpr>(e))
      return true;
    auto *list = dyn_cast<clang::InitListExpr>(e);
    if (!list)
      return false;
    for (auto *init : list->inits())
      if (!self(self, init))
        return false;
    return !list->hasArrayFiller() || self(self, list->getArrayFiller());
  };
  auto fillerIsZero = [&]() { return isZeroFiller(isZeroFiller, filler); };
  if (size == 0) {
    // Nothing in the list. Allocate the type. Scalars and arrays are zero
    // initialized, since `T x{}` and `T x[N] = {}` value initialize them.
    auto alloca = cc::AllocaOp::create(builder, loc, initListTy);
    if (isa<IntegerType, FloatType, cc::ArrayType>(initListTy)) {
      if (!fillerIsZero() || !zeroInitializeMemory(builder, loc, alloca)) {
        TODO_x(loc, x, mangler, "empty initializer list for this type");
        return false;
      }
    }
    return stack.push(alloca);
  }

  // List has 1 or more members.
  if (size == 1 && isa<clang::MaterializeTemporaryExpr>(x->getInit(0)))
    if (auto alloc = stack.peek().getDefiningOp<cudaq::cc::AllocaOp>())
      if (auto arrTy = dyn_cast<cudaq::cc::ArrayType>(initListTy))
        if (alloc.getElementType() == arrTy.getElementType())
          return true;
  auto last = stack.last(size);
  bool allRef = std::all_of(last.begin(), last.end(), [](auto v) {
    return isa<cudaq::quake::RefType, cudaq::quake::VeqType>(v.getType());
  });
  if (allRef && isa<cudaq::quake::StruqType>(initListTy))
    return stack.push(
        cudaq::quake::MakeStruqOp::create(builder, loc, initListTy, last));

  if (allRef && !isa<cc::StructType>(initListTy)) {
    // Initializer list contains all quantum reference types. In this case we
    // want to create quake code to concatenate the references into a veq.
    // This is always a veq, even when the list has a single member.
    auto veqTy = [&]() -> cudaq::quake::VeqType {
      unsigned size = 0;
      for (auto v : last) {
        if (auto veqTy = dyn_cast<cudaq::quake::VeqType>(v.getType())) {
          if (!veqTy.hasSpecifiedSize())
            return cudaq::quake::VeqType::getUnsized(builder.getContext());
          size += veqTy.getSize();
        } else {
          ++size;
        }
      }
      return cudaq::quake::VeqType::get(builder.getContext(), size);
    }();
    return stack.push(
        cudaq::quake::ConcatOp::create(builder, loc, veqTy, last));
  }

  // These initializer expressions are not quantum references. In this case, we
  // allocate some memory for a variable and store the init list elements there.
  auto structTy = dyn_cast<cc::StructType>(initListTy);
  std::int32_t structMems = structTy ? structTy.getMembers().size() : 0;
  std::int32_t numEles = structMems ? size / structMems : size;
  // The declared size of an array can be larger than the list. The remaining
  // elements are zero filled below.
  if (auto declTy = dyn_cast<cc::ArrayType>(initListTy))
    if (!declTy.isUnknownSize() && declTy.getSize() > numEles) {
      if (!fillerIsZero()) {
        TODO_x(loc, x, mangler, "array filler that is not a zero value");
        return false;
      }
      numEles = declTy.getSize();
    }
  // Generate the array size value.
  Value arrSize =
      arith::ConstantIntOp::create(builder, loc, builder.getI64Type(), numEles);

  // Allocate the required memory chunk.
  Type eleTy = [&]() {
    if (auto arrTy = dyn_cast<cc::ArrayType>(initListTy))
      return arrTy.getElementType();
    return initListTy;
  }();

  bool lastValuesAreConstant = [&]() {
    for (Value v : last)
      if (!opt::factory::maybeValueOfFloatConstant(v))
        return false;
    return true;
  }();

  if (initializerIsGlobal && lastValuesAreConstant) {
    static unsigned counter = 0;
    auto *ctx = builder.getContext();
    // The elements after the end of the list are zero.
    std::int32_t globalSize = std::max(size, numEles);
    auto globalTy = cc::ArrayType::get(ctx, eleTy, globalSize);
    SmallVector<Attribute> values;
    auto f64Ty = builder.getF64Type();
    for (Value v : last) {
      auto fp = opt::factory::maybeValueOfFloatConstant(v);
      values.push_back(FloatAttr::get(f64Ty, *fp));
    }
    values.resize(globalSize, FloatAttr::get(f64Ty, 0.0));
    // NB: Unfortunately, the LLVM-IR dialect doesn't lower DenseF64ArrayAttr to
    // LLVM IR without throwing errors.
    auto tensorTy = RankedTensorType::get(globalSize, eleTy);
    auto f64Attr = DenseElementsAttr::get(tensorTy, values);
    // Create a unique name.
    std::string name = "__nvqpp__rodata_init_" + std::to_string(counter++);
    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToEnd(module.getBody());
      cc::GlobalOp::create(builder, loc, globalTy, name, f64Attr,
                           /*constant=*/true, /*external=*/false)
          .setPrivate();
    }
    auto ptrTy = cc::PointerType::get(globalTy);
    auto globalInit = cc::AddressOfOp::create(builder, loc, ptrTy, name);
    return stack.push(globalInit);
  }

  // If quantum, use value semantics with cc insert / extract value.
  if (isa<cudaq::quake::StruqType>(eleTy))
    return stack.push(
        cudaq::quake::MakeStruqOp::create(builder, loc, eleTy, last));

  // A list that initializes an array is always an array allocation, even when
  // it has a single element. Otherwise, `arr[0]` would index a scalar.
  bool allocateArray = numEles > 1 || isa<cc::ArrayType>(initListTy);

  // An aggregate member is lowered by its own initializer list into a
  // temporary. Instead of copying the temporary into the member, build the
  // member in place: allocate this aggregate before the first temporary and
  // use the member's address in place of the temporary. This is only done for
  // a struct, and only when all the uses of the temporary are in this block.
  SmallVector<std::int32_t> inPlace;
  cc::AllocaOp earliest;
  if (structMems && !allocateArray) {
    auto *block = builder.getInsertionBlock();
    for (auto iter : llvm::enumerate(last)) {
      auto temp = iter.value().getDefiningOp<cc::AllocaOp>();
      auto ptrTy = dyn_cast<cc::PointerType>(iter.value().getType());
      if (!temp || !ptrTy || temp->getBlock() != block ||
          ptrTy.getElementType() != structTy.getMembers()[iter.index()] ||
          !isa<cc::StructType, cc::ArrayType>(ptrTy.getElementType()))
        continue;
      if (!llvm::all_of(temp->getUsers(), [&](Operation *user) {
            return user->getBlock() == block;
          }))
        continue;
      // A temporary that is the value of more than one member is not forwarded.
      if (llvm::count(last, iter.value()) != 1)
        continue;
      inPlace.push_back(iter.index());
      if (!earliest || temp->isBeforeInBlock(earliest))
        earliest = temp;
    }
  }

  Value alloca;
  SmallVector<std::pair<Value, Value>> forwards;
  {
    OpBuilder::InsertionGuard guard(builder);
    if (earliest)
      builder.setInsertionPoint(earliest);
    alloca = allocateArray ? cc::AllocaOp::create(builder, loc, eleTy, arrSize)
                           : cc::AllocaOp::create(builder, loc, eleTy);
    for (auto index : inPlace) {
      auto memberTy = structTy.getMembers()[index];
      Value memberPtr =
          cc::ComputePtrOp::create(builder, loc, cc::PointerType::get(memberTy),
                                   alloca, ArrayRef<cc::ComputePtrArg>{index});
      forwards.emplace_back(last[index], memberPtr);
    }
  }
  // The member is initialized where the temporary was. Use its address.
  for (auto [temp, memberPtr] : forwards) {
    temp.replaceAllUsesWith(memberPtr);
    temp.getDefiningOp()->erase();
  }

  // Store the values in the allocated memory
  for (auto iter : llvm::enumerate(last)) {
    std::int32_t i = iter.index();
    // This member was built in place.
    if (llvm::is_contained(inPlace, i))
      continue;
    auto v = iter.value();
    Value ptr;
    if (structMems) {
      if (allocateArray) {
        auto ptrTy =
            cc::PointerType::get(structTy.getMembers()[i % structMems]);
        ptr = cc::ComputePtrOp::create(
            builder, loc, ptrTy, alloca,
            ArrayRef<cc::ComputePtrArg>{i / structMems, i % structMems});
      } else {
        auto ptrTy = cc::PointerType::get(structTy.getMembers()[i]);
        ptr = cc::ComputePtrOp::create(builder, loc, ptrTy, alloca,
                                       ArrayRef<cc::ComputePtrArg>{i});
      }
    } else {
      if (allocateArray) {
        auto ptrTy = cc::PointerType::get(eleTy);
        ptr = cc::ComputePtrOp::create(builder, loc, ptrTy, alloca,
                                       ArrayRef<cc::ComputePtrArg>{i});
      } else {
        auto arrTy = cc::PointerType::get(cc::ArrayType::get(eleTy));
        auto cast = cc::CastOp::create(builder, loc, arrTy, alloca);
        auto ptrTy = cc::PointerType::get(eleTy);
        ptr = cc::ComputePtrOp::create(builder, loc, ptrTy, cast,
                                       ArrayRef<cc::ComputePtrArg>{i});
      }
    }
    // A member that is itself an aggregate is a pointer to the memory
    // initialized by its own initializer list. Copy it into the member.
    auto memberTy = cast<cc::PointerType>(ptr.getType()).getElementType();
    if (v.getType() != memberTy)
      if (auto vPtrTy = dyn_cast<cc::PointerType>(v.getType()))
        if (vPtrTy.getElementType() == memberTy &&
            isa<cc::StructType, cc::ArrayType>(memberTy))
          v = cc::LoadOp::create(builder, loc, v);
    if (!ptr || v.getType() != memberTy) {
      TODO_x(loc, x, mangler, "initializer of this type");
      return false;
    }
    cc::StoreOp::create(builder, loc, v, ptr);
  }

  // Zero fill the elements that follow the end of the list.
  if (!structMems && numEles > size)
    if (!zeroInitializeArrayTail(builder, loc, alloca, size, numEles)) {
      TODO_x(loc, x, mangler, "array filler for this element type");
      return false;
    }

  return stack.push(alloca);
}

QuakeBridgeVisitor::Result
QuakeBridgeVisitor::visit(clang::CXXConstructExpr *x) {
  // The object of a kernel class that has data members does not exist on the
  // device. Another one cannot be made there either.
  if (memberClass && x->getType()->getAsCXXRecordDecl() == memberClass) {
    reportClangError(x, mangler,
                     "cannot create an object of a kernel class that has data "
                     "members inside the kernel");
    return fail();
  }
  if (x->isElidable())
    return std::nullopt;
  bool saveInitializerIsGlobal = initializerIsGlobal;
  auto *ctor = x->getConstructor();
  if (!ctor)
    TODO_loc(toLocation(x), "C++ ctor (NULL)");
  // The ctor type is the class for which the ctor is a member.
  auto ctorTy = convertType(x->getType());
  if (!ctorTy)
    return fail();
  if (x->isStdInitListInitialization() && isa<cudaq::quake::VeqType>(*ctorTy))
    initializerIsGlobal = true;
  // FIXME: this implicit code visit setting is a hack to only visit a default
  // argument value when constructing a complex value. We should always be able
  // to visit default arguments, but we currently trip over default allocators,
  // etc.
  bool saveVisitImplicitCode = visitImplicitCode;
  if (isInClassInNamespace(ctor, "complex", "std"))
    visitImplicitCode = true;
  OperandStack stack;
  bool result = traverseOperands(x->children(), stack);
  visitImplicitCode = saveVisitImplicitCode;
  initializerIsGlobal = saveInitializerIsGlobal;
  if (!result)
    return fail();
  return finishOperands(lowerConstruct(x, stack, *ctorTy), stack);
}

static bool isAllocatorQualType(const clang::QualType &ty) {
  if (auto recordType = dyn_cast<clang::RecordType>(ty.getTypePtr()))
    return recordType->getDecl()->getName() == "allocator";
  return false;
}

static bool isInitializerListQualType(const clang::QualType &ty) {
  if (auto recordType = dyn_cast<clang::RecordType>(ty.getTypePtr()))
    return recordType->getDecl()->getName() == "initializer_list";
  return false;
}

static Type getEleTyFromVectorCtor(Type ctorTy) {
  if (auto sequenceTy = dyn_cast<cc::SequenceType>(ctorTy))
    return sequenceTy.getElementType();
  return ctorTy;
}

bool QuakeBridgeVisitor::lowerParenListInit(clang::CXXParenListInitExpr *x,
                                            OperandStack &stack, Type ty) {
  LLVM_DEBUG(llvm::dbgs() << "paren list type: " << ty << '\n');
  auto structTy = dyn_cast<cudaq::quake::StruqType>(ty);
  if (!structTy)
    return true;
  auto loc = toLocation(x);
  auto last = stack.last(structTy.getMembers().size());
  return stack.push(
      cudaq::quake::MakeStruqOp::create(builder, loc, structTy, last));
}

QuakeBridgeVisitor::Result
QuakeBridgeVisitor::visit(clang::CXXParenListInitExpr *x) {
  auto ty = convertType(x->getType());
  if (!ty)
    return fail();
  OperandStack stack;
  if (!traverseOperands(x->children(), stack))
    return fail();
  return finishOperands(lowerParenListInit(x, stack, *ty), stack);
}

bool QuakeBridgeVisitor::lowerConstruct(clang::CXXConstructExpr *x,
                                        OperandStack &stack, Type ctorTy) {
  auto loc = toLocation(x);
  auto *ctor = x->getConstructor();
  // FIXME: not every constructor has a name.
  std::string ctorName = ctor->getNameAsString();
  if (isInNamespace(ctor, "cudaq")) {
    if (x->getNumArgs() == 0) {
      if (ctorName == "qudit") {
        // This is a single qubit.
        assert(isa<cudaq::quake::RefType>(ctorTy));
        return stack.push(cudaq::quake::AllocaOp::create(builder, loc));
      }
      // These classes have template arguments that may give a compile-time
      // constant size. qarray is the only one that requires it, however.
      if (ctorName == "qreg" || ctorName == "qarray" || ctorName == "qspan") {
        [[maybe_unused]] auto veqTy = cast<cudaq::quake::VeqType>(ctorTy);
        assert(veqTy.hasSpecifiedSize());
        return stack.push(cudaq::quake::AllocaOp::create(builder, loc, ctorTy));
      }
      if (ctorName == "qvector") {
        // The default qvector ctor creates a veq of size 1.
        assert(isa<cudaq::quake::VeqType>(ctorTy));
        auto veq1Ty = cudaq::quake::VeqType::get(builder.getContext(), 1);
        return stack.push(cudaq::quake::AllocaOp::create(builder, loc, veq1Ty));
      }
    } else if (x->getNumArgs() == 1) {
      if (ctorName == "qreg") {
        // This is a cudaq::qreg(std::size_t).
        auto sizeVal = stack.pop();
        assert(isa<IntegerType>(sizeVal.getType()));
        return stack.push(cudaq::quake::AllocaOp::create(
            builder, loc,
            cudaq::quake::VeqType::getUnsized(builder.getContext()), sizeVal));
      }

      if (ctorName == "state") {
        // cudaq::state ctor can be materialized when using local simulators and
        // converting raw data to state vectors. Use a runtime helper function
        // to perform the conversion.
        Value sequence = stack.pop();
        auto stateTy = cudaq::cc::PointerType::get(
            cudaq::quake::StateType::get(builder.getContext()));
        if (auto sequenceTy =
                dyn_cast<cudaq::cc::SequenceType>(sequence.getType())) {
          auto dataTy =
              cudaq::cc::PointerType::get(sequenceTy.getElementType());
          Value data =
              cudaq::cc::SequenceDataOp::create(builder, loc, dataTy, sequence);
          auto i64Ty = builder.getI64Type();
          Value size =
              cudaq::cc::SequenceSizeOp::create(builder, loc, i64Ty, sequence);
          return stack.push(cudaq::quake::CreateStateOp::create(
              builder, loc, stateTy, ValueRange{data, size}));
        }
        if (auto alloc = sequence.getDefiningOp<cudaq::cc::AllocaOp>()) {
          Value size = alloc.getSeqSize();
          return stack.push(cudaq::quake::CreateStateOp::create(
              builder, loc, stateTy, ValueRange{alloc, size}));
        }
        TODO_loc(loc, "unhandled state constructor");
        return false;
      }

      // lambda determines: is `t` a cudaq::state* ?
      auto isStateType = [&](Type t) {
        if (auto ptrTy = dyn_cast<cc::PointerType>(t))
          return isa<cudaq::quake::StateType>(ptrTy.getElementType());
        return false;
      };

      if (ctorName == "qudit") {
        auto initials = stack.pop();
        if (isa<cudaq::quake::StateType>(initials.getType()))
          if (auto load = initials.getDefiningOp<cudaq::cc::LoadOp>())
            initials = load.getPtrvalue();
        if (isStateType(initials.getType())) {
          Value alloca = cudaq::quake::AllocaOp::create(builder, loc);
          auto veq1Ty = cudaq::quake::VeqType::get(builder.getContext(), 1);
          Value initSt = cudaq::quake::InitializeStateOp::create(
              builder, loc, veq1Ty, ValueRange{alloca, initials});
          if (auto initOp =
                  initials.getDefiningOp<cudaq::quake::CreateStateOp>())
            cudaq::quake::DeleteStateOp::create(builder, loc, initOp);
          return stack.push(
              cudaq::quake::ExtractRefOp::create(builder, loc, initSt, 0));
        }
        bool ok = false;
        if (auto ptrTy = dyn_cast<cc::PointerType>(initials.getType()))
          if (auto arrTy = dyn_cast<cc::ArrayType>(ptrTy.getElementType()))
            ok = isa<ComplexType>(arrTy.getElementType());
        if (!ok) {
          // Invalid initializer ignored, but emit an error.
          reportClangError(x, mangler, "invalid qudit initial value");
          return stack.push(cudaq::quake::AllocaOp::create(builder, loc));
        }
        auto *ctx = builder.getContext();
        auto veqTy = cudaq::quake::VeqType::get(ctx, 1);
        auto alloc = cudaq::quake::AllocaOp::create(builder, loc, veqTy);
        auto init = cudaq::quake::InitializeStateOp::create(builder, loc, veqTy,
                                                            alloc, initials);
        return stack.push(
            cudaq::quake::ExtractRefOp::create(builder, loc, init, 0));
      }
      if (ctorName == "qvector") {
        auto initials = stack.pop();
        auto *ctx = builder.getContext();
        if (isa<IntegerType>(initials.getType())) {
          // This is the cudaq::qvector(std::size_t) ctor.
          return stack.push(cudaq::quake::AllocaOp::create(
              builder, loc, cudaq::quake::VeqType::getUnsized(ctx), initials));
        }
        if (isa<cudaq::quake::StateType>(initials.getType()))
          if (auto load = initials.getDefiningOp<cudaq::cc::LoadOp>())
            initials = load.getPtrvalue();
        if (isStateType(initials.getType())) {
          Value state = initials;
          auto i64Ty = builder.getI64Type();
          auto numQubits = cudaq::quake::GetNumberOfQubitsOp::create(
              builder, loc, i64Ty, state);
          auto veqTy = cudaq::quake::VeqType::getUnsized(ctx);
          Value alloc =
              cudaq::quake::AllocaOp::create(builder, loc, veqTy, numQubits);
          Value initSt = cudaq::quake::InitializeStateOp::create(
              builder, loc, veqTy, alloc, state);
          if (auto initOp =
                  initials.getDefiningOp<cudaq::quake::CreateStateOp>())
            cudaq::quake::DeleteStateOp::create(builder, loc, initOp);
          return stack.push(initSt);
        }

        // Otherwise, it is the cudaq::qvector(std::vector<complex>) ctor.
        Value numQubits;
        Type initialsTy = initials.getType();
        if (auto ptrTy = dyn_cast<cc::PointerType>(initialsTy)) {
          if (auto arrTy = dyn_cast<cc::ArrayType>(ptrTy.getElementType())) {
            if (arrTy.isUnknownSize()) {
              if (auto allocOp = initials.getDefiningOp<cc::AllocaOp>())
                if (auto size = allocOp.getSeqSize())
                  numQubits =
                      math::CountTrailingZerosOp::create(builder, loc, size);
            } else {
              std::size_t arraySize = arrTy.getSize();
              if (!std::has_single_bit(arraySize)) {
                reportClangError(x, mangler,
                                 "state vector must be a power of 2 in length");
              }
              numQubits = arith::ConstantIntOp::create(
                  builder, loc, builder.getI64Type(),
                  std::countr_zero(arraySize));
            }
          }
        } else if (auto sequenceTy = dyn_cast<cc::SequenceType>(initialsTy)) {
          Value vecLen = cc::SequenceSizeOp::create(
              builder, loc, builder.getI64Type(), initials);
          numQubits = math::CountTrailingZerosOp::create(builder, loc, vecLen);
          auto ptrTy = cc::PointerType::get(sequenceTy.getElementType());
          initials = cc::SequenceDataOp::create(builder, loc, ptrTy, initials);
        }
        if (!numQubits) {
          reportClangError(
              x, mangler,
              "internal error: could not determine the number of qubits");
          return false;
        }
        auto veqTy = cudaq::quake::VeqType::getUnsized(ctx);
        auto alloc =
            cudaq::quake::AllocaOp::create(builder, loc, veqTy, numQubits);
        return stack.push(cudaq::quake::InitializeStateOp::create(
            builder, loc, veqTy, alloc, initials));
      }
      if ((ctorName == "qspan" || ctorName == "qview") &&
          isa<cudaq::quake::VeqType>(stack.peek().getType())) {
        // One of the qspan ctors, which effectively just makes a copy. Here we
        // omit making a copy and just forward the veq argument.
        assert(isa<cudaq::quake::VeqType>(ctorTy));
        return true;
      }
    }
  } else if (isInNamespace(ctor, "std")) {
    bool isVectorOfQubitRefs = [&]() {
      if (auto *ctor = x->getConstructor()) {
        if (isInNamespace(ctor, "std") && ctor->getNameAsString() == "vector") {
          if (stack.empty())
            return false;
          Value v = stack.peek();
          return v && isa<cudaq::quake::VeqType>(v.getType());
        }
      }
      return false;
    }();
    if (isVectorOfQubitRefs)
      return true;
    if (ctorName == "complex") {
      if (x->getNumArgs() == 2) {
        Value imag = stack.pop();
        Value real = stack.pop();
        return stack.push(complex::CreateOp::create(
            builder, loc, ComplexType::get(real.getType()), real, imag));
      }
      return x->getNumArgs() == 1 && isa<ComplexType>(stack.peek().getType());
    }
    if (ctorName == "function") {
      // Are we converting a lambda expr to a std::function?
      auto backVal = stack.peek();
      auto backTy = backVal.getType();
      if (auto ptrTy = dyn_cast<cc::PointerType>(backTy))
        backTy = ptrTy.getElementType();
      if (isa<cc::CallableType>(backTy)) {
        // Skip this constructor (for now).
        return true;
      }
      if (auto stTy = dyn_cast<cc::StructType>(backTy)) {
        if (!stTy.getMembers().empty()) {
          // TODO: We don't support a callable class with data members yet.
          TODO_loc(loc, "callable class with data members");
        }
        // Constructor generated as degenerate reference to call operator.
        auto *fromTy =
            x->getArg(0)->getType().getTypePtr()->getUnqualifiedDesugaredType();
        auto *fromDecl = dyn_cast_or_null<clang::RecordType>(fromTy)->getDecl();
        if (!fromDecl)
          TODO_loc(loc, "recovering record type for a callable");
        auto *objDecl = dyn_cast_or_null<clang::CXXRecordDecl>(fromDecl);
        if (!objDecl)
          TODO_loc(loc, "recovering C++ declaration for callable");
        auto *callOperDecl = findCallOperator(objDecl);
        if (!callOperDecl) {
          auto &de = mangler->getASTContext().getDiagnostics();
          auto id = de.getCustomDiagID(
              clang::DiagnosticsEngine::Error,
              "std::function initializer must be a callable");
          de.Report(x->getBeginLoc(), id);
          return true;
        }
        auto kernelCallTy = cast<cc::CallableType>(ctorTy);
        auto kernelName = generateCudaqKernelName(callOperDecl);
        stack.pop(); // replace value at TOS.
        return stack.push(cc::CreateLambdaOp::create(
            builder, loc, kernelCallTy, [&](OpBuilder &builder, Location loc) {
              auto args = builder.getBlock()->getArguments();
              auto call = func::CallOp::create(
                  builder, loc, kernelCallTy.getSignature().getResults(),
                  kernelName, args);
              cc::ReturnOp::create(builder, loc, call.getResults());
            }));
      }
    }
    if (ctorName == "reference_wrapper") {
      // The `reference_wrapper` class is used to guide the `qudit&` through a
      // container class (like `std::vector`). It is a NOP at the Quake level.
      [[maybe_unused]] auto tosTy = stack.peek().getType();
      assert((isa<cudaq::quake::RefType, cudaq::quake::VeqType>(tosTy)));
      return true;
    }

    if (ctorName == "vector") {
      LLVM_DEBUG(llvm::dbgs() << "processing std::vector ctor\n");
      auto processVectorCtor = [&]() -> bool {
        // This is a std::vector constructor. Check if it is constructed from a
        // constant initializer list. In that case, we'll have a AllocaOp at the
        // top of the stack that allocates a ptr<array<T x C>>, where C is
        // constant / known.
        auto desugared = x->getArg(0)->getType().getCanonicalType();
        if (isInitializerListQualType(desugared)) {
          auto allocation = stack.pop();
          if (auto ptrTy = dyn_cast<cc::PointerType>(allocation.getType()))
            if (auto arrayTy = dyn_cast<cc::ArrayType>(ptrTy.getElementType()))
              if (auto definingOp = allocation.getDefiningOp<cc::AllocaOp>())
                return stack.push(cc::SequenceInitOp::create(
                    builder, loc,
                    cc::SequenceType::get(arrayTy.getElementType()), allocation,
                    definingOp.getSeqSize()));
        }

        // Next check if its created from a size integer. Let's do a check on
        // the first argument, make sure that when we peel off all the typedefs
        // that it is an integer.
        if (auto builtInType =
                dyn_cast<clang::BuiltinType>(desugared.getTypePtr()))
          if (builtInType->isInteger() &&
              isa<IntegerType>(stack.peek().getType())) {
            // This is an integer argument, and the value on the stack is an
            // integer, so let's connect them up
            auto arrSize = stack.pop();
            auto eleTy = getEleTyFromVectorCtor(ctorTy);

            // Create sequence init op without a buffer. Allocate the required
            // memory chunk.
            Type ty =
                (eleTy == builder.getI1Type()) ? builder.getI8Type() : eleTy;
            Value alloca = cc::AllocaOp::create(builder, loc, ty, arrSize);
            // The size constructor value-initializes its elements. Use the
            // storage type here since a vector of bool occupies a byte per
            // element in the kernel. Class constructors may have other
            // defaults.
            if (isa<IntegerType, FloatType, ComplexType>(ty) &&
                !zeroFillBuffer(builder, loc, alloca, ty, arrSize)) {
              reportClangError(x, mangler,
                               "cannot value-initialize this vector buffer");
              return false;
            }

            // Create the sequence_init op
            return stack.push(cc::SequenceInitOp::create(
                builder, loc, cc::SequenceType::get(eleTy), alloca, arrSize));
          }
        return false;
      };

      // Check for vector constructors with 2 args. The first could be an
      // initializer_list or an integer, while the second should be an
      // allocator. This is the libstdc++ implementation. First, verify that the
      // second argument is the expected allocator before continuing.
      if (x->getNumArgs() == 2 &&
          isAllocatorQualType(x->getArg(1)->getType().getCanonicalType())) {
        if (processVectorCtor())
          return true;
      }

      // Check for vector constructors with 1 args. The argument could be an
      // initializer_list or an integer. This case happens when using libc++.
      if (x->getNumArgs() == 1) {
        if (processVectorCtor())
          return true;
      }

      // Disallow any default vector construction bc we don't want any calls
      // to the push_back member function, etc.
      if (ctor->isDefaultConstructor())
        reportClangError(ctor, mangler,
                         "Default std::vector<T> constructor within quantum "
                         "kernel is not allowed (cannot resize the vector).");

      if (ctor->isCopyOrMoveConstructor()) {
        // Just use the !cc.sequence<T> value at TOS. On the QPU side there is
        // no vector, only a span: a (pointer, length) pair. Copying a span
        // does not duplicate the elements, as the device has no memory to
        // spend on that, so a vector passed by value to a kernel shares the
        // caller's buffer.
        return true;
      }
    }
  }

  if (isa<cudaq::quake::StruqType>(ctorTy)) {
    if (cudaq::quake::isConstantQuantumRefType(ctorTy))
      return stack.push(cudaq::quake::AllocaOp::create(builder, loc, ctorTy));
    return true;
  }

  auto *parent = ctor->getParent();
  if (ctor->isCopyConstructor() && parent->isLambda()) {
    // Copy-ctor on a lambda. For now on the QPU device side, we do not make a
    // copy of a lambda. Any capture data will be marshalled at runtime and
    // passed as ordinary arguments via lambda lifting.
    return true;
  }

  if (ctor->isCopyOrMoveConstructor()) {
    // Just walk through copy constructors for quantum struct types.
    if (isa<cudaq::quake::StruqType>(ctorTy))
      return true;
    if (parent->isPOD()) {
      // Copy or move constructor on a POD struct. The operand is the object to
      // load the value from.
      auto fromStruct = stack.pop();
      assert(isa<cc::StructType>(ctorTy) && "POD must be a struct type");
      return stack.push(cc::LoadOp::create(builder, loc, fromStruct));
    }
    if (isa<quake::MeasureType>(ctorTy))
      return stack.push(loadHandleIfPointer(builder, loc, stack.pop()));
    if (isa<cc::StructType>(ctorTy) && cc::isDynamicType(ctorTy)) {
      // Copy or move constructor on a struct that has a dynamic member, such
      // as a std::vector. As for the constructors of a std::vector itself, the
      // value is used as is: the device side holds only spans, and copying
      // the elements is not something the device has the memory to do.
      Value from = stack.pop();
      if (isa<cc::PointerType>(from.getType()))
        from = cc::LoadOp::create(builder, loc, from);
      return stack.push(from);
    }
  }

  // Default-construct `cudaq::measure_handle`: produce only the storage
  // slot. It is `unbound`: any read at a discriminate site is invalid and must
  // be statically diagnosed where reachable. Allocate the slot here and skip
  // the call. `VisitVarDecl` recognises the `cc::AllocaOp` result and binds it
  // directly, leaving the slot uninitialised so the unbound-handle check in
  // `VisitCXXConversionDecl(operator bool)` fires when reached.
  if (ctor->isDefaultConstructor() && isa<quake::MeasureType>(ctorTy))
    return stack.push(cc::AllocaOp::create(builder, loc, ctorTy));

  if (ctor->isCopyConstructor() && ctor->isTrivial() &&
      isa<cc::StructType>(ctorTy)) {
    auto copyObj = cc::AllocaOp::create(builder, loc, ctorTy);
    auto fromStruct = stack.pop();
    auto fromVal = cc::LoadOp::create(builder, loc, fromStruct);
    cc::StoreOp::create(builder, loc, fromVal, copyObj);
    return stack.push(cc::LoadOp::create(builder, loc, copyObj));
  }

  // TODO: remove this when we can handle ctors more generally.
  if (!ctor->isDefaultConstructor()) {
    LLVM_DEBUG(llvm::dbgs() << ctorName << " - unhandled ctor:\n"; x->dump());
    TODO_x(loc, x, mangler, "C++ constructor (non-default)");
    // Stop here. The value that the rest of the lowering would produce for
    // this constructor is not what the enclosing expression expects, such as
    // an initializer list that has a vector member, which would then fail an
    // assertion instead of simply reporting the error above.
    raisedError = true;
    return false;
  }

  // A C++ constructor lowers as:
  //
  // 1) A unique object must be created, so the type must have a minimum of
  //    one byte.
  // 2) Allocate a new object.
  // 3) If not POD, call the constructor passing the address of the allocation
  //    as `this`.
  auto mem = cc::AllocaOp::create(builder, loc, ctorTy);

  // No constructor call needed for POD types
  if (parent->isPOD())
    return stack.push(mem);

  // FIXME: Using Ctor_Complete for mangled name generation blindly here. Is
  // there a programmatic way of determining which enum to use from the AST?
  auto mangledName =
      cxxMangledDeclName(clang::GlobalDecl{ctor, clang::Ctor_Complete});
  auto funcTy =
      FunctionType::get(builder.getContext(), TypeRange{mem.getType()}, {});
  auto func = getOrAddFunc(loc, mangledName, funcTy).first;
  // FIXME: The ctor may not be the default ctor. Get all the args.
  func::CallOp::create(builder, loc, func, ValueRange{mem});
  return stack.push(mem);
}

QuakeBridgeVisitor::Result
QuakeBridgeVisitor::visit(clang::CXXDefaultArgExpr *x) {
  // Default std::allocator<T> arguments come up in classes like std::vector. We
  // don't want to traverse them.
  if (auto *decl = x->getExpr()->getType()->getAsRecordDecl())
    if (isInNamespace(decl, "std"))
      if (auto *id = decl->getIdentifier())
        if (id->getName() == "allocator")
          return std::nullopt;
  return traverse(x->getExpr());
}

QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::DeclRefExpr *x) {
  auto *decl = x->getDecl();
  if (auto *funcDecl = dyn_cast<clang::FunctionDecl>(decl))
    return visit(funcDecl);
  if (auto *enumerator = dyn_cast<clang::EnumConstantDecl>(decl)) {
    // An enumerator is a constant of the underlying type of its enumeration.
    auto ty = convertType(x->getType());
    if (!ty)
      return std::nullopt;
    auto attr = builder.getIntegerAttr(*ty, enumerator->getInitVal());
    return value(arith::ConstantOp::create(builder, toLocation(x), *ty, attr));
  }
  auto symbolName = getSymbolName(decl);
  if (!symbolTable.count(symbolName)) {
    // This is a catastrophic error. This symbol is unknown and probably came
    // from a context that is inaccessible from this kernel.
    auto &de = astContext->getDiagnostics();
    const auto id =
        de.getCustomDiagID(clang::DiagnosticsEngine::Error,
                           "symbol is not accessible in this kernel");
    auto db = de.Report(x->getBeginLoc(), id);
    const auto range = x->getSourceRange();
    db.AddSourceRange(clang::CharSourceRange::getCharRange(range));
    raisedError = true;
    return fail();
  }
  LLVM_DEBUG(llvm::dbgs() << "decl ref: " << decl << '\n');
  return value(symbolTable.lookup(symbolName));
}

QuakeBridgeVisitor::Result QuakeBridgeVisitor::visit(clang::StringLiteral *x) {
  auto strLitTy = cc::PointerType::get(cc::ArrayType::get(
      builder.getContext(), builder.getI8Type(), x->getString().size() + 1));
  return value(cc::CreateStringLiteralOp::create(
      builder, toLocation(x), strLitTy, builder.getStringAttr(x->getString())));
}

// This walk is lenient: it returns `false` (unbound) only when it can prove no
// measurement reached the vector, and `true` (bound) for every shape it cannot
// disprove. It proves "unbound" through exactly one shape: a local descriptor
// slot initialized from a `cc.sequence_init` whose backing array never receives
// a bound element store.
//
// Limitation: `anyStoreInto` is satisfied by the first bound element, so a
// partially-bound vector (some elements measured, some not) reads as bound.
// Per-element / per-index resolution is deferred (NVIDIA/cuda-quantum#4479),
// the same coarseness `isBoundHandle` carries on aggregates.
bool QuakeBridgeVisitor::isBoundHandleVector(Value v,
                                             SmallPtrSetImpl<Value> &visited) {
  if (!visited.insert(v).second)
    return false;
  if (v.getDefiningOp<cudaq::quake::MeasurementInterface>())
    return true;
  // The vector is a named local; trace its descriptor slot to the store that
  // initialized it. Anything we cannot trace is assumed bound.
  auto load = v.getDefiningOp<cc::LoadOp>();
  if (!load)
    return true;
  Value slotPtr = load.getPtrvalue();
  auto slot = slotPtr.getDefiningOp<cc::AllocaOp>();
  if (!slot)
    return true;
  for (Operation *u : slot->getUsers()) {
    auto store = dyn_cast<cc::StoreOp>(u);
    if (!store || store.getPtrvalue() != slotPtr ||
        !storeDominatesLoad(store, load))
      continue;
    Value stored = store.getValue();
    if (stored.getDefiningOp<cudaq::quake::MeasurementInterface>())
      return true;
    // Bound iff some element was stored from a bound handle; an empty backing
    // array is the only provable "unbound".
    if (auto init = stored.getDefiningOp<cc::SequenceInitOp>()) {
      auto arr = getOwningAlloca(init.getBuffer());
      if (!arr)
        return true;
      return anyStoreInto(arr, [&](cc::StoreOp st) {
        return isBoundHandle(st.getValue(), visited);
      });
    }
    return true;
  }
  return true;
}

} // namespace cudaq::detail
