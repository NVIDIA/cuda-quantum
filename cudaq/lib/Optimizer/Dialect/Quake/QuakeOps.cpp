/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Optimizer/Builder/CompilerNames.h"
#include "cudaq/Optimizer/Builder/Factory.h"
#include "cudaq/Optimizer/Builder/RuntimeNames.h"
#include "cudaq/Optimizer/Dialect/CC/CCOps.h"
#include "cudaq/Optimizer/Dialect/CC/CCTypes.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeDialect.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLForwardCompat.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_set>

using namespace mlir;

#include "CanonicalPatterns.inc"

// A linear value may be forwarded by several branches (CFG terminators) as long
// as every one of those branches delivers it to the same block argument of the
// same successor block. That is a phi node that merges one value: on each path
// the wire is still consumed exactly once, by the block argument. Block
// argument positions must agree, otherwise the block would receive the wire
// more than once.
//
// This is a local check on the uses of one value; it deliberately does not look
// at the control-flow graph, because the verifier runs on every operation of a
// potentially very large function. In particular it does not detect
// hand-written IR where a back edge delivers a value defined outside a loop to
// the loop header again. The passes do not produce that shape: loop-carried
// wires travel through `cc.loop` iteration arguments before CFG lowering.
static bool allUsesMergeIntoOneBlockArgument(Value v) {
  BlockArgument merged;
  for (OpOperand &use : v.getUses()) {
    auto branch = dyn_cast<BranchOpInterface>(use.getOwner());
    if (!branch)
      return false;
    // The block argument that receives this operand. There is none when the
    // operand is not forwarded to a successor, e.g., a branch condition.
    std::optional<BlockArgument> arg =
        branch.getSuccessorBlockArgument(use.getOperandNumber());
    if (!arg)
      return false;
    if (!merged)
      merged = *arg;
    else if (merged != *arg)
      return false;
  }
  return static_cast<bool>(merged);
}

static LogicalResult verifyWireResultsAreLinear(Operation *op) {
  for (Value v : op->getOpResults())
    if (cudaq::quake::isLinearType(v.getType())) {
      // Terminators can forward wire values, but they are not quantum
      // operations.
      if (v.hasOneUse() || v.use_empty())
        continue;
      // Allow a single cf.cond_br to use the value twice, once for each arm.
      std::unordered_set<Operation *> uniqs;
      for (auto *u : v.getUsers())
        uniqs.insert(u);
      if (uniqs.size() == 1 &&
          (*uniqs.begin())->hasTrait<OpTrait::IsTerminator>())
        continue;
      // Allow several branches to forward the value to the same block
      // argument (a phi node merging one value).
      if (allUsesMergeIntoOneBlockArgument(v))
        continue;
      return op->emitOpError(
          "wires are a linear type and must have exactly one use");
    }
  return success();
}

// Verify invariants shared by Quake operators: control polarity metadata must
// align with control operands, and value-form wire results must remain linear.
static LogicalResult
verifyOperator(cudaq::quake::OperatorInterface operatorInterface) {
  auto controlPolarities = operatorInterface.getNegatedControls();
  if (controlPolarities &&
      controlPolarities->size() != operatorInterface.getControls().size())
    return operatorInterface->emitOpError(
        "control polarity count must match control operand count");
  return verifyWireResultsAreLinear(operatorInterface.getOperation());
}

static std::optional<std::size_t> checkedAdd(std::size_t lhs, std::size_t rhs) {
  if (std::numeric_limits<std::size_t>::max() - lhs < rhs)
    return std::nullopt;
  return lhs + rhs;
}

// Return the total number of target qubits when every target has a known size.
// Target operand count is insufficient because one fixed-size aggregate operand
// may represent multiple qubits. With dynamic sizes, the count is unknown.
static std::optional<std::size_t> getStaticTargetQubitCount(Value target) {
  if (auto count = cudaq::quake::getQubitCount(target.getType()))
    return count;
  if (auto relaxOp = target.getDefiningOp<cudaq::quake::RelaxSizeOp>())
    return getStaticTargetQubitCount(relaxOp.getInputVec());
  return std::nullopt;
}

static std::optional<std::size_t>
getStaticTargetQubitCount(ValueRange targets) {
  std::size_t count = 0;
  for (Value target : targets) {
    auto targetCount = getStaticTargetQubitCount(target);
    if (!targetCount)
      return std::nullopt;
    auto updatedCount = checkedAdd(count, *targetCount);
    if (!updatedCount)
      return std::nullopt;
    count = *updatedCount;
  }
  return count;
}

/// When a quake operation is in value form, the number of wire arguments (wire
/// arity) must be the same as the number of wires returned as results (wire
/// coarity). This function verifies that this property is true.
LogicalResult cudaq::quake::verifyWireArityAndCoarity(Operation *op) {
  std::size_t arity = 0;
  std::size_t coarity = 0;
  auto getCounts = [&](auto op) {
    for (auto arg : op.getTargets())
      if (isa<cudaq::quake::WireType>(arg.getType()))
        ++arity;
    coarity = op.getWires().size();
  };
  if (auto gate = dyn_cast<OperatorInterface>(op)) {
    for (auto arg : gate.getControls())
      if (isa<cudaq::quake::WireType>(arg.getType()))
        ++arity;
    getCounts(gate);
  } else if (auto meas = dyn_cast<MeasurementInterface>(op)) {
    getCounts(meas);
  }
  if (arity == coarity)
    return success();
  return op->emitOpError("arity does not equal coarity of wires");
}

bool cudaq::quake::isSupportedMappingOperation(Operation *op) {
  return isa<OperatorInterface, MeasurementInterface, ResetOp, SinkOp,
             ReturnWireOp, EvinceOp>(op);
}

ValueRange cudaq::quake::getQuantumTypesFromRange(ValueRange range) {

  // Skip over classical types at the beginning
  int numClassical = 0;
  for (auto operand : range) {
    if (!isa<RefType, VeqType, WireType>(operand.getType()))
      numClassical++;
    else
      break;
  }

  ValueRange retVals = range.drop_front(numClassical);

  // Make sure all remaining operands are quantum
  for (auto operand : retVals)
    if (!isa<RefType, VeqType, WireType>(operand.getType()))
      return retVals.drop_front(retVals.size());

  return retVals;
}

ValueRange cudaq::quake::getQuantumResults(Operation *op) {
  return getQuantumTypesFromRange(op->getResults());
}

ValueRange cudaq::quake::getQuantumOperands(Operation *op) {
  return getQuantumTypesFromRange(op->getOperands());
}

/// Collect the quantum operands that may thread a wire, controls before
/// targets, together with the wire results they map onto.
static std::optional<cudaq::quake::detail::WireFlow>
getWireFlowOperands(Operation *operation) {
  cudaq::quake::detail::WireFlow flow;
  if (auto quantumOperator =
          dyn_cast<cudaq::quake::OperatorInterface>(operation)) {
    llvm::append_range(flow.inputs, quantumOperator.getControls());
    llvm::append_range(flow.inputs, quantumOperator.getTargets());
    llvm::append_range(flow.results, quantumOperator.getWires());
  } else if (auto measurement =
                 dyn_cast<cudaq::quake::MeasurementInterface>(operation)) {
    llvm::append_range(flow.inputs, measurement.getTargets());
    llvm::append_range(flow.results, measurement.getWires());
  } else if (auto reset = dyn_cast<cudaq::quake::ResetOp>(operation)) {
    flow.inputs.push_back(reset.getTargets());
    llvm::append_range(flow.results, reset.getWires());
  } else {
    return std::nullopt;
  }
  return flow;
}

bool cudaq::quake::detail::mayModifyMemory(Operation *operation) {
  auto effects = dyn_cast<MemoryEffectOpInterface>(operation);
  if (!effects)
    return !isMemoryEffectFree(operation);
  SmallVector<MemoryEffects::EffectInstance, 4> instances;
  effects.getEffects(instances);
  return llvm::any_of(instances, [](const auto &instance) {
    return isa<MemoryEffects::Write, MemoryEffects::Free,
               MemoryEffects::Allocate>(instance.getEffect());
  });
}

std::optional<cudaq::quake::detail::WireFlow>
cudaq::quake::detail::getWireFlow(Operation *operation) {
  if (operation->getNumRegions() != 0 || operation->getNumSuccessors() != 0)
    return std::nullopt;
  if (mayModifyMemory(operation))
    return std::nullopt;

  auto flow = getWireFlowOperands(operation);
  if (!flow)
    return std::nullopt;

  auto isWire = [](Value value) { return isa<WireType>(value.getType()); };
  if (flow->inputs.size() != flow->results.size() ||
      !llvm::all_of(flow->inputs, isWire) ||
      !llvm::all_of(flow->results, isWire))
    return std::nullopt;
  return flow;
}

std::optional<cudaq::quake::detail::WireFlow>
cudaq::quake::detail::getThreadedWireFlow(Operation *operation) {
  auto flow = getWireFlowOperands(operation);
  if (!flow)
    return std::nullopt;

  llvm::erase_if(flow->inputs,
                 [](Value value) { return !isa<WireType>(value.getType()); });
  if (flow->inputs.size() != flow->results.size())
    return std::nullopt;
  return flow;
}

LogicalResult cudaq::quake::setQuantumOperands(Operation *op,
                                               ValueRange quantumVals) {
  ValueRange quantumOperands = getQuantumTypesFromRange(op->getOperands());

  if (quantumOperands.size() != quantumVals.size())
    return failure();

  // Count how many classical operands at beginning
  auto numClassical = op->getOperands().size() - quantumOperands.size();

  for (auto &&[i, quantumVal] : llvm::enumerate(quantumVals))
    op->setOperand(numClassical + i, quantumVal);

  return success();
}

//===----------------------------------------------------------------------===//
// AllocaOp
//===----------------------------------------------------------------------===//

Value cudaq::quake::createConstantAlloca(PatternRewriter &builder, Location loc,
                                         OpResult result, ValueRange args) {
  auto newAlloca = [&]() {
    if (isa<cudaq::quake::VeqType>(result.getType()) &&
        cast<cudaq::quake::VeqType>(result.getType()).hasSpecifiedSize()) {
      return cudaq::quake::AllocaOp::create(
          builder, loc,
          cast<cudaq::quake::VeqType>(result.getType()).getSize());
    }
    auto constOp = cast<arith::ConstantOp>(args[0].getDefiningOp());
    return cudaq::quake::AllocaOp::create(
        builder, loc,
        static_cast<std::size_t>(
            cast<IntegerAttr>(constOp.getValue()).getInt()));
  }();
  return cudaq::quake::RelaxSizeOp::create(
      builder, loc, cudaq::quake::VeqType::getUnsized(builder.getContext()),
      newAlloca);
}

LogicalResult cudaq::quake::AllocaOp::verify() {
  // Result must be RefType or VeqType by construction.
  if (auto resTy = dyn_cast<VeqType>(getResult().getType())) {
    if (resTy.hasSpecifiedSize()) {
      if (getSize())
        return emitOpError("unexpected size operand");
      // Make a check consistent with below in this case. Same TODO comment
      // applies here.
      std::int64_t specSize = resTy.getSize();
      if (specSize < 0)
        return emitOpError("expected a non-negative integer size.");
    } else {
      if (auto size = getSize()) {
        if (auto cnt =
                dyn_cast_or_null<arith::ConstantOp>(size.getDefiningOp())) {
          std::int64_t argSize = cast<IntegerAttr>(cnt.getValue()).getInt();
          // TODO: This is a questionable check. We could have a very large
          // unsigned value that appears to be negative because of two's
          // complement. On the other hand, allocating 2^64 - 1 qubits isn't
          // going to go well.
          if (argSize < 0)
            return emitOpError("expected a non-negative integer size.");
        }
      } else {
        return emitOpError("size operand required");
      }
    }
  } else {
    // Size has no semantics for any type other than quake.veq.
    if (getSize())
      return emitOpError("cannot specify size with this quantum type");

    if (!quake::isConstantQuantumRefType(getResult().getType()))
      return emitOpError("struq type must have specified size");
  }

  // Check the uses. If any use is a InitializeStateOp, then it must be the only
  // use.
  Operation *self = getOperation();
  if (!self->getUsers().empty() && !self->hasOneUse())
    for (auto *op : self->getUsers())
      if (isa<cudaq::quake::InitializeStateOp>(op))
        return emitOpError("init_state must be the only use");
  return success();
}

void cudaq::quake::AllocaOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  // Use a canonicalization pattern as folding the constant into the veq type
  // changes the type. Uses may still expect a veq with unspecified size.
  // Folding is strictly reductive and doesn't allow the creation of ops.
  patterns.add<ReplaceZeroSizeAllocaPattern, FuseConstantToAllocaPattern>(
      context);
}

cudaq::quake::InitializeStateOp cudaq::quake::AllocaOp::getInitializedState() {
  auto *self = getOperation();
  if (self->hasOneUse()) {
    auto x = self->getUsers().begin();
    return dyn_cast<cudaq::quake::InitializeStateOp>(*x);
  }
  return {};
}

void cudaq::quake::DeallocOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<EraseEmptyVeqDeallocPattern>(context);
}

//===----------------------------------------------------------------------===//
// Apply
//===----------------------------------------------------------------------===//

LogicalResult cudaq::quake::ApplyOp::verify() {
  FunctionType asSig;
  if (auto callee = getCallee()) {
    auto fn =
        SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(*this, *callee);
    if (!fn)
      return emitOpError("callee must be declared");
    asSig = fn.getFunctionType();
  } else {
    Value callable = getIndirectCallee();
    if (!callable)
      return emitOpError("must have a callee or an indirect callee");
    asSig = cast<cudaq::cc::CallableType>(callable.getType()).getSignature();
  }

  // Arity of callee's signature must be equal to number of arguments provided.
  bool callingCallable = false;
  if (getActuals().size() == asSig.getInputs().size() + 1) {
    callingCallable = true;
    if (!isa<cudaq::cc::CallableType>(getActuals().front().getType()))
      return emitOpError("hidden argument must be callable");
  } else if (getActuals().size() != asSig.getInputs().size()) {
    return emitOpError("number of arguments must be consistent");
  }

  // Type compatibility rules for quake.apply arguments and results:
  //
  //   (a) Any quantum reference type (ref, veq, struq) may coerce to an
  //       unsized veq<?>.  The lowering inserts a concat op to manifest the
  //       conversion.  (pre-existing rule)
  //
  //   (b) A wire actual may be used where the formal parameter is a ref.
  //       wire and ref both represent a single qubit; wire is the linear-type
  //       (value-semantic) counterpart of ref (reference-semantic).
  //
  //   (c) A cable<N> actual may be used where the formal parameter is a
  //       veq<N> or an unsized veq<?>.  cable<N> is the linear-type
  //       counterpart of veq<N>.
  //
  // For rules (b) and (c), because wire and cable are linear types they must
  // appear in the result list.  The result signature of a wire/cable apply is:
  //
  //   [formal results of callee] ++ [linear actuals, left-to-right]
  //
  auto isCompatible = [](Type actual, Type formal) -> bool {
    // (a) quantum ref/veq/struq → unsized veq.  Only return true here; if
    // actual is not a reference type fall through so case (c) can handle
    // cable → veq<?> without being blocked by this branch.
    if (auto veqFormal = dyn_cast<cudaq::quake::VeqType>(formal))
      if (!veqFormal.hasSpecifiedSize())
        if (cudaq::quake::isQuantumReferenceType(actual))
          return true;
    // (b) wire → ref  /  control → ref
    // Both wire and control represent a single qubit in value-semantic form.
    // wire is linear (must be returned); control is not linear (may be reused).
    if ((isa<cudaq::quake::WireType>(actual) ||
         isa<cudaq::quake::ControlType>(actual)) &&
        isa<cudaq::quake::RefType>(formal))
      return true;
    // (c) cable<N> → veq<N> or unsized veq<?>
    if (isa<cudaq::quake::CableType>(actual)) {
      if (auto veqFormal = dyn_cast<cudaq::quake::VeqType>(formal))
        return !veqFormal.hasSpecifiedSize() ||
               cudaq::quake::getWireCount(actual) ==
                   cudaq::quake::getAllocationSize(formal);
      // (d) cable<N> → struq, provided the struq's constant member sizes sum
      // to N. Like (c), the individual wires making up the cable become the
      // wrapped refs threaded into the struq's ref/veq members.
      if (isa<cudaq::quake::StruqType>(formal))
        return cudaq::quake::isConstantQuantumRefType(formal) &&
               cudaq::quake::getWireCount(actual) ==
                   cudaq::quake::getAllocationSize(formal);
    }
    return false;
  };

  SmallVector<Type> actualTypes{getActuals().getTypes().begin() +
                                    (callingCallable ? 1 : 0),
                                getActuals().getTypes().end()};

  // Validate argument types against the formal signature.
  for (auto [actual, formal] : llvm::zip(actualTypes, asSig.getInputs()))
    if (actual != formal && !isCompatible(actual, formal))
      return emitOpError("argument types must be compatible with callee");

  // Collect linear-type controls.  Wire/cable controls are linear and must be
  // returned so the caller can recover them after the apply.
  SmallVector<Type> linearCtrlTypes;
  for (Type ty : getControls().getTypes())
    if (cudaq::quake::isLinearType(ty))
      linearCtrlTypes.push_back(ty);

  // Collect the linear-type actuals to coerce them to reference types.  If the
  // formal parameter is already a linear type, the value is passed through
  // directly and the function's own declared results must already carry it.
  SmallVector<Type> linearActualTypes;
  for (auto [actual, formal] : llvm::zip(actualTypes, asSig.getInputs()))
    if (cudaq::quake::isLinearType(actual) &&
        !cudaq::quake::isLinearType(formal))
      linearActualTypes.push_back(actual);

  // The result layout is:
  //   [ formal callee results ]
  //   [ linear controls from left to right ]
  //   [ coerced linear actuals from left to right ]
  unsigned formalResultCount = asSig.getResults().size();
  unsigned expectedResultCount =
      formalResultCount + linearCtrlTypes.size() + linearActualTypes.size();
  if (getResultTypes().size() != expectedResultCount)
    return emitOpError("result count (")
           << getResultTypes().size() << ") must equal formal results ("
           << formalResultCount << ") + linear controls ("
           << linearCtrlTypes.size() << ") + linear actuals ("
           << linearActualTypes.size() << ")";

  // Validate formal result types (first formalResultCount results).
  TypeRange allResults(getResultTypes());
  for (auto [result, formal] :
       llvm::zip(allResults.take_front(formalResultCount), asSig.getResults()))
    if (result != formal && !isCompatible(result, formal))
      return emitOpError("result types must match callee return types");

  // Validate linear-control results.
  for (auto [result, ctrl] :
       llvm::zip(allResults.slice(formalResultCount, linearCtrlTypes.size()),
                 linearCtrlTypes))
    if (result != ctrl)
      return emitOpError(
          "appended result types must match linear-type controls in order");

  // Validate appended linear-actual results.
  for (auto [result, linear] : llvm::zip(
           allResults.drop_front(formalResultCount + linearCtrlTypes.size()),
           linearActualTypes))
    if (result != linear)
      return emitOpError(
          "appended result types must match linear-type actuals in order");

  return success();
}

void cudaq::quake::ApplyOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<EraseApplyEmptyVeqControlPattern>(context);
}

void cudaq::quake::ApplyOp::print(OpAsmPrinter &p) {
  if (getIsAdj())
    p << "<adj>";
  p << ' ';
  bool isDirect = getCallee().has_value();
  if (isDirect)
    p.printAttributeWithoutType(getCalleeAttr());
  else
    p << getIndirectCallee();
  p << ' ';
  if (!getControls().empty())
    p << '[' << getControls() << "] ";
  p << '(' << getActuals() << ") : ";
  SmallVector<Type> operandTys{(*this)->getOperandTypes().begin(),
                               (*this)->getOperandTypes().end()};
  p.printFunctionalType(ArrayRef<Type>{operandTys}.drop_front(isDirect ? 0 : 1),
                        (*this)->getResultTypes());
  p.printOptionalAttrDict(
      (*this)->getAttrs(),
      {cudaq::runtime::operandSegmentSizes, "is_adj", getCalleeAttrNameStr()});
}

ParseResult cudaq::quake::ApplyOp::parse(OpAsmParser &parser,
                                         OperationState &result) {
  if (succeeded(parser.parseOptionalLess())) {
    if (parser.parseKeyword("adj") || parser.parseGreater())
      return failure();
    result.addAttribute("is_adj", parser.getBuilder().getUnitAttr());
  }
  OpAsmParser::UnresolvedOperand calleeOpnd;
  SmallVector<OpAsmParser::UnresolvedOperand> calleeOperand;
  bool isDirect;
  if (parser.parseOptionalOperand(calleeOpnd).has_value()) {
    isDirect = false;
    calleeOperand.push_back(calleeOpnd);
  } else {
    isDirect = true;
    NamedAttrList attrs;
    SymbolRefAttr funcAttr;
    if (parser.parseCustomAttributeWithFallback(
            funcAttr, parser.getBuilder().getType<NoneType>(),
            getCalleeAttrNameStr(), attrs))
      return failure();
    result.addAttribute(getCalleeAttrNameStr(), funcAttr);
  }

  SmallVector<OpAsmParser::UnresolvedOperand> controlOperands;
  if (succeeded(parser.parseOptionalLSquare()))
    if (parser.parseOperandList(controlOperands) || parser.parseRSquare())
      return failure();

  SmallVector<OpAsmParser::UnresolvedOperand> miscOperands;
  if (parser.parseLParen() || parser.parseOperandList(miscOperands) ||
      parser.parseRParen() || parser.parseColon())
    return failure();

  FunctionType applyTy;
  if (parser.parseType(applyTy) ||
      parser.parseOptionalAttrDict(result.attributes))
    return failure();
  result.addAttribute(cudaq::runtime::operandSegmentSizes,
                      parser.getBuilder().getDenseI32ArrayAttr(
                          {static_cast<std::int32_t>(calleeOperand.size()),
                           static_cast<std::int32_t>(controlOperands.size()),
                           static_cast<std::int32_t>(miscOperands.size())}));
  result.addTypes(applyTy.getResults());
  if (isDirect) {
    if (parser.resolveOperands(
            llvm::concat<const OpAsmParser::UnresolvedOperand>(
                calleeOperand, controlOperands, miscOperands),
            applyTy.getInputs(), parser.getNameLoc(), result.operands))
      return failure();
  } else {
    auto loc = parser.getNameLoc();
    auto fnTy = parser.getBuilder().getFunctionType(
        applyTy.getInputs().drop_front(controlOperands.size()),
        applyTy.getResults());
    auto callableTy = cudaq::cc::CallableType::get(parser.getContext(), fnTy);
    if (parser.resolveOperands(calleeOperand, callableTy, loc,
                               result.operands) ||
        parser.resolveOperands(
            llvm::concat<const OpAsmParser::UnresolvedOperand>(controlOperands,
                                                               miscOperands),
            applyTy.getInputs(), loc, result.operands))
      return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// ApplyNoiseOp
//===----------------------------------------------------------------------===//

void cudaq::quake::ApplyNoiseOp::print(OpAsmPrinter &p) {
  // noise_func or key
  p << ' ';
  if (auto fn = getNoiseFuncAttr())
    p << fn;
  else
    p << getKey();
  p << '(' << getParameters() << ") " << getQubits() << " : ";
  SmallVector<Type> operandTys{(*this)->getOperandTypes().begin(),
                               (*this)->getOperandTypes().end()};
  p.printFunctionalType(operandTys, (*this)->getResultTypes());
  p.printOptionalAttrDict(
      (*this)->getAttrs(),
      {cudaq::runtime::operandSegmentSizes, getNoiseFuncAttrName()});
}

ParseResult cudaq::quake::ApplyNoiseOp::parse(OpAsmParser &parser,
                                              OperationState &result) {
  SmallVector<OpAsmParser::UnresolvedOperand> keyOperand;
  if (parser.parseOperandList(keyOperand))
    return failure();
  bool isDirect = keyOperand.empty();
  if (keyOperand.size() > 1)
    return failure();
  if (isDirect) {
    NamedAttrList attrs;
    SymbolRefAttr funcAttr;
    if (parser.parseCustomAttributeWithFallback(
            funcAttr, parser.getBuilder().getType<NoneType>(),
            getNoiseFuncAttrNameStr(), attrs))
      return failure();
    result.addAttribute(getNoiseFuncAttrNameStr(), funcAttr);
  }

  SmallVector<OpAsmParser::UnresolvedOperand> parameterOperands;
  if (succeeded(parser.parseOptionalLParen()))
    if (parser.parseOperandList(parameterOperands) || parser.parseRParen())
      return failure();

  SmallVector<OpAsmParser::UnresolvedOperand> targetOperands;
  if (parser.parseOperandList(targetOperands) || parser.parseColon())
    return failure();

  FunctionType applyTy;
  if (parser.parseType(applyTy) ||
      parser.parseOptionalAttrDict(result.attributes))
    return failure();
  result.addAttribute(cudaq::runtime::operandSegmentSizes,
                      parser.getBuilder().getDenseI32ArrayAttr(
                          {static_cast<std::int32_t>(keyOperand.size()),
                           static_cast<std::int32_t>(parameterOperands.size()),
                           static_cast<std::int32_t>(targetOperands.size())}));
  result.addTypes(applyTy.getResults());
  if (parser.resolveOperands(llvm::concat<const OpAsmParser::UnresolvedOperand>(
                                 keyOperand, parameterOperands, targetOperands),
                             applyTy.getInputs(), parser.getNameLoc(),
                             result.operands))
    return failure();
  return success();
}

LogicalResult cudaq::quake::ApplyNoiseOp::verify() {
  // Must have either a noise_func or a key and not both.
  if (!getNoiseFuncAttr()) {
    if (!getKey())
      return emitOpError("must have a noise function or a key");
    if (getKey().getType() != IntegerType::get(getContext(), 64))
      return emitOpError("key must be i64");
  } else {
    if (getKey())
      return emitOpError("cannot have a noise function and a key");
  }

  // Parameters must be exactly one sequence or 0 or more ptr<floating-point>.
  auto params = getParameters();
  if (params.size() == 1) {
    if (auto sequenceTy =
            dyn_cast<cudaq::cc::SequenceType>(params[0].getType())) {
      if (sequenceTy.getElementType() != Float64Type::get(getContext()))
        return emitOpError("must be std::vector<double>");
    } else if (auto ptrTy =
                   dyn_cast<cudaq::cc::PointerType>(params[0].getType())) {
      if (!isa<FloatType>(ptrTy.getElementType()))
        return emitOpError("must be floating-point");
    } else {
      return emitOpError("must be std::vector<double> or floating-point");
    }
  } else {
    for (auto p : params)
      if (auto ptrTy = dyn_cast<cudaq::cc::PointerType>(p.getType()))
        if (!isa<FloatType>(ptrTy.getElementType()))
          return emitOpError("must be floating-point");
  }

  // Must have at least 1 qubit in qubits.
  if (getQubits().empty())
    return emitOpError("must have at least one qubit");
  return success();
}

void cudaq::quake::ApplyNoiseOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<EraseApplyNoiseEmptyVeqQubitPattern>(context);
}

//===----------------------------------------------------------------------===//
// BorrowWire
//===----------------------------------------------------------------------===//

LogicalResult cudaq::quake::BorrowWireOp::verify() {
  std::int32_t id = getIdentity();
  if (id < 0)
    return emitOpError("id cannot be negative");
  ModuleOp module = getOperation()->getParentOfType<ModuleOp>();
  auto wires = module.lookupSymbol<cudaq::quake::WireSetOp>(getSetName());
  if (!wires)
    return emitOpError("wire set could not be found");
  std::int32_t setCardinality = wires.getCardinality();
  if (id >= setCardinality)
    return emitOpError("id is out of bounds for wire set");
  return success();
}

//===----------------------------------------------------------------------===//
// Concat
//===----------------------------------------------------------------------===//

void cudaq::quake::ConcatOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<DropEmptyVeqConcatOperandsPattern, ConcatSizePattern,
               ConcatNoOpPattern, UselessConcatOpPattern, ConcatFlattenPattern>(
      context);
}

LogicalResult cudaq::quake::ConcatOp::verify() {
  if (!getTargets().size())
    return emitOpError("must have at least 1 operand");
  bool isUnspecified = false;
  std::size_t size = 0;
  for (auto tq : getTargets()) {
    Type ty = tq.getType();
    if (auto veq = dyn_cast<cudaq::quake::VeqType>(ty);
        veq && !veq.hasSpecifiedSize()) {
      isUnspecified = true;
      break;
    }
    if (auto struq = dyn_cast<cudaq::quake::StruqType>(ty);
        struq && !struq.hasSpecifiedSize()) {
      isUnspecified = true;
      break;
    }
    size += getAllocationSize(ty);
  }
  auto resTy = cast<cudaq::quake::VeqType>(getType());
  if (isUnspecified && resTy.hasSpecifiedSize())
    return emitOpError("veq size must be non-constant");
  if (resTy.hasSpecifiedSize() && resTy.getSize() != size)
    return emitOpError("veq size must equal size of aggregate operands");
  return success();
}

//===----------------------------------------------------------------------===//
// ExpPauliRef
//===----------------------------------------------------------------------===//

static ParseResult
parseRawString(OpAsmParser &parser,
               std::optional<OpAsmParser::UnresolvedOperand> &value,
               StringAttr &rawString) {
  std::string stringVal;
  auto loc = UnknownLoc::get(parser.getContext());
  if (succeeded(parser.parseOptionalString(&stringVal))) {
    value = std::nullopt;
    rawString = StringAttr::get(parser.getContext(), stringVal);
    return success();
  }
  OpAsmParser::UnresolvedOperand operand;
  if (parser.parseOperand(operand))
    return emitError(loc, "must be an operand");
  value = operand;
  rawString = StringAttr{};
  return success();
}

template <typename OP>
void printRawString(OpAsmPrinter &printer, OP refOp, Value stringVal,
                    StringAttr rawString) {
  if (stringVal)
    printer.printOperand(stringVal);
  else if (rawString)
    printer << rawString;
}

void cudaq::quake::ExpPauliOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<BindExpPauliWord, AdjustAdjointExpPauliPattern,
               EraseEmptyVeqControlPattern<ExpPauliOp>,
               EraseAllFalseNegatedControlsPattern<ExpPauliOp>>(context);
}

void cudaq::quake::MppOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<BindMppPauliWord>(context);
}

LogicalResult cudaq::quake::ExpPauliOp::verify() {
  if (getPauliLiteralAttr()) {
    if (getPauli())
      return emitOpError("cannot have both a literal and a value Pauli word");
    if (!symbolizePauliWord(*getPauliLiteral()))
      return emitOpError("literal Pauli word must contain only I, X, Y, or Z");
    auto targetQubitCount = getStaticTargetQubitCount(getTargets());
    if (targetQubitCount && getPauliLiteral()->size() != *targetQubitCount)
      return emitOpError(
          "literal Pauli word length must match target qubit count");
  } else {
    if (!getPauli())
      return emitOpError("must have either a literal or a value Pauli word");
  }
  if (!(getParameters().empty() || getParameters().size() == 1))
    return emitOpError("can only have 0 or 1 parameter");
  return verifyOperator(cast<cudaq::quake::OperatorInterface>(getOperation()));
}

//===----------------------------------------------------------------------===//
// ExtractRef
//===----------------------------------------------------------------------===//

static ParseResult
parseRawIndex(OpAsmParser &parser,
              std::optional<OpAsmParser::UnresolvedOperand> &index,
              IntegerAttr &rawIndex) {
  std::size_t constantIndex = cudaq::quake::ExtractRefOp::kDynamicIndex;
  OptionalParseResult parsedInteger =
      parser.parseOptionalInteger(constantIndex);
  if (parsedInteger.has_value()) {
    if (failed(parsedInteger.value()))
      return failure();
    index = std::nullopt;
  } else {
    OpAsmParser::UnresolvedOperand operand;
    if (parser.parseOperand(operand))
      return failure();
    index = operand;
  }
  auto i64Ty = IntegerType::get(parser.getContext(), 64);
  rawIndex = IntegerAttr::get(i64Ty, constantIndex);
  return success();
}

template <typename OP>
void printRawIndex(OpAsmPrinter &printer, OP refOp, Value index,
                   IntegerAttr rawIndex) {
  if (rawIndex.getValue() == OP::kDynamicIndex)
    printer.printOperand(index);
  else
    printer << rawIndex.getValue();
}

void cudaq::quake::ExtractRefOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<ReplaceEmptyVeqExtractRefPattern,
               FuseConstantToExtractRefPattern, ForwardConcatExtractSingleton,
               ForwardConcatExtractPattern, ExtractRefFromSubVeqPattern>(
      context);
}

LogicalResult cudaq::quake::ExtractRefOp::verify() {
  if (getIndex()) {
    if (getRawIndex() != kDynamicIndex)
      return emitOpError(
          "must not have both a constant index and an index argument.");
  } else {
    if (getRawIndex() == kDynamicIndex) {
      return emitOpError("invalid constant index value");
    } else {
      auto veqSize = getVeq().getType().getSize();
      if (getVeq().getType().hasSpecifiedSize() && getRawIndex() >= veqSize)
        return emitOpError("invalid index [" + std::to_string(getRawIndex()) +
                           "] because >= size [" + std::to_string(veqSize) +
                           "]");
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// GetMemberOp
//===----------------------------------------------------------------------===//

LogicalResult cudaq::quake::GetMemberOp::verify() {
  std::uint32_t index = getIndex();
  auto strTy = cast<cudaq::quake::StruqType>(getStruq().getType());
  std::uint32_t size = strTy.getNumMembers();
  if (index >= size)
    return emitOpError("invalid index [" + std::to_string(index) +
                       "] because >= size [" + std::to_string(size) + "]");
  if (getType() != strTy.getMembers()[index])
    return emitOpError("result type does not match member " +
                       std::to_string(index) + " type");
  return success();
}

void cudaq::quake::GetMemberOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<ReplaceEmptyVeqGetMemberPattern, BypassMakeStruq>(context);
}

//===----------------------------------------------------------------------===//
// InitializeStateOp
//===----------------------------------------------------------------------===//

LogicalResult cudaq::quake::InitializeStateOp::verify() {
  auto ptrTy = cast<cudaq::cc::PointerType>(getState().getType());
  Type ty = ptrTy.getElementType();
  if (auto arrTy = dyn_cast<cudaq::cc::ArrayType>(ty)) {
    if (!arrTy.isUnknownSize()) {
      std::size_t size = arrTy.getSize();
      if (!std::has_single_bit(size))
        return emitOpError(
            "initialize state vector must be power of 2, but is " +
            std::to_string(size) + " instead.");
    }
    if (!isa<FloatType, ComplexType>(arrTy.getElementType()))
      return emitOpError("invalid data pointer type");
  } else if (!isa<FloatType, ComplexType, cudaq::quake::StateType>(ty)) {
    return emitOpError("invalid data pointer type");
  }
  return success();
}

void cudaq::quake::InitializeStateOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<ForwardEmptyVeqInitStatePattern, ForwardAllocaTypePattern>(
      context);
}

//===----------------------------------------------------------------------===//
// MakeStruqOp
//===----------------------------------------------------------------------===//

LogicalResult cudaq::quake::MakeStruqOp::verify() {
  if (getType().getNumMembers() != getNumOperands())
    return emitOpError("result type has different member count than operands");
  for (auto [ty, opnd] : llvm::zip(getType().getMembers(), getOperands())) {
    if (ty == opnd.getType())
      continue;
    auto veqTy = dyn_cast<cudaq::quake::VeqType>(ty);
    auto veqOpndTy = dyn_cast<cudaq::quake::VeqType>(opnd.getType());
    if (veqTy && !veqTy.hasSpecifiedSize() && veqOpndTy &&
        veqOpndTy.hasSpecifiedSize())
      continue;
    return emitOpError("member type not compatible with operand type");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// RelaxSizeOp
//===----------------------------------------------------------------------===//

LogicalResult cudaq::quake::RelaxSizeOp::verify() {
  if (cast<cudaq::quake::VeqType>(getType()).hasSpecifiedSize())
    emitOpError("return veq type must not specify a size");
  return success();
}

void cudaq::quake::RelaxSizeOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<ForwardRelaxedSizePattern>(context);
}

//===----------------------------------------------------------------------===//
// SubVeqOp
//===----------------------------------------------------------------------===//

LogicalResult cudaq::quake::SubVeqOp::verify() {
  if ((hasConstantLowerBound() && getRawLower() == kDynamicIndex) ||
      (!hasConstantLowerBound() && getRawLower() != kDynamicIndex))
    return emitOpError("invalid lower bound specified");
  if ((hasConstantUpperBound() && getRawUpper() == kDynamicIndex) ||
      (!hasConstantUpperBound() && getRawUpper() != kDynamicIndex))
    return emitOpError("invalid upper bound specified");
  if (hasConstantLowerBound() && hasConstantUpperBound()) {
    if (getRawLower() > getRawUpper())
      return emitOpError("invalid subrange specified");
    if (auto veqTy = dyn_cast<cudaq::quake::VeqType>(getVeq().getType()))
      if (veqTy.hasSpecifiedSize())
        if (getRawLower() >= veqTy.getSize() ||
            getRawUpper() >= veqTy.getSize())
          return emitOpError(
              "subveq range does not fully intersect the input veq");
    if (auto veqTy = dyn_cast<cudaq::quake::VeqType>(getResult().getType()))
      if (veqTy.hasSpecifiedSize())
        if (veqTy.getSize() != getRawUpper() - getRawLower() + 1)
          return emitOpError("incorrect size for result veq type");
  }
  return success();
}

void cudaq::quake::SubVeqOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<ReplaceEmptyVeqSubVeqPattern, FixUnspecifiedSubveqPattern,
               FuseConstantToSubveqPattern, RemoveSubVeqNoOpPattern,
               CombineSubVeqsPattern>(context);
}

//===----------------------------------------------------------------------===//
// VeqSizeOp
//===----------------------------------------------------------------------===//

void cudaq::quake::VeqSizeOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<FoldInitStateSizePattern, ForwardConstantVeqSizePattern,
               ForwardEmptyVeqSizePattern>(context);
}

//===----------------------------------------------------------------------===//
// WrapOp
//===----------------------------------------------------------------------===//

void cudaq::quake::WrapOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<KillDeadWrapPattern>(context);
}

//===----------------------------------------------------------------------===//
// WrapNewOp
//===----------------------------------------------------------------------===//

void cudaq::quake::WrapNewOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<ForwardUnwrappedRefPattern>(context);
}

//===----------------------------------------------------------------------===//
// CallByRefOp
//===----------------------------------------------------------------------===//

LogicalResult cudaq::quake::CallByRefOp::verifySymbolUses(
    SymbolTableCollection &symbolTable) {
  auto fn =
      symbolTable.lookupNearestSymbolFrom<func::FuncOp>(*this, getCalleeAttr());
  if (!fn)
    return emitOpError("callee must be declared");
  return success();
}

// This is syntactic sugar for calling a kernel declared with quantum reference
// types and using "mismatched" arguments of quantum value types. This verify
// enforces all the restrictions on the call.
LogicalResult cudaq::quake::CallByRefOp::verify() {
  // Arguments must be classical or wire types, not ref types.
  for (auto ty : getOperandTypes())
    if (cudaq::quake::isQuantumReferenceType(ty))
      return emitOpError("quantum reference types are not allowed");

  auto fn = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(*this,
                                                               getCalleeAttr());
  if (!fn)
    return emitOpError("callee must be declared");
  FunctionType asSig = fn.getFunctionType();

  // Arity of callee's signature must be equal to number of arguments provided.
  if (getOperands().size() != asSig.getInputs().size())
    return emitOpError("number of arguments must be consistent");

  // Signature of callee must not contain quantum value types.
  for (auto ty : asSig.getResults())
    if (cudaq::quake::isQuantumValueType(ty))
      return emitOpError(
          "quantum value types are not allowed in callee results");
  for (auto ty : asSig.getInputs())
    if (cudaq::quake::isQuantumValueType(ty))
      return emitOpError(
          "quantum value types are not allowed in callee inputs");

  // The first n results are the formal results and they must match.
  const std::size_t formalResultsSize = asSig.getResults().size();
  if (formalResultsSize)
    for (auto [ty1, ty2] : llvm::zip(getResultTypes(), asSig.getResults()))
      if (ty1 != ty2)
        return emitOpError("result types must match");

  // - Each wire type argument should match/promote to `as_signature`
  //   . The next output type in the results exactly
  //   . The arity of a ref type argument in the `as_signature` function type.
  // - Each classical argument should match exactly.
  // The results after the formal ones correspond one-to-one with the quantum
  // value arguments, in left-to-right order, so track that index separately
  // from the operand index.
  SmallVector<Type> myResultTypes{getResultTypes().begin(),
                                  getResultTypes().end()};
  const std::size_t numQuantumValueArgs =
      llvm::count_if(getOperandTypes(), cudaq::quake::isQuantumValueType);
  if (myResultTypes.size() != formalResultsSize + numQuantumValueArgs)
    return emitOpError("must return exactly one quantum value per quantum "
                       "argument, in addition to the callee's results");

  std::size_t quantumValueIdx = 0;
  for (auto iter :
       llvm::enumerate(llvm::zip(getOperandTypes(), asSig.getInputs()))) {
    auto i = iter.index();
    auto [operTy, sigTy] = iter.value();
    if (cudaq::quake::isQuantumValueType(operTy)) {
      const std::size_t resultIndex = formalResultsSize + quantumValueIdx++;
      if (!quake::isQuantumReferenceType(sigTy))
        return emitOpError("argument #" + std::to_string(i) +
                           " must be a quantum type");
      if (cudaq::quake::isConstantQuantumRefType(sigTy) &&
          cudaq::quake::getWireCount(operTy) !=
              cudaq::quake::getAllocationSize(sigTy))
        return emitOpError("argument #" + std::to_string(i) +
                           " must match in size");
      if (operTy != myResultTypes[resultIndex])
        return emitOpError(
            "result quantum value type #" + std::to_string(resultIndex) +
            " must match argument value type #" + std::to_string(i));
    } else {
      if (operTy != sigTy)
        return emitOpError("argument #" + std::to_string(i) +
                           " has incorrect type");
    }
  }

  return success();
}

//===----------------------------------------------------------------------===//
// BatchOp
//===----------------------------------------------------------------------===//

LogicalResult
cudaq::quake::BatchOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto fn =
      symbolTable.lookupNearestSymbolFrom<func::FuncOp>(*this, getCalleeAttr());
  if (!fn)
    return emitOpError("callee must be declared");
  auto inputs = fn.getFunctionType().getInputs();
  if (getArgs().size() != inputs.size())
    return emitOpError("number of arguments must match the callee's");
  for (auto [i, pair] : llvm::enumerate(llvm::zip(getArgs(), inputs))) {
    auto [arg, input] = pair;
    Type ty = arg.getType();
    if (isQuantumReferenceType(ty) || isQuantumValueType(ty))
      return emitOpError("argument #" + std::to_string(i) +
                         " cannot be a quantum value");
    if (ty != input)
      return emitOpError("argument #" + std::to_string(i) +
                         " has incorrect type");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Measurements (MxOp, MyOp, MzOp, MppOp)
//===----------------------------------------------------------------------===//

// Common verification for measurement operations.
template <typename MEAS>
LogicalResult verifyMeasurements(MEAS op, TypeRange targetsType,
                                 const Type bitsType) {
  if (failed(verifyWireResultsAreLinear(op)))
    return failure();
  bool mustBeSequence =
      targetsType.size() > 1 ||
      (targetsType.size() == 1 && isa<cudaq::quake::VeqType>(targetsType[0]));
  if (mustBeSequence) {
    auto sequenceTy =
        dyn_cast<cudaq::cc::SequenceType>(op.getMeasOut().getType());
    if (!sequenceTy ||
        !isa<cudaq::quake::MeasureType>(sequenceTy.getElementType()))
      return op.emitOpError(
          "must return `!cc.sequence<!quake.measure>` when measuring a "
          "qvector, a series of qubits, or both");
  } else {
    if (!isa<cudaq::quake::MeasureType>(op.getMeasOut().getType()))
      return op->emitOpError("must return `!quake.measure` when measuring "
                             "exactly one qubit");
  }
  if (op.getRegisterName())
    if (op.getRegisterName()->empty())
      return op->emitError("quake measurement name cannot be empty.");
  return success();
}

LogicalResult cudaq::quake::MxOp::verify() {
  return verifyMeasurements(*this, getTargets().getType(),
                            getMeasOut().getType());
}

LogicalResult cudaq::quake::MyOp::verify() {
  return verifyMeasurements(*this, getTargets().getType(),
                            getMeasOut().getType());
}

LogicalResult cudaq::quake::MzOp::verify() {
  return verifyMeasurements(*this, getTargets().getType(),
                            getMeasOut().getType());
}

// An mpp measures one Pauli product over all of its targets, so unlike the
// single-axis measurements it yields exactly one measurement result no matter
// how many qubits it acts on. The result type is already restricted to a
// single measure or measure handle by the op definition. The Pauli word is
// either a literal or a value, exactly as for exp_pauli.
LogicalResult cudaq::quake::MppOp::verify() {
  if (failed(verifyWireResultsAreLinear(getOperation())))
    return failure();
  if (getTargets().empty())
    return emitOpError("must have at least one target");
  if (getPauliLiteralAttr()) {
    if (getPauli())
      return emitOpError("cannot have both a literal and a value Pauli word");
    if (!symbolizePauliWord(*getPauliLiteral()))
      return emitOpError("literal Pauli word must contain only I, X, Y, or Z");
    auto targetQubitCount = getStaticTargetQubitCount(getTargets());
    if (targetQubitCount && getPauliLiteral()->size() != *targetQubitCount)
      return emitOpError(
          "literal Pauli word length must match target qubit count");
  } else if (!getPauli()) {
    return emitOpError("must have either a literal or a value Pauli word");
  }
  if (getRegisterName() && getRegisterName()->empty())
    return emitOpError("quake measurement name cannot be empty.");
  return success();
}

//===----------------------------------------------------------------------===//
// Discriminate
//===----------------------------------------------------------------------===//

LogicalResult cudaq::quake::DiscriminateOp::verify() {
  if (isa<cudaq::cc::SequenceType>(getMeasurement().getType())) {
    auto sequenceTy = dyn_cast<cudaq::cc::SequenceType>(getResult().getType());
    if (!sequenceTy || !isa<IntegerType>(sequenceTy.getElementType()))
      return emitOpError(
          "must return a !cc.sequence<integral> type, when discriminating a "
          "qvector, a series of qubits, or both");
  } else {
    if (!isa<cudaq::quake::MeasureType>(getMeasurement().getType()) ||
        !isa<IntegerType>(getResult().getType()))
      return emitOpError(
          "must return integral type when discriminating exactly one qubit");
  }
  return success();
}

void cudaq::quake::DiscriminateOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  if (isa<cudaq::cc::SequenceType>(getMeasurement().getType()))
    effects.emplace_back(MemoryEffects::Read::get(),
                         SideEffects::DefaultResource::get());
}

mlir::Speculation::Speculatability
cudaq::quake::DiscriminateOp::getSpeculatability() {
  return isa<cudaq::cc::SequenceType>(getMeasurement().getType())
             ? Speculation::NotSpeculatable
             : Speculation::Speculatable;
}

LogicalResult cudaq::quake::BundleCableOp::verify() {
  auto ty = cast<cudaq::quake::CableType>(getResult().getType());
  if (getWires().size() != ty.getSize())
    return emitOpError("the cable type size must equal the arity.");
  return success();
}

LogicalResult cudaq::quake::SplitCableOp::verify() {
  if (getResults().size() != getCable().getType().getSize())
    return emitOpError("the cable type size must equal the coarity.");
  return success();
}

LogicalResult cudaq::quake::DetachWireOp::verify() {
  if (!getCable().getType().getSize())
    return emitOpError("cannot remove a wire from an empty cable.");
  if (getIndex() >= getCable().getType().getSize())
    return emitOpError("index into the cable is out of bounds.");
  if (getCableOut().getType().getSize() != getCable().getType().getSize() - 1)
    return emitOpError("the cable result type size must equal the size of the "
                       "cable argument - 1.");
  return success();
}

LogicalResult cudaq::quake::AttachWireOp::verify() {
  if (getIndex() > getCable().getType().getSize())
    return emitOpError("index into the cable is out of bounds.");
  if (getCableOut().getType().getSize() != getCable().getType().getSize() + 1)
    return emitOpError("the cable result type size must equal the size of "
                       "the cable argument + 1.");
  return success();
}

//===----------------------------------------------------------------------===//
// WireSetOp
//===----------------------------------------------------------------------===//

ParseResult cudaq::quake::WireSetOp::parse(OpAsmParser &parser,
                                           OperationState &result) {
  StringAttr name;
  if (parser.parseSymbolName(name, getSymNameAttrName(result.name),
                             result.attributes))
    return failure();
  std::int32_t cardinality = 0;
  if (parser.parseLSquare() || parser.parseInteger(cardinality) ||
      parser.parseRSquare())
    return failure();
  result.addAttribute(getCardinalityAttrName(result.name),
                      parser.getBuilder().getI32IntegerAttr(cardinality));
  Attribute sparseEle;
  if (succeeded(parser.parseOptionalKeyword("adjacency")))
    if (parser.parseAttribute(sparseEle, getAdjacencyAttrName(result.name),
                              result.attributes))
      return failure();
  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();
  return success();
}

void cudaq::quake::WireSetOp::print(OpAsmPrinter &p) {
  p << ' ';
  p.printSymbolName(getSymName());
  p << '[' << getCardinality() << ']';
  if (auto adj = getAdjacency()) {
    p << " adjacency ";
    p.printAttribute(*adj);
  }
  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      {getSymNameAttrName(), getCardinalityAttrName(), getAdjacencyAttrName()});
}

//===----------------------------------------------------------------------===//
// Operator interface
//===----------------------------------------------------------------------===//

// The following methods return to the operator's unitary matrix as a
// column-major array. For parameterizable operations, the matrix can only be
// built if the parameter can be computed at compilation time. These methods
// populate an empty array taken as a input. If the matrix was not successfully
// computed, the array will be left empty.

/// If the parameter is known at compilation-time, set the result value and
/// returns success. Otherwise, returns failure.
static LogicalResult getParameterAsDouble(Value parameter, double &result) {
  auto paramDefOp = parameter.getDefiningOp();
  if (!paramDefOp)
    return failure();
  if (auto constOp = dyn_cast<arith::ConstantOp>(paramDefOp)) {
    if (auto value = dyn_cast<FloatAttr>(constOp.getValue())) {
      result = value.getValueAsDouble();
      return success();
    }
  }
  return failure();
}

void cudaq::quake::ExpPauliOp::getOperatorMatrix(Matrix &matrix) {
  matrix.clear();
}

void cudaq::quake::HOp::getOperatorMatrix(Matrix &matrix) {
  using namespace llvm::numbers;
  matrix.assign({inv_sqrt2, inv_sqrt2, inv_sqrt2, -inv_sqrt2});
}

LogicalResult cudaq::quake::PhaseOp::verify() {
  if (!isa<RefType, WireType>(getTarget().getType()))
    return emitOpError("requires a scalar !quake.ref or !quake.wire anchor");
  if (auto negated = getNegatedQubitControls();
      negated && negated->size() != getControls().size())
    return emitOpError("requires one negated-control flag per control operand");
  return verifyWireResultsAreLinear(getOperation());
}

void cudaq::quake::PhaseOp::getOperatorMatrix(Matrix &matrix) {
  using namespace std::complex_literals;
  double phi;
  if (failed(getParameterAsDouble(getParameter(), phi)))
    return;
  if (getIsAdj())
    phi *= -1;
  auto phase = std::exp(phi * 1i);
  matrix.assign({phase, 0, 0, phase});
}

void cudaq::quake::PhaseOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<AdjustAdjointPhasePattern, EraseZeroPhasePattern,
               MergeAdjacentPhasePattern, EraseEmptyVeqControlPattern<PhaseOp>,
               EraseAllFalseNegatedControlsPattern<PhaseOp>>(context);
}

void cudaq::quake::PhasedRxOp::getOperatorMatrix(Matrix &matrix) {
  using namespace std::complex_literals;

  // Get parameters
  double theta;
  double phi;
  if (failed(getParameterAsDouble(getParameter(0), theta)) ||
      failed(getParameterAsDouble(getParameter(1), phi)))
    return;

  if (getIsAdj())
    theta *= -1;

  matrix.assign(
      {std::cos(theta / 2.), -1i * std::exp(1i * phi) * std::sin(theta / 2.),
       -1i * std::exp(-1i * phi) * std::sin(theta / 2.), std::cos(theta / 2.)});
}

void cudaq::quake::R1Op::getOperatorMatrix(Matrix &matrix) {
  using namespace std::complex_literals;
  double theta;
  if (failed(getParameterAsDouble(getParameter(), theta)))
    return;
  if (getIsAdj())
    theta *= -1;
  matrix.assign({1, 0, 0, std::exp(theta * 1i)});
}

void cudaq::quake::RxOp::getOperatorMatrix(Matrix &matrix) {
  using namespace std::complex_literals;
  double theta;
  if (failed(getParameterAsDouble(getParameter(), theta)))
    return;
  if (getIsAdj())
    theta *= -1;
  matrix.assign({std::cos(theta / 2.), -1i * std::sin(theta / 2.),
                 -1i * std::sin(theta / 2.), std::cos(theta / 2.)});
}

void cudaq::quake::RyOp::getOperatorMatrix(Matrix &matrix) {
  // Get parameter
  double theta;
  if (failed(getParameterAsDouble(getParameter(), theta)))
    return;

  if (getIsAdj())
    theta *= -1;

  matrix.assign({std::cos(theta / 2.), std::sin(theta / 2.),
                 -std::sin(theta / 2.), std::cos(theta / 2.)});
}

void cudaq::quake::RzOp::getOperatorMatrix(Matrix &matrix) {
  using namespace std::complex_literals;

  // Get parameter
  double theta;
  if (failed(getParameterAsDouble(getParameter(), theta)))
    return;

  if (getIsAdj())
    theta *= -1;

  matrix.assign({std::exp(-1i * theta / 2.), 0, 0, std::exp(1i * theta / 2.)});
}

void cudaq::quake::SOp::getOperatorMatrix(Matrix &matrix) {
  using namespace llvm::numbers;
  using namespace std::complex_literals;
  if (getIsAdj())
    matrix.assign({1, 0, 0, -1i});
  else
    matrix.assign({1, 0, 0, 1i});
}

void cudaq::quake::SwapOp::getOperatorMatrix(Matrix &matrix) {
  matrix.assign({1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1});
}

void cudaq::quake::TOp::getOperatorMatrix(Matrix &matrix) {
  using namespace llvm::numbers;
  if (getIsAdj())
    matrix.assign({1, 0, 0, {inv_sqrt2, -inv_sqrt2}});
  else
    matrix.assign({1, 0, 0, {inv_sqrt2, inv_sqrt2}});
}

void cudaq::quake::U2Op::getOperatorMatrix(Matrix &matrix) {
  using namespace llvm::numbers;
  using namespace std::complex_literals;

  // Get parameters
  double phi;
  double lambda;
  if (failed(getParameterAsDouble(getParameter(0), phi)) ||
      failed(getParameterAsDouble(getParameter(1), lambda)))
    return;

  if (getIsAdj()) {
    phi *= -1;
    lambda *= -1;
  }

  matrix.assign({inv_sqrt2, inv_sqrt2 * std::exp(phi * 1i),
                 -inv_sqrt2 * std::exp(lambda * 1i),
                 inv_sqrt2 * std::exp(1i * (phi + lambda))});
}

void cudaq::quake::U3Op::getOperatorMatrix(Matrix &matrix) {
  using namespace std::complex_literals;

  // Get parameters
  double theta;
  double phi;
  double lambda;
  if (failed(getParameterAsDouble(getParameter(0), theta)) ||
      failed(getParameterAsDouble(getParameter(1), phi)) ||
      failed(getParameterAsDouble(getParameter(2), lambda)))
    return;

  if (getIsAdj()) {
    theta *= -1;
    phi *= -1;
    lambda *= -1;
    std::swap(phi, lambda);
  }

  matrix.assign({std::cos(theta / 2.),
                 std::exp(phi * 1i) * std::sin(theta / 2.),
                 -std::exp(lambda * 1i) * std::sin(theta / 2.),
                 std::exp(1i * (phi + lambda)) * std::cos(theta / 2.)});
}

void cudaq::quake::XOp::getOperatorMatrix(Matrix &matrix) {
  matrix.assign({0, 1, 1, 0});
}

void cudaq::quake::YOp::getOperatorMatrix(Matrix &matrix) {
  using namespace std::complex_literals;
  matrix.assign({0, 1i, -1i, 0});
}

void cudaq::quake::ZOp::getOperatorMatrix(Matrix &matrix) {
  matrix.assign({1, 0, 0, -1});
}

void cudaq::quake::CustomUnitaryCallOp::getOperatorMatrix(Matrix &matrix) {}

LogicalResult cudaq::quake::CustomUnitaryCallOp::verify() {
  auto gen = getGenerator();
  auto fn = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(*this, gen);
  if (!fn)
    return emitOpError("symbol must be a func.func");
  return verifyOperator(cast<cudaq::quake::OperatorInterface>(getOperation()));
}

void cudaq::quake::CustomUnitaryCallOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<EraseEmptyVeqControlPattern<CustomUnitaryCallOp>,
               EraseAllFalseNegatedControlsPattern<CustomUnitaryCallOp>>(
      context);
}

void cudaq::quake::CustomUnitaryConstantOp::getOperatorMatrix(Matrix &matrix) {
  matrix.clear();
  // The unitary is held in a `cc.global` constant referenced by this op. Read
  // it (row-major, as authored by `register_operation`) and return it in the
  // column-major layout the `OperatorInterface` contract requires.
  auto global = SymbolTable::lookupNearestSymbolFrom<cudaq::cc::GlobalOp>(
      *this, getMatrix());
  if (!global)
    return;
  auto attr = global.getValue();
  if (!attr)
    return;
  auto elementsAttr = dyn_cast<mlir::ElementsAttr>(*attr);
  if (!elementsAttr)
    return;
  SmallVector<std::complex<double>> rowMajor;
  for (auto valAttr : elementsAttr.getValues<mlir::Attribute>()) {
    if (auto fa = dyn_cast<FloatAttr>(valAttr)) {
      rowMajor.emplace_back(fa.getValue().convertToDouble(), 0.0);
    } else if (auto ia = dyn_cast<IntegerAttr>(valAttr)) {
      rowMajor.emplace_back(static_cast<double>(ia.getInt()), 0.0);
    } else if (auto arrayAttr = dyn_cast<mlir::ArrayAttr>(valAttr)) {
      auto re = cast<FloatAttr>(arrayAttr[0]).getValue().convertToDouble();
      auto im = cast<FloatAttr>(arrayAttr[1]).getValue().convertToDouble();
      rowMajor.emplace_back(re, im);
    } else {
      // Unsupported element type; leave the matrix empty.
      return;
    }
  }
  auto dim = static_cast<size_t>(
      std::llround(std::sqrt(static_cast<double>(rowMajor.size()))));
  if (dim == 0 || dim * dim != rowMajor.size())
    return;
  const bool adj = getIsAdj();
  matrix.resize(dim * dim);
  for (size_t r = 0; r < dim; ++r)
    for (size_t c = 0; c < dim; ++c) {
      auto u = rowMajor[r * dim + c];
      if (adj)
        matrix[c + dim * r] = std::conj(u);
      else
        matrix[r + dim * c] = u;
    }
}

LogicalResult cudaq::quake::CustomUnitaryConstantOp::verify() {
  auto mat = getMatrix();
  auto fn =
      SymbolTable::lookupNearestSymbolFrom<cudaq::cc::GlobalOp>(*this, mat);
  if (!fn)
    return emitOpError("Invalid matrix symbol, must reference a `cc.global`");
  auto attr = fn.getValue();
  if (!attr)
    return emitOpError("Invalid matrix symbol, must have a constant value");
  auto elementsAttr = dyn_cast<mlir::ElementsAttr>(*attr);
  if (!elementsAttr)
    return emitOpError("Invalid matrix symbol, must be an elements attribute");
  auto complex64Ty = ComplexType::get(Float64Type::get(getContext()));
  if (elementsAttr.getElementType() != complex64Ty)
    return emitOpError("Invalid matrix element type, required `complex<f64>`");

  size_t numQubits = 0;
  bool sizeKnown = true;
  for (auto target : getTargets()) {
    if (auto veqTy = dyn_cast<cudaq::quake::VeqType>(target.getType())) {
      if (!veqTy.hasSpecifiedSize()) {
        sizeKnown = false;
        break;
      }
      numQubits += veqTy.getSize();
    } else {
      ++numQubits;
    }
  }
  if (numQubits >= 32)
    return emitOpError("Too many qubits (>=32), not supported");
  if (sizeKnown) {
    const size_t numEntries =
        static_cast<size_t>(elementsAttr.getNumElements());
    const size_t expectedDim = size_t{1} << numQubits;
    if (numEntries != expectedDim * expectedDim)
      return emitOpError(
          "Invalid matrix size, required 2^N * 2^N for N-qubit operation");
  }

  return verifyOperator(cast<cudaq::quake::OperatorInterface>(getOperation()));
}

void cudaq::quake::CustomUnitaryConstantOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<EraseEmptyVeqControlPattern<CustomUnitaryConstantOp>,
               EraseAllFalseNegatedControlsPattern<CustomUnitaryConstantOp>>(
      context);
}

//===----------------------------------------------------------------------===//

/// Never inline a `quake.apply` of a variant form of a kernel. The apply
/// operation must be rewritten to a call before it is inlined when the apply
/// is a variant form. Never inline the callee of a `quake.batch`.
bool cudaq::EnableInlinerInterface::isLegalToInline(Operation *call,
                                                    Operation *callable,
                                                    bool) const {
  if (auto applyOp = dyn_cast<cudaq::quake::ApplyOp>(call))
    if (applyOp.applyToVariant())
      return false;
  // The callee of a batch runs as executions of its own, not as part of the
  // caller.
  if (isa<cudaq::quake::BatchOp>(call))
    return false;
  if (auto destFunc = call->getParentOfType<func::FuncOp>())
    if (destFunc.getName().ends_with(".thunk"))
      if (auto srcFunc = dyn_cast<func::FuncOp>(callable))
        return !(srcFunc->hasAttr(cudaq::entryPointAttrName));
  return true;
}

using EffectsVectorImpl =
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>;

/// For an operation with modeless effects, the operation always has effects
/// on the control and target quantum operands, whether those operands are in
/// reference or value form. A operation with modeless effects is not removed
/// when its result(s) is (are) unused.
[[maybe_unused]] inline static void
getModelessEffectsImpl(EffectsVectorImpl &effects,
                       MutableArrayRef<OpOperand> controls,
                       MutableArrayRef<OpOperand> targets) {
  for (OpOperand &v : controls)
    effects.emplace_back(MemoryEffects::Read::get(), &v,
                         SideEffects::DefaultResource::get());
  for (OpOperand &v : targets) {
    effects.emplace_back(MemoryEffects::Read::get(), &v,
                         SideEffects::DefaultResource::get());
    effects.emplace_back(MemoryEffects::Write::get(), &v,
                         SideEffects::DefaultResource::get());
  }
}

/// For an operation with moded effects, the operation conditionally has
/// effects on the control and target quantum operands. If those operands are
/// in reference form, then the operation does have effects on those
/// references. Control operands have a read effect, while target operands
/// have both a read and write effect. If the operand is in value form, the
/// operation introduces no effects on that operand.
inline static void getModedEffectsImpl(EffectsVectorImpl &effects,
                                       MutableArrayRef<OpOperand> controls,
                                       MutableArrayRef<OpOperand> targets) {
  for (OpOperand &v : controls)
    if (isa<cudaq::quake::RefType, cudaq::quake::VeqType>(v.get().getType()))
      effects.emplace_back(MemoryEffects::Read::get(), &v,
                           SideEffects::DefaultResource::get());
  for (OpOperand &v : targets)
    if (isa<cudaq::quake::RefType, cudaq::quake::VeqType>(v.get().getType())) {
      effects.emplace_back(MemoryEffects::Read::get(), &v,
                           SideEffects::DefaultResource::get());
      effects.emplace_back(MemoryEffects::Write::get(), &v,
                           SideEffects::DefaultResource::get());
    }
}

/// Quake reset has modeless effects.
void cudaq::quake::getResetEffectsImpl(EffectsVectorImpl &effects,
                                       MutableArrayRef<OpOperand> targets) {
  getModedEffectsImpl(effects, {}, targets);
}

/// Quake measurement operations have moded effects.
void cudaq::quake::getMeasurementEffectsImpl(
    EffectsVectorImpl &effects, MutableArrayRef<OpOperand> targets) {
  getModedEffectsImpl(effects, {}, targets);
}

/// Quake quantum operators have moded effects.
void cudaq::quake::getOperatorEffectsImpl(EffectsVectorImpl &effects,
                                          MutableArrayRef<OpOperand> controls,
                                          MutableArrayRef<OpOperand> targets) {
  getModedEffectsImpl(effects, controls, targets);
}

// This is a workaround for ODS generating these member function declarations
// but not having a way to define them in the ODS.
// clang-format off
#define BUILTIN_ROTATION_OPS(MACRO) MACRO(R1Op) MACRO(RxOp) MACRO(RyOp)        \
  MACRO(RzOp)
#define CLIFFORD_OPS(MACRO) MACRO(XOp) MACRO(YOp) MACRO(ZOp) MACRO(HOp)        \
  MACRO(SOp)
#define BUILTIN_OTHER_OPS(MACRO) CLIFFORD_OPS(MACRO) MACRO(TOp) MACRO(SwapOp)  \
  MACRO(U2Op) MACRO(U3Op) MACRO(PhasedRxOp)
#define BUILTIN_GATE_OPS(MACRO) BUILTIN_ROTATION_OPS(MACRO)                    \
  BUILTIN_OTHER_OPS(MACRO)
#define CUSTOM_GATE_OPS(MACRO) MACRO(CustomUnitaryCallOp)                      \
  MACRO(CustomUnitaryConstantOp)
#define GATE_OPS(MACRO) BUILTIN_GATE_OPS(MACRO) CUSTOM_GATE_OPS(MACRO)
#define MEASURE_OPS(MACRO) MACRO(MxOp) MACRO(MyOp) MACRO(MzOp)
#define QUANTUM_OPS(MACRO)                                                     \
  MACRO(ResetOp) MACRO(PhaseOp) GATE_OPS(MACRO)                                \
  MEASURE_OPS(MACRO)
#define WIRE_OPS(MACRO) MACRO(FromControlOp) MACRO(ResetOp) MACRO(NullCableOp) \
  MACRO(NullWireOp) MACRO(UnwrapOp)
// clang-format on

#define INSTANTIATE_CALLBACKS(Op)                                              \
  void cudaq::quake::Op::getEffects(                                           \
      SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>      \
          &effects) {                                                          \
    getEffectsImpl(effects);                                                   \
  }

QUANTUM_OPS(INSTANTIATE_CALLBACKS)

/// An mpp reads the Pauli word, if it is given as an argument, in addition to
/// the effects it has on its qubits, as an exp_pauli does.
void cudaq::quake::MppOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  getEffectsImpl(effects);
  if (getPauli())
    effects.emplace_back(MemoryEffects::Read::get(), &getPauliMutable()[0],
                         SideEffects::DefaultResource::get());
}

/// An exp_pauli reads the Pauli word, if it is given as an argument, in
/// addition to the effects it has on its qubits. This is the case whether the
/// qubits are in reference or in value form.
void cudaq::quake::ExpPauliOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  getEffectsImpl(effects);
  if (getPauli())
    effects.emplace_back(MemoryEffects::Read::get(), &getPauliMutable()[0],
                         SideEffects::DefaultResource::get());
}

#define INSTANTIATE_LINEAR_TYPE_VERIFY(Op)                                     \
  LogicalResult cudaq::quake::Op::verify() {                                   \
    return verifyWireResultsAreLinear(getOperation());                         \
  }

#define INSTANTIATE_OPERATOR_VERIFY(Op)                                        \
  LogicalResult cudaq::quake::Op::verify() {                                   \
    return verifyOperator(                                                     \
        cast<cudaq::quake::OperatorInterface>(getOperation()));                \
  }

BUILTIN_GATE_OPS(INSTANTIATE_OPERATOR_VERIFY)
WIRE_OPS(INSTANTIATE_LINEAR_TYPE_VERIFY)

#define INSTANTIATE_OPERATOR_CANONICALIZATION(Op)                              \
  void cudaq::quake::Op::getCanonicalizationPatterns(                          \
      RewritePatternSet &patterns, MLIRContext *context) {                     \
    patterns.add<EraseEmptyVeqControlPattern<Op>,                              \
                 EraseAllFalseNegatedControlsPattern<Op>>(context);            \
  }

BUILTIN_GATE_OPS(INSTANTIATE_OPERATOR_CANONICALIZATION)

//===----------------------------------------------------------------------===//
// EvinceOp
//===----------------------------------------------------------------------===//

LogicalResult cudaq::quake::EvinceOp::verify() {
  if (getRecord()) {
    // An explicit record publishes exactly one classical value.
    if (getArgs().size() != 1)
      return emitOpError("an explicit record must have exactly one operand");
    if (getCompilerGenerated())
      return emitOpError("an explicit record cannot be compiler generated");
    Type ty = getArgs().front().getType();
    if (isQuantumReferenceType(ty) || isQuantumValueType(ty))
      return emitOpError("cannot record a quantum value; measure it first");
  } else if (getLabel()) {
    return emitOpError("'label' requires 'record'");
  }
  SmallVector<Type> expected;
  for (Value v : getArgs())
    if (isLinearType(v.getType()))
      expected.push_back(v.getType());
  auto actual = getOuts().getTypes();
  if (SmallVector<Type>(actual) != expected)
    return emitOpError("result types must mirror wire/cable operand types "
                       "in left-to-right order");
  return success();
}

void cudaq::quake::EvinceOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<DropEmptyVeqEvinceArgsPattern>(context);
}

//===----------------------------------------------------------------------===//
// Control and wire helpers
//===----------------------------------------------------------------------===//

bool cudaq::quake::isScalarQubitTarget(Value target) {
  return isa<cudaq::quake::RefType, cudaq::quake::WireType>(target.getType());
}

bool cudaq::quake::hasUnresolvedControlVeq(ValueRange controls) {
  return llvm::any_of(controls, [](Value control) {
    return isa<cudaq::quake::VeqType>(control.getType()) &&
           !cudaq::quake::getVeqSize(control);
  });
}

SmallVector<bool> cudaq::quake::getControlPolarities(
    ValueRange controls, std::optional<llvm::ArrayRef<bool>> negatedControls) {
  SmallVector<bool> polarities(controls.size(), false);
  if (negatedControls)
    for (auto [index, value] : llvm::enumerate(*negatedControls))
      polarities[index] = value;
  return polarities;
}

SmallVector<bool>
cudaq::quake::getControlPolarities(cudaq::quake::OperatorInterface op) {
  return cudaq::quake::getControlPolarities(op.getControls(),
                                            op.getNegatedControls());
}

cudaq::quake::ExpandedControlVeqs
cudaq::quake::expandKnownSizedControlVeqs(OpBuilder &builder, Location location,
                                          ValueRange controls,
                                          llvm::ArrayRef<bool> polarities) {
  assert(controls.size() == polarities.size() &&
         "every control must have a corresponding polarity");

  ExpandedControlVeqs expanded;
  for (auto [index, control] : llvm::enumerate(controls)) {
    if (!isa<cudaq::quake::VeqType>(control.getType())) {
      expanded.controls.push_back(control);
      expanded.polarities.push_back(polarities[index]);
      continue;
    }

    auto size = cudaq::quake::getVeqSize(control);
    if (!size) {
      expanded.controls.push_back(control);
      expanded.polarities.push_back(polarities[index]);
      continue;
    }

    // extract_ref requires the sized source of a relaxed vector.
    Value vector = control;
    if (auto relax = control.getDefiningOp<cudaq::quake::RelaxSizeOp>())
      vector = relax.getInputVec();
    for (std::size_t i = 0; i < *size; ++i) {
      expanded.controls.push_back(
          cudaq::quake::ExtractRefOp::create(builder, location, vector, i));
      expanded.polarities.push_back(polarities[index]);
    }
    expanded.didExpand = true;
  }
  return expanded;
}

SmallVector<Type> cudaq::quake::getWireResultTypes(ValueRange controls,
                                                   ValueRange targets) {
  SmallVector<Type> resultTypes;
  for (Value control : controls)
    if (isa<cudaq::quake::WireType>(control.getType()))
      resultTypes.push_back(control.getType());
  for (Value target : targets)
    if (isa<cudaq::quake::WireType>(target.getType()))
      resultTypes.push_back(target.getType());
  return resultTypes;
}

SmallVector<Value> cudaq::quake::getWireValues(ValueRange controls,
                                               ValueRange targets) {
  SmallVector<Value> values;
  for (Value control : controls)
    if (isa<cudaq::quake::WireType>(control.getType()))
      values.push_back(control);
  for (Value target : targets)
    if (isa<cudaq::quake::WireType>(target.getType()))
      values.push_back(target);
  return values;
}

void cudaq::quake::threadWireResults(cudaq::quake::OperatorInterface op,
                                     llvm::MutableArrayRef<Value> controls,
                                     llvm::MutableArrayRef<Value> targets) {
  ValueRange wires = op.getWires();
  unsigned result = 0;
  for (Value &control : controls)
    if (isa<cudaq::quake::WireType>(control.getType()))
      control = wires[result++];
  for (Value &target : targets)
    if (isa<cudaq::quake::WireType>(target.getType()))
      target = wires[result++];
  assert(result == wires.size() &&
         "gate result count does not match its wire operands");
}

//===----------------------------------------------------------------------===//
// Generated logic
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.cpp.inc"
