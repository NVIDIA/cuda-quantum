/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PassDetails.h"
#include "cudaq/Optimizer/Builder/Intrinsics.h"
#include "cudaq/Optimizer/Builder/Runtime.h"
#include "cudaq/Optimizer/CodeGen/Passes.h"
#include "cudaq/Optimizer/CodeGen/QIRAttributeNames.h"
#include "cudaq/Optimizer/CodeGen/QIRFunctionNames.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_EVINCETOOUTPUTLOG
#define GEN_PASS_DEF_ELIDEEVINCECOPY
#include "cudaq/Optimizer/CodeGen/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "evince-to-output-log"

using namespace mlir;

namespace {
/// A kernel returns a vector by copying its data to the heap, as the data would
/// otherwise vanish with the kernel's stack frame. When the kernel has been
/// inlined into the function that logs the result, the data stays alive until
/// that function returns, so the copy (and the allocation, which a device does
/// not have) is not needed to log it.
///
/// ```
///   %p = call @malloc(%n)
///   call @llvm.memcpy(%p, %src, %n, %false)
///   %v = cc.sequence_init %p, %count
///   quake.evince %v
/// ```
/// is rewritten to log `cc.sequence_init %src, %count` directly. The copy is
/// only removed if nothing between it and the log could modify the source.
class ElideEvinceCopy : public OpRewritePattern<cudaq::quake::EvinceOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(cudaq::quake::EvinceOp log,
                                PatternRewriter &rewriter) const override {
    bool changed = false;
    for (auto operand : log.getOperands()) {
      auto seqInit = operand.getDefiningOp<cudaq::cc::SequenceInitOp>();
      if (!seqInit || seqInit->getBlock() != log->getBlock())
        continue;
      auto alloc = seqInit.getBuffer().getDefiningOp<func::CallOp>();
      if (!alloc || alloc.getCallee() != "malloc" ||
          alloc.getNumOperands() != 1)
        continue;
      // The allocation is used by exactly one copy and by the sequence.
      func::CallOp copy;
      bool onlyUses = true;
      for (auto *user : alloc.getResult(0).getUsers()) {
        if (user == seqInit.getOperation())
          continue;
        auto call = dyn_cast<func::CallOp>(user);
        if (call && !copy && call.getCallee() == "llvm.memcpy.p0.p0.i64" &&
            call.getNumOperands() == 4 &&
            call.getOperand(0) == alloc.getResult(0) &&
            call.getOperand(2) == alloc.getOperand(0) &&
            call->getBlock() == log->getBlock()) {
          copy = call;
          continue;
        }
        onlyUses = false;
      }
      if (!onlyUses || !copy)
        continue;
      Value src = copy.getOperand(1);
      if (src.getType() != seqInit.getBuffer().getType() ||
          !seqInit->isBeforeInBlock(log) || !copy->isBeforeInBlock(seqInit))
        continue;
      // Nothing between the copy and the log may write memory.
      bool clean = true;
      for (Operation *op = copy->getNextNode(); op != log.getOperation();
           op = op->getNextNode())
        if (op != seqInit.getOperation() && !isMemoryEffectFree(op))
          clean = false;
      if (!clean)
        continue;
      rewriter.setInsertionPoint(seqInit);
      auto elided = cudaq::cc::SequenceInitOp::create(
          rewriter, seqInit.getLoc(), seqInit.getSequence().getType(), src,
          seqInit.getLength());
      rewriter.replaceOp(seqInit, elided.getSequence());
      rewriter.eraseOp(copy);
      rewriter.eraseOp(alloc);
      changed = true;
      break;
    }
    return success(changed);
  }
};
} // namespace

/// Does \p v reach only a `quake.evince`, directly or as the result of a
/// `cc.scope` that yields it? A value that is only logged does not outlive the
/// function that logs it.
static bool feedsOnlyEvince(Value v) {
  if (!v.hasOneUse())
    return false;
  Operation *user = *v.getUsers().begin();
  if (isa<cudaq::quake::EvinceOp>(user))
    return true;
  if (auto cont = dyn_cast<cudaq::cc::ContinueOp>(user))
    if (auto scope = dyn_cast<cudaq::cc::ScopeOp>(cont->getParentOp()))
      for (auto [i, operand] : llvm::enumerate(cont->getOperands()))
        if (operand == v)
          return feedsOnlyEvince(scope.getResult(i));
  return false;
}

namespace {

/// A kernel that returns a sequence that was made by a measurement, such as
/// `std::vector<bool>`, copies the data of that sequence to the heap. When the
/// kernel is inlined into the function that logs the result, the copy sits in
/// a `cc.scope` that ends where the kernel's body ends, while the log is after
/// the scope.
///
/// ```
///   %n = cc.sequence_size %s
///   %p = call @malloc(%n)
///   call @llvm.memcpy(%p, cc.sequence_data %s, %n, %false)
///   %v = cc.sequence_init %p, %n
/// ```
/// is the sequence `%s` itself, so `%v` is replaced by `%s`. A sequence is a
/// value: there is no memory to keep alive. This is done only when `%v` is
/// logged, as a kernel that returns the sequence to its caller needs the copy.
class ElideScopedSequenceCopy
    : public OpRewritePattern<cudaq::cc::SequenceInitOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(cudaq::cc::SequenceInitOp seqInit,
                                PatternRewriter &rewriter) const override {
    Value length = seqInit.getLength();
    if (!length || !feedsOnlyEvince(seqInit.getSequence()))
      return failure();
    auto alloc = seqInit.getBuffer().getDefiningOp<func::CallOp>();
    if (!alloc || alloc.getCallee() != "malloc" ||
        alloc.getNumOperands() != 1 || alloc.getOperand(0) != length)
      return failure();
    auto sizeOp = length.getDefiningOp<cudaq::cc::SequenceSizeOp>();
    if (!sizeOp)
      return failure();
    Value source = sizeOp.getSequence();
    if (source.getType() != seqInit.getSequence().getType())
      return failure();
    // The allocation is used by exactly one copy and by the sequence.
    func::CallOp copy;
    for (auto *user : alloc.getResult(0).getUsers()) {
      if (user == seqInit.getOperation())
        continue;
      auto call = dyn_cast<func::CallOp>(user);
      if (!call || copy || call.getCallee() != "llvm.memcpy.p0.p0.i64" ||
          call.getNumOperands() != 4 ||
          call.getOperand(0) != alloc.getResult(0) ||
          call.getOperand(2) != length)
        return failure();
      copy = call;
    }
    if (!copy)
      return failure();
    auto dataOp = copy.getOperand(1).getDefiningOp<cudaq::cc::SequenceDataOp>();
    if (!dataOp || dataOp.getSequence() != source)
      return failure();
    rewriter.eraseOp(copy);
    rewriter.replaceOp(seqInit, source);
    rewriter.eraseOp(alloc);
    return success();
  }
};

class EvinceRewrite : public OpRewritePattern<cudaq::quake::EvinceOp> {
public:
  EvinceRewrite(MLIRContext *ctx, bool allowDynamic)
      : OpRewritePattern(ctx), allowDynamic(allowDynamic) {}

  // This is where the heavy lifting is done. We take the return op's operand(s)
  // and convert them to calls to the QIR output logging functions with the
  // appropriate label information.
  LogicalResult matchAndRewrite(cudaq::quake::EvinceOp log,
                                PatternRewriter &rewriter) const override {
    auto loc = log.getLoc();
    // For each operand, generate a QIR logging call.
    for (auto operand : log.getOperands())
      genOutputLog(loc, rewriter, operand, std::nullopt, allowDynamic);
    rewriter.eraseOp(log);
    return success();
  }

  static void genOutputLog(Location loc, PatternRewriter &rewriter, Value val,
                           std::optional<StringRef> prefix,
                           bool allowDynamic = false) {
    Type valTy = val.getType();
    TypeSwitch<Type>(valTy)
        .Case([&](IntegerType intTy) {
          int width = intTy.getWidth();
          std::string labelStr = std::string("i") + std::to_string(width);
          if (prefix)
            labelStr = prefix->str();
          Value label = makeLabel(loc, rewriter, labelStr);
          if (intTy.getWidth() == 1) {
            func::CallOp::create(rewriter, loc, TypeRange{},
                                 cudaq::opt::QIRBoolRecordOutput,
                                 ArrayRef<Value>{val, label});
            return;
          }
          // Integer: convert to (signed) i64. The decoder *must* lop off any
          // higher-order bits added by the sign-extension to get this to 64
          // bits by examining the real integer type.
          Value castVal = val;
          if (intTy.getWidth() < 64)
            castVal =
                cudaq::cc::CastOp::create(rewriter, loc, rewriter.getI64Type(),
                                          val, cudaq::cc::CastOpMode::Signed);
          else if (intTy.getWidth() > 64)
            castVal = cudaq::cc::CastOp::create(rewriter, loc,
                                                rewriter.getI64Type(), val);
          func::CallOp::create(rewriter, loc, TypeRange{},
                               cudaq::opt::QIRIntegerRecordOutput,
                               ArrayRef<Value>{castVal, label});
        })
        .Case([&](FloatType floatTy) {
          int width = floatTy.getWidth();
          std::string labelStr = std::string("f") + std::to_string(width);
          if (prefix)
            labelStr = prefix->str();
          Value label = makeLabel(loc, rewriter, labelStr);
          // Floating point: convert it to double, whatever it actually is.
          Value castVal = val;
          if (floatTy != rewriter.getF64Type())
            castVal = cudaq::cc::CastOp::create(rewriter, loc,
                                                rewriter.getF64Type(), val);
          func::CallOp::create(rewriter, loc, TypeRange{},
                               cudaq::opt::QIRDoubleRecordOutput,
                               ArrayRef<Value>{castVal, label});
        })
        .Case([&](cudaq::cc::StructType structTy) {
          auto labelStr = translateType(structTy);
          if (prefix)
            labelStr = prefix->str();
          Value label = makeLabel(loc, rewriter, labelStr);
          std::int32_t sz = structTy.getNumMembers();
          Value size = arith::ConstantIntOp::create(rewriter, loc, sz, 64);
          func::CallOp::create(rewriter, loc, TypeRange{},
                               cudaq::opt::QIRTupleRecordOutput,
                               ArrayRef<Value>{size, label});
          std::string preStr = prefix ? prefix->str() : std::string{};
          for (std::int32_t i = 0; i < sz; ++i) {
            std::string offset = preStr + std::string(".") + std::to_string(i);
            Value w = cudaq::cc::ExtractValueOp::create(
                rewriter, loc, structTy.getMember(i), val,
                ArrayRef<cudaq::cc::ExtractValueArg>{i});
            genOutputLog(loc, rewriter, w, offset, allowDynamic);
          }
        })
        .Case([&](cudaq::cc::ArrayType arrTy) {
          auto labelStr = translateType(arrTy);
          Value label = makeLabel(loc, rewriter, labelStr);
          std::int32_t sz = arrTy.getSize();
          Value size = arith::ConstantIntOp::create(rewriter, loc, sz, 64);
          func::CallOp::create(rewriter, loc, TypeRange{},
                               cudaq::opt::QIRArrayRecordOutput,
                               ArrayRef<Value>{size, label});
          std::string preStr = prefix ? prefix->str() : std::string{};
          for (std::int32_t i = 0; i < sz; ++i) {
            std::string offset = preStr + std::string("[") + std::to_string(i) +
                                 std::string("]");
            Value w = cudaq::cc::ExtractValueOp::create(
                rewriter, loc, arrTy.getElementType(), val,
                ArrayRef<cudaq::cc::ExtractValueArg>{i});
            genOutputLog(loc, rewriter, w, offset, allowDynamic);
          }
        })
        .Case([&](cudaq::cc::SequenceType vecTy) {
          // For this type, we expect a cc.sequence_init operation as the input.
          // The data will be in a variable.
          if (auto vecInit = val.getDefiningOp<cudaq::cc::SequenceInitOp>()) {
            auto maybeLen = [&]() -> std::optional<std::uint64_t> {
              if (Value len = vecInit.getLength())
                return cudaq::opt::factory::maybeValueOfIntConstant(len);
              auto eleTy =
                  cast<cudaq::cc::PointerType>(vecInit.getBuffer().getType())
                      .getElementType();
              if (auto arrTy = dyn_cast<cudaq::cc::ArrayType>(eleTy);
                  arrTy && !arrTy.isUnknownSize())
                return {arrTy.getSize()};
              return std::nullopt;
            }();
            if (maybeLen) {
              std::int64_t sz = *maybeLen;
              auto labelStr = translateType(vecTy, sz);
              Value label = makeLabel(loc, rewriter, labelStr);
              Value size = arith::ConstantIntOp::create(rewriter, loc, sz, 64);
              func::CallOp::create(rewriter, loc, TypeRange{},
                                   cudaq::opt::QIRArrayRecordOutput,
                                   ArrayRef<Value>{size, label});
              std::string preStr = prefix ? prefix->str() : std::string{};
              Value rawBuffer = vecInit.getBuffer();
              if (auto callOp = rawBuffer.getDefiningOp<func::CallOp>()) {
                if (callOp.getCallee() == "__nvqpp_vectorCopyCtor" &&
                    callOp.getNumOperands() >= 1) {
                  rawBuffer = callOp.getOperand(0);
                } else if (callOp.getCallee() == "malloc") {
                  for (auto *user : rawBuffer.getUsers()) {
                    auto memcpy = dyn_cast<func::CallOp>(user);
                    if (memcpy &&
                        memcpy.getCallee().starts_with("llvm.memcpy") &&
                        memcpy.getNumOperands() >= 2 &&
                        memcpy.getOperand(0) == rawBuffer) {
                      rawBuffer = memcpy.getOperand(1);
                      break;
                    }
                  }
                }
              }
              auto eleTy = vecTy.getElementType();
              auto buffTy = cudaq::cc::PointerType::get(eleTy);
              auto ptrArrTy =
                  cudaq::cc::PointerType::get(cudaq::cc::ArrayType::get(eleTy));
              Value buffer =
                  cudaq::cc::CastOp::create(rewriter, loc, ptrArrTy, rawBuffer);
              for (std::int32_t i = 0; i < sz; ++i) {
                std::string offset = preStr + std::string("[") +
                                     std::to_string(i) + std::string("]");
                auto v = cudaq::cc::ComputePtrOp::create(
                    rewriter, loc, buffTy, buffer,
                    ArrayRef<cudaq::cc::ComputePtrArg>{i});
                Value w = cudaq::cc::LoadOp::create(rewriter, loc, v);
                genOutputLog(loc, rewriter, w, offset, allowDynamic);
              }
              return;
            }
          }
          // Dynamic size: use runtime span logging helpers.
          if (!allowDynamic)
            return;
          auto eleTy = vecTy.getElementType();
          auto i8PtrTy = cudaq::cc::PointerType::get(rewriter.getI8Type());
          Value size = cudaq::cc::SequenceSizeOp::create(
              rewriter, loc, rewriter.getI64Type(), val);
          Value rawData =
              cudaq::cc::SequenceDataOp::create(rewriter, loc, i8PtrTy, val);
          if (auto intTy = dyn_cast<IntegerType>(eleTy)) {
            if (eleTy == rewriter.getI1Type()) {
              func::CallOp::create(rewriter, loc, TypeRange{},
                                   cudaq::opt::QIRBoolSpanRecordOutput,
                                   ArrayRef<Value>{rawData, size});
            } else {
              std::int32_t byteSize =
                  cudaq::opt::convertBitsToBytes(intTy.getWidth());
              Value elemSize =
                  arith::ConstantIntOp::create(rewriter, loc, byteSize, 32);
              func::CallOp::create(rewriter, loc, TypeRange{},
                                   cudaq::opt::QIRIntSpanRecordOutput,
                                   ArrayRef<Value>{rawData, size, elemSize});
            }
          } else if (isa<FloatType>(eleTy)) {
            auto floatTy = cast<FloatType>(eleTy);
            std::int32_t byteSize = floatTy.getWidth() / 8;
            Value elemSize =
                arith::ConstantIntOp::create(rewriter, loc, byteSize, 32);
            func::CallOp::create(rewriter, loc, TypeRange{},
                                 cudaq::opt::QIRFloatSpanRecordOutput,
                                 ArrayRef<Value>{rawData, size, elemSize});
          } else {
            // Unsupported element type — trap.
            LLVM_DEBUG(llvm::dbgs()
                       << "EvinceToOutputLog -- unsupported element type: "
                       << eleTy << "\n");
            Value one = arith::ConstantIntOp::create(rewriter, loc, 1, 64);
            func::CallOp::create(rewriter, loc, TypeRange{},
                                 cudaq::opt::QISTrap, ValueRange{one});
          }
        })
        .Default([&](Type) {
          // If we reach here, we don't know how to handle this type.
          Value one = arith::ConstantIntOp::create(rewriter, loc, 1, 64);
          func::CallOp::create(rewriter, loc, TypeRange{}, cudaq::opt::QISTrap,
                               ValueRange{one});
        });
  }

  static std::string
  translateType(Type ty, std::optional<std::int32_t> vecSz = std::nullopt) {
    if (auto intTy = dyn_cast<IntegerType>(ty)) {
      int width = intTy.getWidth();
      return {std::string("i") + std::to_string(width)};
    }
    if (auto floatTy = dyn_cast<FloatType>(ty)) {
      int width = floatTy.getWidth();
      return {std::string("f") + std::to_string(width)};
    }
    if (auto structTy = dyn_cast<cudaq::cc::StructType>(ty)) {
      std::string result = "tuple<";
      if (structTy.getMembers().empty())
        return {result + std::string(">")};
      result += translateType(structTy.getMembers().front());
      for (auto memTy : structTy.getMembers().drop_front())
        result += std::string(", ") + translateType(memTy);
      return {result + std::string(">")};
    }
    if (auto arrTy = dyn_cast<cudaq::cc::ArrayType>(ty)) {
      std::int32_t size = arrTy.getSize();
      return {std::string("array<") + translateType(arrTy.getElementType()) +
              std::string(" x ") + std::to_string(size) + std::string(">")};
    }
    if (auto arrTy = dyn_cast<cudaq::cc::SequenceType>(ty)) {
      if (!vecSz)
        return {"error"};
      return {std::string("array<") + translateType(arrTy.getElementType()) +
              std::string(" x ") + std::to_string(*vecSz) + std::string(">")};
    }
    return {"error"};
  }

  static Value makeLabel(Location loc, PatternRewriter &rewriter,
                         StringRef label) {
    auto strLitTy = cudaq::cc::PointerType::get(cudaq::cc::ArrayType::get(
        rewriter.getContext(), rewriter.getI8Type(), label.size() + 1));
    Value lit = cudaq::cc::CreateStringLiteralOp::create(
        rewriter, loc, strLitTy, rewriter.getStringAttr(label));
    auto i8PtrTy = cudaq::cc::PointerType::get(rewriter.getI8Type());
    return cudaq::cc::CastOp::create(rewriter, loc, i8PtrTy, lit);
  }

  bool allowDynamic;
};

struct EvinceToOutputLogPass
    : public cudaq::opt::impl::EvinceToOutputLogBase<EvinceToOutputLogPass> {
  using EvinceToOutputLogBase::EvinceToOutputLogBase;

  void runOnOperation() override {
    auto module = getOperation();

    auto *ctx = &getContext();
    auto irBuilder = cudaq::IRBuilder::atBlockEnd(module.getBody());
    if (failed(irBuilder.loadIntrinsic(module,
                                       cudaq::opt::QIRArrayRecordOutput))) {
      module.emitError("could not load QIR output logging functions.");
      signalPassFailure();
      return;
    }
    if (failed(irBuilder.loadIntrinsic(module, cudaq::opt::QISTrap))) {
      module.emitError("could not load QIR trap function.");
      signalPassFailure();
      return;
    }
    if (allowDynamicResult) {
      if (failed(irBuilder.loadIntrinsic(
              module, cudaq::opt::QIRBoolSpanRecordOutput)) ||
          failed(irBuilder.loadIntrinsic(module,
                                         cudaq::opt::QIRIntSpanRecordOutput)) ||
          failed(irBuilder.loadIntrinsic(
              module, cudaq::opt::QIRFloatSpanRecordOutput))) {
        module.emitError("could not load QIR span output logging functions.");
        signalPassFailure();
        return;
      }
    }

    LLVM_DEBUG(llvm::dbgs() << "Before evince to output logging:\n" << module);
    // Remove the heap copies of the results first. The patterns that lower
    // `quake.evince` consume the log, and the copies are recognized by being
    // logged.
    RewritePatternSet elisions(ctx);
    elisions.insert<ElideEvinceCopy>(ctx);
    elisions.insert<ElideScopedSequenceCopy>(ctx);
    if (failed(applyPatternsGreedily(module, std::move(elisions)))) {
      signalPassFailure();
      return;
    }
    RewritePatternSet patterns(ctx);
    patterns.insert<EvinceRewrite>(ctx, allowDynamicResult);
    if (failed(applyPatternsGreedily(module, std::move(patterns))))
      signalPassFailure();
    LLVM_DEBUG(llvm::dbgs() << "After evince to output logging:\n" << module);
  }
};

/// Apply only the `ElideEvinceCopy` rewrite. Nothing else in the function is
/// folded or simplified.
struct ElideEvinceCopyPass
    : public cudaq::opt::impl::ElideEvinceCopyBase<ElideEvinceCopyPass> {
  using ElideEvinceCopyBase::ElideEvinceCopyBase;

  void runOnOperation() override {
    auto func = getOperation();
    bool hasEvince = false;
    func.walk([&](cudaq::quake::EvinceOp) {
      hasEvince = true;
      return WalkResult::interrupt();
    });
    if (!hasEvince)
      return;
    RewritePatternSet patterns(&getContext());
    patterns.insert<ElideEvinceCopy>(&getContext());
    patterns.insert<ElideScopedSequenceCopy>(&getContext());
    GreedyRewriteConfig config;
    config.enableFolding(false).setRegionSimplificationLevel(
        GreedySimplifyRegionLevel::Disabled);
    if (failed(applyPatternsGreedily(func, std::move(patterns), config)))
      signalPassFailure();
  }
};
} // namespace
