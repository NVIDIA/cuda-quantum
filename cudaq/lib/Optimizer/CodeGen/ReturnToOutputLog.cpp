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
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include <optional>

namespace cudaq::opt {
#define GEN_PASS_DEF_RETURNTOOUTPUTLOG
#include "cudaq/Optimizer/CodeGen/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "return-to-output-log"

using namespace mlir;

namespace {
class ReturnRewrite : public OpRewritePattern<cudaq::quake::EvinceOp> {
public:
  ReturnRewrite(MLIRContext *ctx, bool allowDynamic)
      : OpRewritePattern(ctx), allowDynamic(allowDynamic) {}

  // This is where the heavy lifting is done. We take the return op's operand(s)
  // and convert them to calls to the QIR output logging functions with the
  // appropriate label information.
  LogicalResult matchAndRewrite(cudaq::quake::EvinceOp log,
                                PatternRewriter &rewriter) const override {
    auto loc = log.getLoc();
    // A target that cannot log a vector of unknown size loses it. Say so: the
    // output of the kernel is not complete.
    for (auto operand : log.getOperands())
      if (!canLog(operand))
        log.emitWarning(
            "a vector whose size is not known when the kernel is compiled "
            "cannot be logged by this profile, and is not part of the output");
    // For each operand, generate a QIR logging call.
    for (auto operand : log.getOperands())
      genOutputLog(loc, rewriter, operand, std::nullopt, allowDynamic);
    rewriter.eraseOp(log);
    return success();
  }

  /// The number of elements of a vector that is known when the kernel is
  /// compiled.
  static std::optional<std::uint64_t>
  staticLength(cudaq::cc::SequenceInitOp vecInit) {
    if (Value len = vecInit.getLength())
      return cudaq::opt::factory::maybeValueOfIntConstant(len);
    auto eleTy = cast<cudaq::cc::PointerType>(vecInit.getBuffer().getType())
                     .getElementType();
    if (auto arrTy = dyn_cast<cudaq::cc::ArrayType>(eleTy);
        arrTy && !arrTy.isUnknownSize())
      return {arrTy.getSize()};
    return std::nullopt;
  }

  /// A vector whose size is known only when the kernel runs is logged with the
  /// runtime helpers, and only if the pass is told it may use them.
  bool canLog(Value val) const {
    if (!isa<cudaq::cc::SequenceType>(val.getType()))
      return true;
    if (allowDynamic)
      return true;
    auto vecInit = val.getDefiningOp<cudaq::cc::SequenceInitOp>();
    return vecInit && staticLength(vecInit);
  }

  /// The buffer and the constant index of the element that \p ptr addresses:
  /// `compute_ptr` of a constant index, or the buffer itself, which is its
  /// first element.
  static std::optional<std::pair<Value, std::int64_t>> elementSlot(Value ptr) {
    auto strip = [](Value v) {
      while (auto c = v.getDefiningOp<cudaq::cc::CastOp>())
        v = c.getOperand();
      return v;
    };
    if (auto cp = ptr.getDefiningOp<cudaq::cc::ComputePtrOp>()) {
      auto idx = cp.getRawConstantIndices();
      if (idx.size() != 1 || idx[0] == cudaq::cc::ComputePtrOp::kDynamicIndex)
        return std::nullopt;
      return std::make_pair(strip(cp.getBase()), std::int64_t{idx[0]});
    }
    return std::make_pair(strip(ptr), std::int64_t{0});
  }

  /// The handle of the measurement that a logged bit came from, if it can be
  /// told. The bit is the result of reading a measurement, possibly after it
  /// was stored in the buffer of a vector and loaded again.
  static Value measurementHandle(Value bit, PatternRewriter &rewriter,
                                 Location loc, unsigned depth = 0) {
    if (depth > 8)
      return {};
    Operation *def = bit.getDefiningOp();
    if (!def)
      return {};
    if (auto call = dyn_cast<func::CallOp>(def)) {
      auto callee = call.getCallee();
      if ((callee == cudaq::opt::qir1_0::ReadResult ||
           callee == cudaq::opt::qir0_1::ReadResultBody) &&
          call.getNumOperands() == 1) {
        Value r = call.getOperand(0);
        if (auto cast = r.getDefiningOp<cudaq::cc::CastOp>())
          if (cast.getOperand().getType().isInteger(64))
            return cast.getOperand();
        return cudaq::cc::CastOp::create(rewriter, loc, rewriter.getI64Type(),
                                         r);
      }
      return {};
    }
    if (isa<cudaq::cc::CastOp, arith::ExtUIOp, arith::TruncIOp>(def))
      return measurementHandle(def->getOperand(0), rewriter, loc, depth + 1);
    if (auto load = dyn_cast<cudaq::cc::LoadOp>(def)) {
      // The element of a buffer: the value stored to the same slot.
      auto slot = elementSlot(load.getPtrvalue());
      if (!slot)
        return {};
      Value found;
      SmallVector<Value> work{slot->first};
      unsigned seen = 0;
      while (!work.empty() && seen++ < 64) {
        Value v = work.pop_back_val();
        for (Operation *user : v.getUsers()) {
          if (auto c = dyn_cast<cudaq::cc::CastOp>(user)) {
            work.push_back(c.getResult());
          } else if (auto cp = dyn_cast<cudaq::cc::ComputePtrOp>(user)) {
            work.push_back(cp.getResult());
          } else if (auto st = dyn_cast<cudaq::cc::StoreOp>(user)) {
            if (st.getPtrvalue() != v)
              continue;
            auto where = elementSlot(v);
            if (!where || *where != *slot)
              continue;
            if (found)
              return {}; // two stores: not a single source
            found = st.getValue();
          }
        }
      }
      if (!found)
        return {};
      return measurementHandle(found, rewriter, loc, depth + 1);
    }
    return {};
  }

  /// A vector of bits whose size is known only when the kernel runs is filled
  /// in a loop, one bit for each measurement. Make a second buffer of the same
  /// size, and store the handle of each measurement next to its bit. Return the
  /// buffer, or nothing if some bit does not come from a measurement.
  static Value bufferHandles(Value seq, PatternRewriter &rewriter,
                             Location loc) {
    auto vecInit = seq.getDefiningOp<cudaq::cc::SequenceInitOp>();
    if (!vecInit)
      return {};
    Value base = vecInit.getBuffer();
    while (auto c = base.getDefiningOp<cudaq::cc::CastOp>())
      base = c.getOperand();
    auto alloca = base.getDefiningOp<cudaq::cc::AllocaOp>();
    if (!alloca || !alloca.getSeqSize())
      return {};
    SmallVector<std::pair<cudaq::cc::StoreOp, Value>> stores;
    SmallVector<Value> work{base};
    while (!work.empty()) {
      Value v = work.pop_back_val();
      for (Operation *user : v.getUsers()) {
        if (auto c = dyn_cast<cudaq::cc::CastOp>(user)) {
          work.push_back(c.getResult());
        } else if (auto cp = dyn_cast<cudaq::cc::ComputePtrOp>(user)) {
          if (cp.getDynamicIndices().size() != 1 ||
              cp.getRawConstantIndices().size() != 1)
            return {};
          for (Operation *u2 : cp.getResult().getUsers())
            if (auto st = dyn_cast<cudaq::cc::StoreOp>(u2)) {
              Value handle = measurementHandle(st.getValue(), rewriter, loc);
              if (!handle)
                return {};
              stores.emplace_back(st, handle);
            }
        } else if (isa<cudaq::cc::StoreOp>(user)) {
          return {}; // a store of the whole buffer: not understood.
        }
      }
    }
    if (stores.empty())
      return {};
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfter(alloca);
    Type i64Ty = rewriter.getI64Type();
    Value handles =
        cudaq::cc::AllocaOp::create(rewriter, loc, i64Ty, alloca.getSeqSize());
    for (auto &[st, handle] : stores) {
      auto cp = st.getPtrvalue().getDefiningOp<cudaq::cc::ComputePtrOp>();
      rewriter.setInsertionPointAfter(st);
      Value slot = cudaq::cc::ComputePtrOp::create(
          rewriter, loc, cudaq::cc::PointerType::get(i64Ty), handles,
          ArrayRef<cudaq::cc::ComputePtrArg>{cp.getDynamicIndices()[0]});
      cudaq::cc::StoreOp::create(rewriter, loc, handle, slot);
    }
    return handles;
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
            if (allowDynamic) {
              // The simulator targets take the bit with the measurement it came
              // from (-1 if unknown); what the record means depends on the
              // launch.
              Value handle = measurementHandle(val, rewriter, loc);
              if (!handle)
                handle = arith::ConstantIntOp::create(rewriter, loc, -1, 64);
              func::CallOp::create(rewriter, loc, TypeRange{},
                                   cudaq::opt::QIRBoolRecordMeasured,
                                   ArrayRef<Value>{val, label, handle});
              return;
            }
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
            auto maybeLen = staticLength(vecInit);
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
              // The bits go with the measurements they came from (or null).
              auto i64PtrTy =
                  cudaq::cc::PointerType::get(rewriter.getI64Type());
              Value handles = bufferHandles(val, rewriter, loc);
              if (handles) {
                handles =
                    cudaq::cc::CastOp::create(rewriter, loc, i64PtrTy, handles);
              } else {
                Value zero = arith::ConstantIntOp::create(rewriter, loc, 0, 64);
                handles =
                    cudaq::cc::CastOp::create(rewriter, loc, i64PtrTy, zero);
              }
              func::CallOp::create(rewriter, loc, TypeRange{},
                                   cudaq::opt::QIRBoolSpanRecordMeasured,
                                   ArrayRef<Value>{rawData, size, handles});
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
                       << "ReturnToOutputLog -- unsupported element type: "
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

struct ReturnToOutputLogPass
    : public cudaq::opt::impl::ReturnToOutputLogBase<ReturnToOutputLogPass> {
  using ReturnToOutputLogBase::ReturnToOutputLogBase;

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
      if (failed(irBuilder.loadIntrinsic(module,
                                         cudaq::opt::QIRBoolRecordMeasured)) ||
          failed(irBuilder.loadIntrinsic(
              module, cudaq::opt::QIRBoolSpanRecordMeasured))) {
        module.emitError("could not load the QIR bit output function.");
        signalPassFailure();
        return;
      }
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

    RewritePatternSet patterns(ctx);
    patterns.insert<ReturnRewrite>(ctx, allowDynamicResult);
    LLVM_DEBUG(llvm::dbgs() << "Before return to output logging:\n" << module);
    if (failed(applyPatternsGreedily(module, std::move(patterns))))
      signalPassFailure();
    LLVM_DEBUG(llvm::dbgs() << "After return to output logging:\n" << module);
  }
};

} // namespace
