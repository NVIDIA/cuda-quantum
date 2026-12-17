/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PassDetails.h"
#include "cudaq/Optimizer/Builder/Factory.h"
#include "cudaq/Optimizer/Builder/Intrinsics.h"
#include "cudaq/Optimizer/Builder/Runtime.h"
#include "cudaq/Optimizer/CodeGen/Passes.h"
#include "cudaq/Optimizer/CodeGen/QIRAttributeNames.h"
#include "cudaq/Optimizer/CodeGen/QIRFunctionNames.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_RETURNTOOUTPUTLOG
#include "cudaq/Optimizer/CodeGen/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "return-to-output-log"

using namespace mlir;

namespace {
class LowerEvinceToOutputLog : public OpRewritePattern<cudaq::quake::EvinceOp> {
public:
  LowerEvinceToOutputLog(MLIRContext *ctx, bool allowDynamic, bool *anyFailed)
      : OpRewritePattern(ctx), allowDynamic(allowDynamic),
        anyFailed(anyFailed) {}

  // Lower quake.evince to QIR output calls. Both the legacy run wrapper and
  // explicit record calls produce quake.evince operations.
  LogicalResult matchAndRewrite(cudaq::quake::EvinceOp log,
                                PatternRewriter &rewriter) const override {
    auto loc = log.getLoc();
    bool failed = false;
    // The record attribute distinguishes source record calls from the legacy
    // .run wrapper's quake.evince. Keep the wrapper's output format until run
    // publishes its return value through record.
    bool explicitRecord = log.getRecord();
    // An explicit record is wrapped in a one-element tuple whose reserved label
    // carries the encoding version and the user's label, so the decoder can
    // find the record boundary and its label.
    if (explicitRecord) {
      std::string env = cudaq::opt::RecordEnvelopeLabel;
      if (auto userLabel = log.getLabel())
        env += ":" + encodeLabel(*userLabel);
      Value label = makeLabel(loc, rewriter, env);
      Value one = arith::ConstantIntOp::create(rewriter, loc, 1, 64);
      func::CallOp::create(rewriter, loc, TypeRange{},
                           cudaq::opt::QIRTupleRecordOutput,
                           ArrayRef<Value>{one, label});
    }
    // For each operand, generate a QIR logging call.
    for (auto operand : log.getOperands())
      genOutputLog(loc, rewriter, operand, std::nullopt, allowDynamic,
                   explicitRecord, failed);
    // The error is already emitted. Finish the rewrite and fail the pass, since
    // a pattern may not fail after it has modified the IR.
    if (failed)
      *anyFailed = true;
    rewriter.eraseOp(log);
    return success();
  }

  // When \p explicitRecord is set, output that cannot be serialized is a
  // compile-time error (recorded in \p failed) instead of a run-time trap or a
  // silently dropped value.
  static void genOutputLog(Location loc, PatternRewriter &rewriter, Value val,
                           std::optional<StringRef> prefix, bool allowDynamic,
                           bool explicitRecord, bool &failed) {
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
            genOutputLog(loc, rewriter, w, offset, allowDynamic, explicitRecord,
                         failed);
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
            genOutputLog(loc, rewriter, w, offset, allowDynamic, explicitRecord,
                         failed);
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
                genOutputLog(loc, rewriter, w, offset, allowDynamic,
                             explicitRecord, failed);
              }
              return;
            }
          }
          // Dynamic size: use runtime span logging helpers.
          if (!allowDynamic) {
            if (explicitRecord) {
              emitError(loc, "cannot record a sequence whose length is known "
                             "only at run time on this target");
              failed = true;
            }
            return;
          }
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
                       << "ReturnToOutputLog -- unsupported element type: "
                       << eleTy << "\n");
            if (explicitRecord) {
              emitError(loc, "cannot record a sequence with this element "
                             "type");
              failed = true;
              return;
            }
            Value one = arith::ConstantIntOp::create(rewriter, loc, 1, 64);
            func::CallOp::create(rewriter, loc, TypeRange{},
                                 cudaq::opt::QISTrap, ValueRange{one});
          }
        })
        .Default([&](Type) {
          // If we reach here, we don't know how to handle this type.
          if (explicitRecord) {
            emitError(loc, "cannot record a value of this type");
            failed = true;
            return;
          }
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

  /// Encode \p label so it fits in one tab-separated field of a log line:
  /// control characters and `%` become `%` and two uppercase hex digits.
  static std::string encodeLabel(StringRef label) {
    static constexpr char hex[] = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : label) {
      if (c < 0x20 || c == 0x7F || c == '%') {
        out += '%';
        out += hex[c >> 4];
        out += hex[c & 0xF];
      } else {
        out += static_cast<char>(c);
      }
    }
    return out;
  }

  static Value makeLabel(Location loc, PatternRewriter &rewriter,
                         StringRef label) {
    return cudaq::opt::factory::createCStringLiteral(rewriter, loc, label);
  }

  bool allowDynamic;
  bool *anyFailed;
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
    bool anyFailed = false;
    patterns.insert<LowerEvinceToOutputLog>(ctx, allowDynamicResult,
                                            &anyFailed);
    LLVM_DEBUG(llvm::dbgs() << "Before return to output logging:\n" << module);
    if (failed(applyPatternsGreedily(module, std::move(patterns))) || anyFailed)
      signalPassFailure();
    LLVM_DEBUG(llvm::dbgs() << "After return to output logging:\n" << module);
  }
};

} // namespace
