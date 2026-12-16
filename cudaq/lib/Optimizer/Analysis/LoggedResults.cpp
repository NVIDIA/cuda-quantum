/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/Optimizer/Analysis/LoggedResults.h"
#include "cudaq/Optimizer/CodeGen/QIRAttributeNames.h"
#include "cudaq/Optimizer/Dialect/CC/CCOps.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include <optional>

using namespace mlir;

namespace {

/// The value of an integer constant, if \p v is one.
std::optional<std::uint64_t> constantValue(Value v) {
  APInt cst;
  if (matchPattern(v, m_ConstantInt(&cst)))
    return cst.getZExtValue();
  return std::nullopt;
}

cudaq::quake::MzOp measurementOfBit(Value v, unsigned depth = 0) {
  if (depth > 8)
    return {};
  Operation *def = v.getDefiningOp();
  if (!def)
    return {};
  if (auto disc = dyn_cast<cudaq::quake::DiscriminateOp>(def))
    return disc.getMeasurement().getDefiningOp<cudaq::quake::MzOp>();
  if (isa<cudaq::cc::CastOp, arith::ExtUIOp, arith::TruncIOp>(def))
    return measurementOfBit(def->getOperand(0), depth + 1);
  return {};
}


Value storedElement(Value base, std::int64_t index) {
  auto strip = [](Value v) {
    while (auto c = v.getDefiningOp<cudaq::cc::CastOp>())
      v = c.getOperand();
    return v;
  };
  auto slotOf = [&](Value ptr) -> std::optional<std::int64_t> {
    if (auto cp = ptr.getDefiningOp<cudaq::cc::ComputePtrOp>()) {
      auto idx = cp.getRawConstantIndices();
      if (idx.size() != 1 || idx[0] == cudaq::cc::ComputePtrOp::kDynamicIndex ||
          strip(cp.getBase()) != base)
        return std::nullopt;
      return idx[0];
    }
    if (strip(ptr) == base)
      return 0;
    return std::nullopt;
  };
  Value found;
  SmallVector<Value> work{base};
  while (!work.empty()) {
    Value v = work.pop_back_val();
    for (Operation *user : v.getUsers()) {
      if (auto c = dyn_cast<cudaq::cc::CastOp>(user)) {
        work.push_back(c.getResult());
      } else if (auto cp = dyn_cast<cudaq::cc::ComputePtrOp>(user)) {
        work.push_back(cp.getResult());
      } else if (auto st = dyn_cast<cudaq::cc::StoreOp>(user)) {
        auto slot = slotOf(st.getPtrvalue());
        if (!slot || *slot != index)
          continue;
        if (found)
          return {};
        found = st.getValue();
      }
    }
  }
  return found;
}


void eraseBuffer(Value root) {
  SmallVector<Operation *> dead;
  SmallVector<Value> work{root};
  while (!work.empty()) {
    Value v = work.pop_back_val();
    for (Operation *user : v.getUsers()) {
      if (auto c = dyn_cast<cudaq::cc::CastOp>(user))
        work.push_back(c.getResult());
      else if (auto cp = dyn_cast<cudaq::cc::ComputePtrOp>(user))
        work.push_back(cp.getResult());
      dead.push_back(user);
    }
  }
  // Erase the users first: the stores, then the pointers they used.
  for (auto it = dead.rbegin(); it != dead.rend(); ++it)
    if ((*it)->use_empty() || isa<cudaq::cc::StoreOp>(*it))
      (*it)->erase();
  if (auto *def = root.getDefiningOp())
    if (def->use_empty())
      def->erase();
}


} // namespace

LogicalResult cudaq::opt::planLoggedResults(
    func::FuncOp func, DenseMap<Operation *, std::size_t> &rank,
    OpBuilder &builder) {
  SmallVector<cudaq::quake::EvinceOp> evinces;
  func.walk([&](cudaq::quake::EvinceOp ev) { evinces.push_back(ev); });
  if (evinces.empty())
    return success();
  // Only bits can be the result of measurements. A kernel that logs another
  // kind of value has an output for `run`, which a target that reports only
  // measurement results does not run: leave it as it is.
  auto isBits = [](Type t) {
    if (t.isInteger(1))
      return true;
    auto seq = dyn_cast<cudaq::cc::SequenceType>(t);
    return seq && seq.getElementType().isInteger(1);
  };
  for (auto ev : evinces)
    if (ev.getOperands().size() != 1 || !isBits(ev.getOperand(0).getType()))
      return success();
  auto notMeasured = [&](Operation *at) {
    return at->emitError(
        "the target reports only the results of measurements; "
        "`log_output` can log only the measurement results of qubits here");
  };
  SmallVector<Value> buffers;
  for (auto ev : evinces) {
    if (ev.getOperands().size() != 1)
      return notMeasured(ev);
    Value v = ev.getOperand(0);
    if (v.getType().isInteger(1)) {
      auto mz = measurementOfBit(v);
      if (!mz)
        return notMeasured(ev);
      if (!rank.insert({mz, rank.size()}).second)
        return mz->emitError("a measurement is logged more than once");
      continue;
    }
    auto init = v.getDefiningOp<cudaq::cc::SequenceInitOp>();
    if (!init)
      return notMeasured(ev);
    auto size = constantValue(init.getLength());
    Value base = init.getBuffer();
    while (auto c = base.getDefiningOp<cudaq::cc::CastOp>())
      base = c.getOperand();
    buffers.push_back(base);
    if (!size || !storedElement(base, 0)) {
      // A register measured in a loop, and logged whole: the elements are the
      // qubits of the register in order, which is the order they are measured
      // in. There is one measurement, repeated, and nothing else is measured.
      cudaq::quake::MzOp only;
      bool stored = false;
      SmallVector<Value> work{base};
      while (!work.empty()) {
        Value b = work.pop_back_val();
        for (Operation *user : b.getUsers()) {
          if (auto c = dyn_cast<cudaq::cc::CastOp>(user)) {
            work.push_back(c.getResult());
          } else if (auto cp = dyn_cast<cudaq::cc::ComputePtrOp>(user)) {
            work.push_back(cp.getResult());
          } else if (auto st = dyn_cast<cudaq::cc::StoreOp>(user)) {
            auto mz = measurementOfBit(st.getValue());
            if (!mz || (only && mz != only))
              return notMeasured(ev);
            only = mz;
            stored = true;
          }
        }
      }
      unsigned measurements = 0;
      func.walk([&](cudaq::quake::MzOp) { ++measurements; });
      if (!stored || measurements != 1)
        return notMeasured(ev);
      if (!rank.insert({only, rank.size()}).second)
        return only->emitError("a measurement is logged more than once");
      continue;
    }
    for (std::int64_t k = 0; k < static_cast<std::int64_t>(*size); ++k) {
      Value stored = storedElement(base, k);
      auto mz = stored ? measurementOfBit(stored) : cudaq::quake::MzOp{};
      if (!mz)
        return notMeasured(ev);
      if (!rank.insert({mz, rank.size()}).second)
        return mz->emitError("a measurement is logged more than once");
    }
  }
  for (auto &[op, r] : rank)
    op->setAttr(cudaq::opt::LoggedResultAttrName, builder.getUnitAttr());
  for (auto ev : evinces) {
    Value v = ev.getOperand(0);
    ev->erase();
    if (auto init = v.getDefiningOp<cudaq::cc::SequenceInitOp>())
      if (init->use_empty())
        init->erase();
  }
  for (Value b : buffers)
    eraseBuffer(b);
  return success();
}



void cudaq::opt::eraseDeadBitUsers(Value r) {
  for (Operation *user : llvm::make_early_inc_range(r.getUsers())) {
    if (!isa<cudaq::quake::DiscriminateOp, cudaq::cc::CastOp, arith::ExtUIOp,
             arith::TruncIOp>(user))
      continue;
    for (Value result : user->getResults())
      eraseDeadBitUsers(result);
    if (user->use_empty())
      user->erase();
  }
}

