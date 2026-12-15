/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PassDetails.h"
#include "cudaq/Frontend/nvqpp/AttributeNames.h"
#include "cudaq/Optimizer/Transforms/Passes.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_OBSERVEANSATZ
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

using namespace mlir;

namespace {

/// Enum type for Paulis
enum class MeasureBasis { I, X, Y, Z };
} // namespace

/// Apply the one-qubit gate `Op` to \p qubit in front of the builder's
/// insertion point. For a wire, \p qubit becomes the gate's output wire.
template <typename Op>
static void applyGate(OpBuilder &builder, Location loc, Value &qubit,
                      bool isAdj = false) {
  if (cudaq::quake::isLinearType(qubit.getType())) {
    auto op = Op::create(builder, loc, TypeRange{qubit.getType()}, isAdj,
                         ValueRange{}, ValueRange{}, ValueRange{qubit},
                         DenseBoolArrayAttr{});
    qubit = op.getResult(0);
  } else {
    Op::create(builder, loc, isAdj, ValueRange{qubit});
  }
}

/// Change the basis of \p qubit so that measuring it along z measures it in
/// \p basis: `h` for x, and `sdg; h` for y. Both are Clifford gates, which
/// every target basis can express, a Clifford+T basis included.
static void changeBasis(MeasureBasis basis, OpBuilder &builder, Location loc,
                        Value &qubit) {
  if (basis == MeasureBasis::Y)
    applyGate<cudaq::quake::SOp>(builder, loc, qubit, /*isAdj=*/true);
  if (basis == MeasureBasis::X || basis == MeasureBasis::Y)
    applyGate<cudaq::quake::HOp>(builder, loc, qubit);
}

/// Measure \p qubit in \p basis, in front of the builder's insertion point,
/// into a register named \p regName. For a wire, returns the wire that holds
/// the qubit after the measurement; for a reference, returns null.
static Value measureInBasis(MeasureBasis basis, OpBuilder &builder,
                            Location loc, Value qubit, StringRef regName) {
  changeBasis(basis, builder, loc, qubit);
  auto measTy = cudaq::quake::MeasureType::get(builder.getContext());
  auto name = builder.getStringAttr(regName);
  if (cudaq::quake::isLinearType(qubit.getType())) {
    auto meas = cudaq::quake::MzOp::create(builder, loc,
                                           TypeRange{measTy, qubit.getType()},
                                           ValueRange{qubit}, name);
    return meas.getWires()[0];
  }
  cudaq::quake::MzOp::create(builder, loc, measTy, qubit, name);
  return {};
}

namespace {

/// This pass replaces the placeholder measurements, which hold each qubit of
/// an entry point in qubit order, with the measurements of one Pauli term.
class ObserveAnsatzPass
    : public cudaq::opt::impl::ObserveAnsatzBase<ObserveAnsatzPass> {
public:
  using ObserveAnsatzBase::ObserveAnsatzBase;

  ObserveAnsatzPass(const std::vector<bool> &bsfData)
      : binarySymplecticForm{bsfData.begin(), bsfData.end()} {}

  void runOnOperation() override {
    auto funcOp = getOperation();
    if (funcOp.empty() || !funcOp->hasAttr(cudaq::entryPointAttrName))
      return;

    // We can get the pauli term info from the MLIR command line parser, or from
    // a programmatic use of this pass
    if (binarySymplecticForm.empty())
      for (auto &b : termBSF)
        binarySymplecticForm.push_back(b);
    const std::size_t nTermQubits = binarySymplecticForm.size() / 2;

    // The placeholders, in program order, which is qubit order.
    SmallVector<cudaq::quake::MzOp> placeholders;
    auto walkResult = funcOp.walk([&](Operation *op) {
      if (!op->hasTrait<cudaq::QuantumMeasure>())
        return WalkResult::advance();
      auto mz = dyn_cast<cudaq::quake::MzOp>(op);
      if (!mz || mz.getRegisterName()) {
        op->emitOpError("is not a placeholder measurement of observe");
        return WalkResult::interrupt();
      }
      placeholders.push_back(mz);
      return WalkResult::advance();
    });
    if (walkResult.wasInterrupted())
      return signalPassFailure();

    std::size_t qubit = 0;
    std::size_t measureNum = 0;
    // Measure \p target, the qubit `qubit`, in front of the builder's
    // insertion point if the term acts on it. Returns the wire that holds the
    // qubit afterwards, which is \p target when the term does not measure it.
    auto measure = [&](OpBuilder &builder, Location loc, Value target) {
      const std::size_t i = qubit++;
      if (i >= nTermQubits)
        return target;
      const bool xElement = binarySymplecticForm[i];
      const bool zElement = binarySymplecticForm[i + nTermQubits];
      if (!xElement && !zElement)
        return target;
      const MeasureBasis basis = xElement && zElement ? MeasureBasis::Y
                                 : xElement           ? MeasureBasis::X
                                                      : MeasureBasis::Z;
      char regName[16];
      std::snprintf(regName, sizeof(regName), "r%05lu", measureNum++);
      Value wire = measureInBasis(basis, builder, loc, target, regName);
      return wire ? wire : target;
    };

    for (auto mz : placeholders) {
      for (Value measOut : mz->getResults())
        if (!cudaq::quake::isLinearType(measOut.getType()) &&
            !measOut.use_empty()) {
          mz.emitOpError("is not a placeholder measurement of observe: its "
                         "result is used");
          return signalPassFailure();
        }
      OpBuilder builder(mz);
      auto loc = mz.getLoc();
      auto wires = mz.getWires();
      std::size_t wireIdx = 0;
      for (Value target : mz.getTargets()) {
        if (auto veq = dyn_cast<cudaq::quake::VeqType>(target.getType())) {
          if (!veq.hasSpecifiedSize()) {
            mz.emitOpError("measures a register of unknown size");
            return signalPassFailure();
          }
          for (std::size_t i = 0; i < veq.getSize(); ++i) {
            Value ref =
                cudaq::quake::ExtractRefOp::create(builder, loc, target, i);
            measure(builder, loc, ref);
          }
        } else if (cudaq::quake::isLinearType(target.getType())) {
          wires[wireIdx++].replaceAllUsesWith(measure(builder, loc, target));
        } else {
          measure(builder, loc, target);
        }
      }
      mz->dropAllReferences();
      mz->erase();
    }

    if (qubit < nTermQubits) {
      funcOp.emitOpError(
          "Invalid number of binary-symplectic elements "
          "provided: " +
          std::to_string(binarySymplecticForm.size()) +
          ". Must provide at most 2 * NQubits = " + std::to_string(2 * qubit));
      signalPassFailure();
    }
  }

protected:
  SmallVector<bool> binarySymplecticForm;
};
} // namespace

std::unique_ptr<Pass>
cudaq::opt::createObserveAnsatzPass(const std::vector<bool> &packed) {
  return std::make_unique<ObserveAnsatzPass>(packed);
}
