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
#define GEN_PASS_DEF_SPLITSPINTERMS
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

using namespace mlir;

using cudaq::quake::Pauli;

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
/// \p basis.
///
/// In other words, adds `h` for X, resp. `sdg; h` for Y measurements.
static void changeBasis(Pauli basis, OpBuilder &builder, Location loc,
                        Value &qubit) {
  if (basis == Pauli::Y)
    applyGate<cudaq::quake::SOp>(builder, loc, qubit, /*isAdj=*/true);
  if (basis == Pauli::X || basis == Pauli::Y)
    applyGate<cudaq::quake::HOp>(builder, loc, qubit);
}

/// Measure \p qubit in \p basis into a register named \p regName.
///
/// For a wire, returns the wire that holds the qubit after the measurement; for
/// a reference, returns null.
static Value measureInBasis(Pauli basis, OpBuilder &builder, Location loc,
                            Value qubit, StringRef regName) {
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

/// Replace the placeholder measurements of \p funcOp with the measurements of
/// the Pauli term \p term.
///
/// The i-th measurement in program order is identified with the i-th qubit in
/// the term.
static LogicalResult replaceMeasurements(func::FuncOp funcOp,
                                         ArrayRef<Pauli> term) {

  SmallVector<cudaq::quake::MzOp> placeholders;
  auto walkResult = funcOp.walk([&](Operation *op) {
    if (!op->hasTrait<cudaq::QuantumMeasure>())
      return WalkResult::advance();
    auto mz = dyn_cast<cudaq::quake::MzOp>(op);
    if (!mz || mz.getRegisterName()) {
      op->emitOpError("could not replace unsupported measurement");
      return WalkResult::interrupt();
    }
    placeholders.push_back(mz);
    return WalkResult::advance();
  });
  if (walkResult.wasInterrupted())
    return failure();

  std::size_t qubit = 0;
  std::size_t measureNum = 0;
  // Measure \p target in the required basis (or skip it).
  auto measure = [&](OpBuilder &builder, Location loc, Value target) {
    const std::size_t i = qubit++;
    if (i >= term.size() || term[i] == Pauli::I)
      return target;
    const Pauli basis = term[i];
    char regName[16];
    std::snprintf(regName, sizeof(regName), "r%05lu", measureNum++);
    Value wire = measureInBasis(basis, builder, loc, target, regName);
    return wire ? wire : target;
  };

  for (auto mz : placeholders) {
    for (Value measOut : mz->getResults())
      if (!cudaq::quake::isLinearType(measOut.getType()) &&
          !measOut.use_empty())
        return mz.emitOpError("could not replace measurement with "
                              "a used result");
    OpBuilder builder(mz);
    auto loc = mz.getLoc();
    auto wires = mz.getWires();
    std::size_t wireIdx = 0;
    for (Value target : mz.getTargets()) {
      if (auto veq = dyn_cast<cudaq::quake::VeqType>(target.getType())) {
        if (!veq.hasSpecifiedSize())
          return mz.emitOpError("measures a register of unknown size");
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

  if (qubit < term.size())
    return funcOp.emitOpError(
        "observe term acts on " + std::to_string(term.size()) +
        " qubits, but the kernel has " + std::to_string(qubit));
  return success();
}

std::string cudaq::opt::getSpinTermName(StringRef kernel, std::size_t i) {
  return (kernel + ".term" + Twine(i)).str();
}

namespace {

/// This pass clones each entry point once per Pauli term, and replaces the
/// placeholder measurements of each clone with the measurements of its term.
class SplitSpinTermsPass
    : public cudaq::opt::impl::SplitSpinTermsBase<SplitSpinTermsPass> {
public:
  using SplitSpinTermsBase::SplitSpinTermsBase;

  SplitSpinTermsPass(const std::vector<std::string> &pauliWords) {
    terms = pauliWords;
  }

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    SmallVector<cudaq::quake::PauliWord> pauliTerms;
    for (const std::string &word : terms) {
      auto term = cudaq::quake::symbolizePauliWord(word);
      if (!term) {
        moduleOp.emitError("observe term '" + word + "' is not a Pauli word");
        return signalPassFailure();
      }
      pauliTerms.push_back(std::move(*term));
    }

    SmallVector<func::FuncOp> entryPoints;
    for (auto funcOp : moduleOp.getOps<func::FuncOp>())
      if (!funcOp.empty() && funcOp->hasAttr(cudaq::entryPointAttrName))
        entryPoints.push_back(funcOp);

    for (auto funcOp : entryPoints) {
      Operation *insertAfter = funcOp;
      for (auto [i, term] : llvm::enumerate(pauliTerms)) {
        auto termFunc = funcOp.clone();
        termFunc.setSymName(
            cudaq::opt::getSpinTermName(funcOp.getSymName(), i));
        moduleOp.getBody()->getOperations().insertAfter(
            insertAfter->getIterator(), termFunc);
        insertAfter = termFunc;
        if (failed(replaceMeasurements(termFunc, term)))
          return signalPassFailure();
      }
    }
  }
};
} // namespace

std::unique_ptr<Pass>
cudaq::opt::createSplitSpinTermsPass(const std::vector<std::string> &terms) {
  return std::make_unique<SplitSpinTermsPass>(terms);
}
