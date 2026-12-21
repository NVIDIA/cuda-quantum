/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CliffordTAngle.h"
#include "DecompositionPatterns.h"
#include "EulerDecomposition.h"
#include "PassDetails.h"
#include "PhaseUtilities.h"
#include "SingleQubitChain.h"
#include "common/EigenDense.h"
#include "cudaq/Optimizer/Builder/Factory.h"
#include "cudaq/Optimizer/Builder/OptimizationLevel.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeTypes.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <array>
#include <cmath>
#include <compare>
#include <complex>
#include <memory>
#include <numbers>
#include <optional>

namespace cudaq::opt {
#define GEN_PASS_DEF_FUSE1QTOU3
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

using namespace mlir;
using cudaq::opt::EulerDecomposition;
using cudaq::opt::roundoffTolerance;
using cudaq::quake::Pauli;

/// Return the value of `parameter` when it is a finite `arith.constant` that
/// converts to double exactly, as the angle classifier requires, and null
/// otherwise. `arith.constant` is the only producer `getOperatorMatrix` reads.
/// `factory::maybeValueOfFloatConstant` is not used because it accepts any
/// constant-like operation and does not check the precision.
static FloatAttr getConstantAngle(Value parameter) {
  auto constant = parameter.getDefiningOp<arith::ConstantOp>();
  auto angle = constant ? dyn_cast<FloatAttr>(constant.getValue()) : nullptr;
  if (!angle || !angle.getValue().isFinite() ||
      !APFloat::isRepresentableBy(angle.getValue().getSemantics(),
                                  APFloat::IEEEdouble()))
    return nullptr;
  return angle;
}

/// Return whether the pass composes `operation`: an uncontrolled single-qubit
/// gate whose parameters are all accepted by `getConstantAngle`. Any other
/// parameter ends the chain.
static bool isFusable(Operation *operation) {
  if (!isa<cudaq::quake::HOp, cudaq::quake::PhaseOp, cudaq::quake::R1Op,
           cudaq::quake::RxOp, cudaq::quake::RyOp, cudaq::quake::RzOp,
           cudaq::quake::SOp, cudaq::quake::TOp, cudaq::quake::U3Op,
           cudaq::quake::XOp, cudaq::quake::YOp, cudaq::quake::ZOp>(operation))
    return false;
  auto gate = cast<cudaq::quake::OperatorInterface>(operation);
  return gate.getControls().empty() && gate.getTargets().size() == 1 &&
         llvm::all_of(gate.getParameters(), [](Value parameter) {
           return static_cast<bool>(getConstantAngle(parameter));
         });
}

/// Return the matrix of a gate accepted by `isFusable`.
static Eigen::Matrix2cd getMatrix(Operation *operation) {
  SmallVector<std::complex<double>, 4> columnMajor;
  cast<cudaq::quake::OperatorInterface>(operation).getOperatorMatrix(
      columnMajor);
  assert(columnMajor.size() == 4 && "fusable gates have constant parameters");
  return Eigen::Map<const Eigen::Matrix2cd>(columnMajor.data());
}

/// Return whether some entry of `basis` covers `gate`, an uncontrolled gate
/// accepted by `isFusable`. As in `basis-conversion`, the adjoint flag is
/// ignored.
static bool isInBasis(Operation *gate,
                      ArrayRef<cudaq::detail::OperatorInfo> basis) {
  const cudaq::detail::OperatorInfo info(gate->getName().stripDialect());
  return llvm::any_of(basis, [&](const cudaq::detail::OperatorInfo &entry) {
    return entry.covers(info);
  });
}

namespace {

/// The cost of a one-qubit gate sequence, compared lexicographically.
struct Cost {
  /// What the cost model minimizes as the first priority.
  unsigned primary = 0;
  /// What the cost model minimizes as a tie break.
  unsigned secondary = 0;

  Cost &operator+=(const Cost &other) {
    primary += other.primary;
    secondary += other.secondary;
    return *this;
  }

  auto operator<=>(const Cost &) const = default;
};

/// What the pass minimizes.
class CostModel {
public:
  virtual ~CostModel() = default;

  /// Cost of `gate`, a gate accepted by `isFusable` other than `quake.phase`
  /// and `quake.u3`.
  virtual Cost getGateCost(Operation *gate) const = 0;

  /// Cost of a `u3` that `U3ToRotations` expands in the form `decomposition`.
  virtual Cost
  getDecompositionCost(const EulerDecomposition &decomposition) const = 0;

  /// Return whether a chain of cost `chainCost` is known to be optimal, i.e. no
  /// fusion of it can be strictly cheaper. Used to short-circuit the search for
  /// a cheaper fusion.
  virtual bool isOptimal(const Cost &chainCost) const { return false; }

  /// Sum of costs of the gates in `operations`.
  ///
  /// Gate costs:
  ///  - `quake.phase` cost is 0,
  ///  - `quake.u3` cost is obtained using `getDecompositionCost`,
  ///  - Other gates cost is obtained using `getGateCost`.
  Cost getChainCost(ArrayRef<Operation *> operations) const {
    Cost cost;
    for (Operation *operation : operations) {
      if (isa<cudaq::quake::PhaseOp>(operation))
        continue;
      if (auto u3 = dyn_cast<cudaq::quake::U3Op>(operation)) {
        std::optional<EulerDecomposition> decomposition =
            EulerDecomposition::get(u3);
        assert(decomposition && "fusable gates have constant parameters");
        cost += getDecompositionCost(*decomposition);
        continue;
      }
      cost += getGateCost(operation);
    }
    return cost;
  }
};

/// Cost function to minimize the (estimated) number of gates after basis
/// conversion.
///
/// Every non-`u3` gate costs one. A `u3` costs one when `u3` is a basis gate,
/// and otherwise costs the number of rotations `U3ToRotations` expands it into.
class GateCountModel final : public CostModel {
public:
  explicit GateCountModel(bool containsU3) : containsU3(containsU3) {}

  Cost getGateCost(Operation *) const override { return {1, 0}; }

  Cost
  getDecompositionCost(const EulerDecomposition &decomposition) const override {
    return {containsU3 ? 1u : decomposition.numRotations(), 0};
  }

private:
  /// Whether the basis is empty or contains an uncontrolled `u3`.
  bool containsU3;
};

/// Cost function to minimize the number of rotations that cannot be expressed
/// with a single Cliffrd+T gate.
///
/// Rotations with angles that are multiples of pi/8 are free. Every other
/// rotation costs one.
class CliffordTFreeModel final : public CostModel {
public:
  /// `epsilon` is the operator-norm distance within which a rotation counts as
  /// a quarter turn.
  explicit CliffordTFreeModel(double epsilon) : epsilon(epsilon) {}

  Cost getGateCost(Operation *gate) const override {
    if (!isa<cudaq::quake::R1Op, cudaq::quake::RxOp, cudaq::quake::RyOp,
             cudaq::quake::RzOp>(gate))
      return {};
    FloatAttr angle = getConstantAngle(
        cast<cudaq::quake::OperatorInterface>(gate).getParameters()[0]);
    return getRotationCost(
        angle.getValue().convertToDouble(),
        isa<cudaq::quake::R1Op>(gate)
            ? cudaq::opt::detail::clifford_t_rotation_kind::r1
            : cudaq::opt::detail::clifford_t_rotation_kind::axis);
  }

  Cost
  getDecompositionCost(const EulerDecomposition &decomposition) const override {
    Cost cost;
    for (double angle : decomposition.angles)
      cost += getRotationCost(
          angle, cudaq::opt::detail::clifford_t_rotation_kind::axis);
    return cost;
  }

  /// A chain without an approximate rotation or with a single rotation cannot
  /// get strictly cheaper.
  bool isOptimal(const Cost &chainCost) const override {
    return chainCost.primary == 0 || chainCost.secondary == 1;
  }

private:
  /// Cost of one rotation by `angle`, which is free when `angle` is zero.
  Cost
  getRotationCost(double angle,
                  cudaq::opt::detail::clifford_t_rotation_kind kind) const {
    if (angle == 0.0)
      return {};
    const bool approximate = !cudaq::opt::detail::classifyCliffordTAngle(
        APFloat(angle), epsilon, kind);
    return {approximate ? 1u : 0u, 1};
  }

  double epsilon;
};

/// A specific qubit position on a multi-qubit gate, along with the Pauli matrix
/// that it commutes with.
struct MultiQubitGatePort {
  /// A gate on at least 2 qubits, implementing the `getWireFlow` interface.
  Operation *gate;
  /// An index into the inputs and results of `gate`.
  unsigned qubit_position;
  /// Whether the qubit at the given position on `gate` commutes with `X` or
  /// `Z`.
  Pauli commutationBasis;
};

/// A possible decomposition of a chain of single-qubit gates.
struct Fused1QChain {
  /// The single-qubit unitary that corresponds to the whole chain of gates,
  /// expressed as three rotations, either in ZXZ or XZX form.
  EulerDecomposition angles;
  /// Whether the last rotation of `angles` should be commuted past the next
  /// multi-qubit gate.
  bool commuted;
  /// The cost of this rewrite for the chain.
  Cost cost;

  /// If `commuted` is true, split `this` into a component that comes before the
  /// multi-qubit gate, and a rotation that comes after.
  std::pair<EulerDecomposition, std::optional<double>> splitOnCommuted() const {
    if (!commuted)
      return {angles, std::nullopt};
    EulerDecomposition inPlace = angles;
    inPlace.angles[2] = 0.0;
    return {inPlace, angles.angles[2]};
  }

  /// Key to order decompositions in order of preference (lower is better).
  std::pair<Cost, bool> key() const { return {cost, commuted}; }
};

} // namespace

static Pauli swapXandZ(Pauli p) {
  assert(p == Pauli::Z || p == Pauli::X);
  return p == Pauli::Z ? Pauli::X : Pauli::Z;
}

/// Return the Pauli that `gate` commutes with at index `qubit_position`.
///
/// Currently supports X and Z commutation. Returns I when no commutation basis
/// could be inferred.
static Pauli getPortCommutationBasis(cudaq::quake::OperatorInterface gate,
                                     unsigned qubit_position) {
  if (qubit_position < gate.getControls().size())
    return Pauli::Z;
  if (gate.getTargets().size() != 1)
    return Pauli::I;
  Operation *operation = gate.getOperation();
  if (isa<cudaq::quake::XOp, cudaq::quake::RxOp>(operation))
    return Pauli::X;
  if (isa<cudaq::quake::ZOp, cudaq::quake::SOp, cudaq::quake::TOp,
          cudaq::quake::RzOp, cudaq::quake::R1Op, cudaq::quake::PhaseOp>(
          operation))
    return Pauli::Z;
  return Pauli::I;
}

/// The multi-qubit gate that ends the `chain` of single-qubit gates, along with
/// the qubit position on that multi-qubit gate and its commutation basis.
static std::optional<MultiQubitGatePort>
findNextMultiQubitGate(const cudaq::opt::SingleQubitChain &chain) {
  Operation *last = chain.operations.back();
  Value output = last->getResult(0);
  if (!output.hasOneUse())
    return std::nullopt;
  Operation *user = output.use_begin()->getOwner();
  auto gate = dyn_cast<cudaq::quake::OperatorInterface>(user);
  if (!gate || user->getBlock() != last->getBlock())
    return std::nullopt;
  auto flow = cudaq::quake::detail::getWireFlow(user);
  if (!flow || flow->inputs.size() < 2)
    return std::nullopt;
  const auto *input = llvm::find(flow->inputs, output);
  if (input == flow->inputs.end())
    return std::nullopt;
  const unsigned qubit_position = input - flow->inputs.begin();
  auto basis = getPortCommutationBasis(gate, qubit_position);
  if (basis != Pauli::X && basis != Pauli::Z)
    return std::nullopt;
  return MultiQubitGatePort{user, qubit_position, basis};
}

static Fused1QChain makeChainNoCommutation(const Eigen::Matrix2cd &matrix,
                                           Pauli outer,
                                           const CostModel &costModel) {
  EulerDecomposition form =
      EulerDecomposition::get(matrix, outer, swapXandZ(outer));
  return {form, /*commuted=*/false, costModel.getDecompositionCost(form)};
}

static std::optional<Fused1QChain>
makeChainWithCommutation(const Eigen::Matrix2cd &matrix,
                         const MultiQubitGatePort &port,
                         const CostModel &costModel) {
  const Pauli outer = port.commutationBasis;
  EulerDecomposition form =
      EulerDecomposition::get(matrix, outer, swapXandZ(outer));
  std::array<double, 3> &angles = form.angles;
  // Normalize angles, so that as much as possible can be commuted through
  if (std::fabs(angles[1]) <= roundoffTolerance)
    angles = {0.0, 0.0, angles[0] + angles[2]};
  else if (std::fabs(angles[1] - std::numbers::pi) <= roundoffTolerance &&
           std::fabs(angles[2]) <= roundoffTolerance)
    angles = {0.0, std::numbers::pi, -angles[0]};
  if (std::fabs(angles[2]) <= roundoffTolerance)
    return std::nullopt;
  Fused1QChain fusion{form, /*commuted=*/true, {}};
  fusion.cost = costModel.getDecompositionCost(fusion.splitOnCommuted().first);
  return fusion;
}

/// Given a sequence of fusable single-qubit operations (see `isFusable`),
/// return the best decomposition of the fused sequence into rotation angles, or
/// nothing when the chain should stay as it is.
///
/// The following decompositions are considered:
///  - decomposition into Rz+Rx+Rz rotations ('ZXZ form'),
///  - decomposition into Rx+Rz+Rx rotations ('XZX form'), and
///  - either ZXZ or XZX form, with the last rotation pushed past the next gate
///  following the sequence.
///
/// The one with the lowest `key` wins. Ties are resolved based on the ordering
/// of the listing. Unless `force` is set, the chain is fused only when the
/// best decomposition is strictly cheaper than the chain.
///
/// ## Why we are currently not considering Y rotations:
///
/// The two middle axes for one outer axis differ only by a pi/2 shift of the
/// outer angles, which leaves the count of approximate rotations unchanged, so
/// ZYZ and XYX add nothing to ZXZ and XZX. A Y outer axis can save a rotation
/// locally, but Ry commutes with neither the control nor the target of a
/// controlled X, so it blocks the rotation merging that quake-simplify does
/// afterwards and raised the T count of Fermi-Hubbard circuits.
static std::optional<Fused1QChain>
findFusion(ArrayRef<Operation *> operations,
           std::optional<MultiQubitGatePort> port, const CostModel &costModel,
           bool force) {
  if (llvm::all_of(operations, [](Operation *operation) {
        return isa<cudaq::quake::PhaseOp>(operation);
      }))
    return std::nullopt;
  const Cost chainCost = costModel.getChainCost(operations);
  if (!force && !port && costModel.isOptimal(chainCost))
    return std::nullopt;

  Eigen::Matrix2cd product = Eigen::Matrix2cd::Identity();
  for (Operation *operation : operations)
    product = getMatrix(operation) * product;

  SmallVector<Fused1QChain, 3> candidates{
      makeChainNoCommutation(product, Pauli::Z, costModel),
      makeChainNoCommutation(product, Pauli::X, costModel)};
  if (port)
    if (auto commuting = makeChainWithCommutation(product, *port, costModel))
      candidates.push_back(*commuting);
  const Fused1QChain &best = *llvm::min_element(
      candidates, [](const Fused1QChain &lhs, const Fused1QChain &rhs) {
        return lhs.key() < rhs.key();
      });
  if (!force && !(best.key() < std::pair(chainCost, false)))
    return std::nullopt;
  return best;
}

/// Record the cheaper form on a `u3` that is a chain on its own, and leave it
/// otherwise unchanged.
static void recordPreferredForm(cudaq::quake::U3Op u3,
                                const CostModel &costModel) {
  const Eigen::Matrix2cd matrix = getMatrix(u3);
  EulerDecomposition zxz = EulerDecomposition::get(matrix, Pauli::Z, Pauli::X);
  EulerDecomposition xzx = EulerDecomposition::get(matrix, Pauli::X, Pauli::Z);
  if (costModel.getDecompositionCost(xzx) < costModel.getDecompositionCost(zxz))
    u3->setAttr(cudaq::opt::eulerFormAttrName,
                StringAttr::get(u3.getContext(), xzx.formName()));
  else
    u3->removeAttr(cudaq::opt::eulerFormAttrName);
}

/// Emit `angles` as one `u3` and a phase correction on `input`, and return the
/// wire it produces.
///
/// `U3(theta, phi, lambda) = exp(i(phi+lambda)/2) Rz(phi) Ry(theta) Rz(lambda)`
/// has the rotations of the ZXZ form of `angles`, so the `u3` needs a phase
/// correction of `zxz.phase - (phi+lambda)/2`. `U3ToRotations` later expands
/// the `u3` with its own correction `p = getU3GlobalPhase(phi, lambda)`, and
/// `canonicalize` adds the two. The
/// correction emitted here is therefore the total, snapped to a multiple of
/// pi/4 within roundoff, minus `p`, so that a total of zero cancels.
static Value emitFusion(OpBuilder &builder, Location location, Value input,
                        const EulerDecomposition &angles) {
  constexpr double twoPi = 2 * std::numbers::pi;
  // Don't emit a `u3` if all angles are zero
  if (angles.numRotations() == 0) {
    const double phase =
        cudaq::opt::snapAngleToQuarterTurn(std::remainder(angles.phase, twoPi));
    Value phaseValue =
        cudaq::opt::factory::createF64Constant(location, builder, phase);
    return cudaq::opt::emitPhaseCorrection(builder, location, phaseValue, {},
                                           {}, input)
        .anchor;
  }
  const EulerDecomposition zxz = angles.toZXZ();
  const auto [theta, phi, lambda] = zxz.toU3Angles();
  SmallVector<Value, 3> parameters;
  for (double angle : {theta, phi, lambda})
    parameters.push_back(
        cudaq::opt::factory::createF64Constant(location, builder, angle));
  SmallVector<Value> targets{input};
  auto u3 = cudaq::quake::createAndThreadGate<cudaq::quake::U3Op>(
      builder, location, /*isAdj=*/UnitAttr{}, parameters, {}, targets);
  if (angles.outer != Pauli::Z)
    u3->setAttr(cudaq::opt::eulerFormAttrName,
                builder.getStringAttr(angles.formName()));
  const double expansionPhase = cudaq::opt::getU3GlobalPhase(phi, lambda);
  const double total = cudaq::opt::snapAngleToQuarterTurn(
      std::remainder(zxz.phase - (phi + lambda) / 2 + expansionPhase, twoPi));
  Value phaseValue = cudaq::opt::factory::createF64Constant(
      location, builder, total - expansionPhase);
  return cudaq::opt::emitPhaseCorrection(builder, location, phaseValue, {}, {},
                                         targets.front())
      .anchor;
}

/// Insert a rotation by `angle` around the `port.commutationBasis` axis right
/// after `port.gate`, on qubit `port.qubit_position`.
static void emitRotationPastMultiQubitGate(const MultiQubitGatePort &port,
                                           double angle) {
  auto flow = cudaq::quake::detail::getWireFlow(port.gate);
  assert(flow && "a port's gate has a wire flow");
  Value result = flow->results[port.qubit_position];
  OpBuilder builder(port.gate->getContext());
  builder.setInsertionPointAfter(port.gate);
  Value output = cudaq::opt::emitRotation(builder, port.gate->getLoc(), result,
                                          port.commutationBasis, angle);
  result.replaceAllUsesExcept(output, output.getDefiningOp());
}

/// Fuse one chain. When all gates in the chain are in `basis`, the chain is
/// fused only when the fusion is cheaper. If a gate is not in `basis`, the
/// chain is always fused. May commute gates past multi-qubit gates into the
/// next chain when `commute` is true.
static void fuseChain(cudaq::opt::SingleQubitChain &chain,
                      const CostModel &costModel,
                      ArrayRef<cudaq::detail::OperatorInfo> basis,
                      bool commute) {
  auto gates = llvm::make_filter_range(chain.operations, [](Operation *op) {
    return !isa<cudaq::quake::PhaseOp>(op);
  });
  const bool force =
      !basis.empty() && llvm::any_of(gates, [&](Operation *gate) {
        return !isInBasis(gate, basis);
      });
  std::optional<MultiQubitGatePort> port;
  if (commute)
    port = findNextMultiQubitGate(chain);
  std::optional<Fused1QChain> fusion =
      findFusion(chain.operations, port, costModel, force);
  // A lone `u3` is already fused. Only choose its form.
  if (llvm::hasSingleElement(gates))
    if (auto u3 = dyn_cast<cudaq::quake::U3Op>(*gates.begin()))
      if (!fusion || !fusion->commuted) {
        recordPreferredForm(u3, costModel);
        return;
      }
  if (!fusion)
    return;
  Operation *first = chain.operations.front();
  OpBuilder builder(first);
  auto [inPlace, commutedAngle] = fusion->splitOnCommuted();
  Value output =
      emitFusion(builder, first->getLoc(), chain.inputs.front(), inPlace);
  if (commutedAngle)
    emitRotationPastMultiQubitGate(*port, *commutedAngle);
  cudaq::opt::replaceSingleQubitChain(std::move(chain), {output});
}

static void fuseBlock(Block &block, const CostModel &costModel,
                      ArrayRef<cudaq::detail::OperatorInfo> basis,
                      bool commute) {
  cudaq::opt::forEachSingleQubitChain(
      block, isFusable, [&](cudaq::opt::SingleQubitChain &chain) {
        fuseChain(chain, costModel, basis, commute);
      });
}

namespace {

class Fuse1QToU3Pass : public cudaq::opt::impl::Fuse1QToU3Base<Fuse1QToU3Pass> {
public:
  using Fuse1QToU3Base::Fuse1QToU3Base;

  LogicalResult initialize(MLIRContext *context) override {
    if (!std::isfinite(epsilon) || epsilon < 0.0)
      return emitError(UnknownLoc::get(context),
                       "fuse-1q-to-u3 epsilon must be finite and non-negative");
    basisInfo.assign(basis.begin(), basis.end());
    if (cost == "gate-count") {
      const cudaq::detail::OperatorInfo u3("u3");
      const bool containsU3 =
          basisInfo.empty() ||
          llvm::any_of(basisInfo,
                       [&](const cudaq::detail::OperatorInfo &entry) {
                         return entry.covers(u3);
                       });
      costModel = std::make_shared<GateCountModel>(containsU3);
    } else if (cost == "clifford-t-free") {
      costModel = std::make_shared<CliffordTFreeModel>(epsilon);
    } else {
      return emitError(UnknownLoc::get(context),
                       "fuse-1q-to-u3 cost must be 'gate-count' or "
                       "'clifford-t-free'");
    }
    return success();
  }

  void runOnOperation() override {
    func::FuncOp function = getOperation();
    if (cudaq::runtime::isQuantumOptimizationDisabled(function))
      return;
    cudaq::opt::forEachNestedBlock(function.getBody(), [&](Block &block) {
      fuseBlock(block, *costModel, basisInfo, commute);
    });
  }

private:
  /// Shared as the type must be copyable.
  std::shared_ptr<const CostModel> costModel;
  /// The parsed `basis` option.
  SmallVector<cudaq::detail::OperatorInfo> basisInfo;
};

} // namespace
