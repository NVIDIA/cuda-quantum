/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "EulerDecomposition.h"
#include "CliffordTAngle.h"
#include "PhaseUtilities.h"
#include "cudaq/Optimizer/Builder/Factory.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "llvm/ADT/STLExtras.h"
#include <cmath>
#include <complex>
#include <numbers>

using namespace mlir;
using cudaq::quake::Pauli;

double cudaq::opt::snapAngleToQuarterTurn(double angle) {
  if (auto quarterTurns = cudaq::opt::detail::matchMultipleOfPi(
          APFloat(angle), /*denominator=*/4, roundoffTolerance))
    return cudaq::opt::detail::canonicalMultipleOfPi(
               *quarterTurns, /*denominator=*/4, APFloat::IEEEdouble())
        .convertToDouble();
  return angle;
}

/// Decompose a unitary into rotations about `outer`, `middle`, `outer`, where
/// the basis is ZXZ or XZX. This is the Euler decomposition of a one-qubit
/// unitary (Barenco et al., https://arxiv.org/abs/quant-ph/9503016, Lemma 4.1)
/// with the axes relabeled.
///
/// Write the special unitary as `w*I - i*(x*X + y*Y + z*Z)`. With `a` the
/// outer axis, `b` the middle axis, and `c` the remaining axis, the middle
/// angle is `2*atan2(hypot(b, c), hypot(w, a))` and the outer angles are
/// `atan2(a, w) +/- atan2(+/-c, b)`, where the inner sign is negative exactly
/// when (a, b, c) is a cyclic permutation of (x, y, z). In both bases the
/// remaining axis is Y, and only ZXZ, as (z, x, y), is cyclic. Every angle
/// comes from an `atan2`, so the result is defined for singular unitaries and
/// unchanged by a uniform scaling of the input, which absorbs roundoff drift
/// from long products.
cudaq::opt::EulerDecomposition
cudaq::opt::EulerDecomposition::get(const Eigen::Matrix2cd &u, Pauli outerAxis,
                                    Pauli middleAxis) {
  return get(u, outerAxis, middleAxis, std::arg(u.determinant()) / 2);
}

cudaq::opt::EulerDecomposition
cudaq::opt::EulerDecomposition::get(const Eigen::Matrix2cd &u, Pauli outerAxis,
                                    Pauli middleAxis, double globalPhase) {
  // The coefficients below are indexed by `Pauli`.
  static_assert(static_cast<unsigned>(Pauli::I) == 0 &&
                static_cast<unsigned>(Pauli::X) == 1 &&
                static_cast<unsigned>(Pauli::Y) == 2 &&
                static_cast<unsigned>(Pauli::Z) == 3);
  assert(((outerAxis == Pauli::Z && middleAxis == Pauli::X) ||
          (outerAxis == Pauli::X && middleAxis == Pauli::Z)) &&
         "only ZXZ and XZX are emitted");
  using namespace std::complex_literals;
  const Eigen::Matrix2cd su = std::exp(-1i * globalPhase) * u;

  const std::array<double, 4> coefficients{
      (su(0, 0).real() + su(1, 1).real()) / 2,
      -(su(0, 1).imag() + su(1, 0).imag()) / 2,
      (su(1, 0).real() - su(0, 1).real()) / 2,
      (su(1, 1).imag() - su(0, 0).imag()) / 2};
  const double w = coefficients[static_cast<unsigned>(Pauli::I)];
  const double a = coefficients[static_cast<unsigned>(outerAxis)];
  const double b = coefficients[static_cast<unsigned>(middleAxis)];
  const double c = coefficients[static_cast<unsigned>(Pauli::Y)];
  const bool cyclic = outerAxis == Pauli::Z;

  const double sum = std::atan2(a, w);
  const double difference = std::atan2(cyclic ? -c : c, b);
  const double middleAngle = 2 * std::atan2(std::hypot(b, c), std::hypot(w, a));
  std::array<double, 3> eulerAngles{sum + difference, middleAngle,
                                    sum - difference};
  // The outer angles are only determined as a pair when the middle rotation
  // is neither the identity nor a half turn. Otherwise their split is rounding
  // noise, so use the sum or difference that is well defined and put it in
  // one rotation.
  if (middleAngle <= roundoffTolerance)
    eulerAngles = {2 * sum, 0.0, 0.0};
  else if (std::numbers::pi - middleAngle <= roundoffTolerance)
    eulerAngles = {2 * difference, std::numbers::pi, 0.0};
  // A rotation that is a multiple of pi/4 in exact arithmetic comes out a few
  // ulps off. Replace it with the canonical value so that it counts as a
  // quarter turn even with a zero tolerance, and so that a zero rotation
  // neither counts as a rotation nor survives as a no-op.
  for (double &angle : eulerAngles)
    angle = snapAngleToQuarterTurn(angle);
  return {outerAxis, middleAxis, eulerAngles, globalPhase};
}

unsigned cudaq::opt::EulerDecomposition::numRotations() const {
  return llvm::count_if(angles, [](double angle) { return angle != 0.0; });
}

StringRef cudaq::opt::EulerDecomposition::formName() const {
  return outer == Pauli::Z ? "zxz" : "xzx";
}

/// Return the matrix of a `u3` op.
static std::optional<Eigen::Matrix2cd> getU3Matrix(cudaq::quake::U3Op u3) {
  SmallVector<std::complex<double>, 4> columnMajor;
  u3.getOperatorMatrix(columnMajor);
  if (columnMajor.size() != 4) {
    // could not infer the op matrix (runtime arguments)
    return std::nullopt;
  }
  return Eigen::Map<const Eigen::Matrix2cd>(columnMajor.data());
}

std::optional<cudaq::opt::EulerDecomposition>
cudaq::opt::EulerDecomposition::get(cudaq::quake::U3Op u3) {
  // Default to ZXZ form...
  std::pair<Pauli, Pauli> axes{Pauli::Z, Pauli::X};
  if (auto name = u3->getAttrOfType<StringAttr>(cudaq::opt::eulerFormAttrName))
    // ...but override to XZX if there is an`euler=xzx` attribute
    if (name == "xzx")
      axes = std::pair{Pauli::X, Pauli::Z};

  std::optional<Eigen::Matrix2cd> matrix = getU3Matrix(u3);
  if (!matrix)
    return std::nullopt;
  std::optional<double> phi =
      cudaq::opt::factory::maybeValueOfFloatConstant(u3.getParameters()[1]);
  std::optional<double> lambda =
      cudaq::opt::factory::maybeValueOfFloatConstant(u3.getParameters()[2]);
  if (!phi || !lambda)
    return EulerDecomposition::get(*matrix, axes.first, axes.second);
  // The adjoint is `u3(-theta, -lambda, -phi)`.
  const double globalPhase = u3.isAdj() ? getU3GlobalPhase(-*lambda, -*phi)
                                        : getU3GlobalPhase(*phi, *lambda);
  return EulerDecomposition::get(*matrix, axes.first, axes.second, globalPhase);
}

double cudaq::opt::getU3GlobalPhase(double phi, double lambda) {
  return std::remainder(phi + lambda, 2 * std::numbers::pi) / 2;
}

Eigen::Matrix2cd cudaq::opt::EulerDecomposition::getMatrix() const {
  using namespace std::complex_literals;
  return std::exp(1i * phase) * getRotationMatrix(outer, angles[2]) *
         getRotationMatrix(middle, angles[1]) *
         getRotationMatrix(outer, angles[0]);
}

cudaq::opt::EulerDecomposition cudaq::opt::EulerDecomposition::toZXZ() const {
  if (outer == Pauli::Z && middle == Pauli::X)
    return *this;
  assert(outer == Pauli::X && middle == Pauli::Z &&
         "only ZXZ and XZX are supported");
  const auto [a0, b, a2] = angles;
  /// Whenever one of the XZX angles is zero, it is a valid ZXZ decomposition
  std::array<double, 3> zxzAngles;
  if (std::fabs(a0) <= roundoffTolerance)
    zxzAngles = {b, a2, 0.0};
  else if (std::fabs(a2) <= roundoffTolerance)
    zxzAngles = {0.0, a0, b};
  else if (std::fabs(b) <= roundoffTolerance)
    zxzAngles = {0.0, snapAngleToQuarterTurn(a0 + a2), 0.0};
  else
    return get(getMatrix(), Pauli::Z, Pauli::X);
  return {Pauli::Z, Pauli::X, zxzAngles, phase};
}

/// `U3(theta, phi, lambda) = exp(i(phi+lambda)/2) Rz(phi) Ry(theta) Rz(lambda)`
/// and `Ry(theta) = Rz(pi/2) Rx(theta) Rz(-pi/2)`, so the ZXZ form
/// `Rz(a2) Rx(b) Rz(a0)` is `U3(b, a2 - pi/2, a0 + pi/2)` up to the phase
/// `(a0 + a2)/2`.
std::array<double, 3> cudaq::opt::EulerDecomposition::toU3Angles() const {
  constexpr double halfPi = std::numbers::pi / 2;
  const std::array<double, 3> zxz = toZXZ().angles;
  const double theta = zxz[1];
  double phi = zxz[2] - halfPi;
  double lambda = zxz[0] + halfPi;
  // Without a middle rotation only phi + lambda is meaningful. Put it all in
  // lambda, which reads as `U3(0, 0, lambda) = R1(lambda)`.
  if (theta == 0.0) {
    lambda = zxz[0] + zxz[2];
    phi = 0.0;
  }
  return {theta, snapAngleToQuarterTurn(phi), snapAngleToQuarterTurn(lambda)};
}

Eigen::Matrix2cd cudaq::opt::getRotationMatrix(Pauli axis, double angle) {
  assert((axis == Pauli::X || axis == Pauli::Z) && "only X and Z rotations");
  using namespace std::complex_literals;
  const double c = std::cos(angle / 2);
  const double s = std::sin(angle / 2);
  Eigen::Matrix2cd matrix;
  if (axis == Pauli::X)
    matrix << c, -1i * s, -1i * s, c;
  else
    matrix << c - 1i * s, 0, 0, c + 1i * s;
  return matrix;
}

template <typename OpTy>
static Value emitRotationHelper(OpBuilder &builder, Location location,
                                Value wire, double angle) {
  Value parameter =
      cudaq::opt::factory::createF64Constant(location, builder, angle);
  SmallVector<Value> targets{wire};
  cudaq::quake::createAndThreadGate<OpTy>(builder, location,
                                          /*isAdj=*/UnitAttr{},
                                          ValueRange{parameter}, {}, targets);
  return targets.front();
}

Value cudaq::opt::emitRotation(OpBuilder &builder, Location location,
                               Value wire, Pauli axis, double angle) {
  assert((axis == Pauli::X || axis == Pauli::Z) &&
         "only X and Z rotations are emitted");
  return axis == Pauli::X
             ? emitRotationHelper<cudaq::quake::RxOp>(builder, location, wire,
                                                      angle)
             : emitRotationHelper<cudaq::quake::RzOp>(builder, location, wire,
                                                      angle);
}

Value cudaq::opt::EulerDecomposition::emit(OpBuilder &builder,
                                           Location location,
                                           Value input) const {
  const std::array<Pauli, 3> axes{outer, middle, outer};
  Value wire = input;
  for (auto [rotationAxis, angle] : llvm::zip(axes, angles)) {
    if (angle == 0.0)
      continue;
    wire =
        cudaq::opt::emitRotation(builder, location, wire, rotationAxis, angle);
  }
  Value phaseValue =
      cudaq::opt::factory::createF64Constant(location, builder, phase);
  return cudaq::opt::emitPhaseCorrection(builder, location, phaseValue, {}, {},
                                         wire)
      .anchor;
}
