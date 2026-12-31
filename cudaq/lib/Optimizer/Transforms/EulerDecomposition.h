/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

// Euler decompositions of one-qubit unitaries, shared by `fuse-1q-to-u3`,
// which uses them for decomposition cost estimatations, and the `U3ToRotations`
// decomposition pattern.

#include "common/EigenDense.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeTypes.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"
#include <array>
#include <limits>
#include <optional>

namespace cudaq::opt {

/// The discard-able attribute on a `quake.u3` that hints the preferred Euler
/// decomposition, as chosen by `fuse-1q-to-u3` (`"zxz"` or `"xzx"`).
inline constexpr llvm::StringLiteral eulerFormAttrName = "euler";

/// One unit in the last place of a double in [4, 8). Every Euler angle has a
/// magnitude of at most 2*pi, which lies in that range, so the unit bounds the
/// spacing of doubles near any of them.
inline constexpr double ulpAtTwoPi = 4 * std::numeric_limits<double>::epsilon();

/// The absolute drift, in multiples of `ulpAtTwoPi`, assumed for an Euler angle
/// computed from a product of constant gates. The bound covers the chains in
/// the tests and benchmarks; a chain that drifts further only misses a snap and
/// keeps an approximate rotation, and the rewrite stays exact up to the drift.
inline constexpr double eulerAngleUlps = 8;

/// An Euler angle within this distance, about 7e-15 radians, of a degenerate
/// middle angle or a multiple of pi/4 is treated as that value.
/// https://github.com/NVIDIA/cuda-quantum/issues/5680 tracks making exact-angle
/// matching consistent across passes.
inline constexpr double roundoffTolerance = eulerAngleUlps * ulpAtTwoPi;

/// The represented matrix is
/// `exp(i*phase) R_outer(angles[2]) R_middle(angles[1]) R_outer(angles[0])`.
struct EulerDecomposition {
  cudaq::quake::Pauli outer;
  cudaq::quake::Pauli middle;
  std::array<double, 3> angles;
  double phase;

  /// Decompose `u` into rotations about `outerAxis`, `middleAxis`, and
  /// `outerAxis`, which must be ZXZ or XZX.
  ///
  /// Rounds angles within rounding error of a multiple of pi/4.
  static EulerDecomposition get(const Eigen::Matrix2cd &u,
                                cudaq::quake::Pauli outerAxis,
                                cudaq::quake::Pauli middleAxis);

  /// As above, with the global phase given. `exp(2i*globalPhase)` must be
  /// `det(u)`, within round-off.
  static EulerDecomposition get(const Eigen::Matrix2cd &u,
                                cudaq::quake::Pauli outerAxis,
                                cudaq::quake::Pauli middleAxis,
                                double globalPhase);

  /// Decompose `u3` into rotations.
  ///
  /// Decomposes into ZXZ or XZX based on the value of the `euler` attribute,
  /// if present. Defaults to ZXZ decomposition.
  static std::optional<EulerDecomposition> get(cudaq::quake::U3Op u3);

  /// The number of nonzero rotations `emit` creates.
  unsigned numRotations() const;

  /// The represented matrix, including the global phase.
  Eigen::Matrix2cd getMatrix() const;

  /// Normalize matrix into ZXZ form.
  ///
  /// Currently only ZXZ and XZX forms are supported. If `this` is already in
  /// ZXZ form, return a copy of `this`.
  EulerDecomposition toZXZ() const;

  /// The `u3(theta, phi, lambda)` angles of the represented matrix, up to a
  /// global phase.
  ///
  /// Rounds angles within rounding error of a multiple of pi/4.
  std::array<double, 3> toU3Angles() const;

  /// The name of this form for `eulerFormAttrName`.
  llvm::StringRef formName() const;

  /// Emit the nonzero rotations of the decomposition on the `input` wire.
  ///
  /// Returns the wire it produces.
  mlir::Value emit(mlir::OpBuilder &builder, mlir::Location location,
                   mlir::Value input) const;
};

/// Parse an Euler form name. If valid returns the (outer, middle) axes.
std::optional<std::pair<cudaq::quake::Pauli, cudaq::quake::Pauli>>
parseEulerForm(llvm::StringRef name);

/// Snap `angle` to an exact multiple of pi/4 when it is within rounding error.
double snapAngleToQuarterTurn(double angle);

/// The global phase of the Euler decomposition of `u3(theta, phi, lambda)`.
double getU3GlobalPhase(double phi, double lambda);

/// The 2x2 unitary matrix of the rotation of angle `angle` around axis `axis`.
Eigen::Matrix2cd getRotationMatrix(cudaq::quake::Pauli axis, double angle);

/// Emit a rotation by the constant `angle` about `axis` (X or Z) on `wire`.
///
/// Returns the wire it produces.
mlir::Value emitRotation(mlir::OpBuilder &builder, mlir::Location location,
                         mlir::Value wire, cudaq::quake::Pauli axis,
                         double angle);

} // namespace cudaq::opt
