/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/Support/Hash.h"
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cudaq::config {

/// What the optimizer of a `quake-unmapped` stage minimizes.
enum class CostModel {
  /// Minimize T gates and non-Clifford rotations, which dominate the cost on
  /// fault-tolerant hardware.
  t_count,
  /// Minimize two-qubit gates, which dominate the error and routing cost on
  /// noisy hardware.
  two_qubit_gate_count,
  /// Minimize the total number of gates, since a simulator's run time grows
  /// with the number of gates it applies.
  gate_count,
};

/// Which loops a `quake-unmapped` stage unrolls when it converts to wires.
enum class LoopUnrolling {
  /// Every loop with a constant trip count.
  all,
  /// Only loops whose induction variable is used in the body, such as a loop
  /// that indexes a register or sets a rotation angle. A loop that repeats the
  /// same body stays rolled.
  index_use,
};

/// The form that a `quake-unmapped` stage gives each measurement.
enum class MeasurementForm {
  /// Any measurement is allowed.
  any,
  /// Each measurement operates on exactly one qubit.
  single_qubit,
};

/// A custom decomposition of `u3(theta, phi, lambda)` into Clifford+T, up to
/// global phase, within approximation error `epsilon`.
///
/// Backed by a `shared_ptr`, hence cheap to copy.
struct U3SynthesisFn {
  /// The result of synthesizing one `u3`.
  struct Result {
    /// Clifford+T word in chronological order (first gate is applied first).
    /// Valid gate names are `h`, `s`, `sdg`, `t`, `tdg`, `x`, `y` and `z`.
    std::vector<std::string> gates{};
    /// Non-empty when synthesis failed.
    std::string error{};
  };
  using Fn = std::function<Result(double theta, double phi, double lambda,
                                  double epsilon)>;
  std::shared_ptr<const Fn> fn;

  bool operator==(const U3SynthesisFn &other) const { return fn == other.fn; }

  Result operator()(double theta, double phi, double lambda,
                    double epsilon) const {
    if (!fn)
      return {.error = "u3_synthesis callable was not set"};
    return (*fn)(theta, phi, lambda, epsilon);
  }
};

/// IR profile for Quake before qubit mapping. Qubits come from allocations
/// rather than a device's wire set, and any two may interact. Wires and
/// references are both allowed.
///
/// Use it for a target that needs a fixed gate set but not a placement of
/// qubits on a device, such as a fault-tolerant target that counts logical
/// resources or hardware where any two qubits can interact, or before a
/// `quake-mapped` stage. With a cost model, the stage optimizes for that cost,
/// and with `t-count` and a basis that has no rotation gate it synthesizes
/// each rotation within the tolerance. Without a cost model, the stage only
/// converts to the basis. For example, a Clifford+T target lists:
///
/// \code{.yaml}
///   ir-output-profile:
///     name: quake-unmapped
///     options:
///       basis-gates: [h, s, t, x, y, z, swap, "x(1)", "y(1)", "z(1)"]
///       approximation-tolerance: 1e-10
///       cost-model: t-count
/// \endcode
struct QuakeUnmappedProfile {
  /// Name identifying this profile in target configurations.
  static constexpr char name[] = "quake-unmapped";

  /// Gates the IR is restricted to, using the basis-conversion grammar. An
  /// empty list imposes no gate-basis restriction.
  std::vector<std::string> basisGates = {};

  /// Largest operator-norm error the stage may introduce per rotation. From
  /// optimization level 1, rotations smaller than this are dropped. From level
  /// 2, rotations this close to a Clifford+T angle become Clifford+T gates.
  /// Synthesis approximates each remaining rotation within it, so a smaller
  /// tolerance costs more T gates and compile time. Zero accepts only exact
  /// rewrites, so synthesis needs a positive tolerance.
  double approximationTolerance = 0;

  /// Without a cost model, the stage runs no optimization.
  std::optional<CostModel> costModel = std::nullopt;

  /// Which loops the stage unrolls when it converts to wires. Unless the
  /// target sets `preserveLoops`, prep and deploy first unroll the loops
  /// within their own limit, so this and `maxUnrollIterations` decide only the
  /// longer loops.
  LoopUnrolling unrollLoops = LoopUnrolling::all;

  /// The most iterations of a loop that the stage unrolls. A selected loop
  /// with more iterations stays rolled.
  unsigned maxUnrollIterations = 1024;

  /// A custom callable to decompose `u3` into Clifford+T gates
  ///
  /// Only supported by the `t_count` cost model. When set, every `u3` gate is
  /// replaced by the Clifford+T decomposition returned by `u3Synthesis`.
  std::optional<U3SynthesisFn> u3Synthesis = std::nullopt;

  /// Required measurement form.
  MeasurementForm measurementType = MeasurementForm::any;

  /// Whether a measured qubit must be reset before any subsequent
  /// non-measurement quantum use.
  bool resetAfterMeasure = false;

  bool operator==(const QuakeUnmappedProfile &other) const = default;
};

} // namespace cudaq::config

template <>
struct cudaq::fallible_hash<cudaq::config::QuakeUnmappedProfile> {
  std::optional<std::size_t>
  operator()(const cudaq::config::QuakeUnmappedProfile &profile) const;
};
