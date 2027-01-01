/*******************************************************************************
 * Copyright (c) 2026-2027 SANAD Technologies.                                   *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "cudaq/algorithms/optimizer.h"

namespace cudaq::optimizers {

/// Gradient-free safeguarded coordinate fixed-point optimizer for exact,
/// noiseless single-frequency periodic objectives (SANAD Quantum V1.5).
/// Each coordinate must have the form a + b*cos(t) + c*sin(t) with other
/// coordinates fixed, as for an independent angle in one Pauli rotation.
/// Endpoint checks detect some violations of this assumption, but do not
/// certify it. No global optimality or finite-shot convergence is guaranteed.
/// Every objective evaluation, including probes, counts toward max_eval.
/// The returned value and parameters always come from an actual evaluation.
/// The fixed-point viewpoint is inspired by Sami Atif Shukri, Fixed Point
/// Theory of Nonexpansive Mappings in Hyperbolic Spaces (2016).
class sanad : public optimizer {
  static constexpr double pi = 3.14159265358979323846;
  struct budget_exhausted {};

  static double wrap(double x) {
    double r = std::fmod(x + pi, 2.0 * pi);
    return (r < 0.0 ? r + 2.0 * pi : r) - pi;
  }

  static double dot(const std::vector<double> &a,
                    const std::vector<double> &b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
  }

public:
  /// Maximum objective evaluations (including probes); defaults to 600.
  std::optional<int> max_eval;
  /// Initial parameters; defaults to zero for each coordinate.
  std::optional<std::vector<double>> initial_parameters;
  /// Bounds are not supported by this periodic optimizer.
  std::optional<std::vector<double>> lower_bounds, upper_bounds;
  /// Relative measured sweep improvement stopping tolerance.
  double f_tol = 1e-12;

  bool requiresGradients() override { return false; }

  optimization_result optimize(const int dim,
                               optimizable_function &&function) override {
    if (dim <= 0 || max_eval.value_or(600) <= 0 ||
        !std::isfinite(f_tol) || f_tol < 0.0)
      throw std::invalid_argument("SANAD requires positive dimension and "
                                  "budget and finite nonnegative tolerance");
    if (lower_bounds || upper_bounds)
      throw std::invalid_argument("SANAD does not support parameter bounds");
    if (initial_parameters &&
        initial_parameters->size() != static_cast<std::size_t>(dim))
      throw std::invalid_argument("SANAD initial parameter dimension mismatch");
    std::vector<double> x = initial_parameters
                                ? *initial_parameters
                                : std::vector<double>(dim, 0.0);
    auto finite = [](double v) { return std::isfinite(v); };
    if (!std::all_of(x.begin(), x.end(), finite))
      throw std::invalid_argument("SANAD requires finite initial parameters");

    const int budget = max_eval.value_or(600);
    int calls = 0;
    double best = std::numeric_limits<double>::infinity();
    std::vector<double> best_parameters;
    std::vector<double> gradient(dim, 0.0);
    auto observe = [&](const std::vector<double> &p) {
      if (calls >= budget)
        throw budget_exhausted{};
      if (!std::all_of(p.begin(), p.end(), finite))
        throw std::invalid_argument("SANAD encountered nonfinite parameters");
      ++calls;
      const double value = function(p, gradient);
      if (!finite(value))
        throw std::invalid_argument("SANAD requires finite objective values");
      if (value < best) {
        best = value;
        best_parameters = p;
      }
      return value;
    };
    auto update = [&](std::vector<double> &p, int i, double &f) {
      auto probe = p;
      probe[i] += pi / 2.0;
      const double plus = observe(probe);
      probe[i] = p[i] - pi / 2.0;
      const double minus = observe(probe);
      // For a + b*cos(t) + c*sin(t), the two shifted values recover
      // a and c, and the current value recovers b. The exact coordinate
      // minimum is a - hypot(b, c) at atan2(c, b) + pi.
      const double a = (plus + minus) / 2.0;
      const double b = f - a, c = (plus - minus) / 2.0;
      const double amplitude = std::hypot(b, c);
      if (!finite(a) || !finite(amplitude))
        throw std::invalid_argument("SANAD nonfinite coordinate model");
      if (amplitude > 1e-13) {
        p[i] += wrap(std::atan2(c, b) + pi);
        f = a - amplitude;
        if (!finite(f))
          throw std::invalid_argument("SANAD nonfinite model prediction");
        return true;
      }
      return false;
    };
    auto verify = [](double measured, double predicted) {
      if (std::abs(measured - predicted) >
          1e-8 * (1.0 + std::abs(measured)))
        throw std::invalid_argument(
            "SANAD one-frequency/noiseless coordinate assumption violated");
    };

    try {
      double f = observe(x);
      if (dim == 1) {
        if (update(x, 0, f))
          verify(observe(x), f);
        return {best, best_parameters};
      }
      std::vector<double> previous_delta;
      bool previous_extrapolated = false;
      while (calls < budget) {
        auto tx = x;
        double predicted = f;
        for (int i = 0; i < dim; ++i)
          update(tx, i, predicted);
        double ft = observe(tx);
        verify(ft, predicted);
        if (ft > f + 1e-10 * (1.0 + std::abs(f)))
          throw std::invalid_argument("SANAD monotonicity check failed");
        if (ft >= f || f - ft <= f_tol * (1.0 + std::abs(f)))
          break;

        std::vector<double> delta(dim);
        for (int i = 0; i < dim; ++i)
          delta[i] = wrap(tx[i] - x[i]);
        bool extrapolated = false;
        // Estimate a local contraction from consecutive sweep displacements.
        // Only a measured improvement may replace the sweep endpoint.
        if (!previous_delta.empty() && !previous_extrapolated) {
          const double norm2 = dot(previous_delta, previous_delta);
          if (norm2 > 1e-16) {
            const double q = dot(delta, previous_delta) / norm2;
            if (q >= 0.10 && q <= 0.85) {
              std::vector<double> residual(dim);
              for (int i = 0; i < dim; ++i)
                residual[i] = delta[i] - q * previous_delta[i];
              if (std::sqrt(dot(residual, residual)) <=
                      0.75 * std::sqrt(dot(delta, delta)) &&
                  calls < budget) {
                auto z = tx;
                const double scale = std::min(q / (1.0 - q), 2.0);
                for (int i = 0; i < dim; ++i)
                  z[i] += scale * delta[i];
                const double fz = observe(z);
                if (fz < ft) {
                  tx = std::move(z);
                  ft = fz;
                  extrapolated = true;
                }
              }
            }
          }
        }
        previous_delta = std::move(delta);
        previous_extrapolated = extrapolated;
        x = std::move(tx);
        f = ft;
      }
    } catch (const budget_exhausted &) {
      // Even when a sweep is interrupted, the best measured point is valid.
    }
    return {best, best_parameters};
  }
};

} // namespace cudaq::optimizers
