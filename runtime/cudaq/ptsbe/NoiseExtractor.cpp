/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "NoiseExtractor.h"
#include "common/EigenDense.h"
#include "common/FmtCore.h"
#include "cudaq/runtime/logger/logger.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>

namespace cudaq::ptsbe::detail {

namespace {

// Round residual probabilities at or below this threshold to zero.
// Stop remixing when the sum of lower bounds is this close to its upper bound.
constexpr double probabilityTolerance = 1e-9;

// Maximum spectral norm of sum_i R_i - I. Division by a small residual
// probability amplifies rounding errors in FP32 Kraus entries.
constexpr double residualTolerance = 1e-4;

// Maximum absolute change in any Choi matrix entry after remixing.
// Trace preservation alone cannot establish that the channel is unchanged.
constexpr double choiTolerance = 1e-10;

using Matrix = Eigen::Matrix<std::complex<double>, Eigen::Dynamic,
                             Eigen::Dynamic, Eigen::RowMajor>;

// View row i of ops as a dim-by-dim matrix in kraus_op's row-major order.
Eigen::Map<const Matrix> krausOperator(const Matrix &ops, int i, int dim) {
  return {ops.row(i).data(), dim, dim};
}

// Return the minimum of ||K_i psi||^2 over normalized states psi for each
// operator K_i, in row order. This minimum is the square of its smallest
// singular value.
std::vector<double> lowerBounds(const Matrix &ops, int dim) {
  std::vector<double> bounds;
  bounds.reserve(ops.rows());
  for (int i = 0; i < ops.rows(); ++i) {
    const double minSingularValue =
        krausOperator(ops, i, dim).jacobiSvd().singularValues().minCoeff();
    bounds.push_back(minSingularValue * minSingularValue);
  }
  return bounds;
}

// Return the sum of the vector entries, or zero for an empty vector.
inline double sum(const std::vector<double> &bounds) {
  return std::accumulate(bounds.begin(), bounds.end(), 0.0);
}

// Generate a count-by-count unitary exp(i * scale * H) from a random
// Hermitian matrix H. Scale H to have spectral norm at most step.
Matrix randomRotation(int count, double step, double normalizationFloor,
                      std::mt19937_64 &rng) {
  std::normal_distribution<double> normal;
  Matrix h = Matrix::NullaryExpr(count, count, [&] {
    return std::complex<double>{normal(rng), normal(rng)};
  });
  h = ((h + h.adjoint()) * 0.5).eval();
  const Eigen::SelfAdjointEigenSolver<Matrix> solver(h);
  const auto &eigenvalues = solver.eigenvalues();
  const auto &eigenvectors = solver.eigenvectors();
  const double scale =
      step / std::max(eigenvalues.cwiseAbs().maxCoeff(), normalizationFloor);
  const auto phases =
      (std::complex<double>{0, scale} * eigenvalues.array()).exp();
  return eigenvectors * phases.matrix().asDiagonal() * eigenvectors.adjoint();
}

// Search for a unitary mixing of the rows of ops that increases the sum of
// the lower bounds above its initial value, bestProbability. Return nullopt
// if the search finds no improvement or the Choi matrix check fails.
std::optional<Matrix>
optimizeRepresentation(const Matrix &ops, int dim, double bestProbability,
                       const KrausRemixingOptions &options) {
  // Unitary remixing preserves sum_i K_i K_i^dagger. Its smallest eigenvalue
  // is an upper bound on the sum of the lower bounds for any such remixing.
  Matrix channelOnIdentity = Matrix::Zero(dim, dim);
  for (int i = 0; i < ops.rows(); ++i) {
    const auto k = krausOperator(ops, i, dim);
    channelOnIdentity += k * k.adjoint();
  }
  const Eigen::SelfAdjointEigenSolver<Matrix> solver(channelOnIdentity,
                                                     Eigen::EigenvaluesOnly);
  const double target = solver.eigenvalues().minCoeff() - probabilityTolerance;

  const auto &[defaultStarts, defaultSteps] =
      dim == 2 ? KrausRemixingOptions::single_qubit_defaults
               : KrausRemixingOptions::multi_qubit_defaults;
  const auto starts = options.num_starts.value_or(defaultStarts);
  const auto steps = options.num_steps.value_or(defaultSteps);
  std::mt19937_64 rng(options.seed);
  const auto rotation = [&](double step) {
    return randomRotation(ops.rows(), step, options.normalization_floor, rng);
  };
  std::optional<Matrix> best;
  for (std::size_t start = 0; start < starts && bestProbability < target;
       ++start) {
    Matrix mixing = start == 0 ? Matrix::Identity(ops.rows(), ops.rows()).eval()
                               : rotation(std::numbers::pi);
    double probability =
        start == 0 ? bestProbability : sum(lowerBounds(mixing * ops, dim));
    double step = options.initial_step;
    for (std::size_t j = 0; j < steps && probability < target; ++j) {
      Matrix candidate = rotation(step) * mixing;
      const double candidateProbability =
          sum(lowerBounds(candidate * ops, dim));
      if (candidateProbability > probability) {
        mixing = std::move(candidate);
        probability = candidateProbability;
      } else {
        step = std::max(options.step_decay * step, options.min_step);
      }
    }
    if (probability > bestProbability) {
      bestProbability = probability;
      best = mixing * ops;
    }
  }
  if (best) {
    // Compare the Choi matrices to verify that remixing preserved the channel.
    // Each row of ops contributes one outer product to the Choi matrix.
    const Matrix delta = best->transpose() * best->conjugate() -
                         ops.transpose() * ops.conjugate();
    if (!delta.allFinite() || delta.cwiseAbs().maxCoeff() > choiTolerance)
      return std::nullopt;
  }
  return best;
}

/// @brief Preprocessing results cached per distinct Kraus representation
/// Sites with the same ordered Kraus matrices reuse these results within a
/// trace.
struct ChannelData {
  /// @brief State-independent probabilities in Kraus operator order
  /// Empty when remixing yields a unitary mixture with its own probabilities.
  std::vector<double> bounds;

  /// @brief Probability remaining for state-dependent sampling
  double residual = 0.0;

  /// @brief Residual measurement operators shared across noise sites
  /// Null when residual is zero.
  std::shared_ptr<const std::vector<kraus_op>> povm;

  /// @brief Validated remixed channel, or nullopt to keep the original
  std::optional<kraus_channel> remixed;
};

// Dividing by a small residual can amplify FP32 rounding enough that the
// residual POVM fails its completeness check. For S = sum_i R_i, replacing
// each R_i with S^(-1/2) R_i S^(-1/2) preserves positivity and restores a
// unit sum without changing the supplied Kraus operators or lower bounds.
bool normalizeResidual(std::vector<kraus_op> &povm, const Matrix &sum) {
  const Eigen::SelfAdjointEigenSolver<Matrix> solver(sum);
  if (solver.info() != Eigen::Success || solver.eigenvalues().minCoeff() <= 0)
    return false;

  const Matrix inverseRoot = solver.operatorInverseSqrt();
  Matrix error = -Matrix::Identity(sum.rows(), sum.cols());
  for (auto &op : povm) {
    Eigen::Map<Matrix> r(op.data.data(), op.nRows, op.nCols);
    r = (inverseRoot * r * inverseRoot).eval();
    error += r;
  }
  return error.allFinite() && error.operatorNorm() <= residualTolerance;
}

// Split each Kraus outcome probability into a state-independent lower bound
// and a state-dependent remainder. Return nullopt if the residual operators
// fail the completeness check.
std::optional<ChannelData> decompose(const Matrix &ops, int dim,
                                     std::vector<double> bounds) {
  // The sum is the probability of drawing from the state-independent part.
  // Clamp it to one so rounding cannot make the residual negative.
  const double totalLowerBound = sum(bounds);
  const double residual = 1.0 - std::min(totalLowerBound, 1.0);
  if (residual <= probabilityTolerance) {
    // Renormalize the lower bounds to sum to one after dropping the residual.
    for (auto &p : bounds)
      p /= totalLowerBound;
    return ChannelData{std::move(bounds), 0.0, nullptr, std::nullopt};
  }

  // For each outcome i, construct the residual measurement operator R_i so
  // that K_i^dagger K_i = bounds[i] * I + residual * R_i.
  auto povm = std::make_shared<std::vector<kraus_op>>();
  povm->reserve(ops.rows());
  Matrix error = -Matrix::Identity(dim, dim);
  for (int i = 0; i < ops.rows(); ++i) {
    const auto k = krausOperator(ops, i, dim);
    Matrix r = k.adjoint() * k;
    r.diagonal().array() -= bounds[i];
    r /= residual;
    error += r;
    povm->emplace_back(
        std::vector<kraus_op::value_type>(r.data(), r.data() + r.size()));
  }
  if (!error.allFinite())
    return std::nullopt;
  const double norm = error.operatorNorm();
  if (!(norm <= residualTolerance)) {
    // kraus_op stores both FP32 and FP64 inputs as doubles. Only correct
    // FP32-representable inputs whose original completeness error, before
    // division by the residual, is within one FP32 epsilon.
    if (!(norm * residual <= std::numeric_limits<float>::epsilon()) ||
        ops != ops.cast<std::complex<float>>().cast<std::complex<double>>())
      return std::nullopt;
    if (!normalizeResidual(*povm, error + Matrix::Identity(dim, dim)))
      return std::nullopt;
  }
  return ChannelData{std::move(bounds), residual, std::move(povm),
                     std::nullopt};
}

// Return the decomposition of an improved representation, or nullopt if
// the search finds no improvement that passes validation.
std::optional<ChannelData> tryRemixing(const Matrix &ops, int dim,
                                       double totalLowerBound,
                                       const KrausRemixingOptions &options) {
  const auto mixed = optimizeRepresentation(ops, dim, totalLowerBound, options);
  if (!mixed)
    return std::nullopt;

  std::vector<kraus_op> remixed;
  for (int i = 0; i < mixed->rows(); ++i) {
    const auto *const row = mixed->row(i).data();
    remixed.emplace_back(
        std::vector<kraus_op::value_type>(row, row + mixed->cols()));
  }
  std::optional<kraus_channel> channel;
  try {
    channel.emplace(remixed);
  } catch (const std::runtime_error &e) {
    cudaq::warn("[ptsbe] Remixed channel rejected. Keeping the original Kraus "
                "operators. {}",
                e.what());
    return std::nullopt;
  }

  if (channel->is_unitary_mixture())
    return ChannelData{{}, 0.0, nullptr, std::move(channel)};
  auto data = decompose(*mixed, dim, lowerBounds(*mixed, dim));
  if (data)
    data->remixed = std::move(channel);
  return data;
}

// Validate and decompose one general channel. Fall back to the supplied
// operators if the remixed representation fails validation.
ChannelData preprocess(const std::vector<kraus_op> &kraus,
                       const std::optional<KrausRemixingOptions> &remixing) {
  // Some ways of constructing a channel, such as adding Kraus operators
  // one at a time with push_back, leave completeness unchecked.
  cudaq::validateCompletenessRelation(kraus);

  const auto dim = kraus.front().nRows;
  Matrix ops(kraus.size(), kraus.front().data.size());
  for (int i = 0; i < ops.rows(); ++i)
    std::copy(kraus[i].data.begin(), kraus[i].data.end(), ops.row(i).data());
  auto bounds = lowerBounds(ops, dim);
  if (remixing && ops.rows() > 1)
    if (auto data = tryRemixing(ops, dim, sum(bounds), *remixing))
      return std::move(*data);

  auto data = decompose(ops, dim, std::move(bounds));
  if (!data)
    throw std::invalid_argument(fmt::format(
        "incomplete residual POVM (spectral norm of sum R_i - I must be "
        "finite and at most {})",
        residualTolerance));
  return std::move(*data);
}

// Whether each Kraus operator is a nonzero multiple of the identity. Such an
// operator leaves the state unchanged, so it is not an error.
std::vector<bool> scaledIdentityFlags(const std::vector<kraus_op> &ops) {
  constexpr double tol = 1e-9;
  std::vector<bool> flags;
  flags.reserve(ops.size());
  for (const auto &op : ops) {
    const std::complex<double> scale = op.data.empty() ? 0.0 : op.data[0];
    bool isIdentity = op.nRows == op.nCols && std::abs(scale) > tol;
    for (std::size_t r = 0; isIdentity && r < op.nRows; ++r)
      for (std::size_t c = 0; isIdentity && c < op.nCols; ++c)
        isIdentity =
            std::abs(op.data[r * op.nCols + c] -
                     (r == c ? scale : std::complex<double>(0.0))) <= tol;
    flags.push_back(isIdentity);
  }
  return flags;
}

// Validate the matrix shapes and entries, then key the cache by dimension
// and ordered matrix entries. Custom channels can share a name and parameters
// while differing in their matrices or operator order.
std::vector<double> channelKey(const std::vector<kraus_op> &ops) {
  const auto dim = ops.front().nRows;
  std::vector<double> key;
  key.reserve(1 + 2 * ops.size() * ops.front().data.size());
  key.push_back(static_cast<double>(dim));
  for (const auto &k : ops) {
    if (!std::has_single_bit(dim) || k.nRows != dim || k.nCols != dim ||
        k.data.size() != dim * dim)
      throw std::invalid_argument("expected equal square 2^q Kraus matrices");
    for (const auto &z : k.data) {
      if (!std::isfinite(z.real()) || !std::isfinite(z.imag()))
        throw std::invalid_argument("non-finite Kraus matrix entry");
      key.push_back(z.real());
      key.push_back(z.imag());
    }
  }
  return key;
}

} // namespace

NoiseExtractionResult
extractNoiseSites(std::span<const TraceInstruction> ptsbeTrace,
                  const std::optional<KrausRemixingOptions> &remixing) {
  if (remixing && !remixing->valid())
    throw std::invalid_argument(
        "Invalid Kraus remixing step sizes, decay or normalization floor.");

  NoiseExtractionResult result;
  result.total_instructions = ptsbeTrace.size();
  result.noisy_instructions = 0;
  result.all_unitary_mixtures = true;
  std::map<std::vector<double>, ChannelData> cache;

  for (std::size_t i = 0; i < ptsbeTrace.size(); ++i) {
    const auto &inst = ptsbeTrace[i];
    if (inst.type != TraceInstructionType::Noise)
      continue;

    if (!inst.channel.has_value() || inst.channel->empty())
      continue;

    const auto &channel = inst.channel.value();
    NoisePoint point;
    point.circuit_location = i;
    point.op_name = inst.name;
    point.qubits = inst.targets;

    // CUDA-Q already supplies the probabilities for unitary mixtures.
    if (channel.is_unitary_mixture()) {
      point.channel = channel;
    } else {
      try {
        const auto ops = channel.get_ops();
        const auto [it, inserted] = cache.try_emplace(channelKey(ops));
        if (inserted)
          it->second = preprocess(ops, remixing);
        const auto &data = it->second;
        point.channel = data.remixed ? *data.remixed : channel;
        if (data.remixed) {
          point.channel.noise_type = channel.noise_type;
          point.channel.parameters = channel.parameters;
          point.channel.populateDefaultOpNames();
        }
        // CUDA-Q sets the identity flags only for a unitary mixture.
        point.channel.identity_flags =
            scaledIdentityFlags(point.channel.get_ops());
        point.lower_bound_probabilities = data.bounds;
        point.residual_probability = data.residual;
        point.residual_operators = data.povm;
        result.all_unitary_mixtures &= data.residual == 0;
      } catch (const std::invalid_argument &e) {
        throw std::invalid_argument("Noise channel '" + inst.name +
                                    "' at trace index " + std::to_string(i) +
                                    ": " + e.what());
      }
    }
    result.noise_sites.push_back(std::move(point));
    result.noisy_instructions++;
  }

  return result;
}

} // namespace cudaq::ptsbe::detail
