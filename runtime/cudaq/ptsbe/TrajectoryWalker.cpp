/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "TrajectoryWalker.h"
#include "NoiseExtractor.h"
#include "PTSBESample.h"
#include "PTSBESamplerImpl.h"
#include "ShotAllocationStrategy.h"
#include "common/ExecutionContext.h"
#include "cudaq/runtime/logger/logger.h"
#include "cudaq/simulators.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace cudaq::ptsbe::detail {

namespace {

constexpr std::size_t kNoIndex = std::numeric_limits<std::size_t>::max();
constexpr std::size_t kDefaultCacheBytes = 4ULL * 1024 * 1024 * 1024;
constexpr double kLowerBoundScaleFloor = 1e-12;
// Normalize whenever accumulated upper-bound norm growth reaches 1e6 so
// squared norms stay well below FLT_MAX even on high-gamma fp32 circuits.
const double kMaxLogNormGain = std::log(1e6);

const std::vector<std::vector<std::complex<double>>> kZProjectors{
    {1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0}};

enum class ReadoutMode { Immediate, Replay };

ReadoutMode getReadoutMode() {
  const char *env = std::getenv("CUDAQ_PTSBE_READOUT");
  if (!env || *env == '\0')
    return ReadoutMode::Immediate;
  const std::string_view mode(env);
  if (mode == "immediate")
    return ReadoutMode::Immediate;
  if (mode == "replay")
    return ReadoutMode::Replay;
  throw std::invalid_argument("Invalid CUDAQ_PTSBE_READOUT value '" +
                              std::string(mode) +
                              "': expected 'immediate' or 'replay'.");
}

std::size_t getSnapshotCacheBudgetBytes() {
  const char *env = std::getenv("CUDAQ_PTSBE_CACHE_BYTES");
  if (!env || *env == '\0')
    return kDefaultCacheBytes;
  const std::string_view sv(env);
  std::size_t value = 0;
  const auto *end = sv.data() + sv.size();
  const auto [ptr, ec] = std::from_chars(sv.data(), end, value);
  if (ec != std::errc{} || ptr != end)
    throw std::invalid_argument(
        "Invalid CUDAQ_PTSBE_CACHE_BYTES value '" + std::string(sv) +
        "': expected a non-negative integer byte count.");
  return value;
}

std::uint64_t splitMix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Dedicated branch-splitting seed, independent of pre-sampling and readout.
std::uint64_t makeSplitSeed() {
  const auto globalSeed = cudaq::get_random_seed();
  if (globalSeed != 0)
    return splitMix64(globalSeed ^ 0x517cc1b727220a95ULL);
  return std::random_device{}();
}

// Memory-bounded FIFO branch-state cache wrapping `WalkerSnapshots`.
// Holds one unit-norm snapshot per split, shared by deferred siblings and freed
// when the last sibling restores it. Oldest snapshots evict first at the byte
// budget; evicted or uncached branches replay from |0>.
class BranchSnapshotCache {
public:
  BranchSnapshotCache(WalkerSnapshots *snapshots, std::size_t stateBytes,
                      std::size_t budgetBytes)
      : snapshots_(snapshots), stateBytes_(stateBytes),
        budgetBytes_(budgetBytes) {}

  std::optional<std::size_t> put(std::size_t waitingBranches) {
    if (!snapshots_ || waitingBranches == 0 || budgetBytes_ == 0 ||
        stateBytes_ == 0)
      return std::nullopt;
    if (stateBytes_ > budgetBytes_) {
      if (!loggedOversized_) {
        loggedOversized_ = true;
        cudaq::info("[ptsbe] Single state ({} bytes) exceeds snapshot cache "
                    "budget ({} bytes); secondary branches will replay from "
                    "|0>.",
                    stateBytes_, budgetBytes_);
      }
      return std::nullopt;
    }

    while (usedBytes_ + stateBytes_ > budgetBytes_ && !fifoOrder_.empty())
      evictOldest();
    if (usedBytes_ + stateBytes_ > budgetBytes_)
      return std::nullopt;

    std::unique_ptr<WalkerSnapshots::Snapshot> snap;
    while (true) {
      try {
        snap = snapshots_->saveState();
        break;
      } catch (const std::exception &e) {
        if (fifoOrder_.empty()) {
          cudaq::info("[ptsbe] Snapshot allocation failed ({}); deferred "
                      "branches will replay from |0>.",
                      e.what());
          return std::nullopt;
        }
        evictOldest();
      }
    }

    const std::size_t id = ++nextId_;
    pool_.emplace(id, Entry{std::move(snap), waitingBranches});
    fifoOrder_.push_back(id);
    usedBytes_ += stateBytes_;
    return id;
  }

  bool restore(std::size_t id) {
    if (!snapshots_)
      return false;
    auto it = pool_.find(id);
    if (it == pool_.end())
      return false;

    snapshots_->restoreState(*it->second.snapshot);
    if (--it->second.remainingBranches == 0) {
      pool_.erase(it);
      std::erase(fifoOrder_, id);
      usedBytes_ -= stateBytes_;
    }
    return true;
  }

private:
  void evictOldest() {
    const std::size_t oldestId = fifoOrder_.front();
    fifoOrder_.pop_front();
    if (pool_.erase(oldestId) > 0)
      usedBytes_ -= stateBytes_;
  }

  struct Entry {
    std::unique_ptr<WalkerSnapshots::Snapshot> snapshot;
    std::size_t remainingBranches = 0;
  };

  WalkerSnapshots *snapshots_ = nullptr;
  std::size_t stateBytes_ = 0;
  std::size_t budgetBytes_ = 0;
  std::size_t usedBytes_ = 0;
  std::size_t nextId_ = 0;
  bool loggedOversized_ = false;
  std::unordered_map<std::size_t, Entry> pool_;
  std::deque<std::size_t> fifoOrder_;
};

// A residual operator as U D U^dagger.
struct ResidualEigenbasis {
  // U^dagger
  std::vector<std::complex<double>> toBasis;
  // U
  std::vector<std::complex<double>> fromBasis;
  // D
  std::vector<std::complex<double>> spectrum;
};

ResidualEigenbasis
makeResidualEigenbasis(const std::vector<std::complex<double>> &matrix) {
  using Matrix = Eigen::Matrix<std::complex<double>, Eigen::Dynamic,
                               Eigen::Dynamic, Eigen::RowMajor>;
  const auto dim = static_cast<Eigen::Index>(std::sqrt(matrix.size()));
  const Eigen::Map<const Matrix> r(matrix.data(), dim, dim);
  const Eigen::SelfAdjointEigenSolver<Matrix> solver(r);
  const Matrix u = solver.eigenvectors();
  const Matrix uDagger = u.adjoint();
  const Matrix d = solver.eigenvalues().cwiseMax(0.0).asDiagonal();
  const auto toVector = [](const Matrix &m) {
    return std::vector<std::complex<double>>(m.data(), m.data() + m.size());
  };
  return {toVector(uDagger), toVector(u), toVector(d)};
}

struct PreparedNoiseSite {
  std::size_t circuitLocation = 0;
  std::vector<std::size_t> walkerTargets;
  const NoisePoint *point = nullptr;
  bool isUnitaryMixture = false;
  // Scaled Kraus matrices (`K_i / sqrt(pbar_i)` when `pbar_i > 1e-12`, raw
  // `K_i` otherwise; for unitary mixtures, `channel.unitary_ops[i]`).
  std::vector<std::vector<std::complex<double>>> scaledOps;
  // Upper bound on `log(||scaledOps[k]||_2) = -0.5 * log(pbar_k)` for scaled
  // non-unitary ops, used to cap norm growth before fp32 overflow.
  std::vector<double> logGain;
  std::vector<bool> isRawJump;
  std::vector<std::vector<std::complex<double>>> residualPovm;
  // Whether every residual operator is diagonal with entries >= 0.
  bool residualIsDiagonal = false;
  // Set on fp32 when a residual operator is not diagonal.
  std::shared_ptr<const std::vector<ResidualEigenbasis>> residualEigenbases;
};

// Whether `matrix` (row-major, `dim` x `dim`) is diagonal with entries >= 0.
bool isNonNegativeDiagonal(const std::vector<std::complex<double>> &matrix) {
  const auto dim = static_cast<std::size_t>(std::sqrt(matrix.size()));
  for (std::size_t r = 0; r < dim; ++r)
    for (std::size_t c = 0; c < dim; ++c) {
      const auto &entry = matrix[r * dim + c];
      if (r != c ? entry != 0.0 : entry.imag() != 0.0 || entry.real() < 0.0)
        return false;
    }
  return true;
}

// `buildPTSBETrace` stores the noise qubits of a controlled gate as
// `[gate.targets..., gate.controls...]` and repeats the controls in
// `inst.controls`, whereas `WalkerSimulator` and `density-matrix-cpu` expect
// `[controls..., targets...]` with `targets[0]` as the MSB. Rotating the
// trailing controls to the front restores MSB order.
std::vector<std::size_t>
computeWalkerNoiseTargets(const TraceInstruction &inst) {
  std::vector<std::size_t> targets = inst.targets;
  const auto &controls = inst.controls;
  if (!controls.empty() && controls.size() < targets.size() &&
      std::equal(controls.rbegin(), controls.rend(), targets.rbegin())) {
    const auto split =
        targets.end() - static_cast<std::ptrdiff_t>(controls.size());
    std::rotate(targets.begin(), split, targets.end());
  }
  return targets;
}

std::vector<PreparedNoiseSite>
prepareNoiseSites(std::span<const TraceInstruction> trace,
                  std::span<const NoisePoint> noiseSites,
                  bool needsEigenbases) {
  std::vector<PreparedNoiseSite> prepared;
  prepared.reserve(noiseSites.size());
  // Sites with the same channel share their residual operators.
  std::unordered_map<const std::vector<cudaq::kraus_op> *,
                     std::shared_ptr<const std::vector<ResidualEigenbasis>>>
      eigenbases;

  for (const auto &site : noiseSites) {
    if (site.circuit_location >= trace.size() ||
        trace[site.circuit_location].type != TraceInstructionType::Noise)
      throw std::runtime_error(
          "[ptsbe] Noise site at trace index " +
          std::to_string(site.circuit_location) +
          " does not reference a Noise instruction in trace.");

    PreparedNoiseSite item;
    item.circuitLocation = site.circuit_location;
    item.point = &site;
    item.isUnitaryMixture = site.channel.is_unitary_mixture();

    item.walkerTargets =
        computeWalkerNoiseTargets(trace[site.circuit_location]);

    if (item.isUnitaryMixture) {
      item.scaledOps = site.channel.unitary_ops;
      item.logGain.assign(item.scaledOps.size(), 0.0);
      item.isRawJump.assign(item.scaledOps.size(), false);
    } else {
      const auto ops = site.channel.get_ops();
      item.scaledOps.reserve(ops.size());
      item.logGain.reserve(ops.size());
      item.isRawJump.reserve(ops.size());
      for (std::size_t k = 0; k < ops.size(); ++k) {
        const double pbar = (k < site.lower_bound_probabilities.size())
                                ? site.lower_bound_probabilities[k]
                                : 0.0;
        if (pbar > kLowerBoundScaleFloor) {
          const double invSqrt = 1.0 / std::sqrt(pbar);
          std::vector<std::complex<double>> scaled;
          scaled.reserve(ops[k].data.size());
          for (const auto &entry : ops[k].data)
            scaled.push_back(entry * invSqrt);
          item.scaledOps.push_back(std::move(scaled));
          item.logGain.push_back(std::max(0.0, -0.5 * std::log(pbar)));
          item.isRawJump.push_back(false);
        } else {
          item.scaledOps.push_back(ops[k].data);
          item.logGain.push_back(0.0);
          item.isRawJump.push_back(true);
        }
      }

      if (site.hasResidual() && site.residual_operators) {
        if (site.residual_operators->size() != item.scaledOps.size())
          throw std::runtime_error(
              "[ptsbe] Residual POVM count (" +
              std::to_string(site.residual_operators->size()) +
              ") does not match Kraus operator count (" +
              std::to_string(item.scaledOps.size()) + ") at trace index " +
              std::to_string(site.circuit_location) + ".");
        item.residualPovm.reserve(site.residual_operators->size());
        for (const auto &op : *site.residual_operators)
          item.residualPovm.push_back(op.data);
        item.residualIsDiagonal =
            std::ranges::all_of(item.residualPovm, isNonNegativeDiagonal);
        if (needsEigenbases && !item.residualIsDiagonal) {
          auto &shared = eigenbases[site.residual_operators.get()];
          if (!shared) {
            std::vector<ResidualEigenbasis> bases;
            bases.reserve(item.residualPovm.size());
            for (const auto &op : item.residualPovm)
              bases.push_back(makeResidualEigenbasis(op));
            shared = std::make_shared<const std::vector<ResidualEigenbasis>>(
                std::move(bases));
          }
          item.residualEigenbases = shared;
        }
      }
    }

    prepared.push_back(std::move(item));
  }
  return prepared;
}

struct MeasurementLayout {
  std::vector<std::vector<bool>> isMidCircuit;
  std::size_t numMidCircuit = 0;
  std::size_t totalMeasurements = 0;
  std::vector<std::size_t> midBitPos;
  std::vector<std::size_t> terminalQubits;
  std::vector<std::size_t> terminalBitPos;
};

MeasurementLayout
buildMeasurementLayout(std::span<const TraceInstruction> trace) {
  MeasurementLayout layout;
  layout.isMidCircuit.resize(trace.size());

  std::unordered_set<std::size_t> usedLater;
  for (std::size_t i = trace.size(); i-- > 0;) {
    const auto &inst = trace[i];
    switch (inst.type) {
    case TraceInstructionType::Noise:
      // Only `apply_noise` counts as a later use.
      if (!inst.from_apply_noise)
        break;
      usedLater.insert(inst.targets.begin(), inst.targets.end());
      usedLater.insert(inst.controls.begin(), inst.controls.end());
      break;
    case TraceInstructionType::Measurement:
      layout.isMidCircuit[i].resize(inst.targets.size(), false);
      for (std::size_t t = inst.targets.size(); t-- > 0;) {
        const std::size_t q = inst.targets[t];
        layout.isMidCircuit[i][t] = usedLater.contains(q);
        usedLater.insert(q);
      }
      break;
    case TraceInstructionType::Gate:
    case TraceInstructionType::Reset:
      usedLater.insert(inst.targets.begin(), inst.targets.end());
      usedLater.insert(inst.controls.begin(), inst.controls.end());
      break;
    }
  }

  for (std::size_t i = 0; i < trace.size(); ++i) {
    const auto &inst = trace[i];
    if (inst.type != TraceInstructionType::Measurement)
      continue;
    for (std::size_t t = 0; t < inst.targets.size(); ++t) {
      const std::size_t bitPos = layout.totalMeasurements++;
      if (layout.isMidCircuit[i][t]) {
        ++layout.numMidCircuit;
        layout.midBitPos.push_back(bitPos);
      } else {
        layout.terminalQubits.push_back(inst.targets[t]);
        layout.terminalBitPos.push_back(bitPos);
      }
    }
  }
  return layout;
}

struct SplitBranch {
  std::size_t outcome = 0;
  std::size_t draws = 0;
  double probability = 0.0;
};

// Multinomial draw split returning occupied `(outcome, draws, probability)`
// branches in ascending outcome order.
template <typename ContextFn>
std::vector<SplitBranch>
splitDraws(std::span<const double> rawProbs, std::size_t draws,
           double zeroFloor, std::mt19937_64 &rng, ContextFn &&contextFn) {
  if (draws == 0)
    return {};

  std::vector<double> probs(rawProbs.size(), 0.0);
  double rawSum = 0.0;
  double minVal = 0.0;
  for (std::size_t i = 0; i < rawProbs.size(); ++i) {
    const double v = rawProbs[i];
    if (!std::isfinite(v))
      throw std::runtime_error("[ptsbe] Non-finite branch probability at " +
                               contextFn());
    minVal = std::min(minVal, v);
    if (v > zeroFloor) {
      probs[i] = v;
      rawSum += v;
    }
  }

  if (rawSum <= 0.0)
    throw std::runtime_error("[ptsbe] Zero total branch probability at " +
                             contextFn());
  if (minVal < -1e-3 * std::max(rawSum, 1.0))
    throw std::runtime_error("[ptsbe] Negative branch probability (" +
                             std::to_string(minVal) + ") at " + contextFn());

  std::vector<std::size_t> active;
  active.reserve(probs.size());
  for (std::size_t i = 0; i < probs.size(); ++i) {
    probs[i] = std::clamp(probs[i] / rawSum, 0.0, 1.0);
    if (probs[i] > 0.0)
      active.push_back(i);
  }

  if (active.size() == 1)
    return {SplitBranch{active.front(), draws, 1.0}};

  std::vector<SplitBranch> occupied;
  occupied.reserve(active.size());
  std::size_t remainingDraws = draws;
  double remainingProb = 1.0;

  for (std::size_t idx = 0; idx < active.size() && remainingDraws > 0; ++idx) {
    const std::size_t outcome = active[idx];
    const double p = probs[outcome];
    std::size_t count = 0;
    if (idx + 1 == active.size() || p >= remainingProb) {
      count = remainingDraws;
    } else {
      const double condP = std::clamp(p / remainingProb, 0.0, 1.0);
      std::binomial_distribution<std::size_t> binom(remainingDraws, condP);
      count = binom(rng);
    }
    remainingDraws -= count;
    remainingProb -= p;
    if (count > 0)
      occupied.push_back(SplitBranch{outcome, count, p});
  }
  return occupied;
}

void mergeExecutionResult(cudaq::ExecutionResult &dst,
                          cudaq::ExecutionResult &&src) {
  for (const auto &[bits, count] : src.counts)
    dst.counts[bits] += count;
  // Reserving on every merge would move the earlier data each time.
  dst.sequentialData.insert(dst.sequentialData.end(),
                            std::make_move_iterator(src.sequentialData.begin()),
                            std::make_move_iterator(src.sequentialData.end()));
}

// Leaf identity for cross-tape merging: resolved `(location, op_index)` pairs
// plus mid-circuit measurement and internal reset outcomes (keeping distinct
// post-reset pure states separate even when reset is unmeasured).
struct LeafKey {
  std::vector<std::pair<std::size_t, std::size_t>> krausDecisions;
  std::vector<bool> measurementOutcomes;
  std::vector<bool> resetOutcomes;

  bool operator==(const LeafKey &other) const = default;
};

LeafKey makeLeafKey(const std::vector<cudaq::KrausSelection> &selections,
                    const std::vector<bool> &measurementOutcomes,
                    const std::vector<bool> &resetOutcomes) {
  LeafKey key;
  key.krausDecisions.reserve(selections.size());
  for (const auto &sel : selections)
    key.krausDecisions.emplace_back(sel.circuit_location,
                                    sel.kraus_operator_index);
  key.measurementOutcomes = measurementOutcomes;
  key.resetOutcomes = resetOutcomes;
  return key;
}

struct LeafKeyHash {
  std::size_t operator()(const LeafKey &key) const {
    std::size_t h = 0;
    const auto combine = [&h](std::size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    for (const auto &[loc, opIdx] : key.krausDecisions) {
      combine(std::hash<std::size_t>{}(loc));
      combine(std::hash<std::size_t>{}(opIdx));
    }
    combine(std::hash<std::vector<bool>>{}(key.measurementOutcomes));
    combine(std::hash<std::vector<bool>>{}(key.resetOutcomes));
    return h;
  }
};

struct ResolvedLeaf {
  cudaq::KrausTrajectory trajectory;
  std::vector<bool> resetOutcomes;
  // Probability of each reset outcome, in the order of `resetOutcomes`.
  std::vector<double> resetProbabilities;
  cudaq::ExecutionResult result;
};

struct WalkOutput {
  bool trackShots = false;
  bool immediateReadout = false;
  std::vector<ResolvedLeaf> leaves;
  std::unordered_map<LeafKey, std::size_t, LeafKeyHash> leafMap;
};

struct QueuedGateOp {
  std::size_t traceIdx = 0;
};
struct QueuedNoiseOp {
  std::size_t siteIdx = 0;
  std::size_t krausOpIdx = 0;
};
struct QueuedResetFlipX {
  std::size_t qubit = 0;
};
// Projection of `qubit` onto an outcome whose probability is already known.
struct QueuedProjection {
  std::size_t qubit = 0;
  bool outcome = false;
  double probability = 1.0;
};
using QueuedOp = std::variant<QueuedGateOp, QueuedNoiseOp, QueuedResetFlipX,
                              QueuedProjection>;

struct NoPendingDecision {};
struct PendingResidual {
  std::size_t siteIdx = 0;
  std::size_t krausOpIdx = 0;
};
struct PendingProjection {
  std::size_t qubit = 0;
  bool outcome = false;
  bool isReset = false;
  double probability = 1.0;
};
using PendingDecision =
    std::variant<NoPendingDecision, PendingResidual, PendingProjection>;

// Operator chosen for a residual token: index into the tape's selections,
// the operator, and whether it is an error.
struct ResolvedResidual {
  std::size_t selIdx = 0;
  std::size_t krausOpIdx = 0;
  bool isError = false;
};

// The tape's selections with the residual tokens of a branch resolved.
std::vector<cudaq::KrausSelection>
resolveSelections(std::span<const cudaq::KrausSelection> tapeSelections,
                  std::span<const ResolvedResidual> resolved) {
  std::vector<cudaq::KrausSelection> selections(tapeSelections.begin(),
                                                tapeSelections.end());
  for (const auto &r : resolved) {
    auto &sel = selections[r.selIdx];
    sel.kraus_operator_index = r.krausOpIdx;
    sel.is_residual = false;
    sel.is_error = r.isError;
  }
  return selections;
}

struct WalkNode {
  std::optional<std::size_t> snapshotId;
  std::size_t traceIdx = 0;
  std::size_t targetSubIdx = 0;
  PendingDecision pending = NoPendingDecision{};
  std::size_t draws = 0;
  double weight = 0.0;
  double routeProbability = 1.0;
  std::vector<QueuedOp> queuedOperators;
  std::vector<bool> measurementOutcomes;
  std::vector<double> branchProbabilities;
  std::vector<bool> resetOutcomes;
  std::vector<double> resetProbabilities;
  // Residual tokens resolved so far. The other selections are the tape's, so
  // a split does not copy them.
  std::vector<ResolvedResidual> resolvedResiduals;
};

std::pair<std::size_t, std::size_t>
advancePosition(std::span<const TraceInstruction> trace, std::size_t traceIdx,
                std::size_t targetSubIdx) {
  if (traceIdx < trace.size() &&
      (trace[traceIdx].type == TraceInstructionType::Measurement ||
       trace[traceIdx].type == TraceInstructionType::Reset) &&
      targetSubIdx + 1 < trace[traceIdx].targets.size()) {
    return {traceIdx, targetSubIdx + 1};
  }
  return {traceIdx + 1, 0};
}

template <typename ScalarType>
class TrajectoryWalkerEngine {
public:
  TrajectoryWalkerEngine(nvqir::CircuitSimulatorBase<ScalarType> &simulator,
                         WalkerSimulator &walker, WalkerSnapshots *snapshots,
                         const PTSBatch &batch,
                         std::span<const NoisePoint> noiseSites,
                         std::mt19937_64 &splitRng,
                         std::size_t cacheBudgetBytes)
      : sim_(simulator), walker_(walker), batch_(batch), trace_(batch.trace),
        preparedSites_(
            prepareNoiseSites(batch.trace, noiseSites, kSinglePrecision)),
        measLayout_(buildMeasurementLayout(batch.trace)), splitRng_(splitRng),
        cache_(snapshots, computeStateBytes(numQubits(batch.trace)),
               cacheBudgetBytes) {
    traceToSite_.assign(trace_.size(), kNoIndex);
    for (std::size_t i = 0; i < preparedSites_.size(); ++i)
      traceToSite_[preparedSites_[i].circuitLocation] = i;

    gateTasks_.resize(trace_.size());
    for (std::size_t i = 0; i < trace_.size(); ++i)
      if (trace_[i].type == TraceInstructionType::Gate)
        gateTasks_[i] = convertToSimulatorTask<ScalarType>(trace_[i]);

    // Pre-build 1-qubit unitary-mixture noise tasks so `sim_.applyGate` fuses
    // them with surrounding gates instead of flushing via `applyOperator`.
    unitaryNoiseTasks_.resize(preparedSites_.size());
    for (std::size_t s = 0; s < preparedSites_.size(); ++s) {
      const auto &site = preparedSites_[s];
      if (!site.isUnitaryMixture || site.walkerTargets.size() != 1)
        continue;
      auto &tasks = unitaryNoiseTasks_[s];
      tasks.resize(site.scaledOps.size());
      for (std::size_t k = 0; k < site.scaledOps.size(); ++k) {
        if (site.point->channel.is_identity_op(k))
          continue;
        std::vector<std::complex<ScalarType>> mat;
        mat.reserve(site.scaledOps[k].size());
        for (const auto &entry : site.scaledOps[k])
          mat.emplace_back(static_cast<ScalarType>(entry.real()),
                           static_cast<ScalarType>(entry.imag()));
        tasks[k].emplace("noise", std::move(mat), std::vector<std::size_t>{},
                         site.walkerTargets, std::vector<ScalarType>{});
      }
    }

    const std::size_t nQubits = numQubits(trace_);
    const auto xMat = nvqir::getGateByName<ScalarType>(nvqir::GateName::X);
    resetXTasks_.reserve(nQubits);
    for (std::size_t q = 0; q < nQubits; ++q)
      resetXTasks_.emplace_back("x", xMat, std::vector<std::size_t>{},
                                std::vector<std::size_t>{q},
                                std::vector<ScalarType>{});
  }

  void walkTape(const cudaq::KrausTrajectory &tape, std::size_t draws,
                double weight, WalkOutput &out) {
    if (draws == 0)
      return;

    std::vector<std::size_t> traceToSelection(trace_.size(), kNoIndex);
    for (std::size_t si = 0; si < tape.kraus_selections.size(); ++si) {
      const auto &sel = tape.kraus_selections[si];
      const std::size_t loc = sel.circuit_location;
      if (loc >= trace_.size())
        throw std::runtime_error(
            "[ptsbe] Invalid circuit_location: " + std::to_string(loc) +
            " >= " + std::to_string(trace_.size()));
      const std::size_t siteIdx = traceToSite_[loc];
      if (siteIdx == kNoIndex)
        throw std::runtime_error("[ptsbe] KrausSelection at trace index " +
                                 std::to_string(loc) +
                                 " does not match any noise site.");
      if (traceToSelection[loc] != kNoIndex)
        throw std::runtime_error(
            "[ptsbe] Duplicate KrausSelection at trace index " +
            std::to_string(loc) + ".");
      const auto &site = preparedSites_[siteIdx];
      if (!sel.is_residual && sel.kraus_operator_index >= site.scaledOps.size())
        throw std::runtime_error(
            "[ptsbe] Kraus operator index " +
            std::to_string(sel.kraus_operator_index) + " out of range (" +
            std::to_string(site.scaledOps.size()) + ") at trace index " +
            std::to_string(loc) + ".");
      traceToSelection[loc] = si;
    }
    for (const auto &site : preparedSites_) {
      if (!site.isUnitaryMixture &&
          traceToSelection[site.circuitLocation] == kNoIndex)
        throw std::runtime_error(
            "[ptsbe] Missing KrausSelection for non-unitary noise site at "
            "trace index " +
            std::to_string(site.circuitLocation) + ".");
    }

    WalkNode root;
    root.draws = draws;
    root.weight = weight;
    root.routeProbability = tape.probability;

    std::vector<WalkNode> stack;
    stack.push_back(std::move(root));

    while (!stack.empty()) {
      WalkNode node = std::move(stack.back());
      stack.pop_back();
      walkBranch(std::move(node), tape.kraus_selections, traceToSelection,
                 stack, out);
    }
  }

  cudaq::ExecutionResult
  replayAndSample(const cudaq::KrausTrajectory &trajectory,
                  const ResolvedLeaf &leaf, std::size_t shots) {
    if (shots == 0)
      return {};

    std::vector<std::size_t> traceToSelection(trace_.size(), kNoIndex);
    for (std::size_t si = 0; si < trajectory.kraus_selections.size(); ++si)
      traceToSelection[trajectory.kraus_selections[si].circuit_location] = si;

    std::vector<QueuedOp> queue;
    replayRange(trajectory.kraus_selections, trajectory.measurement_outcomes,
                trajectory.branch_probabilities, leaf.resetOutcomes,
                leaf.resetProbabilities, traceToSelection, trace_.size(), 0,
                queue);
    flushQueue(queue);
    return sampleAndStitchTerminal(trajectory.measurement_outcomes, shots);
  }

private:
  static constexpr bool kSinglePrecision = std::is_same_v<ScalarType, float>;

  static std::size_t computeStateBytes(std::size_t nQubits) {
    if (nQubits >= 60)
      return std::numeric_limits<std::size_t>::max();
    return sizeof(std::complex<ScalarType>) * (std::size_t{1} << nQubits);
  }

  static double projectorZeroFloor() {
    return 4.0 *
           static_cast<double>(std::numeric_limits<ScalarType>::epsilon());
  }

  // A measurement probability is a sum of squared amplitudes, so its rounding
  // error is of the order of epsilon squared.
  static double measurementZeroFloor() {
    const double eps =
        static_cast<double>(std::numeric_limits<ScalarType>::epsilon());
    return eps * eps;
  }

  // On fp32, compute the small values of `raw` again in the eigenbasis of
  // their operator. Returns whether this was done.
  bool refineSmallExpectations(const PreparedNoiseSite &site,
                               std::vector<double> &raw) {
    if (!kSinglePrecision)
      return false;
    const double floor = projectorZeroFloor();
    for (std::size_t i = 0; i < raw.size(); ++i) {
      if (std::abs(raw[i]) > floor)
        continue;
      const auto &basis = (*site.residualEigenbases)[i];
      walker_.applyOperator(basis.toBasis, site.walkerTargets);
      raw[i] = walker_.expectations({basis.spectrum}, site.walkerTargets)[0];
      walker_.applyOperator(basis.fromBasis, site.walkerTargets);
    }
    return true;
  }

  // Apply queued gates and Kraus operators and flush the simulator queue.
  // Raw jump operators (`pbar <= 1e-12`, which can underflow) and scaled
  // non-unitary ops whose cumulative log norm gain exceeds `kMaxLogNormGain`
  // (which can overflow on fp32) normalize inline.
  void flushQueue(std::vector<QueuedOp> &queue) {
    for (const auto &op : queue) {
      if (const auto *gate = std::get_if<QueuedGateOp>(&op)) {
        sim_.applyGate(*gateTasks_[gate->traceIdx]);
      } else if (const auto *noise = std::get_if<QueuedNoiseOp>(&op)) {
        const auto &site = preparedSites_[noise->siteIdx];
        if (site.isUnitaryMixture) {
          if (site.point->channel.is_identity_op(noise->krausOpIdx))
            continue;
          const auto &fused = unitaryNoiseTasks_[noise->siteIdx];
          if (!fused.empty()) {
            sim_.applyGate(*fused[noise->krausOpIdx]);
            continue;
          }
        }
        walker_.applyOperator(site.scaledOps[noise->krausOpIdx],
                              site.walkerTargets);
        if (!site.isUnitaryMixture) {
          logNormGain_ += site.logGain[noise->krausOpIdx];
          stateNeedsNorm_ = true;
          if (site.isRawJump[noise->krausOpIdx] ||
              logNormGain_ >= kMaxLogNormGain) {
            sim_.flushGateQueue();
            walker_.normalize();
            logNormGain_ = 0.0;
            stateNeedsNorm_ = false;
          }
        }
      } else if (const auto *flip = std::get_if<QueuedResetFlipX>(&op)) {
        sim_.applyGate(resetXTasks_[flip->qubit]);
      } else if (const auto *proj = std::get_if<QueuedProjection>(&op)) {
        projectKnownOutcome(proj->qubit, proj->outcome, proj->probability);
      }
    }
    queue.clear();
    sim_.flushGateQueue();
  }

  // Project `qubit` onto `outcome` of known `probability`. The norm stays as
  // it was, and the projector is fused with the gates that follow.
  void projectKnownOutcome(std::size_t qubit, bool outcome,
                           double probability) {
    std::vector<std::complex<double>> projector(4, 0.0);
    projector[outcome ? 3 : 0] = 1.0 / std::sqrt(probability);
    walker_.applyOperator(projector, {qubit});
  }

  void ensureUnitNorm() {
    if (stateNeedsNorm_) {
      walker_.normalize();
      logNormGain_ = 0.0;
      stateNeedsNorm_ = false;
    }
  }

  // Replay instructions `0 .. (stopTraceIdx, stopTargetSubIdx)` inclusive from
  // `|0>` (`stopTraceIdx == trace_.size()` replays the entire trace). The
  // operations are left in `queue`. Each projection uses the probability
  // found during the walk, so it needs no pass over the state and is fused
  // with the gates around it.
  void replayRange(const std::vector<cudaq::KrausSelection> &selections,
                   const std::vector<bool> &measurementOutcomes,
                   const std::vector<double> &measurementProbabilities,
                   const std::vector<bool> &resetOutcomes,
                   const std::vector<double> &resetProbabilities,
                   const std::vector<std::size_t> &traceToSelection,
                   std::size_t stopTraceIdx, std::size_t stopTargetSubIdx,
                   std::vector<QueuedOp> &queue) {
    assert(measurementProbabilities.size() == measurementOutcomes.size());
    assert(resetProbabilities.size() == resetOutcomes.size());
    sim_.setToZeroState();
    logNormGain_ = 0.0;
    stateNeedsNorm_ = false;

    std::size_t mIdx = 0;
    std::size_t rIdx = 0;
    const std::size_t endIdx =
        stopTraceIdx == trace_.size() ? trace_.size() : stopTraceIdx + 1;

    for (std::size_t ti = 0; ti < endIdx; ++ti) {
      const auto &inst = trace_[ti];
      switch (inst.type) {
      case TraceInstructionType::Gate:
        queue.push_back(QueuedGateOp{ti});
        break;

      case TraceInstructionType::Noise: {
        const std::size_t siteIdx = traceToSite_[ti];
        const std::size_t selIdx = traceToSelection[ti];
        if (siteIdx == kNoIndex || selIdx == kNoIndex)
          break;
        const auto &sel = selections[selIdx];
        assert(!sel.is_residual &&
               "replayRange encountered unresolved residual");
        queue.push_back(QueuedNoiseOp{siteIdx, sel.kraus_operator_index});
        break;
      }

      case TraceInstructionType::Measurement: {
        const std::size_t lastT =
            (ti == stopTraceIdx) ? stopTargetSubIdx + 1 : inst.targets.size();
        for (std::size_t t = 0; t < lastT; ++t) {
          if (!measLayout_.isMidCircuit[ti][t])
            continue;
          assert(mIdx < measurementOutcomes.size());
          queue.push_back(QueuedProjection{inst.targets[t],
                                           measurementOutcomes[mIdx],
                                           measurementProbabilities[mIdx]});
          ++mIdx;
        }
        break;
      }

      case TraceInstructionType::Reset: {
        const std::size_t lastT =
            (ti == stopTraceIdx) ? stopTargetSubIdx + 1 : inst.targets.size();
        for (std::size_t t = 0; t < lastT; ++t) {
          assert(rIdx < resetOutcomes.size());
          const bool outcome = resetOutcomes[rIdx];
          queue.push_back(QueuedProjection{inst.targets[t], outcome,
                                           resetProbabilities[rIdx]});
          ++rIdx;
          if (outcome)
            queue.push_back(QueuedResetFlipX{inst.targets[t]});
        }
        break;
      }
      }
    }

    assert(mIdx == measurementOutcomes.size());
    assert(rIdx == resetOutcomes.size());
  }

  cudaq::ExecutionResult
  sampleAndStitchTerminal(const std::vector<bool> &measurementOutcomes,
                          std::size_t shots) {
    if (measLayout_.numMidCircuit == 0) {
      if (batch_.measureQubits.empty())
        return {};
      ensureUnitNorm();
      return sim_.sample(batch_.measureQubits, static_cast<int>(shots),
                         batch_.includeSequentialData);
    }

    std::string baseBits(measLayout_.totalMeasurements, '0');
    assert(measurementOutcomes.size() == measLayout_.numMidCircuit);
    for (std::size_t m = 0; m < measLayout_.numMidCircuit; ++m)
      baseBits[measLayout_.midBitPos[m]] = measurementOutcomes[m] ? '1' : '0';

    if (measLayout_.terminalQubits.empty()) {
      cudaq::ExecutionResult res;
      res.counts[baseBits] = shots;
      if (batch_.includeSequentialData)
        res.sequentialData.assign(shots, baseBits);
      return res;
    }

    ensureUnitNorm();
    auto raw = sim_.sample(measLayout_.terminalQubits, static_cast<int>(shots),
                           batch_.includeSequentialData);
    cudaq::ExecutionResult stitched;
    const auto stitch = [&](std::string_view termBits) {
      std::string full = baseBits;
      for (std::size_t j = 0; j < measLayout_.terminalBitPos.size(); ++j)
        full[measLayout_.terminalBitPos[j]] = termBits[j];
      return full;
    };

    for (const auto &[termBits, count] : raw.counts)
      stitched.counts[stitch(termBits)] += count;

    if (batch_.includeSequentialData) {
      stitched.sequentialData.reserve(raw.sequentialData.size());
      for (const auto &termBits : raw.sequentialData)
        stitched.sequentialData.push_back(stitch(termBits));
    }
    return stitched;
  }

  // Push secondary occupied branches onto `stack` (sharing one unit-norm
  // snapshot when available) and update `node` in place for `occupied.front()`.
  template <typename ConfigureChildFn>
  SplitBranch forkBranches(WalkNode &node, std::size_t ti, std::size_t subIdx,
                           std::span<const SplitBranch> occupied,
                           std::vector<WalkNode> &stack,
                           ConfigureChildFn &&configureChild) {
    std::optional<std::size_t> snapId;
    if (occupied.size() > 1) {
      // Always save unit-norm snapshots so restored siblings start cleanly.
      ensureUnitNorm();
      snapId = cache_.put(occupied.size() - 1);
    }

    const std::size_t parentDraws = node.draws;
    const double parentWeight = node.weight;
    const double parentRouteProb = node.routeProbability;

    for (std::size_t b = occupied.size(); b-- > 1;) {
      const auto &br = occupied[b];
      WalkNode child;
      child.snapshotId = snapId;
      child.traceIdx = ti;
      child.targetSubIdx = subIdx;
      child.draws = br.draws;
      child.weight = parentWeight * (static_cast<double>(br.draws) /
                                     static_cast<double>(parentDraws));
      child.routeProbability = parentRouteProb * br.probability;
      child.measurementOutcomes = node.measurementOutcomes;
      child.branchProbabilities = node.branchProbabilities;
      child.resetOutcomes = node.resetOutcomes;
      child.resetProbabilities = node.resetProbabilities;
      child.resolvedResiduals = node.resolvedResiduals;
      configureChild(child, br);
      stack.push_back(std::move(child));
    }

    const SplitBranch primary = occupied.front();
    node.draws = primary.draws;
    node.weight = parentWeight * (static_cast<double>(primary.draws) /
                                  static_cast<double>(parentDraws));
    node.routeProbability = parentRouteProb * primary.probability;
    return primary;
  }

  void splitZProjection(WalkNode &node, std::size_t ti, std::size_t qi,
                        bool isReset, std::vector<WalkNode> &stack) {
    const std::size_t qubit = trace_[ti].targets[qi];
    flushQueue(node.queuedOperators);
    const auto probs = walker_.expectations(kZProjectors, {qubit});
    const auto occupied =
        splitDraws(probs, node.draws, measurementZeroFloor(), splitRng_, [&] {
          return std::string(isReset ? "reset" : "mid-circuit measurement") +
                 " at trace index " + std::to_string(ti) + " qubit " +
                 std::to_string(qubit);
        });

    const SplitBranch primary =
        forkBranches(node, ti, qi, occupied, stack,
                     [&](WalkNode &child, const SplitBranch &br) {
                       const bool outcome = br.outcome != 0;
                       child.pending = PendingProjection{
                           qubit, outcome, isReset, br.probability};
                       if (isReset) {
                         child.resetOutcomes.push_back(outcome);
                         child.resetProbabilities.push_back(br.probability);
                       } else {
                         child.measurementOutcomes.push_back(outcome);
                         child.branchProbabilities.push_back(br.probability);
                       }
                     });

    const bool outcome = primary.outcome != 0;
    projectKnownOutcome(qubit, outcome, primary.probability);
    if (isReset) {
      if (outcome)
        node.queuedOperators.push_back(QueuedResetFlipX{qubit});
      node.resetOutcomes.push_back(outcome);
      node.resetProbabilities.push_back(primary.probability);
    } else {
      node.measurementOutcomes.push_back(outcome);
      node.branchProbabilities.push_back(primary.probability);
    }
    std::tie(node.traceIdx, node.targetSubIdx) =
        advancePosition(trace_, ti, qi);
  }

  void resumeBranch(WalkNode &node,
                    std::span<const cudaq::KrausSelection> tapeSelections,
                    const std::vector<std::size_t> &traceToSelection) {
    if (std::holds_alternative<NoPendingDecision>(node.pending)) {
      sim_.setToZeroState();
      logNormGain_ = 0.0;
      stateNeedsNorm_ = false;
      return;
    }

    if (node.snapshotId && cache_.restore(*node.snapshotId)) {
      logNormGain_ = 0.0;
      stateNeedsNorm_ = false;
      if (const auto *res = std::get_if<PendingResidual>(&node.pending)) {
        node.queuedOperators.push_back(
            QueuedNoiseOp{res->siteIdx, res->krausOpIdx});
      } else if (const auto *proj =
                     std::get_if<PendingProjection>(&node.pending)) {
        projectKnownOutcome(proj->qubit, proj->outcome, proj->probability);
        if (proj->isReset && proj->outcome)
          node.queuedOperators.push_back(QueuedResetFlipX{proj->qubit});
      }
    } else {
      replayRange(resolveSelections(tapeSelections, node.resolvedResiduals),
                  node.measurementOutcomes, node.branchProbabilities,
                  node.resetOutcomes, node.resetProbabilities, traceToSelection,
                  node.traceIdx, node.targetSubIdx, node.queuedOperators);
    }

    std::tie(node.traceIdx, node.targetSubIdx) =
        advancePosition(trace_, node.traceIdx, node.targetSubIdx);
    node.pending = NoPendingDecision{};
  }

  void finishLeaf(WalkNode &node,
                  std::span<const cudaq::KrausSelection> tapeSelections,
                  WalkOutput &out) {
    cudaq::ExecutionResult sampled;
    if (out.immediateReadout) {
      flushQueue(node.queuedOperators);
      sampled = sampleAndStitchTerminal(node.measurementOutcomes, node.draws);
    }

    auto selections = resolveSelections(tapeSelections, node.resolvedResiduals);
    LeafKey key =
        makeLeafKey(selections, node.measurementOutcomes, node.resetOutcomes);
    if (auto it = out.leafMap.find(key); it != out.leafMap.end()) {
      auto &existing = out.leaves[it->second];
      existing.trajectory.multiplicity += node.draws;
      existing.trajectory.weight += node.weight;
      existing.trajectory.probability = std::min(
          1.0, existing.trajectory.probability + node.routeProbability);
      if (out.trackShots)
        existing.trajectory.num_shots += node.draws;
      if (out.immediateReadout)
        mergeExecutionResult(existing.result, std::move(sampled));
      return;
    }

    ResolvedLeaf leaf;
    leaf.trajectory = cudaq::KrausTrajectory(
        out.leaves.size(), std::move(selections),
        std::min(1.0, node.routeProbability), out.trackShots ? node.draws : 0);
    leaf.trajectory.multiplicity = node.draws;
    leaf.trajectory.weight = node.weight;
    leaf.trajectory.measurement_outcomes = std::move(node.measurementOutcomes);
    leaf.trajectory.branch_probabilities = std::move(node.branchProbabilities);
    leaf.resetOutcomes = std::move(node.resetOutcomes);
    leaf.resetProbabilities = std::move(node.resetProbabilities);
    if (out.immediateReadout)
      leaf.result = std::move(sampled);

    out.leafMap.emplace(std::move(key), out.leaves.size());
    out.leaves.push_back(std::move(leaf));
  }

  void walkBranch(WalkNode node,
                  std::span<const cudaq::KrausSelection> tapeSelections,
                  const std::vector<std::size_t> &traceToSelection,
                  std::vector<WalkNode> &stack, WalkOutput &out) {
    resumeBranch(node, tapeSelections, traceToSelection);

    while (node.traceIdx < trace_.size()) {
      const std::size_t ti = node.traceIdx;
      const auto &inst = trace_[ti];

      switch (inst.type) {
      case TraceInstructionType::Gate:
        node.queuedOperators.push_back(QueuedGateOp{ti});
        ++node.traceIdx;
        node.targetSubIdx = 0;
        break;

      case TraceInstructionType::Noise: {
        const std::size_t siteIdx = traceToSite_[ti];
        const std::size_t selIdx = traceToSelection[ti];
        if (siteIdx == kNoIndex || selIdx == kNoIndex) {
          ++node.traceIdx;
          node.targetSubIdx = 0;
          break;
        }

        // Each site is visited once on a branch, so the tape's selection is
        // still the one to read here.
        const auto &sel = tapeSelections[selIdx];
        if (!sel.is_residual) {
          node.queuedOperators.push_back(
              QueuedNoiseOp{siteIdx, sel.kraus_operator_index});
          ++node.traceIdx;
          node.targetSubIdx = 0;
          break;
        }

        flushQueue(node.queuedOperators);
        const auto &site = preparedSites_[siteIdx];
        if (site.residualPovm.empty())
          throw std::runtime_error("[ptsbe] Residual token at trace index " +
                                   std::to_string(ti) +
                                   " has no residual POVM operators.");
        auto raw = walker_.expectations(site.residualPovm, site.walkerTargets);
        // A diagonal operator gives a sum of squared amplitudes, as a
        // measurement does.
        const bool accurate =
            site.residualIsDiagonal || refineSmallExpectations(site, raw);
        const double zeroFloor =
            accurate ? measurementZeroFloor() : projectorZeroFloor();
        const auto occupied =
            splitDraws(raw, node.draws, zeroFloor, splitRng_, [&] {
              return "residual site at trace index " + std::to_string(ti);
            });

        const auto resolvedAs = [&](std::size_t outcome) {
          return ResolvedResidual{selIdx, outcome,
                                  !site.point->channel.is_identity_op(outcome)};
        };
        const SplitBranch primary = forkBranches(
            node, ti, 0, occupied, stack,
            [&](WalkNode &child, const SplitBranch &br) {
              child.pending = PendingResidual{siteIdx, br.outcome};
              child.resolvedResiduals.push_back(resolvedAs(br.outcome));
            });

        node.resolvedResiduals.push_back(resolvedAs(primary.outcome));
        node.queuedOperators.push_back(QueuedNoiseOp{siteIdx, primary.outcome});
        ++node.traceIdx;
        node.targetSubIdx = 0;
        break;
      }

      case TraceInstructionType::Measurement: {
        const std::size_t qi = node.targetSubIdx;
        if (qi >= inst.targets.size()) {
          ++node.traceIdx;
          node.targetSubIdx = 0;
          break;
        }
        if (!measLayout_.isMidCircuit[ti][qi]) {
          std::tie(node.traceIdx, node.targetSubIdx) =
              advancePosition(trace_, ti, qi);
          break;
        }
        splitZProjection(node, ti, qi, /*isReset=*/false, stack);
        break;
      }

      case TraceInstructionType::Reset: {
        const std::size_t qi = node.targetSubIdx;
        if (qi >= inst.targets.size()) {
          ++node.traceIdx;
          node.targetSubIdx = 0;
          break;
        }
        splitZProjection(node, ti, qi, /*isReset=*/true, stack);
        break;
      }
      }
    }

    finishLeaf(node, tapeSelections, out);
  }

  nvqir::CircuitSimulatorBase<ScalarType> &sim_;
  WalkerSimulator &walker_;
  const PTSBatch &batch_;
  std::span<const TraceInstruction> trace_;
  std::vector<PreparedNoiseSite> preparedSites_;
  std::vector<std::size_t> traceToSite_;
  std::vector<std::optional<GateTask<ScalarType>>> gateTasks_;
  std::vector<std::vector<std::optional<GateTask<ScalarType>>>>
      unitaryNoiseTasks_;
  std::vector<GateTask<ScalarType>> resetXTasks_;
  MeasurementLayout measLayout_;
  std::mt19937_64 &splitRng_;
  BranchSnapshotCache cache_;
  double logNormGain_ = 0.0;
  bool stateNeedsNorm_ = false;
};

template <typename ScalarType>
std::vector<cudaq::sample_result>
runWalkerTyped(nvqir::CircuitSimulatorBase<ScalarType> &simulator,
               WalkerSimulator &walker, WalkerSnapshots *snapshots,
               PTSBatch &batch, std::span<const NoisePoint> noiseSites,
               std::size_t shots, const PTSBEOptions &options,
               ReadoutMode requestedMode, std::size_t cacheBudgetBytes) {
  std::mt19937_64 splitRng(makeSplitSeed());
  TrajectoryWalkerEngine<ScalarType> engine(simulator, walker, snapshots, batch,
                                            noiseSites, splitRng,
                                            cacheBudgetBytes);

  const bool isProportional = options.shot_allocation.type ==
                              ShotAllocationStrategy::Type::PROPORTIONAL;
  const bool immediateReadout =
      isProportional && requestedMode == ReadoutMode::Immediate;

  WalkOutput out;
  out.trackShots = isProportional;
  out.immediateReadout = immediateReadout;

  // A trajectory with zero weight cannot occur, so it is not walked. When no
  // trajectory has a weight, the weights are unset and all are walked.
  const bool hasWeights = std::ranges::any_of(
      batch.trajectories, [](const auto &tape) { return tape.weight > 0.0; });
  const auto cannotOccur = [&](const cudaq::KrausTrajectory &tape) {
    return hasWeights && tape.weight <= 0.0;
  };

  double totalInputWeight = 0.0;
  for (const auto &tape : batch.trajectories) {
    if (cannotOccur(tape))
      continue;
    totalInputWeight +=
        tape.weight > 0.0
            ? tape.weight
            : static_cast<double>(std::max<std::size_t>(
                  1, isProportional ? tape.num_shots : tape.multiplicity));
  }

  if (isProportional) {
    for (const auto &tape : batch.trajectories) {
      if (tape.num_shots == 0 || cannotOccur(tape))
        continue;
      const double weight =
          tape.weight > 0.0 ? tape.weight : static_cast<double>(tape.num_shots);
      engine.walkTape(tape, tape.num_shots, weight, out);
    }
  } else {
    // Non-proportional allocation (UNIFORM / biased) needs all merged leaves
    // before allocating shots, so walk first and replay afterwards.
    // `max_trajectories` does not limit the draws of the walk.
    const std::size_t targetDraws = shots;
    for (const auto &tape : batch.trajectories) {
      if (cannotOccur(tape))
        continue;
      const double weight =
          noiseSites.empty() ? 1.0 : (tape.weight > 0.0 ? tape.weight : 1.0);
      const double frac =
          totalInputWeight > 0.0
              ? weight / totalInputWeight
              : 1.0 / static_cast<double>(batch.trajectories.size());
      const std::size_t weightedDraws = std::max<std::size_t>(
          1, static_cast<std::size_t>(
                 std::llround(static_cast<double>(targetDraws) * frac)));
      const std::size_t draws =
          noiseSites.empty() ? std::max<std::size_t>(1, targetDraws)
                             : std::max(tape.multiplicity, weightedDraws);
      engine.walkTape(tape, draws, weight, out);
    }
  }

  // The trajectories move out of the leaves; the replay reads them from here.
  std::vector<cudaq::KrausTrajectory> resolvedTrajectories;
  resolvedTrajectories.reserve(out.leaves.size());
  for (std::size_t i = 0; i < out.leaves.size(); ++i) {
    out.leaves[i].trajectory.trajectory_id = i;
    resolvedTrajectories.push_back(std::move(out.leaves[i].trajectory));
  }

  if (totalInputWeight > 0.0) {
    for (auto &traj : resolvedTrajectories)
      traj.estimated_probability = traj.weight / totalInputWeight;
  } else {
    setEstimatedProbabilities(resolvedTrajectories);
  }

  if (!isProportional && !resolvedTrajectories.empty() && shots > 0)
    allocateShots(resolvedTrajectories, shots, options.shot_allocation);

  std::vector<cudaq::sample_result> results;
  results.reserve(out.leaves.size());

  if (immediateReadout) {
    for (std::size_t i = 0; i < out.leaves.size(); ++i) {
      if (resolvedTrajectories[i].num_shots == 0) {
        results.push_back(cudaq::sample_result{
            cudaq::ExecutionResult{cudaq::CountsDictionary{}}});
      } else {
        results.push_back(
            cudaq::sample_result{std::move(out.leaves[i].result)});
      }
    }
  } else {
    for (std::size_t i = 0; i < out.leaves.size(); ++i) {
      const std::size_t leafShots = resolvedTrajectories[i].num_shots;
      if (leafShots == 0) {
        results.push_back(cudaq::sample_result{
            cudaq::ExecutionResult{cudaq::CountsDictionary{}}});
        continue;
      }
      results.push_back(cudaq::sample_result{engine.replayAndSample(
          resolvedTrajectories[i], out.leaves[i], leafShots)});
    }
  }

  batch.trajectories = std::move(resolvedTrajectories);
  return results;
}

template <typename ScalarType>
std::vector<cudaq::sample_result>
sampleWithWalkerTyped(nvqir::CircuitSimulatorBase<ScalarType> &simulator,
                      WalkerSimulator &walker, WalkerSnapshots *snapshots,
                      const PTSBatch &batch,
                      std::span<const NoisePoint> noiseSites,
                      ReadoutMode requestedMode, std::size_t cacheBudgetBytes) {
  std::mt19937_64 splitRng(makeSplitSeed());
  TrajectoryWalkerEngine<ScalarType> engine(simulator, walker, snapshots, batch,
                                            noiseSites, splitRng,
                                            cacheBudgetBytes);
  const bool immediateReadout = requestedMode == ReadoutMode::Immediate;

  std::vector<cudaq::sample_result> results;
  results.reserve(batch.trajectories.size());

  for (const auto &tape : batch.trajectories) {
    if (tape.num_shots == 0) {
      results.push_back(cudaq::sample_result{
          cudaq::ExecutionResult{cudaq::CountsDictionary{}}});
      continue;
    }

    WalkOutput out;
    out.trackShots = true;
    out.immediateReadout = immediateReadout;
    const double weight =
        tape.weight > 0.0 ? tape.weight : static_cast<double>(tape.num_shots);
    engine.walkTape(tape, tape.num_shots, weight, out);

    cudaq::ExecutionResult combined;
    if (immediateReadout) {
      for (auto &leaf : out.leaves)
        mergeExecutionResult(combined, std::move(leaf.result));
    } else {
      for (const auto &leaf : out.leaves) {
        if (leaf.trajectory.num_shots == 0)
          continue;
        mergeExecutionResult(combined,
                             engine.replayAndSample(leaf.trajectory, leaf,
                                                    leaf.trajectory.num_shots));
      }
    }
    results.push_back(cudaq::sample_result{std::move(combined)});
  }

  return results;
}

template <typename Fn>
std::vector<cudaq::sample_result>
withWalkerSimulator(const char *caller, const PTSBatch &batch,
                    std::size_t activeShots, Fn &&fn) {
  if (!cudaq::getExecutionContext())
    throw std::runtime_error(std::string(caller) +
                             " requires ExecutionContext to be set.");

  const ReadoutMode requestedMode = getReadoutMode();
  const std::size_t cacheBudgetBytes = getSnapshotCacheBudgetBytes();

  auto *baseSim = nvqir::getCircuitSimulatorInternal();
  auto &walker = getWalkerSimulator(*baseSim);

  if (!batch.qubitBatchOptions.proportional)
    throw std::runtime_error(
        "Non-proportional PTSBE sampling is not supported on this target.");

  if (batch.trajectories.empty() || activeShots == 0)
    return {};

  const std::size_t nQubits = numQubits(batch.trace);
  if (nQubits > 0)
    baseSim->allocateQubits(nQubits);

  auto *snapshots = getWalkerSnapshots(*baseSim);

  if (baseSim->isSinglePrecision()) {
    auto *sim = dynamic_cast<nvqir::CircuitSimulatorBase<float> *>(baseSim);
    if (!sim)
      throw std::runtime_error(
          "Failed to cast simulator to CircuitSimulatorBase<float>");
    return fn(*sim, walker, snapshots, requestedMode, cacheBudgetBytes);
  }
  auto *sim = dynamic_cast<nvqir::CircuitSimulatorBase<double> *>(baseSim);
  if (!sim)
    throw std::runtime_error(
        "Failed to cast simulator to CircuitSimulatorBase<double>");
  return fn(*sim, walker, snapshots, requestedMode, cacheBudgetBytes);
}

} // namespace

std::vector<cudaq::sample_result>
runTrajectoryWalker(PTSBatch &batch, std::size_t shots,
                    const PTSBEOptions &options) {
  ScopedTraceWithContext("ptsbe::runTrajectoryWalker",
                         batch.trajectories.size(), shots);
  cudaq::info("[ptsbe] Dispatching to trajectory walker ({} input tapes, {} "
              "shots)",
              batch.trajectories.size(), shots);
  auto results = withWalkerSimulator(
      "runTrajectoryWalker", batch, shots,
      [&](auto &sim, WalkerSimulator &walker, WalkerSnapshots *snapshots,
          ReadoutMode mode, std::size_t cacheBytes) {
        // `buildPTSBatchFromTrace` already persisted any remixed channel from
        // `options.kraus_remixing` into `batch.trace`. Extract without remixing
        // so the walker decomposes the exact Kraus operators sampled into the
        // batch.
        const auto noiseResult = extractNoiseSites(batch.trace);
        return runWalkerTyped(sim, walker, snapshots, batch,
                              noiseResult.noise_sites, shots, options, mode,
                              cacheBytes);
      });
  if (results.empty())
    batch.trajectories.clear();
  return results;
}

std::vector<cudaq::sample_result> samplePTSBEWithWalker(const PTSBatch &batch) {
  ScopedTraceWithContext("ptsbe::samplePTSBEWithWalker",
                         batch.trajectories.size(), batch.totalShots());
  return withWalkerSimulator(
      "samplePTSBEWithWalker", batch, batch.totalShots(),
      [&](auto &sim, WalkerSimulator &walker, WalkerSnapshots *snapshots,
          ReadoutMode mode, std::size_t cacheBytes) {
        const auto noiseResult = extractNoiseSites(batch.trace);
        return sampleWithWalkerTyped(sim, walker, snapshots, batch,
                                     noiseResult.noise_sites, mode, cacheBytes);
      });
}

} // namespace cudaq::ptsbe::detail
