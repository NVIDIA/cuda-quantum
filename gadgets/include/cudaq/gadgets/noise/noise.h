/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/circuit/instructions.h"
#include "cudaq/gadgets/gadget/gadget.h"

#include <unordered_map>

namespace cudaq::gadgets {
inline namespace v0 {

/// At most one outcome in support occurs, support[i] with probabilities[i].
struct DiscreteDistribution {
  /// Throws std::invalid_argument unless support is sorted without repeats,
  /// with one probability per entry, non-negative and summing to at most 1.
  DiscreteDistribution(std::vector<std::size_t> support,
                       std::vector<double> probabilities);

  const std::vector<std::size_t> &get_support() const { return support; }
  const std::vector<double> &get_probabilities() const { return probabilities; }

private:
  std::vector<std::size_t> support;
  std::vector<double> probabilities;
};

/// Independent groups over outcomes 0 .. support_size - 1.
struct ProbabilityDistribution {
  /// Throws std::invalid_argument unless every outcome is in exactly one
  /// group.
  ProbabilityDistribution(std::size_t support_size,
                          std::vector<DiscreteDistribution> groups);

  std::size_t get_support_size() const { return support_size; }
  const std::vector<DiscreteDistribution> &get_groups() const { return groups; }

private:
  std::size_t support_size;
  std::vector<DiscreteDistribution> groups;
};

/// A Pauli error on each of some wires, occurring together.
using ElementaryFault = std::vector<std::pair<WireId, Pauli>>;

/// General stochastic Pauli noise: elementary faults, with a distribution over
/// which occur.
struct StochasticPauliNoise {
  /// Throws std::invalid_argument unless the distribution's support is the
  /// faults.
  StochasticPauliNoise(std::vector<ElementaryFault> faults,
                       ProbabilityDistribution distribution);

  const std::vector<ElementaryFault> &get_faults() const { return faults; }
  const ProbabilityDistribution &get_distribution() const {
    return distribution;
  }

private:
  std::vector<ElementaryFault> faults;
  ProbabilityDistribution distribution;
};

/// Stochastic Pauli noise on the wires of a gadget's realization.
struct GadgetNoise : StochasticPauliNoise {
  /// Throws std::invalid_argument unless each fault names wires of the
  /// target's realization.
  GadgetNoise(const Gadget &target, std::vector<ElementaryFault> faults,
              ProbabilityDistribution distribution);

  const Gadget &get_target() const { return *target; }

private:
  const Gadget *target;
};

/// Stochastic Pauli noise on the wires of a physical instruction's action,
/// applied at each call to it.
struct PhysicalInstructionNoise : StochasticPauliNoise {
  PhysicalInstructionNoise(std::string target,
                           std::vector<ElementaryFault> faults,
                           ProbabilityDistribution distribution)
      : StochasticPauliNoise(std::move(faults), std::move(distribution)),
        target(std::move(target)) {}

  /// The name of the instruction.
  const std::string &get_target() const { return target; }

private:
  std::string target;
};

struct NoiseModel {
  virtual ~NoiseModel() = default;
  virtual StochasticPauliNoise
  noise(const InstructionCircuit &circuit) const = 0;
};

/// Noise per instruction, applied at every call to it, independently between
/// calls. Unlisted instructions are noiseless.
struct InstructionSetNoiseModel : NoiseModel {
  /// Throws std::invalid_argument unless each noise targets a distinct
  /// instruction of instruction_set, and its faults name only that
  /// instruction's boundary wires.
  InstructionSetNoiseModel(const PhysicalInstructionSet &instruction_set,
                           std::vector<PhysicalInstructionNoise> noise);

  /// Each call's instruction noise, on the call's wires: a fault on an
  /// instruction's port lands on the wire bound to that port. Throws
  /// std::invalid_argument if circuit does not use instruction_set.
  StochasticPauliNoise noise(const InstructionCircuit &circuit) const override;

private:
  const PhysicalInstructionSet *instruction_set;
  /// By instruction index.
  std::unordered_map<std::size_t, PhysicalInstructionNoise> instruction_noise;
};

} // namespace v0
} // namespace cudaq::gadgets
