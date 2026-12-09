/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/circuit/Instructions.h"
#include "cudaq/gadgets/gadget/Gadget.h"
#include <unordered_map>

namespace cudaq::gadgets {
inline namespace v0 {

/// At most one outcome in support occurs, support[i] with probabilities[i].
class DiscreteDistribution {
public:
  /// Throws std::invalid_argument unless support is sorted without repeats,
  /// with one probability per entry.
  DiscreteDistribution(std::vector<std::size_t> support,
                       std::vector<double> probabilities);

  std::vector<std::size_t> &get_support() { return support; }
  std::vector<double> &get_probabilities() { return probabilities; }

  /// Whether each probability is in [0, 1] and they sum to at most 1.
  bool validate();

private:
  std::vector<std::size_t> support;
  std::vector<double> probabilities;
};

/// Independent groups over outcomes 0 .. support_size - 1.
class ProbabilityDistribution {
public:
  /// Throws std::invalid_argument unless every outcome is in exactly one
  /// group.
  ProbabilityDistribution(std::size_t support_size,
                          std::vector<DiscreteDistribution> groups);

  std::size_t get_support_size() { return support_size; }
  std::vector<DiscreteDistribution> &get_groups() { return groups; }

  /// Whether each group is valid.
  bool validate() {
    for (DiscreteDistribution &group : groups)
      if (!group.validate())
        return false;
    return true;
  }

private:
  std::size_t support_size;
  std::vector<DiscreteDistribution> groups;
};

/// A Pauli error on each of some wires, occurring together.
using ElementaryFault = std::vector<std::pair<WireId, Pauli>>;

/// General stochastic Pauli noise: elementary faults, with a distribution over
/// which occur.
class StochasticPauliNoise {
public:
  /// Throws std::invalid_argument unless the distribution's support is the
  /// faults.
  StochasticPauliNoise(std::vector<ElementaryFault> faults,
                       ProbabilityDistribution distribution);
  virtual ~StochasticPauliNoise() = default;

  std::vector<ElementaryFault> &get_faults() { return faults; }
  ProbabilityDistribution &get_distribution() { return distribution; }

  /// Whether the distribution is valid.
  virtual bool validate() { return distribution.validate(); }

private:
  std::vector<ElementaryFault> faults;
  ProbabilityDistribution distribution;
};

/// Stochastic Pauli noise on the wires of a gadget's realization.
class GadgetNoise : public StochasticPauliNoise {
public:
  /// Throws std::invalid_argument unless each fault names wires of the
  /// target's realization.
  GadgetNoise(std::shared_ptr<Gadget> target,
              std::vector<ElementaryFault> faults,
              ProbabilityDistribution distribution);

  Gadget &get_target() { return *target; }

  /// Whether faults on classical wires are X, and the distribution is valid.
  bool validate() override;

private:
  std::shared_ptr<Gadget> target;
};

/// Stochastic Pauli noise on the wires of a physical instruction's action,
/// applied at each call to it.
class PhysicalInstructionNoise : public StochasticPauliNoise {
public:
  PhysicalInstructionNoise(std::string target,
                           std::vector<ElementaryFault> faults,
                           ProbabilityDistribution distribution)
      : StochasticPauliNoise(std::move(faults), std::move(distribution)),
        target(std::move(target)) {}

  /// The name of the instruction.
  std::string &get_target() { return target; }

private:
  std::string target;
};

class NoiseModel {
public:
  virtual ~NoiseModel() = default;
  virtual StochasticPauliNoise noise(InstructionCircuit &circuit) = 0;
};

/// Noise per instruction, applied at every call to it, independently between
/// calls. Unlisted instructions are noiseless.
class InstructionSetNoiseModel : public NoiseModel {
public:
  /// Throws std::invalid_argument unless each noise targets a distinct
  /// instruction of instruction_set, and its faults name only that
  /// instruction's boundary wires.
  InstructionSetNoiseModel(
      std::shared_ptr<PhysicalInstructionSet> instruction_set,
      std::vector<PhysicalInstructionNoise> noise);

  /// Each call's instruction noise, on the call's wires: a fault on an
  /// instruction's port lands on the wire bound to that port. Throws
  /// std::invalid_argument if circuit does not use instruction_set.
  StochasticPauliNoise noise(InstructionCircuit &circuit) override;

  /// Whether faults on classical ports are X, and each distribution is valid.
  bool validate();

private:
  /// A boundary wire of an instruction: one of its Wires lists, and an index.
  using Port = std::pair<std::vector<WireId> Wires::*, std::size_t>;
  /// An instruction's noise, with each fault's wires resolved to ports.
  struct PortNoise {
    std::vector<std::vector<std::pair<Port, Pauli>>> faults;
    ProbabilityDistribution distribution;
  };

  std::shared_ptr<PhysicalInstructionSet> instruction_set;
  /// By instruction name.
  std::unordered_map<std::string, PortNoise> instruction_noise;
};

} // namespace v0
} // namespace cudaq::gadgets
