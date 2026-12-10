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
  DiscreteDistribution(const std::vector<std::size_t> &support,
                       const std::vector<double> &probabilities);

  const std::vector<std::size_t> &getSupport() const { return support; }
  const std::vector<double> &getProbabilities() const { return probabilities; }

  /// Whether each probability is in [0, 1] and they sum to at most 1.
  bool validate() const;

private:
  std::vector<std::size_t> support;
  std::vector<double> probabilities;
};

/// Independent groups over outcomes 0 .. supportSize - 1.
class ProbabilityDistribution {
public:
  /// Throws std::invalid_argument unless every outcome is in exactly one
  /// group.
  ProbabilityDistribution(std::size_t supportSize,
                          const std::vector<DiscreteDistribution> &groups);

  std::size_t getSupportSize() const { return supportSize; }
  const std::vector<DiscreteDistribution> &getGroups() const { return groups; }

  /// Whether each group is valid.
  bool validate() const {
    for (auto &group : groups)
      if (!group.validate())
        return false;
    return true;
  }

private:
  std::size_t supportSize;
  std::vector<DiscreteDistribution> groups;
};

/// A Pauli error on each of some wires, occurring together.
using ElementaryFault = std::vector<std::pair<WireId, Pauli>>;

/// General stochastic Pauli noise: elementary faults, with a distribution over
/// which occur.
class StochasticPauliNoise {
public:
  /// Throws std::invalid_argument unless the distribution's support size is
  /// the number of faults.
  StochasticPauliNoise(const std::vector<ElementaryFault> &faults,
                       const ProbabilityDistribution &distribution);
  virtual ~StochasticPauliNoise() = default;

  /// The elementary faults; fault i is outcome i of the distribution.
  const std::vector<ElementaryFault> &getFaults() const & { return faults; }
  /// Which faults occur, and with what probability.
  const ProbabilityDistribution &getDistribution() const & {
    return distribution;
  }

  // On a temporary, such as noise()'s result, these return by value (moved
  // out), so a reference bound to the result does not dangle.

  std::vector<ElementaryFault> getFaults() && { return std::move(faults); }
  ProbabilityDistribution getDistribution() && {
    return std::move(distribution);
  }

  /// Whether the distribution is valid.
  virtual bool validate() const { return distribution.validate(); }

private:
  std::vector<ElementaryFault> faults;
  ProbabilityDistribution distribution;
};

/// Stochastic Pauli noise on the wires of a gadget's realization.
class GadgetNoise : public StochasticPauliNoise {
public:
  /// Throws std::invalid_argument unless target is set and each fault names
  /// wires of its realization.
  GadgetNoise(const std::shared_ptr<Gadget> &target,
              const std::vector<ElementaryFault> &faults,
              const ProbabilityDistribution &distribution);

  const Gadget &getTarget() const { return *target; }

  /// Whether faults on classical wires are X, and the distribution is valid.
  bool validate() const override;

private:
  std::shared_ptr<Gadget> target;
};

/// Stochastic Pauli noise on the wires of a physical instruction's action,
/// applied at each call to it.
class PhysicalInstructionNoise : public StochasticPauliNoise {
public:
  PhysicalInstructionNoise(const std::string &target,
                           const std::vector<ElementaryFault> &faults,
                           const ProbabilityDistribution &distribution)
      : StochasticPauliNoise(faults, distribution), target(target) {}

  /// The name of the instruction.
  const std::string &getTarget() const { return target; }

private:
  std::string target;
};

/// Noise on circuits of type CircuitType.
template <typename CircuitType>
class NoiseModel {
public:
  virtual ~NoiseModel() = default;
  virtual StochasticPauliNoise noise(const CircuitType &circuit) const = 0;
};

/// Noise per instruction, applied at every call to it, independently between
/// calls. Unlisted instructions are noiseless.
class InstructionSetNoiseModel : public NoiseModel<InstructionCircuit> {
public:
  /// Throws std::invalid_argument unless instructionSet is set, each noise
  /// targets a distinct instruction of it, and its faults name only that
  /// instruction's boundary wires.
  InstructionSetNoiseModel(
      const std::shared_ptr<PhysicalInstructionSet> &instructionSet,
      const std::vector<PhysicalInstructionNoise> &noise);

  /// Each call's instruction noise, on the call's wires: a fault on an
  /// instruction's port lands on the wire bound to that port. Throws
  /// std::invalid_argument if circuit does not use instructionSet.
  StochasticPauliNoise noise(const InstructionCircuit &circuit) const override;

  /// Whether faults on classical ports are X, and each distribution is valid.
  bool validate() const;

private:
  /// A boundary wire of an instruction: one of its Wires lists, and an index.
  using Port = std::pair<std::vector<WireId> Wires::*, std::size_t>;
  /// An instruction's noise, with each fault's wires resolved to ports.
  struct PortNoise {
    std::vector<std::vector<std::pair<Port, Pauli>>> faults;
    ProbabilityDistribution distribution;
  };

  std::shared_ptr<PhysicalInstructionSet> instructionSet;
  /// By instruction name.
  std::unordered_map<std::string, PortNoise> instructionNoise;
};

} // namespace v0
} // namespace cudaq::gadgets
