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
class discrete_distribution {
public:
  /// Throws std::invalid_argument unless support is sorted without repeats,
  /// with one probability per entry.
  discrete_distribution(const std::vector<std::size_t> &support,
                        const std::vector<double> &probabilities);

  const std::vector<std::size_t> &get_support() const { return support; }
  const std::vector<double> &get_probabilities() const { return probabilities; }

  /// Whether each probability is in [0, 1] and they sum to at most 1.
  bool check_legal() const;

private:
  std::vector<std::size_t> support;
  std::vector<double> probabilities;
};

/// Independent groups over outcomes 0 .. support_size - 1.
class probability_distribution {
public:
  /// Throws std::invalid_argument unless every outcome is in exactly one
  /// group.
  probability_distribution(std::size_t support_size,
                           const std::vector<discrete_distribution> &groups);

  std::size_t get_support_size() const { return support_size; }
  const std::vector<discrete_distribution> &get_groups() const {
    return groups;
  }

  /// Whether each group is valid.
  bool check_legal() const {
    for (auto &group : groups)
      if (!group.check_legal())
        return false;
    return true;
  }

private:
  std::size_t support_size;
  std::vector<discrete_distribution> groups;
};

/// A Pauli error on each of some wires, occurring together.
using elementary_fault = std::vector<std::pair<wire_id, pauli>>;

/// General stochastic Pauli noise: elementary faults, with a distribution over
/// which occur.
class stochastic_pauli_noise {
public:
  /// Throws std::invalid_argument unless the distribution's support size is
  /// the number of faults.
  stochastic_pauli_noise(const std::vector<elementary_fault> &faults,
                         const probability_distribution &distribution);
  virtual ~stochastic_pauli_noise() = default;

  /// The elementary faults; fault i is outcome i of the distribution.
  const std::vector<elementary_fault> &get_faults() const & { return faults; }
  /// Which faults occur, and with what probability.
  const probability_distribution &get_distribution() const & {
    return distribution;
  }

  // On a temporary, such as noise()'s result, these return by value (moved
  // out), so a reference bound to the result does not dangle.

  std::vector<elementary_fault> get_faults() && { return std::move(faults); }
  probability_distribution get_distribution() && {
    return std::move(distribution);
  }

  /// Whether the distribution is valid.
  virtual bool check_legal() const { return distribution.check_legal(); }

private:
  std::vector<elementary_fault> faults;
  probability_distribution distribution;
};

/// Stochastic Pauli noise on the wires of a gadget's realization.
class gadget_noise : public stochastic_pauli_noise {
public:
  /// Throws std::invalid_argument unless target is set and each fault names
  /// wires of its realization.
  gadget_noise(const std::shared_ptr<gadget> &target,
               const std::vector<elementary_fault> &faults,
               const probability_distribution &distribution);

  const gadget &get_target() const { return *target; }

  /// Whether faults on classical wires are X, and the distribution is valid.
  bool check_legal() const override;

private:
  std::shared_ptr<gadget> target;
};

/// Stochastic Pauli noise on the wires of a physical instruction's action,
/// applied at each call to it.
class physical_instruction_noise : public stochastic_pauli_noise {
public:
  physical_instruction_noise(const std::string &target,
                             const std::vector<elementary_fault> &faults,
                             const probability_distribution &distribution)
      : stochastic_pauli_noise(faults, distribution), target(target) {}

  /// The name of the instruction.
  const std::string &get_target() const { return target; }

private:
  std::string target;
};

/// Noise on circuits of type CircuitType.
template <typename CircuitType>
class noise_model {
public:
  virtual ~noise_model() = default;
  virtual stochastic_pauli_noise noise(const CircuitType &circuit) const = 0;
};

/// Noise per instruction, applied at every call to it, independently between
/// calls. Unlisted instructions are noiseless.
class instruction_set_noise_model : public noise_model<instruction_circuit> {
public:
  /// Throws std::invalid_argument unless instruction_set is set, each noise
  /// targets a distinct instruction of it, and its faults name only that
  /// instruction's boundary wires.
  instruction_set_noise_model(
      const std::shared_ptr<physical_instruction_set> &instruction_set,
      const std::vector<physical_instruction_noise> &noise);

  /// Each call's instruction noise, on the call's wires: a fault on an
  /// instruction's port lands on the wire bound to that port. Throws
  /// std::invalid_argument if circuit does not use instruction_set.
  stochastic_pauli_noise
  noise(const instruction_circuit &circuit) const override;

  /// Whether faults on classical ports are X, and each distribution is valid.
  bool check_legal() const;

private:
  /// A boundary wire of an instruction: one of its wires lists, and an index.
  using port = std::pair<std::vector<wire_id> wires::*, std::size_t>;
  /// An instruction's noise, with each fault's wires resolved to ports.
  struct port_noise {
    std::vector<std::vector<std::pair<port, pauli>>> faults;
    probability_distribution distribution;
  };

  std::shared_ptr<physical_instruction_set> instruction_set;
  /// By instruction name.
  std::unordered_map<std::string, port_noise> instruction_noise;
};

} // namespace v0
} // namespace cudaq::gadgets
