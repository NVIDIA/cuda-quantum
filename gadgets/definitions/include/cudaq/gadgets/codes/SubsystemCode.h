/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/
#pragma once

#include "cudaq/gadgets/Utils.h"
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace cudaq::gadgets {
inline namespace v0 {

/// A type alias for a pair of SparsePauliStrings:
/// Representatives of X and Z for one qubit.
using PauliPair = std::pair<SparsePauliString, SparsePauliString>;

/// A subsystem code: k logical qubits and k' gauge qubits (unused logical
/// qubits) encoded in n physical qubits.
class SubsystemCode {
public:
  /// Throws std::invalid_argument unless:
  /// - independent indexes generators, without repeats;
  /// - every Pauli acts on qubits below numQubits;
  /// - r + k + k' = n, for r independent generators.
  SubsystemCode(const std::string &name, std::size_t numQubits,
                const std::vector<SparsePauliString> &generators,
                const std::vector<std::size_t> &independent,
                const std::vector<PauliPair> &logicals,
                const std::vector<PauliPair> &gauges);

  /// As above, with every generator independent.
  SubsystemCode(const std::string &name, std::size_t numQubits,
                const std::vector<SparsePauliString> &generators,
                const std::vector<PauliPair> &logicals,
                const std::vector<PauliPair> &gauges);

  /// Unique name, to refer to the code unambiguously.
  const std::string &getName() const { return name; }
  /// n, the number of physical qubits.
  std::size_t getNumQubits() const { return numQubits; }
  /// Stabilizer generators, possibly over-complete; one syndrome bit each.
  const std::vector<SparsePauliString> &getGenerators() const {
    return generators;
  }
  /// Indices of generators that form an independent generating set.
  const std::vector<std::size_t> &getIndependent() const { return independent; }
  /// One X/Z pair per logical qubit; k pairs.
  const std::vector<PauliPair> &getLogicals() const { return logicals; }
  /// One X/Z pair per gauge qubit; k' pairs.
  const std::vector<PauliPair> &getGauges() const { return gauges; }

  /// TODO: Return false unless generators commute with each other and with the
  /// logical and gauge pairs, each pair anti-commutes within itself and
  /// commutes with the others, and the independent generators are independent.
  bool validate() const { return true; }

private:
  /// Throws std::invalid_argument unless the code is consistent, as described
  /// on the constructor.
  void check();

  std::string name;
  std::size_t numQubits;
  std::vector<SparsePauliString> generators;
  std::vector<std::size_t> independent;
  std::vector<PauliPair> logicals;
  std::vector<PauliPair> gauges;
};

} // namespace v0
} // namespace cudaq::gadgets
