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
  /// - every Pauli acts on qubits below num_qubits;
  /// - r + k + k' = n, for r independent generators.
  SubsystemCode(std::string name, std::size_t num_qubits,
                std::vector<SparsePauliString> generators,
                std::vector<std::size_t> independent,
                std::vector<PauliPair> logicals, std::vector<PauliPair> gauges);

  /// As above, with every generator independent.
  SubsystemCode(std::string name, std::size_t num_qubits,
                std::vector<SparsePauliString> generators,
                std::vector<PauliPair> logicals, std::vector<PauliPair> gauges);
  SubsystemCode &operator=(SubsystemCode &) = delete;

  /// Unique name, to refer to the code unambiguously.
  std::string &get_name() { return name; }
  /// n, the number of physical qubits.
  std::size_t get_num_qubits() { return num_qubits; }
  /// Stabilizer generators, possibly over-complete; one syndrome bit each.
  std::vector<SparsePauliString> &get_generators() { return generators; }
  /// Indices of generators that form an independent generating set.
  std::vector<std::size_t> &get_independent() { return independent; }
  /// One X/Z pair per logical qubit; k pairs.
  std::vector<PauliPair> &get_logicals() { return logicals; }
  /// One X/Z pair per gauge qubit; k' pairs.
  std::vector<PauliPair> &get_gauges() { return gauges; }

  /// TODO: Return false unless generators commute with each other and with the
  /// logical and gauge pairs, each pair anti-commutes within itself and
  /// commutes with the others, and the independent generators are independent.
  bool validate() { return true; }

private:
  /// Throws std::invalid_argument unless the code is consistent, as described
  /// on the constructor.
  void check();

  std::string name;
  std::size_t num_qubits;
  std::vector<SparsePauliString> generators;
  std::vector<std::size_t> independent;
  std::vector<PauliPair> logicals;
  std::vector<PauliPair> gauges;
};

} // namespace v0
} // namespace cudaq::gadgets
