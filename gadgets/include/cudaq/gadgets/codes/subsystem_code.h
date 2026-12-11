/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/
#pragma once

#include "cudaq/gadgets/utils.h"
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace cudaq::gadgets {
inline namespace v0 {

/// Representatives of X and Z for one qubit.
using pauli_pair = std::pair<sparse_pauli_string, sparse_pauli_string>;

/// A subsystem code: k logical qubits and k' gauge qubits (unused logical
/// qubits) encoded in n physical qubits.
class subsystem_code {
public:
  /// Throws std::invalid_argument unless:
  /// - independent indexes generators, without repeats;
  /// - every Pauli acts on qubits below num_qubits;
  /// - the independent generators, logical qubits, and gauge qubits together
  ///   number the physical qubits.
  subsystem_code(const std::string &name, std::size_t num_qubits,
                 const std::vector<sparse_pauli_string> &generators,
                 const std::vector<std::size_t> &independent,
                 const std::vector<pauli_pair> &logicals,
                 const std::vector<pauli_pair> &gauges);

  /// As above, with every generator independent.
  subsystem_code(const std::string &name, std::size_t num_qubits,
                 const std::vector<sparse_pauli_string> &generators,
                 const std::vector<pauli_pair> &logicals,
                 const std::vector<pauli_pair> &gauges);
  subsystem_code(const subsystem_code &) = default;
  subsystem_code &operator=(const subsystem_code &) = delete;

  /// The code's name, for messages and debugging.
  const std::string &get_name() const { return name; }
  /// n, the number of physical qubits.
  std::size_t get_num_qubits() const { return num_qubits; }
  /// Stabilizer generators, possibly over-complete; one syndrome bit each.
  const std::vector<sparse_pauli_string> &get_generators() const {
    return generators;
  }
  /// Indices of generators that form an independent generating set.
  const std::vector<std::size_t> &get_independent() const {
    return independent;
  }
  /// One X/Z pair per logical qubit; k pairs.
  const std::vector<pauli_pair> &get_logicals() const { return logicals; }
  /// One X/Z pair per gauge qubit; k' pairs.
  const std::vector<pauli_pair> &get_gauges() const { return gauges; }

  /// Whether generators commute with each other and with the logical and gauge
  /// pairs, each pair anti-commutes within itself and commutes with the
  /// others, and the independent generators are independent. Signs are not
  /// checked.
  bool check_legal() const;

private:
  /// Throws std::invalid_argument unless the code is consistent, as described
  /// on the constructor.
  void check();

  std::string name;
  std::size_t num_qubits;
  std::vector<sparse_pauli_string> generators;
  std::vector<std::size_t> independent;
  std::vector<pauli_pair> logicals;
  std::vector<pauli_pair> gauges;
};

} // namespace v0
} // namespace cudaq::gadgets
