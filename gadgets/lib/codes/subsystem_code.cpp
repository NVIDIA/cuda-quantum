/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/codes/subsystem_code.h"
#include "../internal.h"
#include <stdexcept>
#include <utility>

namespace cudaq::gadgets {
inline namespace v0 {

subsystem_code::subsystem_code(
    const std::string &name, std::size_t num_qubits,
    const std::vector<sparse_pauli_string> &generators,
    const std::vector<std::size_t> &independent,
    const std::vector<pauli_pair> &logicals,
    const std::vector<pauli_pair> &gauges)
    : name(name), num_qubits(num_qubits), generators(generators),
      independent(independent), logicals(logicals), gauges(gauges) {
  check();
}

subsystem_code::subsystem_code(
    const std::string &name, std::size_t num_qubits,
    const std::vector<sparse_pauli_string> &generators,
    const std::vector<pauli_pair> &logicals,
    const std::vector<pauli_pair> &gauges)
    : name(name), num_qubits(num_qubits), generators(generators),
      logicals(logicals), gauges(gauges) {
  for (std::size_t i = 0; i < this->generators.size(); ++i)
    independent.push_back(i);
  check();
}

/// Throws std::invalid_argument if pauli acts on a qubit at or beyond
/// num_qubits; where prefixes the message.
static void check_qubits(const sparse_pauli_string &pauli,
                         std::size_t num_qubits, const std::string &where) {
  for (auto &[op, qubit] : pauli.get_ops())
    if (qubit >= num_qubits)
      throw std::invalid_argument(where + "Pauli acts on qubit " +
                                  std::to_string(qubit) + " outside the code");
}

void subsystem_code::check() {
  std::string where = "code '" + name + "': ";
  std::vector<bool> seen(generators.size());
  for (std::size_t i : independent) {
    if (i >= generators.size())
      throw std::invalid_argument(where + "independent generator " +
                                  std::to_string(i) + " does not exist");
    if (seen[i])
      throw std::invalid_argument(where + "independent generator " +
                                  std::to_string(i) + " is repeated");
    seen[i] = true;
  }
  for (auto &generator : generators)
    check_qubits(generator, num_qubits, where);
  for (auto *pairs : {&logicals, &gauges})
    for (auto &[x, z] : *pairs) {
      check_qubits(x, num_qubits, where);
      check_qubits(z, num_qubits, where);
    }
  // Each independent generator, logical pair, and gauge pair accounts for one
  // qubit.
  if (independent.size() + logicals.size() + gauges.size() != num_qubits)
    throw std::invalid_argument(
        where + std::to_string(independent.size()) +
        " independent generators, " + std::to_string(logicals.size()) +
        " logical pairs, and " + std::to_string(gauges.size()) +
        " gauge pairs do not add up to " + std::to_string(num_qubits) +
        " qubits");
}

bool subsystem_code::check_legal() const {
  // The X of each logical and gauge pair, then their Z, then the generators.
  std::vector<std::vector<bool>> rows;
  for (bool z_side : {false, true})
    for (auto *side : {&logicals, &gauges})
      for (auto &pair : *side)
        rows.push_back(
            (z_side ? pair.second : pair.first).to_symplectic(num_qubits));
  std::size_t num_pairs = logicals.size() + gauges.size();
  for (auto &generator : generators)
    rows.push_back(generator.to_symplectic(num_qubits));
  if (!commute_except_pairs(rows, num_pairs))
    return false;
  std::vector<std::vector<bool>> independent_rows;
  for (std::size_t i : independent)
    independent_rows.push_back(rows[2 * num_pairs + i]);
  return gf2_rank(independent_rows) == independent.size();
}

} // namespace v0
} // namespace cudaq::gadgets
