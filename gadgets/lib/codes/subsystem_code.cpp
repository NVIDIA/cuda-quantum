/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/codes/subsystem_code.h"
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

void subsystem_code::check() {
  auto throw_invalid = [this](std::string message) {
    throw std::invalid_argument("code '" + name + "': " + message);
  };
  std::vector<bool> seen(generators.size());
  for (std::size_t i : independent) {
    if (i >= generators.size())
      throw_invalid("independent generator " + std::to_string(i) +
                    " does not exist");
    if (seen[i])
      throw_invalid("independent generator " + std::to_string(i) +
                    " is repeated");
    seen[i] = true;
  }
  auto check_qubits = [&](const sparse_pauli_string &pauli) {
    for (auto &[op, qubit] : pauli.ops)
      if (qubit >= num_qubits)
        throw_invalid("Pauli acts on qubit " + std::to_string(qubit) +
                      " outside the code");
  };
  for (auto &generator : generators)
    check_qubits(generator);
  for (auto *pairs : {&logicals, &gauges})
    for (auto &[x, z] : *pairs) {
      check_qubits(x);
      check_qubits(z);
    }
  // Each independent generator, logical pair, and gauge pair accounts for one
  // qubit.
  if (independent.size() + logicals.size() + gauges.size() != num_qubits)
    throw_invalid("r + k + k' must be n");
}

} // namespace v0
} // namespace cudaq::gadgets
