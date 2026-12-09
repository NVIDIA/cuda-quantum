/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/codes/SubsystemCode.h"
#include <stdexcept>
#include <utility>

namespace cudaq::gadgets {
inline namespace v0 {

SubsystemCode::SubsystemCode(std::string name, std::size_t numQubits,
                             std::vector<SparsePauliString> generators,
                             std::vector<std::size_t> independent,
                             std::vector<PauliPair> logicals,
                             std::vector<PauliPair> gauges)
    : name(std::move(name)), numQubits(numQubits),
      generators(std::move(generators)), independent(std::move(independent)),
      logicals(std::move(logicals)), gauges(std::move(gauges)) {
  check();
}

SubsystemCode::SubsystemCode(std::string name, std::size_t numQubits,
                             std::vector<SparsePauliString> generators,
                             std::vector<PauliPair> logicals,
                             std::vector<PauliPair> gauges)
    : name(std::move(name)), numQubits(numQubits),
      generators(std::move(generators)), logicals(std::move(logicals)),
      gauges(std::move(gauges)) {
  for (std::size_t i = 0; i < this->generators.size(); ++i)
    independent.push_back(i);
  check();
}

void SubsystemCode::check() {
  auto fail = [this](std::string message) {
    throw std::invalid_argument("code '" + name + "': " + message);
  };
  std::vector<bool> seen(generators.size());
  for (std::size_t i : independent) {
    if (i >= generators.size())
      fail("independent generator " + std::to_string(i) + " does not exist");
    if (seen[i])
      fail("independent generator " + std::to_string(i) + " is repeated");
    seen[i] = true;
  }
  auto checkQubits = [&](SparsePauliString pauli) {
    for (auto &[op, qubit] : pauli.ops)
      if (qubit >= numQubits)
        fail("Pauli acts on qubit " + std::to_string(qubit) +
             " outside the code");
  };
  for (SparsePauliString generator : generators)
    checkQubits(generator);
  for (auto *pairs : {&logicals, &gauges})
    for (auto &[x, z] : *pairs) {
      checkQubits(x);
      checkQubits(z);
    }
  // Each independent generator, logical pair, and gauge pair accounts for one
  // qubit.
  if (independent.size() + logicals.size() + gauges.size() != numQubits)
    fail("r + k + k' must be n");
}

} // namespace v0
} // namespace cudaq::gadgets
