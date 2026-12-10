/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cudaq::gadgets {
inline namespace v0 {

enum class Pauli : std::uint8_t { I, X, Y, Z };

/// Throws std::invalid_argument for an invalid value.
char toChar(Pauli pauli);

/// Accepts IXYZ, and "_" for I; throws std::invalid_argument otherwise.
Pauli pauliFromChar(char c);

/// (-1)^negative * ops[0] (x) ops[1] (x) ..., one op per qubit.
class DensePauliString {
public:
  DensePauliString(const std::vector<Pauli> &ops = {}, bool negative = false)
      : ops(ops), negative(negative) {}
  /// Parses toString's format; the sign defaults to "+", and "_" means I.
  /// Throws std::invalid_argument on bad input.
  explicit DensePauliString(std::string_view text);

  std::size_t size() const { return ops.size(); }
  bool isNegative() const { return negative; }
  /// The Pauli on qubit.
  Pauli operator[](std::size_t qubit) const { return ops[qubit]; }

  /// Sign and ops, e.g. "-XIZ".
  std::string toString() const;

private:
  std::vector<Pauli> ops;
  bool negative;
};

/// (-1)^negative times the product of the listed Paulis (X, Y, or Z), each on
/// its qubit index; other qubits are I.
struct SparsePauliString {
  SparsePauliString(const std::vector<std::pair<Pauli, std::size_t>> &ops = {},
                    bool negative = false)
      : negative(negative), ops(ops) {}
  /// Parses a sign (default "+") and space-separated terms of a Pauli and its
  /// qubit index, e.g. "-X0 Z5". Throws std::invalid_argument on bad input.
  explicit SparsePauliString(std::string_view text);

  bool negative;
  std::vector<std::pair<Pauli, std::size_t>> ops;
};

} // namespace v0
} // namespace cudaq::gadgets
