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

enum class pauli : std::uint8_t { I, X, Y, Z };

/// Throws std::invalid_argument for an invalid value.
char to_char(pauli pauli);

/// Accepts IXYZ, and "_" for I; throws std::invalid_argument otherwise.
pauli pauli_from_char(char c);

/// (-1)^negative * ops[0] (x) ops[1] (x) ..., one op per qubit.
class dense_pauli_string {
public:
  dense_pauli_string(const std::vector<pauli> &ops = {}, bool negative = false)
      : ops(ops), negative(negative) {}
  /// Parses to_string's format; the sign defaults to "+", and "_" means I.
  /// Throws std::invalid_argument on bad input.
  explicit dense_pauli_string(std::string_view text);

  std::size_t size() const { return ops.size(); }
  bool is_negative() const { return negative; }
  /// The Pauli on qubit.
  pauli operator[](std::size_t qubit) const { return ops[qubit]; }

  /// Sign and ops, e.g. "-XIZ".
  std::string to_string() const;
  /// The symplectic form, sign dropped: X bits, then Z bits.
  std::vector<bool> to_symplectic() const;

private:
  std::vector<pauli> ops;
  bool negative;
};

/// (-1)^negative times the product of the listed Paulis (X, Y, or Z), each on
/// its qubit index; other qubits are I.
class sparse_pauli_string {
public:
  /// Throws std::invalid_argument if any Pauli is I.
  sparse_pauli_string(
      const std::vector<std::pair<pauli, std::size_t>> &ops = {},
      bool negative = false);
  /// Parses a sign (default "+") and space-separated terms of a Pauli and its
  /// qubit index, e.g. "-X0 Z5". Throws std::invalid_argument on bad input.
  explicit sparse_pauli_string(std::string_view text);

  /// The Paulis and the qubits they act on.
  const std::vector<std::pair<pauli, std::size_t>> &get_ops() const {
    return ops;
  }
  bool is_negative() const { return negative; }

  /// The symplectic form on num_qubits qubits, sign dropped: X bits, then Z
  /// bits. Throws std::out_of_range if it acts on a qubit at or beyond
  /// num_qubits.
  std::vector<bool> to_symplectic(std::size_t num_qubits) const;

private:
  std::vector<std::pair<pauli, std::size_t>> ops;
  bool negative;
};

/// Whether two Pauli strings in symplectic form, of equal size, commute.
bool commute(const std::vector<bool> &a, const std::vector<bool> &b);

/// Whether rows, Pauli strings in symplectic form, commute except in pairs:
/// for i below num_pairs, rows i and i + num_pairs anti-commute, and every
/// other two rows commute. Rows from 2 * num_pairs on are unpaired.
bool commute_except_pairs(const std::vector<std::vector<bool>> &rows,
                          std::size_t num_pairs);

} // namespace v0
} // namespace cudaq::gadgets
