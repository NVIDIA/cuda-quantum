/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/pauli.h"
#include <charconv>
#include <stdexcept>

namespace cudaq::gadgets {
inline namespace v0 {

char to_char(pauli pauli) {
  switch (pauli) {
  case pauli::I:
    return 'I';
  case pauli::X:
    return 'X';
  case pauli::Y:
    return 'Y';
  case pauli::Z:
    return 'Z';
  }
  throw std::invalid_argument("invalid Pauli");
}

pauli pauli_from_char(char c) {
  switch (c) {
  case 'I':
  case '_':
    return pauli::I;
  case 'X':
    return pauli::X;
  case 'Y':
    return pauli::Y;
  case 'Z':
    return pauli::Z;
  default:
    throw std::invalid_argument(std::string("invalid Pauli character '") + c +
                                "'");
  }
}

std::string dense_pauli_string::to_string() const {
  std::string result(negative ? "-" : "+");
  for (pauli op : ops)
    result += to_char(op);
  return result;
}

/// Removes a leading sign from text; whether it was "-".
static bool take_sign(std::string_view &text) {
  bool negative = !text.empty() && text[0] == '-';
  if (!text.empty() && (text[0] == '+' || text[0] == '-'))
    text.remove_prefix(1);
  return negative;
}

dense_pauli_string::dense_pauli_string(std::string_view text)
    : negative(take_sign(text)) {
  for (char c : text)
    ops.push_back(pauli_from_char(c));
}

sparse_pauli_string::sparse_pauli_string(
    const std::vector<std::pair<pauli, std::size_t>> &ops, bool negative)
    : ops(ops), negative(negative) {
  for (auto &[op, qubit] : ops)
    if (op == pauli::I)
      throw std::invalid_argument("sparse Pauli on qubit " +
                                  std::to_string(qubit) + " is I");
}

sparse_pauli_string::sparse_pauli_string(std::string_view text)
    : negative(take_sign(text)) {
  while (true) {
    std::size_t start = text.find_first_not_of(' ');
    if (start == std::string_view::npos)
      return;
    text.remove_prefix(start);
    std::string_view term = text.substr(0, text.find(' '));
    text.remove_prefix(term.size());
    std::size_t qubit = 0;
    auto [end, error] =
        std::from_chars(term.data() + 1, term.data() + term.size(), qubit);
    pauli pauli = pauli_from_char(term[0]);
    if (pauli == pauli::I || term.size() == 1 || error != std::errc() ||
        end != term.data() + term.size())
      throw std::invalid_argument("invalid sparse Pauli term '" +
                                  std::string(term) + "'");
    ops.push_back({pauli, qubit});
  }
}

std::vector<bool>
sparse_pauli_string::to_symplectic(std::size_t num_qubits) const {
  std::vector<bool> bits(2 * num_qubits);
  for (auto &[op, qubit] : ops) {
    if (qubit >= num_qubits)
      throw std::out_of_range("Pauli acts on qubit " + std::to_string(qubit) +
                              " of " + std::to_string(num_qubits));
    if (op == pauli::X || op == pauli::Y)
      bits[qubit] = !bits[qubit];
    if (op == pauli::Z || op == pauli::Y)
      bits[num_qubits + qubit] = !bits[num_qubits + qubit];
  }
  return bits;
}

std::vector<bool> dense_pauli_string::to_symplectic() const {
  std::size_t n = size();
  std::vector<bool> bits(2 * n);
  for (std::size_t q = 0; q < n; ++q) {
    bits[q] = ops[q] == pauli::X || ops[q] == pauli::Y;
    bits[n + q] = ops[q] == pauli::Z || ops[q] == pauli::Y;
  }
  return bits;
}

bool commute(const std::vector<bool> &a, const std::vector<bool> &b) {
  std::size_t n = a.size() / 2;
  bool odd = false;
  for (std::size_t q = 0; q < n; ++q)
    odd ^= (a[q] && b[n + q]) != (a[n + q] && b[q]);
  return !odd;
}

bool commute_except_pairs(const std::vector<std::vector<bool>> &rows,
                          std::size_t num_pairs) {
  for (std::size_t i = 0; i < rows.size(); ++i)
    for (std::size_t j = i + 1; j < rows.size(); ++j)
      if (commute(rows[i], rows[j]) == (i < num_pairs && j == i + num_pairs))
        return false;
  return true;
}

} // namespace v0
} // namespace cudaq::gadgets
