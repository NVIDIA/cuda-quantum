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

} // namespace v0
} // namespace cudaq::gadgets
