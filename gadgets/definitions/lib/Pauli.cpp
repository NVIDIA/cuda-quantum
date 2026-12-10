/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/Pauli.h"
#include <charconv>
#include <stdexcept>

namespace cudaq::gadgets {
inline namespace v0 {

char toChar(Pauli pauli) {
  switch (pauli) {
  case Pauli::I:
    return 'I';
  case Pauli::X:
    return 'X';
  case Pauli::Y:
    return 'Y';
  case Pauli::Z:
    return 'Z';
  }
  throw std::invalid_argument("invalid Pauli");
}

Pauli pauliFromChar(char c) {
  switch (c) {
  case 'I':
  case '_':
    return Pauli::I;
  case 'X':
    return Pauli::X;
  case 'Y':
    return Pauli::Y;
  case 'Z':
    return Pauli::Z;
  default:
    throw std::invalid_argument(std::string("invalid Pauli character '") + c +
                                "'");
  }
}

std::string DensePauliString::toString() const {
  std::string result(negative ? "-" : "+");
  for (Pauli op : ops)
    result += toChar(op);
  return result;
}

/// Removes a leading sign from text; whether it was "-".
static bool takeSign(std::string_view &text) {
  bool negative = !text.empty() && text[0] == '-';
  if (!text.empty() && (text[0] == '+' || text[0] == '-'))
    text.remove_prefix(1);
  return negative;
}

DensePauliString::DensePauliString(std::string_view text)
    : negative(takeSign(text)) {
  for (char c : text)
    ops.push_back(pauliFromChar(c));
}

SparsePauliString::SparsePauliString(std::string_view text)
    : negative(takeSign(text)) {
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
    Pauli pauli = pauliFromChar(term[0]);
    if (pauli == Pauli::I || term.size() == 1 || error != std::errc() ||
        end != term.data() + term.size())
      throw std::invalid_argument("invalid sparse Pauli term '" +
                                  std::string(term) + "'");
    ops.push_back({pauli, qubit});
  }
}

} // namespace v0
} // namespace cudaq::gadgets
