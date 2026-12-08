/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/Pauli.h"
#include <stdexcept>

namespace cudaq::gadgets {
inline namespace v0 {

char to_char(Pauli pauli) {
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

Pauli pauli_from_char(char c) {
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

std::string DensePauliString::to_string() {
  std::string result(negative ? "-" : "+");
  for (Pauli op : ops)
    result += to_char(op);
  return result;
}

DensePauliString DensePauliString::from_string(std::string_view text) {
  bool negative = false;
  if (!text.empty() && (text[0] == '+' || text[0] == '-')) {
    negative = text[0] == '-';
    text.remove_prefix(1);
  }
  std::vector<Pauli> ops;
  for (char c : text)
    ops.push_back(pauli_from_char(c));
  return DensePauliString(std::move(ops), negative);
}

} // namespace v0
} // namespace cudaq::gadgets
