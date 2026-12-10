/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/pauli.h"
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace cudaq::gadgets {
inline namespace v0 {

using u32 = std::uint32_t;
using param = std::string;
/// A constant or a parameter name.
using param_value = std::variant<double, param>;

/// Whether a qubit is real or phantom. Only CREATE_PHANTOM and DESTROY_PHANTOM
/// may touch a phantom qubit.
enum class qubit_kind : std::uint8_t { real, phantom };

/// An operation's inputs and outputs: the kind of each qubit, and the number of
/// classical bits.
struct signature {
  std::vector<qubit_kind> q_in;
  std::vector<qubit_kind> q_out;
  std::size_t c_in = 0;
  std::size_t c_out = 0;

  bool operator==(const signature &other) const {
    return q_in == other.q_in && q_out == other.q_out && c_in == other.c_in &&
           c_out == other.c_out;
  }
  bool operator!=(const signature &other) const { return !(*this == other); }
};

/// Images of X and Z on each of a Clifford's n qubits.
class clifford_images {
public:
  /// Throws std::invalid_argument unless there are n images of each, all on
  /// n qubits.
  clifford_images(const std::vector<dense_pauli_string> &x,
                  const std::vector<dense_pauli_string> &z)
      : x(x), z(z) {
    bool square = this->z.size() == size();
    for (auto *side : {&this->x, &this->z})
      for (dense_pauli_string image : *side)
        square = square && image.size() == size();
    if (!square)
      throw std::invalid_argument("Clifford images are not n x n");
  }
  std::size_t size() const { return x.size(); }
  const std::vector<dense_pauli_string> &get_x() const { return x; }
  const std::vector<dense_pauli_string> &get_z() const { return z; }

private:
  std::vector<dense_pauli_string> x;
  std::vector<dense_pauli_string> z;
};

/// Applies pauli when the parity of the operation's num_bits classical
/// inputs, flipped if offset, is one.
struct conditional_pauli {
  dense_pauli_string pauli;
  std::size_t num_bits = 0;
  bool offset = false;
};

/// A diagonal unitary on n qubits, by its 2^n diagonal entries.
class diagonal_unitary {
public:
  /// Throws std::invalid_argument unless there are 2^n entries.
  explicit diagonal_unitary(const std::vector<std::complex<double>> &diagonal);
  std::size_t size() const { return n; }
  const std::vector<std::complex<double>> &get_diagonal() const {
    return diagonal;
  }
  /// Whether every entry has modulus 1, to rounding.
  bool validate() const;

private:
  std::vector<std::complex<double>> diagonal;
  std::size_t n;
};

/// A unitary on n qubits, by its row-major 2^n x 2^n matrix.
class unitary {
public:
  /// Throws std::invalid_argument unless there are 4^n entries.
  explicit unitary(const std::vector<std::complex<double>> &matrix);
  std::size_t size() const { return n; }
  const std::vector<std::complex<double>> &get_matrix() const { return matrix; }
  /// Whether U^dagger U is the identity, to rounding.
  bool validate() const;

private:
  std::vector<std::complex<double>> matrix;
  std::size_t n;
};

/// The pointer, unless it is null; then throws std::invalid_argument naming
/// what.
template <typename T>
const std::shared_ptr<T> &non_null(const std::shared_ptr<T> &ptr,
                                   const std::string &what) {
  if (!ptr)
    throw std::invalid_argument(what + " is null");
  return ptr;
}

using wire_id = std::string;

/// Qubit and classical input and output wires, of a node or a circuit.
struct wires {
  wires(const std::vector<wire_id> &q_in = {},
        const std::vector<wire_id> &q_out = {},
        const std::vector<wire_id> &c_in = {},
        const std::vector<wire_id> &c_out = {})
      : q_in(q_in), q_out(q_out), c_in(c_in), c_out(c_out) {}

  /// Whether the wire counts fit signature.
  bool fits(const signature &signature) const {
    return q_in.size() == signature.q_in.size() &&
           q_out.size() == signature.q_out.size() &&
           c_in.size() == signature.c_in && c_out.size() == signature.c_out;
  }

  std::vector<wire_id> q_in;
  std::vector<wire_id> q_out;
  std::vector<wire_id> c_in;
  std::vector<wire_id> c_out;
};

} // namespace v0
} // namespace cudaq::gadgets
