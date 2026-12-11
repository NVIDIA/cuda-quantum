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

using param = std::string;
/// A constant or a parameter name.
using param_value = std::variant<double, param>;

/// Whether a qubit is real or phantom. Only CreatePhantom and DestroyPhantom
/// may touch a phantom qubit.
enum class qubit_kind : std::uint8_t { real, phantom };

/// An operation's inputs and outputs: the kind of each qubit, and the number of
/// classical bits.
struct signature {
  std::vector<qubit_kind> qubit_inputs;
  std::vector<qubit_kind> qubit_outputs;
  std::size_t bit_inputs = 0;
  std::size_t bit_outputs = 0;

  bool operator==(const signature &) const = default;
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
      for (auto &image : *side)
        square = square && image.size() == size();
    if (!square)
      throw std::invalid_argument("Clifford images are not n x n");
  }
  std::size_t size() const { return x.size(); }
  const std::vector<dense_pauli_string> &get_x() const { return x; }
  const std::vector<dense_pauli_string> &get_z() const { return z; }

  /// Whether the images form a Clifford: each qubit's X and Z images
  /// anti-commute, and every other pair of images commutes. Signs are not
  /// checked.
  bool check_legal() const;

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
  std::size_t size() const { return num_qubits; }
  const std::vector<std::complex<double>> &get_diagonal() const {
    return diagonal;
  }
  /// Whether every entry has modulus 1, to rounding.
  bool check_legal() const;

private:
  std::vector<std::complex<double>> diagonal;
  std::size_t num_qubits;
};

/// A unitary on n qubits, by its row-major 2^n x 2^n matrix.
class unitary {
public:
  /// Throws std::invalid_argument unless there are 4^n entries.
  explicit unitary(const std::vector<std::complex<double>> &matrix);
  std::size_t size() const { return num_qubits; }
  const std::vector<std::complex<double>> &get_matrix() const { return matrix; }
  /// Whether U^dagger U is the identity, to rounding.
  bool check_legal() const;

private:
  std::vector<std::complex<double>> matrix;
  std::size_t num_qubits;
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
  wires(const std::vector<wire_id> &qubit_inputs = {},
        const std::vector<wire_id> &qubit_outputs = {},
        const std::vector<wire_id> &bit_inputs = {},
        const std::vector<wire_id> &bit_outputs = {})
      : qubit_inputs(qubit_inputs), qubit_outputs(qubit_outputs),
        bit_inputs(bit_inputs), bit_outputs(bit_outputs) {}

  /// Whether the wire counts fit signature.
  bool fits(const signature &signature) const {
    return qubit_inputs.size() == signature.qubit_inputs.size() &&
           qubit_outputs.size() == signature.qubit_outputs.size() &&
           bit_inputs.size() == signature.bit_inputs &&
           bit_outputs.size() == signature.bit_outputs;
  }

  std::vector<wire_id> qubit_inputs;
  std::vector<wire_id> qubit_outputs;
  std::vector<wire_id> bit_inputs;
  std::vector<wire_id> bit_outputs;
};

/// The rank of rows, bit vectors of equal size, over GF(2).
std::size_t gf2_rank(std::vector<std::vector<bool>> rows);

} // namespace v0
} // namespace cudaq::gadgets
