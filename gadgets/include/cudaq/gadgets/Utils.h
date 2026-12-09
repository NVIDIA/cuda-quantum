/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/Pauli.h"
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace cudaq::gadgets {
inline namespace v0 {

using u32 = std::uint32_t;
using Param = std::string;
/// A constant or a parameter name.
using ParamValue = std::variant<double, Param>;

/// Whether a qubit is real or phantom. Only CREATE_PHANTOM and DESTROY_PHANTOM
/// may touch a phantom qubit.
enum class QubitKind : std::uint8_t { Real, Phantom };

/// An operation's inputs and outputs: the kind of each qubit, and the number of
/// classical bits.
struct Signature {
  std::vector<QubitKind> q_in;
  std::vector<QubitKind> q_out;
  std::size_t c_in = 0;
  std::size_t c_out = 0;

  bool operator==(Signature other) {
    return q_in == other.q_in && q_out == other.q_out && c_in == other.c_in &&
           c_out == other.c_out;
  }
  bool operator!=(Signature other) { return !(*this == other); }
};

/// Images of X and Z on each of a Clifford's n qubits.
class CliffordImages {
public:
  /// Throws std::invalid_argument unless there are n images of each, all on
  /// n qubits.
  CliffordImages(std::vector<DensePauliString> x,
                 std::vector<DensePauliString> z)
      : x(std::move(x)), z(std::move(z)) {
    bool square = this->z.size() == size();
    for (auto *side : {&this->x, &this->z})
      for (DensePauliString image : *side)
        square = square && image.size() == size();
    if (!square)
      throw std::invalid_argument("Clifford images are not n x n");
  }
  std::size_t size() { return x.size(); }
  std::vector<DensePauliString> &get_x() { return x; }
  std::vector<DensePauliString> &get_z() { return z; }

private:
  std::vector<DensePauliString> x;
  std::vector<DensePauliString> z;
};

/// Applies pauli when the parity of the operation's num_bits classical
/// inputs, flipped if offset, is one.
struct ConditionalPauli {
  DensePauliString pauli;
  std::size_t num_bits = 0;
  bool offset = false;
};

/// A diagonal unitary on n qubits, by its 2^n diagonal entries.
class DiagonalUnitary {
public:
  /// Throws std::invalid_argument unless there are 2^n entries.
  explicit DiagonalUnitary(std::vector<std::complex<double>> diagonal);
  std::size_t size() { return n; }
  std::vector<std::complex<double>> &get_diagonal() { return diagonal; }

private:
  std::vector<std::complex<double>> diagonal;
  std::size_t n;
};

/// A unitary on n qubits, by its row-major 2^n x 2^n matrix.
class Unitary {
public:
  /// Throws std::invalid_argument unless there are 4^n entries.
  explicit Unitary(std::vector<std::complex<double>> matrix);
  std::size_t size() { return n; }
  std::vector<std::complex<double>> &get_matrix() { return matrix; }

private:
  std::vector<std::complex<double>> matrix;
  std::size_t n;
};

using WireId = std::string;

/// Qubit and classical input and output wires, of a node or a circuit.
struct Wires {
  Wires(std::vector<WireId> q_in = {}, std::vector<WireId> q_out = {},
        std::vector<WireId> c_in = {}, std::vector<WireId> c_out = {})
      : q_in(std::move(q_in)), q_out(std::move(q_out)), c_in(std::move(c_in)),
        c_out(std::move(c_out)) {}

  /// Whether the wire counts fit signature.
  bool fits(Signature &signature) {
    return q_in.size() == signature.q_in.size() &&
           q_out.size() == signature.q_out.size() &&
           c_in.size() == signature.c_in && c_out.size() == signature.c_out;
  }

  std::vector<WireId> q_in;
  std::vector<WireId> q_out;
  std::vector<WireId> c_in;
  std::vector<WireId> c_out;
};

} // namespace v0
} // namespace cudaq::gadgets
