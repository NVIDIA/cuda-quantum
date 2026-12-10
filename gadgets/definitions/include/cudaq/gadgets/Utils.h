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
using Param = std::string;
/// A constant or a parameter name.
using ParamValue = std::variant<double, Param>;

/// Whether a qubit is real or phantom. Only CREATE_PHANTOM and DESTROY_PHANTOM
/// may touch a phantom qubit.
enum class QubitKind : std::uint8_t { Real, Phantom };

/// An operation's inputs and outputs: the kind of each qubit, and the number of
/// classical bits.
struct Signature {
  std::vector<QubitKind> qIn;
  std::vector<QubitKind> qOut;
  std::size_t cIn = 0;
  std::size_t cOut = 0;

  bool operator==(const Signature &other) const {
    return qIn == other.qIn && qOut == other.qOut && cIn == other.cIn &&
           cOut == other.cOut;
  }
  bool operator!=(const Signature &other) const { return !(*this == other); }
};

/// Images of X and Z on each of a Clifford's n qubits.
class CliffordImages {
public:
  /// Throws std::invalid_argument unless there are n images of each, all on
  /// n qubits.
  CliffordImages(const std::vector<DensePauliString> &x,
                 const std::vector<DensePauliString> &z)
      : x(x), z(z) {
    bool square = this->z.size() == size();
    for (auto *side : {&this->x, &this->z})
      for (DensePauliString image : *side)
        square = square && image.size() == size();
    if (!square)
      throw std::invalid_argument("Clifford images are not n x n");
  }
  std::size_t size() const { return x.size(); }
  const std::vector<DensePauliString> &getX() const { return x; }
  const std::vector<DensePauliString> &getZ() const { return z; }

private:
  std::vector<DensePauliString> x;
  std::vector<DensePauliString> z;
};

/// Applies pauli when the parity of the operation's numBits classical
/// inputs, flipped if offset, is one.
struct ConditionalPauli {
  DensePauliString pauli;
  std::size_t numBits = 0;
  bool offset = false;
};

/// A diagonal unitary on n qubits, by its 2^n diagonal entries.
class DiagonalUnitary {
public:
  /// Throws std::invalid_argument unless there are 2^n entries.
  explicit DiagonalUnitary(const std::vector<std::complex<double>> &diagonal);
  std::size_t size() const { return n; }
  const std::vector<std::complex<double>> &getDiagonal() const {
    return diagonal;
  }
  /// Whether every entry has modulus 1, to rounding.
  bool validate() const;

private:
  std::vector<std::complex<double>> diagonal;
  std::size_t n;
};

/// A unitary on n qubits, by its row-major 2^n x 2^n matrix.
class Unitary {
public:
  /// Throws std::invalid_argument unless there are 4^n entries.
  explicit Unitary(const std::vector<std::complex<double>> &matrix);
  std::size_t size() const { return n; }
  const std::vector<std::complex<double>> &getMatrix() const { return matrix; }
  /// Whether U^dagger U is the identity, to rounding.
  bool validate() const;

private:
  std::vector<std::complex<double>> matrix;
  std::size_t n;
};

/// ptr; throws std::invalid_argument naming what if it is null.
template <typename T>
const std::shared_ptr<T> &nonNull(const std::shared_ptr<T> &ptr,
                                  const std::string &what) {
  if (!ptr)
    throw std::invalid_argument(what + " is null");
  return ptr;
}

using WireId = std::string;

/// Qubit and classical input and output wires, of a node or a circuit.
struct Wires {
  Wires(const std::vector<WireId> &qIn = {},
        const std::vector<WireId> &qOut = {},
        const std::vector<WireId> &cIn = {},
        const std::vector<WireId> &cOut = {})
      : qIn(qIn), qOut(qOut), cIn(cIn), cOut(cOut) {}

  /// Whether the wire counts fit signature.
  bool fits(const Signature &signature) const {
    return qIn.size() == signature.qIn.size() &&
           qOut.size() == signature.qOut.size() &&
           cIn.size() == signature.cIn && cOut.size() == signature.cOut;
  }

  std::vector<WireId> qIn;
  std::vector<WireId> qOut;
  std::vector<WireId> cIn;
  std::vector<WireId> cOut;
};

} // namespace v0
} // namespace cudaq::gadgets
