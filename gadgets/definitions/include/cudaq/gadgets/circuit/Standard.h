/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/circuit/Circuit.h"
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace cudaq::gadgets {
inline namespace v0 {

using OutcomeRef = std::string;

/// Data a standard operation carries.
// TODO: validate() that Clifford images form a valid Clifford.
using Payload = std::variant<ParamValue, DensePauliString, CliffordImages,
                             ConditionalPauli, DiagonalUnitary, Unitary>;

/// Standard operations. Variable-width ones take their width from a payload.
enum class Opcode : u32 {
  // Paulis.
  I,
  X,
  Y,
  Z,
  // Cliffords.
  H,
  S,
  SX,
  SY,
  CX,
  CZ,
  CY,
  SWAP,
  CLIFFORD, // Variable width: images of X and Z.
  // Preparation of the +1 eigenstate, measurement, and reset.
  PREPARE_X,
  PREPARE_Y,
  PREPARE_Z,
  MEASURE_X, // Destructive.
  MEASURE_Y,
  MEASURE_Z,
  BELL_MEASURE, // Destructive.
  BELL_PREPARE,
  RESET,
  IDLE,
  RANDOM_BIT,     // Produces a uniformly random bit.
  CREATE_PHANTOM, // Phantom qubits: only these two operations touch them.
  DESTROY_PHANTOM,
  PAULI_MEASUREMENT, // Variable width: joint, by Pauli string; one outcome.
  CONDITIONAL_PAULI, // Variable width: on the parity of outcomes.
  // Non-Cliffords.
  T,
  SQRT_T,
  CS,
  CCZ,
  CCX,
  CSWAP,
  RX,
  RY,
  RZ,
  DIAGONAL_UNITARY, // Variable width: by its diagonal.
  UNITARY,          // Variable width: by its matrix. Keep last.
};

inline constexpr u32 numOpcodes = static_cast<u32>(Opcode::UNITARY) + 1;

/// The signature of opcode given its payload; a variable-width opcode takes its
/// width from the payload. Input i continues as output i. CREATE_PHANTOM
/// produces and DESTROY_PHANTOM consumes a phantom qubit; all other qubits are
/// real. Throws std::invalid_argument if the payload does not fit the opcode.
Signature getSignature(Opcode opcode,
                       const std::optional<Payload> &payload = std::nullopt);

/// The name of opcode, e.g. "CX".
std::string_view toString(Opcode opcode);

/// The opcode with this name or alias (NOT, CNOT, PREPARE_ZERO, PREPARE_PLUS,
/// TOFFOLI, FREDKIN), if any.
std::optional<Opcode> findOpcode(std::string_view name);

/// A semantic operation, with a payload if its opcode takes one.
class OpcodeNode : public Node {
public:
  /// Throws std::invalid_argument if the payload or wires do not fit opcode.
  OpcodeNode(Opcode opcode, const Wires &wires,
             const std::optional<Payload> &payload = std::nullopt)
      : Node(wires, cudaq::gadgets::getSignature(opcode, payload)),
        opcode(opcode), payload(payload) {}
  Opcode getOpcode() const { return opcode; }
  const std::optional<Payload> &getPayload() const { return payload; }
  /// Qubit input k continues as output k, if there is one.
  std::optional<std::size_t> trace(std::size_t k) const {
    if (k >= getWires().qIn.size())
      throw std::out_of_range("no qubit input " + std::to_string(k));
    return k < getWires().qOut.size() ? std::optional(k) : std::nullopt;
  }

private:
  Opcode opcode;
  std::optional<Payload> payload;
};

/// A circuit of semantic operations.
class SemanticCircuit : public Circuit<OpcodeNode> {
public:
  using Circuit::Circuit;
};

} // namespace v0
} // namespace cudaq::gadgets
