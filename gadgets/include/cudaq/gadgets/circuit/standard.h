/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/circuit/circuit.h"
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

using outcome_ref = std::string;

/// Data a standard operation carries.
// TODO: validate() that Clifford images form a valid Clifford.
using payload = std::variant<param_value, dense_pauli_string, clifford_images,
                             conditional_pauli, diagonal_unitary, unitary>;

/// Standard operations. Variable-width ones take their width from a payload.
enum class opcode : u32 {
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

inline constexpr u32 num_opcodes = static_cast<u32>(opcode::UNITARY) + 1;

/// The signature of opcode given its payload; a variable-width opcode takes its
/// width from the payload. Input i continues as output i. CREATE_PHANTOM
/// produces and DESTROY_PHANTOM consumes a phantom qubit; all other qubits are
/// real. Throws std::invalid_argument if the payload does not fit the opcode.
signature get_signature(opcode opcode,
                        const std::optional<payload> &payload = std::nullopt);

/// The name of opcode, e.g. "CX".
std::string_view to_string(opcode opcode);

/// The opcode with this name or alias (NOT, CNOT, PREPARE_ZERO, PREPARE_PLUS,
/// TOFFOLI, FREDKIN), if any.
std::optional<opcode> find_opcode(std::string_view name);

/// A semantic operation, with a payload if its opcode takes one.
class opcode_node : public node {
public:
  /// Throws std::invalid_argument if the payload or wires do not fit opcode.
  opcode_node(opcode opcode, const wires &wires,
              const std::optional<payload> &payload = std::nullopt)
      : node(wires, cudaq::gadgets::get_signature(opcode, payload)), op(opcode),
        data(payload) {}
  opcode get_opcode() const { return op; }
  const std::optional<payload> &get_payload() const { return data; }
  /// Qubit input k continues as output k, if there is one.
  std::optional<std::size_t> trace(std::size_t k) const {
    if (k >= get_wires().q_in.size())
      throw std::out_of_range("no qubit input " + std::to_string(k));
    return k < get_wires().q_out.size() ? std::optional(k) : std::nullopt;
  }

private:
  opcode op;
  std::optional<payload> data;
};

/// A circuit of semantic operations.
class semantic_circuit : public circuit<opcode_node> {
public:
  using circuit::circuit;
};

} // namespace v0
} // namespace cudaq::gadgets
