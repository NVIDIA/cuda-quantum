/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/circuit/standard.h"
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cudaq::gadgets {
inline namespace v0 {
namespace {
/// The alternatives of payload, in order.
enum class payload_kind : u32 {
  param,
  dense_pauli_string,
  clifford_images,
  conditional_pauli,
  diagonal_unitary,
  unitary,
};

/// Numbers of qubit and classical inputs and outputs.
struct counts {
  std::size_t q_in = 0;
  std::size_t q_out = 0;
  std::size_t c_in = 0;
  std::size_t c_out = 0;
};

struct entry {
  opcode op;
  const char *name;
  /// Unused for variable-width opcodes.
  counts arity;
  /// Variable width when the payload is other than a param.
  std::optional<payload_kind> payload;
  /// The kind of every qubit the opcode touches.
  qubit_kind kind = qubit_kind::real;
};
} // namespace

static signature make_signature(counts counts,
                                qubit_kind kind = qubit_kind::real) {
  return {std::vector<qubit_kind>(counts.q_in, kind),
          std::vector<qubit_kind>(counts.q_out, kind), counts.c_in,
          counts.c_out};
}

static constexpr entry gate(opcode op, const char *name, std::size_t width) {
  return {op, name, {width, width, 0, 0}, {}};
}
static constexpr entry rotation(opcode op, const char *name) {
  return {op, name, {1, 1, 0, 0}, payload_kind::param};
}
static constexpr entry prepare(opcode op, const char *name, std::size_t width) {
  return {op, name, {0, width, 0, 0}, {}};
}
static constexpr entry measure(opcode op, const char *name, std::size_t width) {
  return {op, name, {width, 0, 0, width}, {}};
}
static constexpr entry variable(opcode op, const char *name,
                                payload_kind payload) {
  return {op, name, {}, payload};
}

/// Indexed by opcode.
constexpr entry entries[] = {
    gate(opcode::I, "I", 1),
    gate(opcode::X, "X", 1),
    gate(opcode::Y, "Y", 1),
    gate(opcode::Z, "Z", 1),
    gate(opcode::H, "H", 1),
    gate(opcode::S, "S", 1),
    gate(opcode::SX, "SX", 1),
    gate(opcode::SY, "SY", 1),
    gate(opcode::CX, "CX", 2),
    gate(opcode::CZ, "CZ", 2),
    gate(opcode::CY, "CY", 2),
    gate(opcode::SWAP, "SWAP", 2),
    variable(opcode::CLIFFORD, "CLIFFORD", payload_kind::clifford_images),
    prepare(opcode::PREPARE_X, "PREPARE_X", 1),
    prepare(opcode::PREPARE_Y, "PREPARE_Y", 1),
    prepare(opcode::PREPARE_Z, "PREPARE_Z", 1),
    measure(opcode::MEASURE_X, "MEASURE_X", 1),
    measure(opcode::MEASURE_Y, "MEASURE_Y", 1),
    measure(opcode::MEASURE_Z, "MEASURE_Z", 1),
    measure(opcode::BELL_MEASURE, "BELL_MEASURE", 2),
    prepare(opcode::BELL_PREPARE, "BELL_PREPARE", 2),
    gate(opcode::RESET, "RESET", 1),
    gate(opcode::IDLE, "IDLE", 1),
    {opcode::RANDOM_BIT, "RANDOM_BIT", {0, 0, 0, 1}, {}},
    {opcode::CREATE_PHANTOM,
     "CREATE_PHANTOM",
     {0, 1, 0, 0},
     {},
     qubit_kind::phantom},
    {opcode::DESTROY_PHANTOM,
     "DESTROY_PHANTOM",
     {1, 0, 0, 0},
     {},
     qubit_kind::phantom},
    variable(opcode::PAULI_MEASUREMENT, "PAULI_MEASUREMENT",
             payload_kind::dense_pauli_string),
    variable(opcode::CONDITIONAL_PAULI, "CONDITIONAL_PAULI",
             payload_kind::conditional_pauli),
    gate(opcode::T, "T", 1),
    gate(opcode::SQRT_T, "SQRT_T", 1),
    gate(opcode::CS, "CS", 2),
    gate(opcode::CCZ, "CCZ", 3),
    gate(opcode::CCX, "CCX", 3),
    gate(opcode::CSWAP, "CSWAP", 3),
    rotation(opcode::RX, "RX"),
    rotation(opcode::RY, "RY"),
    rotation(opcode::RZ, "RZ"),
    variable(opcode::DIAGONAL_UNITARY, "DIAGONAL_UNITARY",
             payload_kind::diagonal_unitary),
    variable(opcode::UNITARY, "UNITARY", payload_kind::unitary),
};

constexpr std::pair<const char *, opcode> aliases[] = {
    {"NOT", opcode::X},
    {"CNOT", opcode::CX},
    {"PREPARE_ZERO", opcode::PREPARE_Z},
    {"PREPARE_PLUS", opcode::PREPARE_X},
    {"TOFFOLI", opcode::CCX},
    {"FREDKIN", opcode::CSWAP},
};

static constexpr bool entries_in_opcode_order() {
  for (u32 i = 0; i < std::size(entries); ++i)
    if (static_cast<u32>(entries[i].op) != i)
      return false;
  return true;
}
static_assert(entries_in_opcode_order() && std::size(entries) == num_opcodes);
template <payload_kind kind, typename T>
constexpr bool payload_is = std::is_same_v<
    std::variant_alternative_t<static_cast<std::size_t>(kind), payload>, T>;
static_assert(
    payload_is<payload_kind::param, param_value> &&
    payload_is<payload_kind::dense_pauli_string, dense_pauli_string> &&
    payload_is<payload_kind::clifford_images, clifford_images> &&
    payload_is<payload_kind::conditional_pauli, conditional_pauli> &&
    payload_is<payload_kind::diagonal_unitary, diagonal_unitary> &&
    payload_is<payload_kind::unitary, unitary>);

signature get_signature(opcode opcode, const std::optional<payload> &payload) {
  entry entry = entries[static_cast<u32>(opcode)];
  if (payload.has_value() != entry.payload.has_value() ||
      (payload && payload->index() != static_cast<std::size_t>(*entry.payload)))
    throw std::invalid_argument("payload does not match the opcode");
  if (!entry.payload || *entry.payload == payload_kind::param)
    return make_signature(entry.arity, entry.kind);

  std::size_t n = 0, c_in = 0, c_out = 0;
  switch (opcode) {
  case opcode::CLIFFORD:
    n = std::get<clifford_images>(*payload).size();
    break;
  case opcode::PAULI_MEASUREMENT:
    n = std::get<dense_pauli_string>(*payload).size();
    c_out = 1; // The parity.
    break;
  case opcode::CONDITIONAL_PAULI: {
    auto &conditional = std::get<conditional_pauli>(*payload);
    n = conditional.pauli.size();
    c_in = conditional.num_bits;
    break;
  }
  case opcode::DIAGONAL_UNITARY:
    n = std::get<diagonal_unitary>(*payload).size();
    break;
  default: // UNITARY
    n = std::get<unitary>(*payload).size();
  }
  return make_signature({n, n, c_in, c_out});
}

std::string_view to_string(opcode opcode) {
  return entries[static_cast<u32>(opcode)].name;
}

std::optional<opcode> find_opcode(std::string_view name) {
  for (entry entry : entries)
    if (name == entry.name)
      return entry.op;
  for (auto &[alias, opcode] : aliases)
    if (name == alias)
      return opcode;
  return std::nullopt;
}

} // namespace v0
} // namespace cudaq::gadgets
