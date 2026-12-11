/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/circuit/standard.h"
#include <cassert>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cudaq::gadgets {
inline namespace v0 {
namespace {
/// The alternatives of payload, in order.
enum class payload_kind : std::uint32_t {
  param,
  dense_pauli_string,
  clifford_images,
  conditional_pauli,
  diagonal_unitary,
  unitary,
};

/// Numbers of qubit and classical inputs and outputs.
struct counts {
  std::size_t qubit_inputs = 0;
  std::size_t qubit_outputs = 0;
  std::size_t bit_inputs = 0;
  std::size_t bit_outputs = 0;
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
  return {std::vector<qubit_kind>(counts.qubit_inputs, kind),
          std::vector<qubit_kind>(counts.qubit_outputs, kind),
          counts.bit_inputs, counts.bit_outputs};
}

static constexpr entry make_gate(opcode op, const char *name,
                                 std::size_t width) {
  return {op, name, {width, width, 0, 0}, {}};
}
static constexpr entry make_rotation(opcode op, const char *name) {
  return {op, name, {1, 1, 0, 0}, payload_kind::param};
}
static constexpr entry make_prepare(opcode op, const char *name,
                                    std::size_t width) {
  return {op, name, {0, width, 0, 0}, {}};
}
static constexpr entry make_measure(opcode op, const char *name,
                                    std::size_t width) {
  return {op, name, {width, 0, 0, width}, {}};
}
static constexpr entry make_variable(opcode op, const char *name,
                                     payload_kind payload) {
  return {op, name, {}, payload};
}

/// Indexed by opcode.
constexpr entry entries[] = {
    make_gate(opcode::I, "I", 1),
    make_gate(opcode::X, "X", 1),
    make_gate(opcode::Y, "Y", 1),
    make_gate(opcode::Z, "Z", 1),
    make_gate(opcode::H, "H", 1),
    make_gate(opcode::S, "S", 1),
    make_gate(opcode::SX, "SX", 1),
    make_gate(opcode::SY, "SY", 1),
    make_gate(opcode::CX, "CX", 2),
    make_gate(opcode::CZ, "CZ", 2),
    make_gate(opcode::CY, "CY", 2),
    make_gate(opcode::Swap, "SWAP", 2),
    make_variable(opcode::Clifford, "CLIFFORD", payload_kind::clifford_images),
    make_prepare(opcode::PrepareX, "PREPARE_X", 1),
    make_prepare(opcode::PrepareY, "PREPARE_Y", 1),
    make_prepare(opcode::PrepareZ, "PREPARE_Z", 1),
    make_measure(opcode::MeasureX, "MEASURE_X", 1),
    make_measure(opcode::MeasureY, "MEASURE_Y", 1),
    make_measure(opcode::MeasureZ, "MEASURE_Z", 1),
    make_measure(opcode::BellMeasure, "BELL_MEASURE", 2),
    make_prepare(opcode::BellPrepare, "BELL_PREPARE", 2),
    make_gate(opcode::Reset, "RESET", 1),
    make_gate(opcode::Idle, "IDLE", 1),
    {opcode::RandomBit, "RANDOM_BIT", {0, 0, 0, 1}, {}},
    {opcode::CreatePhantom,
     "CREATE_PHANTOM",
     {0, 1, 0, 0},
     {},
     qubit_kind::phantom},
    {opcode::DestroyPhantom,
     "DESTROY_PHANTOM",
     {1, 0, 0, 0},
     {},
     qubit_kind::phantom},
    make_variable(opcode::PauliMeasurement, "PAULI_MEASUREMENT",
                  payload_kind::dense_pauli_string),
    make_variable(opcode::ConditionalPauli, "CONDITIONAL_PAULI",
                  payload_kind::conditional_pauli),
    make_gate(opcode::T, "T", 1),
    make_gate(opcode::SqrtT, "SQRT_T", 1),
    make_gate(opcode::CS, "CS", 2),
    make_gate(opcode::CCZ, "CCZ", 3),
    make_gate(opcode::CCX, "CCX", 3),
    make_gate(opcode::CSwap, "CSWAP", 3),
    make_rotation(opcode::RX, "RX"),
    make_rotation(opcode::RY, "RY"),
    make_rotation(opcode::RZ, "RZ"),
    make_variable(opcode::DiagonalUnitary, "DIAGONAL_UNITARY",
                  payload_kind::diagonal_unitary),
    make_variable(opcode::Unitary, "UNITARY", payload_kind::unitary),
};

constexpr std::pair<const char *, opcode> aliases[] = {
    {"NOT", opcode::X},
    {"CNOT", opcode::CX},
    {"PREPARE_ZERO", opcode::PrepareZ},
    {"PREPARE_PLUS", opcode::PrepareX},
    {"TOFFOLI", opcode::CCX},
    {"FREDKIN", opcode::CSwap},
};

static constexpr bool entries_in_opcode_order() {
  for (std::uint32_t i = 0; i < std::size(entries); ++i)
    if (static_cast<std::uint32_t>(entries[i].op) != i)
      return false;
  return true;
}
static_assert(entries_in_opcode_order() && std::size(entries) == num_opcodes);

/// The table entry of op; throws std::out_of_range for an invalid opcode.
static const entry &entry_of(opcode op) {
  auto index = static_cast<std::uint32_t>(op);
  if (index >= num_opcodes)
    throw std::out_of_range("invalid opcode " + std::to_string(index));
  return entries[index];
}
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
  auto &entry = entry_of(opcode);
  if (payload.has_value() != entry.payload.has_value() ||
      (payload && payload->index() != static_cast<std::size_t>(*entry.payload)))
    throw std::invalid_argument("payload does not match the opcode");
  if (!entry.payload || *entry.payload == payload_kind::param)
    return make_signature(entry.arity, entry.kind);

  std::size_t n = 0, bit_inputs = 0, bit_outputs = 0;
  switch (opcode) {
  case opcode::Clifford:
    n = std::get<clifford_images>(*payload).get_num_qubits();
    break;
  case opcode::PauliMeasurement:
    n = std::get<dense_pauli_string>(*payload).size();
    bit_outputs = 1; // The parity.
    break;
  case opcode::ConditionalPauli: {
    auto &conditional = std::get<conditional_pauli>(*payload);
    n = conditional.pauli.size();
    bit_inputs = conditional.num_bits;
    break;
  }
  case opcode::DiagonalUnitary:
    n = std::get<diagonal_unitary>(*payload).get_num_qubits();
    break;
  case opcode::Unitary:
    n = std::get<unitary>(*payload).get_num_qubits();
    break;
  default:
    assert(false && "fixed-width opcodes return above");
  }
  return make_signature({n, n, bit_inputs, bit_outputs});
}

std::string_view to_string(opcode opcode) { return entry_of(opcode).name; }

std::optional<opcode> find_opcode(std::string_view name) {
  for (auto &entry : entries)
    if (name == entry.name)
      return entry.op;
  for (auto &[alias, opcode] : aliases)
    if (name == alias)
      return opcode;
  return std::nullopt;
}

} // namespace v0
} // namespace cudaq::gadgets
