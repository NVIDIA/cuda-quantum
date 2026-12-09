/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/circuit/Standard.h"
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cudaq::gadgets {
inline namespace v0 {
namespace {
/// Payload alternatives, in Payload's order.
enum class PayloadKind : u32 {
  Param,
  DensePauliString,
  CliffordImages,
  ConditionalPauli,
  DiagonalUnitary,
  Unitary,
};

/// Numbers of qubit and classical inputs and outputs.
struct Counts {
  std::size_t qIn = 0;
  std::size_t qOut = 0;
  std::size_t cIn = 0;
  std::size_t cOut = 0;
};

struct Entry {
  Opcode opcode;
  const char *name;
  /// Unused for variable-width opcodes.
  Counts counts;
  /// Variable width when the payload is other than a Param.
  std::optional<PayloadKind> payload;
  /// The kind of every qubit the opcode touches.
  QubitKind kind = QubitKind::Real;
};
} // namespace

static Signature makeSignature(Counts counts,
                               QubitKind kind = QubitKind::Real) {
  return {std::vector<QubitKind>(counts.qIn, kind),
          std::vector<QubitKind>(counts.qOut, kind), counts.cIn, counts.cOut};
}

static constexpr Entry gate(Opcode op, const char *name, std::size_t width) {
  return {op, name, {width, width, 0, 0}, {}};
}
static constexpr Entry rotation(Opcode op, const char *name) {
  return {op, name, {1, 1, 0, 0}, PayloadKind::Param};
}
static constexpr Entry prepare(Opcode op, const char *name, std::size_t width) {
  return {op, name, {0, width, 0, 0}, {}};
}
static constexpr Entry measure(Opcode op, const char *name, std::size_t width) {
  return {op, name, {width, 0, 0, width}, {}};
}
static constexpr Entry variable(Opcode op, const char *name,
                                PayloadKind payload) {
  return {op, name, {}, payload};
}

/// Indexed by Opcode.
constexpr Entry entries[] = {
    gate(Opcode::I, "I", 1),
    gate(Opcode::X, "X", 1),
    gate(Opcode::Y, "Y", 1),
    gate(Opcode::Z, "Z", 1),
    gate(Opcode::H, "H", 1),
    gate(Opcode::S, "S", 1),
    gate(Opcode::SX, "SX", 1),
    gate(Opcode::SY, "SY", 1),
    gate(Opcode::CX, "CX", 2),
    gate(Opcode::CZ, "CZ", 2),
    gate(Opcode::CY, "CY", 2),
    gate(Opcode::SWAP, "SWAP", 2),
    variable(Opcode::CLIFFORD, "CLIFFORD", PayloadKind::CliffordImages),
    prepare(Opcode::PREPARE_X, "PREPARE_X", 1),
    prepare(Opcode::PREPARE_Y, "PREPARE_Y", 1),
    prepare(Opcode::PREPARE_Z, "PREPARE_Z", 1),
    measure(Opcode::MEASURE_X, "MEASURE_X", 1),
    measure(Opcode::MEASURE_Y, "MEASURE_Y", 1),
    measure(Opcode::MEASURE_Z, "MEASURE_Z", 1),
    measure(Opcode::BELL_MEASURE, "BELL_MEASURE", 2),
    prepare(Opcode::BELL_PREPARE, "BELL_PREPARE", 2),
    gate(Opcode::RESET, "RESET", 1),
    gate(Opcode::IDLE, "IDLE", 1),
    {Opcode::RANDOM_BIT, "RANDOM_BIT", {0, 0, 0, 1}, {}},
    {Opcode::CREATE_PHANTOM,
     "CREATE_PHANTOM",
     {0, 1, 0, 0},
     {},
     QubitKind::Phantom},
    {Opcode::DESTROY_PHANTOM,
     "DESTROY_PHANTOM",
     {1, 0, 0, 0},
     {},
     QubitKind::Phantom},
    variable(Opcode::PAULI_MEASUREMENT, "PAULI_MEASUREMENT",
             PayloadKind::DensePauliString),
    variable(Opcode::CONDITIONAL_PAULI, "CONDITIONAL_PAULI",
             PayloadKind::ConditionalPauli),
    gate(Opcode::T, "T", 1),
    gate(Opcode::SQRT_T, "SQRT_T", 1),
    gate(Opcode::CS, "CS", 2),
    gate(Opcode::CCZ, "CCZ", 3),
    gate(Opcode::CCX, "CCX", 3),
    gate(Opcode::CSWAP, "CSWAP", 3),
    rotation(Opcode::RX, "RX"),
    rotation(Opcode::RY, "RY"),
    rotation(Opcode::RZ, "RZ"),
    variable(Opcode::DIAGONAL_UNITARY, "DIAGONAL_UNITARY",
             PayloadKind::DiagonalUnitary),
    variable(Opcode::UNITARY, "UNITARY", PayloadKind::Unitary),
};

constexpr std::pair<const char *, Opcode> aliases[] = {
    {"NOT", Opcode::X},
    {"CNOT", Opcode::CX},
    {"PREPARE_ZERO", Opcode::PREPARE_Z},
    {"PREPARE_PLUS", Opcode::PREPARE_X},
    {"TOFFOLI", Opcode::CCX},
    {"FREDKIN", Opcode::CSWAP},
};

static constexpr bool entriesInOpcodeOrder() {
  for (u32 i = 0; i < std::size(entries); ++i)
    if (static_cast<u32>(entries[i].opcode) != i)
      return false;
  return true;
}
static_assert(entriesInOpcodeOrder() && std::size(entries) == numOpcodes);
template <PayloadKind kind, typename T>
constexpr bool payloadIs = std::is_same_v<
    std::variant_alternative_t<static_cast<std::size_t>(kind), Payload>, T>;
static_assert(payloadIs<PayloadKind::Param, ParamValue> &&
              payloadIs<PayloadKind::DensePauliString, DensePauliString> &&
              payloadIs<PayloadKind::CliffordImages, CliffordImages> &&
              payloadIs<PayloadKind::ConditionalPauli, ConditionalPauli> &&
              payloadIs<PayloadKind::DiagonalUnitary, DiagonalUnitary> &&
              payloadIs<PayloadKind::Unitary, Unitary>);

Signature getSignature(Opcode opcode, const std::optional<Payload> &payload) {
  Entry entry = entries[static_cast<u32>(opcode)];
  if (payload.has_value() != entry.payload.has_value() ||
      (payload && payload->index() != static_cast<std::size_t>(*entry.payload)))
    throw std::invalid_argument("payload does not match the opcode");
  if (!entry.payload || *entry.payload == PayloadKind::Param)
    return makeSignature(entry.counts, entry.kind);

  std::size_t n = 0, cIn = 0, cOut = 0;
  switch (opcode) {
  case Opcode::CLIFFORD:
    n = std::get<CliffordImages>(*payload).size();
    break;
  case Opcode::PAULI_MEASUREMENT:
    n = std::get<DensePauliString>(*payload).size();
    cOut = 1; // The parity.
    break;
  case Opcode::CONDITIONAL_PAULI: {
    auto &conditional = std::get<ConditionalPauli>(*payload);
    n = conditional.pauli.size();
    cIn = conditional.numBits;
    break;
  }
  case Opcode::DIAGONAL_UNITARY:
    n = std::get<DiagonalUnitary>(*payload).size();
    break;
  default: // UNITARY
    n = std::get<Unitary>(*payload).size();
  }
  return makeSignature({n, n, cIn, cOut});
}

std::string_view toString(Opcode opcode) {
  return entries[static_cast<u32>(opcode)].name;
}

std::optional<Opcode> findOpcode(std::string_view name) {
  for (Entry entry : entries)
    if (name == entry.name)
      return entry.opcode;
  for (auto &[alias, opcode] : aliases)
    if (name == alias)
      return opcode;
  return std::nullopt;
}

} // namespace v0
} // namespace cudaq::gadgets
