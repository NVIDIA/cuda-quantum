/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/circuit/Instructions.h"
#include <cstdio>
#include <memory>

using namespace cudaq::gadgets;
using WireList = std::vector<WireId>;

namespace {
int failures = 0;

template <typename F>
void expect_throw(const char *name, F f) {
  try {
    f();
  } catch (std::invalid_argument &) {
    return;
  }
  std::printf("FAIL: %s did not throw\n", name);
  ++failures;
}

template <typename F>
void expect_ok(const char *name, F f) {
  try {
    f();
  } catch (std::invalid_argument &e) {
    std::printf("FAIL: %s threw: %s\n", name, e.what());
    ++failures;
  }
}

OpcodeNode op(Opcode opcode, WireList q_in, WireList q_out,
              WireList c_out = {}) {
  return OpcodeNode(opcode,
                    {std::move(q_in), std::move(q_out), {}, std::move(c_out)});
}

/// Appends node to an empty semantic circuit.
void append(OpcodeNode node) { SemanticCircuit().append(std::move(node)); }

/// H a; CX a b; MEASURE_Z a -> m; X b if m.
SemanticCircuit bell_correction() {
  SemanticCircuit circuit({{"a0", "b0"}, {"b2"}, {}, {"m"}});
  circuit.append(Opcode::H, {{"a0"}, {"a1"}});
  circuit.append(Opcode::CX, {{"a1", "b0"}, {"a2", "b1"}});
  std::size_t index =
      circuit.append(Opcode::MEASURE_Z, {{"a2"}, {}, {}, {"m"}});
  if (index != 2) {
    std::printf("FAIL: append result\n");
    ++failures;
  }
  circuit.append(Opcode::CONDITIONAL_PAULI, {{"b1"}, {"b2"}, {"m"}, {}},
                 ConditionalPauli{DensePauliString::from_string("+X"), 1});
  return circuit;
}
} // namespace

int main() {
  expect_ok("valid circuit", [] { bell_correction().validate(); });
  {
    SemanticCircuit bell = bell_correction();
    Circuit<OpcodeNode> &circuit = bell;
    if (circuit.get_nodes().size() != 4 ||
        circuit.get_nodes()[2].get_wires().c_out != WireList{"m"}) {
      std::printf("FAIL: nodes through the base circuit\n");
      ++failures;
    }
  }
  expect_ok("random bit, idle, and reset", [] {
    SemanticCircuit circuit({{"a"}, {"c"}, {}, {"r"}});
    circuit.append(OpcodeNode(Opcode::RANDOM_BIT, {{}, {}, {}, {"r"}}));
    circuit.append(op(Opcode::IDLE, {"a"}, {"b"}));
    circuit.append(op(Opcode::RESET, {"b"}, {"c"}));
    circuit.validate();
  });

  expect_throw("wire counts", [] { append(op(Opcode::CX, {"a"}, {"b"})); });
  expect_throw("conditional Pauli width", [] {
    append(OpcodeNode(Opcode::CONDITIONAL_PAULI, {{"a"}, {"b"}},
                      ConditionalPauli{DensePauliString::from_string("+ZZ")}));
  });
  expect_throw("conditional Pauli bits", [] {
    append(
        OpcodeNode(Opcode::CONDITIONAL_PAULI, {{"a"}, {"b"}, {"m", "n"}, {}},
                   ConditionalPauli{DensePauliString::from_string("+Z"), 1}));
  });
  expect_throw("Clifford images", [] {
    CliffordImages({DensePauliString::from_string("X")},
                   {DensePauliString::from_string("ZZ")});
  });
  expect_throw("imaginary phase", [] { DensePauliString::from_string("+iZ"); });
  if (DensePauliString::from_string("-XIZ").to_string() != "-XIZ" ||
      DensePauliString::from_string("Y").to_string() != "+Y" ||
      DensePauliString::from_string("-XYZ")[1] != Pauli::Y ||
      !DensePauliString::from_string("-XYZ").is_negative()) {
    std::printf("FAIL: Pauli string round trip\n");
    ++failures;
  }
  expect_throw("missing param", [] { append(op(Opcode::RX, {"a"}, {"b"})); });
  expect_throw("unexpected payload", [] {
    append(OpcodeNode(Opcode::X, {{"a"}, {"b"}}, ParamValue(1.0)));
  });
  expect_throw("unitary size", [] {
    append(OpcodeNode(Opcode::UNITARY, {{"a"}, {"b"}},
                      Unitary(std::vector<std::complex<double>>(2))));
  });
  expect_ok("payloads", [] {
    append(OpcodeNode(Opcode::RX, {{"a"}, {"b"}}, ParamValue("theta")));
    append(OpcodeNode(Opcode::CLIFFORD, {{"a", "b"}, {"c", "d"}},
                      CliffordImages{{DensePauliString::from_string("IX"),
                                      DensePauliString::from_string("XI")},
                                     {DensePauliString::from_string("IZ"),
                                      DensePauliString::from_string("ZI")}}));
    append(OpcodeNode(Opcode::PAULI_MEASUREMENT,
                      {{"a", "b"}, {"c", "d"}, {}, {"m"}},
                      DensePauliString::from_string("ZZ")));
    append(OpcodeNode(Opcode::DIAGONAL_UNITARY, {{"a"}, {"b"}},
                      DiagonalUnitary({1, {0, 1}})));
    append(OpcodeNode(
        Opcode::CONDITIONAL_PAULI, {{"a"}, {"b"}, {"m", "n"}, {}},
        ConditionalPauli{DensePauliString::from_string("+Z"), 2, true}));
  });

  SemanticCircuit cz({{"a", "b"}, {"c", "d"}});
  cz.append(op(Opcode::CZ, {"a", "b"}, {"c", "d"}));
  using K = QubitKind;
  PhysicalInstructionDefinition cz_definition(
      "CZ", std::move(cz), {{K::Real, K::Real}, {K::Real, K::Real}});
  auto native = std::make_shared<PhysicalInstructionSet>(
      "native", std::vector{cz_definition});
  std::size_t cz_index = *native->index_of("CZ");
  expect_throw("input reaching no output", [&] {
    PhysicalInstructionDefinition("lost", SemanticCircuit({{"a"}, {"b"}}),
                                  {{K::Real}, {K::Real}});
  });
  // A pass-through qubit takes the declared kind, real or phantom.
  expect_ok("pass-through phantom", [&] {
    PhysicalInstructionDefinition("idle", SemanticCircuit({{"a"}, {"a"}}),
                                  {{K::Phantom}, {K::Phantom}});
  });
  expect_throw("pass-through changes kind", [&] {
    PhysicalInstructionDefinition("idle", SemanticCircuit({{"a"}, {"a"}}),
                                  {{K::Real}, {K::Phantom}});
  });
  expect_throw("signature counts", [&] {
    SemanticCircuit action({{"a"}, {"a"}});
    PhysicalInstructionDefinition("idle", action, {{K::Real}, {}});
  });
  expect_throw("signature kind disagrees with node", [&] {
    SemanticCircuit action({{"a"}, {}});
    action.append(Opcode::DESTROY_PHANTOM, {{"a"}, {}});
    PhysicalInstructionDefinition("destroy", action, {{K::Real}, {}});
  });
  expect_throw("duplicate instruction", [&] {
    PhysicalInstructionSet("native", {cz_definition, cz_definition});
  });
  auto physical = [&] {
    return InstructionCircuit(native, {{"a", "b"}, {"c", "d"}});
  };
  expect_ok("instruction", [&] {
    InstructionCircuit circuit = physical();
    circuit.append(cz_index, {{"a", "b"}, {"c", "d"}});
    circuit.validate();
  });
  expect_throw("instruction wire count", [&] {
    physical().append(InstructionNode(cz_index, {{"a"}, {"c"}}));
  });
  expect_throw("instruction not in the set", [&] {
    physical().append(InstructionNode(cz_index + 1, {{"a", "b"}, {"c", "d"}}));
  });

  // Ports traced: a -> H -> RESET -> out 1, b measured destructively, c
  // straight to out 2, out 0 prepared.
  {
    SemanticCircuit action({{"a", "b", "c"}, {"p", "a2", "c"}, {}, {"m"}});
    action.append(op(Opcode::H, {"a"}, {"a1"}));
    action.append(op(Opcode::RESET, {"a1"}, {"a2"}));
    action.append(op(Opcode::MEASURE_Z, {"b"}, {}, {"m"}));
    action.append(op(Opcode::PREPARE_Z, {}, {"p"}));
    PhysicalInstructionDefinition def(
        "composite", std::move(action),
        {{K::Real, K::Real, K::Real}, {K::Real, K::Real, K::Real}, 0, 1});
    std::vector<std::pair<std::size_t, std::size_t>> port_map = {{0, 1},
                                                                 {2, 2}};
    if (def.get_port_map() != port_map) {
      std::printf("FAIL: port map\n");
      ++failures;
    }
  }

  // Phantom ports: input a is destroyed, output p created.
  {
    SemanticCircuit action({{"a", "b"}, {"b", "p"}});
    action.append(Opcode::DESTROY_PHANTOM, {{"a"}, {}});
    action.append(Opcode::CREATE_PHANTOM, {{}, {"p"}});
    Signature signature{{K::Phantom, K::Real}, {K::Real, K::Phantom}, 0, 0};
    PhysicalInstructionDefinition def("phantom", std::move(action), signature);
    if (def.get_signature() != signature) {
      std::printf("FAIL: phantom signature\n");
      ++failures;
    }
  }

  return failures;
}
