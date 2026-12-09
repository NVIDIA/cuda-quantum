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
#include <type_traits>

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
    if constexpr (std::is_same_v<decltype(f()), bool>) {
      if (!f()) {
        std::printf("FAIL: %s is invalid\n", name);
        ++failures;
      }
    } else {
      f();
    }
  } catch (std::invalid_argument &e) {
    std::printf("FAIL: %s threw: %s\n", name, e.what());
    ++failures;
  }
}

/// Expects f, a validate(), to return false without throwing.
template <typename F>
void expect_invalid(const char *name, F f) {
  try {
    if (f()) {
      std::printf("FAIL: %s is valid\n", name);
      ++failures;
    }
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

/// Builds node; its constructor checks the payload and wire counts.
void build(OpcodeNode) {}

using K = QubitKind;
using Nodes = std::vector<OpcodeNode>;

/// H a; CX a b; MEASURE_Z a -> m; X b if m.
SemanticCircuit bell_correction() {
  return SemanticCircuit(
      {{K::Real, K::Real}, {K::Real}, 0, 1}, {{"a0", "b0"}, {"b2"}, {}, {"m"}},
      Nodes{op(Opcode::H, {"a0"}, {"a1"}),
            op(Opcode::CX, {"a1", "b0"}, {"a2", "b1"}),
            op(Opcode::MEASURE_Z, {"a2"}, {}, {"m"}),
            OpcodeNode(
                Opcode::CONDITIONAL_PAULI, {{"b1"}, {"b2"}, {"m"}, {}},
                ConditionalPauli{DensePauliString::from_string("+X"), 1})});
}

/// A one-qubit circuit a -> out with nodes.
SemanticCircuit one_qubit(WireId out, Nodes nodes) {
  return SemanticCircuit({{K::Real}, {K::Real}}, {{"a"}, {out}},
                         std::move(nodes));
}
} // namespace

int main() {
  expect_ok("valid circuit", [] { return bell_correction().validate(); });
  {
    SemanticCircuit bell = bell_correction();
    Circuit<OpcodeNode> &circuit = bell;
    if (circuit.get_nodes().size() != 4 ||
        circuit.get_nodes()[2].get_wires().c_out != WireList{"m"}) {
      std::printf("FAIL: nodes through the base circuit\n");
      ++failures;
    }
    // a0 is measured; b0 continues through CX and the correction to b2.
    if (bell.trace(0) || bell.trace(1) != 0) {
      std::printf("FAIL: bell trace\n");
      ++failures;
    }
  }
  expect_ok("random bit, idle, and reset", [] {
    return SemanticCircuit(
               {{K::Real}, {K::Real}, 0, 1}, {{"a"}, {"c"}, {}, {"r"}},
               Nodes{OpcodeNode(Opcode::RANDOM_BIT, {{}, {}, {}, {"r"}}),
                     op(Opcode::IDLE, {"a"}, {"b"}),
                     op(Opcode::RESET, {"b"}, {"c"})})
        .validate();
  });
  expect_throw("boundary does not fit the signature", [] {
    SemanticCircuit({{K::Real}, {K::Real}}, {{"a", "b"}, {"c"}}, Nodes{});
  });

  // Wiring is checked at construction. Each circuit below is sound but for
  // the one flaw named.
  Signature split{{K::Real}, {K::Real, K::Real}};
  expect_throw("input not outstanding", [&] {
    SemanticCircuit(split, {{"a"}, {"a", "y"}},
                    Nodes{op(Opcode::H, {"x"}, {"y"})});
  });
  expect_throw("qubit consumed twice", [&] {
    SemanticCircuit(split, {{"a"}, {"b", "c"}},
                    Nodes{op(Opcode::CX, {"a", "a"}, {"b", "c"})});
  });
  expect_throw("wire defined twice", [] {
    one_qubit("a",
              Nodes{op(Opcode::H, {"a"}, {"b"}), op(Opcode::H, {"b"}, {"a"})});
  });
  expect_throw("bit not defined", [] {
    one_qubit("b",
              Nodes{OpcodeNode(
                  Opcode::CONDITIONAL_PAULI, {{"a"}, {"b"}, {"m"}, {}},
                  ConditionalPauli{DensePauliString::from_string("+X"), 1})});
  });
  expect_throw("input defined twice", [] {
    SemanticCircuit({{K::Real}, {K::Real}, 1}, {{"a"}, {"a"}, {"a"}}, Nodes{});
  });
  expect_throw("outstanding qubit not an output", [] {
    SemanticCircuit({{K::Real, K::Real}, {K::Real}}, {{"a", "b"}, {"a"}},
                    Nodes{});
  });
  expect_throw("output bit not defined", [] {
    SemanticCircuit({{K::Real}, {K::Real}, 0, 1}, {{"a"}, {"a"}, {}, {"m"}},
                    Nodes{});
  });
  // Qubit kinds are checked by validate().
  expect_invalid("qubit kind disagrees with node", [] {
    return SemanticCircuit({{K::Real}, {}}, {{"a"}},
                           Nodes{OpcodeNode(Opcode::DESTROY_PHANTOM, {{"a"}})})
        .validate();
  });
  expect_invalid("output kind disagrees with signature", [] {
    return SemanticCircuit({{K::Real}, {K::Phantom}}, {{"a"}, {"a"}}, Nodes{})
        .validate();
  });
  expect_throw("wire counts", [] { build(op(Opcode::CX, {"a"}, {"b"})); });
  expect_throw("conditional Pauli width", [] {
    build(OpcodeNode(Opcode::CONDITIONAL_PAULI, {{"a"}, {"b"}},
                     ConditionalPauli{DensePauliString::from_string("+ZZ")}));
  });
  expect_throw("conditional Pauli bits", [] {
    build(OpcodeNode(Opcode::CONDITIONAL_PAULI, {{"a"}, {"b"}, {"m", "n"}, {}},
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
  expect_throw("missing param", [] { build(op(Opcode::RX, {"a"}, {"b"})); });
  expect_throw("unexpected payload", [] {
    build(OpcodeNode(Opcode::X, {{"a"}, {"b"}}, ParamValue(1.0)));
  });
  expect_throw("unitary size", [] {
    build(OpcodeNode(Opcode::UNITARY, {{"a"}, {"b"}},
                     Unitary(std::vector<std::complex<double>>(2))));
  });
  expect_ok("payloads", [] {
    build(OpcodeNode(Opcode::RX, {{"a"}, {"b"}}, ParamValue("theta")));
    build(OpcodeNode(Opcode::CLIFFORD, {{"a", "b"}, {"c", "d"}},
                     CliffordImages{{DensePauliString::from_string("IX"),
                                     DensePauliString::from_string("XI")},
                                    {DensePauliString::from_string("IZ"),
                                     DensePauliString::from_string("ZI")}}));
    build(OpcodeNode(Opcode::PAULI_MEASUREMENT,
                     {{"a", "b"}, {"c", "d"}, {}, {"m"}},
                     DensePauliString::from_string("ZZ")));
    build(OpcodeNode(Opcode::DIAGONAL_UNITARY, {{"a"}, {"b"}},
                     DiagonalUnitary({1, {0, 1}})));
    build(OpcodeNode(
        Opcode::CONDITIONAL_PAULI, {{"a"}, {"b"}, {"m", "n"}, {}},
        ConditionalPauli{DensePauliString::from_string("+Z"), 2, true}));
  });

  Signature two{{K::Real, K::Real}, {K::Real, K::Real}};
  PhysicalInstructionDefinition cz_definition(
      "CZ",
      SemanticCircuit(two, {{"a", "b"}, {"c", "d"}},
                      Nodes{op(Opcode::CZ, {"a", "b"}, {"c", "d"})}),
      two);
  auto native = std::make_shared<PhysicalInstructionSet>(
      "native", std::vector{cz_definition});
  expect_throw("action not valid", [] {
    PhysicalInstructionDefinition("lost", one_qubit("b", Nodes{}),
                                  {{K::Real}, {K::Real}});
  });
  // A pass-through qubit takes the declared kind, real or phantom.
  expect_ok("pass-through phantom", [] {
    PhysicalInstructionDefinition(
        "idle",
        SemanticCircuit({{K::Phantom}, {K::Phantom}}, {{"a"}, {"a"}}, Nodes{}),
        {{K::Phantom}, {K::Phantom}});
  });
  expect_throw("signature counts", [] {
    PhysicalInstructionDefinition("idle", one_qubit("a", Nodes{}),
                                  {{K::Real}, {}});
  });
  expect_throw("duplicate instruction", [&] {
    PhysicalInstructionSet("native", {cz_definition, cz_definition});
  });
  auto physical = [&](std::vector<InstructionNode> nodes) {
    return InstructionCircuit(native, two, {{"a", "b"}, {"c", "d"}},
                              std::move(nodes));
  };
  expect_ok("instruction", [&] {
    InstructionCircuit circuit =
        physical({InstructionNode(native, "CZ", {{"a", "b"}, {"c", "d"}})});
    return circuit.validate() && circuit.trace(1) == 1;
  });
  expect_throw("instruction wire count",
               [&] { InstructionNode(native, "CZ", {{"a"}, {"c"}}); });
  expect_throw("instruction not in the set",
               [&] { InstructionNode(native, "T", {{"a", "b"}, {"c", "d"}}); });
  expect_ok("instruction from another set", [&] {
    auto other = std::make_shared<PhysicalInstructionSet>(
        "other", std::vector{cz_definition});
    return !physical({InstructionNode(other, "CZ", {{"a", "b"}, {"c", "d"}})})
                .validate();
  });

  // Ports traced: a -> H -> RESET -> out 1, b measured destructively, c
  // straight to out 2, out 0 prepared.
  {
    Signature signature{
        {K::Real, K::Real, K::Real}, {K::Real, K::Real, K::Real}, 0, 1};
    PhysicalInstructionDefinition def(
        "composite",
        SemanticCircuit(signature,
                        {{"a", "b", "c"}, {"p", "a2", "c"}, {}, {"m"}},
                        Nodes{op(Opcode::H, {"a"}, {"a1"}),
                              op(Opcode::RESET, {"a1"}, {"a2"}),
                              op(Opcode::MEASURE_Z, {"b"}, {}, {"m"}),
                              op(Opcode::PREPARE_Z, {}, {"p"})}),
        signature);
    if (def.trace(0) != 1 || def.trace(1) || def.trace(2) != 2) {
      std::printf("FAIL: port map\n");
      ++failures;
    }
  }

  // Phantom ports: input a is destroyed, output p created.
  {
    Signature signature{{K::Phantom, K::Real}, {K::Real, K::Phantom}, 0, 0};
    PhysicalInstructionDefinition def(
        "phantom",
        SemanticCircuit(signature, {{"a", "b"}, {"b", "p"}},
                        Nodes{OpcodeNode(Opcode::DESTROY_PHANTOM, {{"a"}}),
                              OpcodeNode(Opcode::CREATE_PHANTOM, {{}, {"p"}})}),
        signature);
    if (def.get_signature() != signature) {
      std::printf("FAIL: phantom signature\n");
      ++failures;
    }
  }

  return failures;
}
