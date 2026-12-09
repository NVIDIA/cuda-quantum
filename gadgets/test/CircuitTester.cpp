/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/circuit/Instructions.h"
#include <cmath>
#include <cstdio>
#include <memory>
#include <type_traits>

using namespace cudaq::gadgets;
using WireList = std::vector<WireId>;

namespace {
int failures = 0;

template <typename F>
void expectThrow(const char *name, F f) {
  try {
    f();
  } catch (std::invalid_argument &) {
    return;
  }
  std::printf("FAIL: %s did not throw\n", name);
  ++failures;
}

template <typename F>
void expectOk(const char *name, F f) {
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
void expectInvalid(const char *name, F f) {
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

OpcodeNode op(Opcode opcode, WireList qIn, WireList qOut, WireList cOut = {}) {
  return OpcodeNode(opcode,
                    {std::move(qIn), std::move(qOut), {}, std::move(cOut)});
}

/// Builds node; its constructor checks the payload and wire counts.
void build(OpcodeNode) {}

using K = QubitKind;
using Nodes = std::vector<OpcodeNode>;

/// H a; CX a b; MEASURE_Z a -> m; X b if m.
SemanticCircuit bellCorrection() {
  return SemanticCircuit(
      {{K::Real, K::Real}, {K::Real}, 0, 1}, {{"a0", "b0"}, {"b2"}, {}, {"m"}},
      Nodes{
          op(Opcode::H, {"a0"}, {"a1"}),
          op(Opcode::CX, {"a1", "b0"}, {"a2", "b1"}),
          op(Opcode::MEASURE_Z, {"a2"}, {}, {"m"}),
          OpcodeNode(Opcode::CONDITIONAL_PAULI, {{"b1"}, {"b2"}, {"m"}, {}},
                     ConditionalPauli{DensePauliString::fromString("+X"), 1})});
}

/// A one-qubit circuit a -> out with nodes.
SemanticCircuit oneQubit(WireId out, Nodes nodes) {
  return SemanticCircuit({{K::Real}, {K::Real}}, {{"a"}, {out}},
                         std::move(nodes));
}
} // namespace

int main() {
  expectOk("valid circuit", [] { return bellCorrection().validate(); });
  {
    SemanticCircuit bell = bellCorrection();
    Circuit<OpcodeNode> &circuit = bell;
    if (circuit.getNodes().size() != 4 ||
        circuit.getNodes()[2].getWires().cOut != WireList{"m"}) {
      std::printf("FAIL: nodes through the base circuit\n");
      ++failures;
    }
    // a0 is measured; b0 continues through CX and the correction to b2.
    if (bell.trace(0) || bell.trace(1) != 0) {
      std::printf("FAIL: bell trace\n");
      ++failures;
    }
  }
  expectOk("random bit, idle, and reset", [] {
    return SemanticCircuit(
               {{K::Real}, {K::Real}, 0, 1}, {{"a"}, {"c"}, {}, {"r"}},
               Nodes{OpcodeNode(Opcode::RANDOM_BIT, {{}, {}, {}, {"r"}}),
                     op(Opcode::IDLE, {"a"}, {"b"}),
                     op(Opcode::RESET, {"b"}, {"c"})})
        .validate();
  });
  expectThrow("boundary does not fit the signature", [] {
    SemanticCircuit({{K::Real}, {K::Real}}, {{"a", "b"}, {"c"}}, Nodes{});
  });

  // Wiring is checked at construction. Each circuit below is sound but for
  // the one flaw named.
  Signature split{{K::Real}, {K::Real, K::Real}};
  expectThrow("input not outstanding", [&] {
    SemanticCircuit(split, {{"a"}, {"a", "y"}},
                    Nodes{op(Opcode::H, {"x"}, {"y"})});
  });
  expectThrow("qubit consumed twice", [&] {
    SemanticCircuit(split, {{"a"}, {"b", "c"}},
                    Nodes{op(Opcode::CX, {"a", "a"}, {"b", "c"})});
  });
  expectThrow("wire defined twice", [] {
    oneQubit("a",
             Nodes{op(Opcode::H, {"a"}, {"b"}), op(Opcode::H, {"b"}, {"a"})});
  });
  expectThrow("bit not defined", [] {
    oneQubit("b",
             Nodes{OpcodeNode(
                 Opcode::CONDITIONAL_PAULI, {{"a"}, {"b"}, {"m"}, {}},
                 ConditionalPauli{DensePauliString::fromString("+X"), 1})});
  });
  expectThrow("input defined twice", [] {
    SemanticCircuit({{K::Real}, {K::Real}, 1}, {{"a"}, {"a"}, {"a"}}, Nodes{});
  });
  expectThrow("outstanding qubit not an output", [] {
    SemanticCircuit({{K::Real, K::Real}, {K::Real}}, {{"a", "b"}, {"a"}},
                    Nodes{});
  });
  expectThrow("output bit not defined", [] {
    SemanticCircuit({{K::Real}, {K::Real}, 0, 1}, {{"a"}, {"a"}, {}, {"m"}},
                    Nodes{});
  });
  // Qubit kinds are checked by validate().
  expectInvalid("qubit kind disagrees with node", [] {
    return SemanticCircuit({{K::Real}, {}}, {{"a"}},
                           Nodes{OpcodeNode(Opcode::DESTROY_PHANTOM, {{"a"}})})
        .validate();
  });
  expectInvalid("output kind disagrees with signature", [] {
    return SemanticCircuit({{K::Real}, {K::Phantom}}, {{"a"}, {"a"}}, Nodes{})
        .validate();
  });
  expectThrow("wire counts", [] { build(op(Opcode::CX, {"a"}, {"b"})); });
  expectThrow("conditional Pauli width", [] {
    build(OpcodeNode(Opcode::CONDITIONAL_PAULI, {{"a"}, {"b"}},
                     ConditionalPauli{DensePauliString::fromString("+ZZ")}));
  });
  expectThrow("conditional Pauli bits", [] {
    build(OpcodeNode(Opcode::CONDITIONAL_PAULI, {{"a"}, {"b"}, {"m", "n"}, {}},
                     ConditionalPauli{DensePauliString::fromString("+Z"), 1}));
  });
  expectThrow("Clifford images", [] {
    CliffordImages({DensePauliString::fromString("X")},
                   {DensePauliString::fromString("ZZ")});
  });
  expectThrow("imaginary phase", [] { DensePauliString::fromString("+iZ"); });
  if (DensePauliString::fromString("-XIZ").toString() != "-XIZ" ||
      DensePauliString::fromString("Y").toString() != "+Y" ||
      DensePauliString::fromString("-XYZ")[1] != Pauli::Y ||
      !DensePauliString::fromString("-XYZ").isNegative()) {
    std::printf("FAIL: Pauli string round trip\n");
    ++failures;
  }
  expectThrow("missing param", [] { build(op(Opcode::RX, {"a"}, {"b"})); });
  expectThrow("unexpected payload", [] {
    build(OpcodeNode(Opcode::X, {{"a"}, {"b"}}, ParamValue(1.0)));
  });
  expectThrow("unitary size", [] {
    build(OpcodeNode(Opcode::UNITARY, {{"a"}, {"b"}},
                     Unitary(std::vector<std::complex<double>>(2))));
  });
  expectOk("payloads", [] {
    build(OpcodeNode(Opcode::RX, {{"a"}, {"b"}}, ParamValue("theta")));
    build(OpcodeNode(Opcode::CLIFFORD, {{"a", "b"}, {"c", "d"}},
                     CliffordImages{{DensePauliString::fromString("IX"),
                                     DensePauliString::fromString("XI")},
                                    {DensePauliString::fromString("IZ"),
                                     DensePauliString::fromString("ZI")}}));
    build(OpcodeNode(Opcode::PAULI_MEASUREMENT,
                     {{"a", "b"}, {"c", "d"}, {}, {"m"}},
                     DensePauliString::fromString("ZZ")));
    build(OpcodeNode(Opcode::DIAGONAL_UNITARY, {{"a"}, {"b"}},
                     DiagonalUnitary({1, {0, 1}})));
    build(OpcodeNode(
        Opcode::CONDITIONAL_PAULI, {{"a"}, {"b"}, {"m", "n"}, {}},
        ConditionalPauli{DensePauliString::fromString("+Z"), 2, true}));
  });
  double h = 1 / std::sqrt(2.0);
  expectOk("unitary", [h] { return Unitary({h, h, h, -h}).validate(); });
  expectInvalid("non-unitary",
                [h] { return Unitary({h, h, h, h}).validate(); });
  expectOk("diagonal unitary",
           [] { return DiagonalUnitary({1, {0, 1}}).validate(); });
  expectInvalid("non-unitary diagonal",
                [] { return DiagonalUnitary({1, 2}).validate(); });

  Signature two{{K::Real, K::Real}, {K::Real, K::Real}};
  PhysicalInstructionDefinition czDefinition(
      "CZ",
      SemanticCircuit(two, {{"a", "b"}, {"c", "d"}},
                      Nodes{op(Opcode::CZ, {"a", "b"}, {"c", "d"})}),
      two);
  auto native = std::make_shared<PhysicalInstructionSet>(
      "native", std::vector{czDefinition});
  expectThrow("action not valid", [] {
    PhysicalInstructionDefinition("lost", oneQubit("b", Nodes{}),
                                  {{K::Real}, {K::Real}});
  });
  // A pass-through qubit takes the declared kind, real or phantom.
  expectOk("pass-through phantom", [] {
    PhysicalInstructionDefinition(
        "idle",
        SemanticCircuit({{K::Phantom}, {K::Phantom}}, {{"a"}, {"a"}}, Nodes{}),
        {{K::Phantom}, {K::Phantom}});
  });
  expectThrow("signature counts", [] {
    PhysicalInstructionDefinition("idle", oneQubit("a", Nodes{}),
                                  {{K::Real}, {}});
  });
  expectThrow("duplicate instruction", [&] {
    PhysicalInstructionSet("native", {czDefinition, czDefinition});
  });
  auto physical = [&](std::vector<InstructionCall> calls) {
    return InstructionCircuit(native, two, {{"a", "b"}, {"c", "d"}},
                              std::move(calls));
  };
  expectOk("instruction", [&] {
    InstructionCircuit circuit = physical({{"CZ", {{"a", "b"}, {"c", "d"}}}});
    return circuit.validate() && circuit.trace(1) == 1;
  });
  expectThrow("instruction wire count",
              [&] { physical({{"CZ", {{"a"}, {"c"}}}}); });
  expectThrow("instruction not in the set",
              [&] { physical({{"T", {{"a", "b"}, {"c", "d"}}}}); });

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
      std::printf("FAIL: instruction trace\n");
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
    if (def.getSignature() != signature) {
      std::printf("FAIL: phantom signature\n");
      ++failures;
    }
  }

  return failures;
}
