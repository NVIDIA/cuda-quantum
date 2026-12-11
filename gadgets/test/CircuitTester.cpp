/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/circuit/instructions.h"
#include <cmath>
#include <cstdio>
#include <memory>
#include <type_traits>

using namespace cudaq::gadgets;
using WireList = std::vector<wire_id>;

namespace {
int failures = 0;

template <typename E = std::invalid_argument, typename F>
void expect_throw(const char *name, F f) {
  try {
    f();
  } catch (E &) {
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

/// Expects f, a check_legal(), to return false without throwing.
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

opcode_node op(opcode opcode, WireList qubit_inputs, WireList qubit_outputs,
               WireList bit_outputs = {}) {
  return opcode_node(opcode, {qubit_inputs, qubit_outputs, {}, bit_outputs});
}

/// Builds node; its constructor checks the payload and wire counts.
void build(opcode_node) {}

using K = qubit_kind;
using Nodes = std::vector<opcode_node>;

/// H a; CX a b; MeasureZ a -> m; X b if m.
semantic_circuit bell_correction() {
  return semantic_circuit(
      {{K::real, K::real}, {K::real}, 0, 1}, {{"a0", "b0"}, {"b2"}, {}, {"m"}},
      Nodes{op(opcode::H, {"a0"}, {"a1"}),
            op(opcode::CX, {"a1", "b0"}, {"a2", "b1"}),
            op(opcode::MeasureZ, {"a2"}, {}, {"m"}),
            opcode_node(opcode::ConditionalPauli, {{"b1"}, {"b2"}, {"m"}, {}},
                        conditional_pauli{dense_pauli_string("+X"), 1})});
}

/// A one-qubit circuit a -> out with nodes.
semantic_circuit one_qubit(wire_id out, Nodes nodes) {
  return semantic_circuit({{K::real}, {K::real}}, {{"a"}, {out}},
                          std::move(nodes));
}
} // namespace

int main() {
  expect_ok("valid circuit", [] { return bell_correction().check_legal(); });
  {
    semantic_circuit bell = bell_correction();
    circuit<opcode_node> &circuit = bell;
    if (circuit.get_nodes().size() != 4 ||
        circuit.get_nodes()[2].get_wires().bit_outputs != WireList{"m"}) {
      std::printf("FAIL: nodes through the base circuit\n");
      ++failures;
    }
    // a0 is measured; b0 continues through CX and the correction to b2.
    if (bell.trace(0) || bell.trace(1) != 0) {
      std::printf("FAIL: bell trace\n");
      ++failures;
    }
  }
  expect_throw<std::out_of_range>("trace past the inputs",
                                  [] { return bell_correction().trace(2); });
  expect_throw<std::out_of_range>("trace of a node without inputs", [] {
    return op(opcode::PrepareZ, {}, {"a"}).trace(0);
  });
  expect_ok("random bit, idle, and reset", [] {
    return semantic_circuit(
               {{K::real}, {K::real}, 0, 1}, {{"a"}, {"c"}, {}, {"r"}},
               Nodes{opcode_node(opcode::RandomBit, {{}, {}, {}, {"r"}}),
                     op(opcode::Idle, {"a"}, {"b"}),
                     op(opcode::Reset, {"b"}, {"c"})})
        .check_legal();
  });
  expect_throw("boundary does not fit the signature", [] {
    semantic_circuit({{K::real}, {K::real}}, {{"a", "b"}, {"c"}}, Nodes{});
  });

  // Wiring is checked at construction. Each circuit below is sound but for
  // the one flaw named.
  signature split{{K::real}, {K::real, K::real}};
  expect_throw("input not outstanding", [&] {
    semantic_circuit(split, {{"a"}, {"a", "y"}},
                     Nodes{op(opcode::H, {"x"}, {"y"})});
  });
  expect_throw("qubit consumed twice", [&] {
    semantic_circuit(split, {{"a"}, {"b", "c"}},
                     Nodes{op(opcode::CX, {"a", "a"}, {"b", "c"})});
  });
  expect_throw("wire defined twice", [] {
    one_qubit("a",
              Nodes{op(opcode::H, {"a"}, {"b"}), op(opcode::H, {"b"}, {"a"})});
  });
  expect_throw("bit not defined", [] {
    one_qubit("b", Nodes{opcode_node(
                       opcode::ConditionalPauli, {{"a"}, {"b"}, {"m"}, {}},
                       conditional_pauli{dense_pauli_string("+X"), 1})});
  });
  expect_throw("input defined twice", [] {
    semantic_circuit({{K::real}, {K::real}, 1}, {{"a"}, {"a"}, {"a"}}, Nodes{});
  });
  expect_throw("outstanding qubit not an output", [] {
    semantic_circuit({{K::real, K::real}, {K::real}}, {{"a", "b"}, {"a"}},
                     Nodes{});
  });
  expect_throw("output bit not defined", [] {
    semantic_circuit({{K::real}, {K::real}, 0, 1}, {{"a"}, {"a"}, {}, {"m"}},
                     Nodes{});
  });
  // Qubit kinds are checked by check_legal().
  expect_invalid("qubit kind disagrees with node", [] {
    return semantic_circuit({{K::real}, {}}, {{"a"}},
                            Nodes{opcode_node(opcode::DestroyPhantom, {{"a"}})})
        .check_legal();
  });
  expect_invalid("output kind disagrees with signature", [] {
    return semantic_circuit({{K::real}, {K::phantom}}, {{"a"}, {"a"}}, Nodes{})
        .check_legal();
  });
  expect_throw("wire counts", [] { build(op(opcode::CX, {"a"}, {"b"})); });
  expect_throw("conditional Pauli width", [] {
    build(opcode_node(opcode::ConditionalPauli, {{"a"}, {"b"}},
                      conditional_pauli{dense_pauli_string("+ZZ")}));
  });
  expect_throw("conditional Pauli bits", [] {
    build(opcode_node(opcode::ConditionalPauli, {{"a"}, {"b"}, {"m", "n"}, {}},
                      conditional_pauli{dense_pauli_string("+Z"), 1}));
  });
  expect_throw("Clifford images", [] {
    clifford_images({dense_pauli_string("X")}, {dense_pauli_string("ZZ")});
  });
  expect_throw("imaginary phase", [] { dense_pauli_string("+iZ"); });
  if (dense_pauli_string("-XIZ").to_string() != "-XIZ" ||
      dense_pauli_string("Y").to_string() != "+Y" ||
      dense_pauli_string("-XYZ")[1] != pauli::Y ||
      !dense_pauli_string("-XYZ").is_negative()) {
    std::printf("FAIL: Pauli string round trip\n");
    ++failures;
  }
  expect_throw("missing param", [] { build(op(opcode::RX, {"a"}, {"b"})); });
  expect_throw("unexpected payload", [] {
    build(opcode_node(opcode::X, {{"a"}, {"b"}}, param_value(1.0)));
  });
  expect_throw("unitary size", [] {
    build(opcode_node(opcode::Unitary, {{"a"}, {"b"}},
                      unitary(std::vector<std::complex<double>>(2))));
  });
  expect_ok("payloads", [] {
    build(opcode_node(opcode::RX, {{"a"}, {"b"}}, param_value("theta")));
    build(opcode_node(
        opcode::Clifford, {{"a", "b"}, {"c", "d"}},
        clifford_images{{dense_pauli_string("IX"), dense_pauli_string("XI")},
                        {dense_pauli_string("IZ"), dense_pauli_string("ZI")}}));
    build(opcode_node(opcode::PauliMeasurement,
                      {{"a", "b"}, {"c", "d"}, {}, {"m"}},
                      dense_pauli_string("ZZ")));
    build(opcode_node(opcode::DiagonalUnitary, {{"a"}, {"b"}},
                      diagonal_unitary({1, {0, 1}})));
    build(opcode_node(opcode::ConditionalPauli, {{"a"}, {"b"}, {"m", "n"}, {}},
                      conditional_pauli{dense_pauli_string("+Z"), 2, true}));
  });
  double h = 1 / std::sqrt(2.0);
  expect_ok("unitary", [h] { return unitary({h, h, h, -h}).check_legal(); });
  expect_invalid("non-unitary",
                 [h] { return unitary({h, h, h, h}).check_legal(); });
  expect_invalid("non-unitary node", [h] {
    return semantic_circuit({{K::real}, {K::real}}, {{"a"}, {"b"}},
                            Nodes{opcode_node(opcode::Unitary, {{"a"}, {"b"}},
                                              unitary({h, h, h, h}))})
        .check_legal();
  });
  using P = dense_pauli_string;
  expect_ok("Hadamard images",
            [] { return clifford_images({P("Z")}, {P("X")}).check_legal(); });
  expect_ok("swap images", [] {
    return clifford_images({P("IX"), P("XI")}, {P("IZ"), P("ZI")})
        .check_legal();
  });
  expect_invalid("X and Z images commute", [] {
    return clifford_images({P("X")}, {P("X")}).check_legal();
  });
  expect_invalid("images of different qubits anti-commute", [] {
    return clifford_images({P("XI"), P("ZX")}, {P("ZI"), P("IZ")})
        .check_legal();
  });
  expect_invalid("non-Clifford node", [] {
    return semantic_circuit(
               {{K::real}, {K::real}}, {{"a"}, {"b"}},
               Nodes{opcode_node(opcode::Clifford, {{"a"}, {"b"}},
                                 clifford_images({P("X")}, {P("X")}))})
        .check_legal();
  });
  expect_ok("diagonal unitary",
            [] { return diagonal_unitary({1, {0, 1}}).check_legal(); });
  expect_invalid("non-unitary diagonal",
                 [] { return diagonal_unitary({1, 2}).check_legal(); });

  signature two{{K::real, K::real}, {K::real, K::real}};
  physical_instruction_definition cz_definition(
      "CZ",
      semantic_circuit(two, {{"a", "b"}, {"c", "d"}},
                       Nodes{op(opcode::CZ, {"a", "b"}, {"c", "d"})}),
      two);
  auto native = std::make_shared<physical_instruction_set>(
      "native", std::vector{cz_definition});
  expect_throw("action not valid", [] {
    physical_instruction_definition("lost", one_qubit("b", Nodes{}),
                                    {{K::real}, {K::real}});
  });
  // A pass-through qubit takes the declared kind, real or phantom.
  expect_ok("pass-through phantom", [] {
    physical_instruction_definition(
        "idle",
        semantic_circuit({{K::phantom}, {K::phantom}}, {{"a"}, {"a"}}, Nodes{}),
        {{K::phantom}, {K::phantom}});
  });
  expect_throw("signature counts", [] {
    physical_instruction_definition("idle", one_qubit("a", Nodes{}),
                                    {{K::real}, {}});
  });
  expect_throw("duplicate instruction", [&] {
    physical_instruction_set("native", {cz_definition, cz_definition});
  });
  auto physical = [&](std::vector<instruction_call> calls) {
    return instruction_circuit(native, two, {{"a", "b"}, {"c", "d"}}, calls);
  };
  expect_ok("instruction", [&] {
    instruction_circuit circuit = physical({{"CZ", {{"a", "b"}, {"c", "d"}}}});
    return circuit.check_legal() && circuit.trace(1) == 1;
  });
  expect_throw("instruction wire count",
               [&] { physical({{"CZ", {{"a"}, {"c"}}}}); });
  expect_throw("instruction not in the set",
               [&] { physical({{"T", {{"a", "b"}, {"c", "d"}}}}); });

  // Ports traced: a -> H -> Reset -> out 1, b measured destructively, c
  // straight to out 2, out 0 prepared.
  {
    signature signature{
        {K::real, K::real, K::real}, {K::real, K::real, K::real}, 0, 1};
    physical_instruction_definition def(
        "composite",
        semantic_circuit(signature,
                         {{"a", "b", "c"}, {"p", "a2", "c"}, {}, {"m"}},
                         Nodes{op(opcode::H, {"a"}, {"a1"}),
                               op(opcode::Reset, {"a1"}, {"a2"}),
                               op(opcode::MeasureZ, {"b"}, {}, {"m"}),
                               op(opcode::PrepareZ, {}, {"p"})}),
        signature);
    if (def.trace(0) != 1 || def.trace(1) || def.trace(2) != 2) {
      std::printf("FAIL: instruction trace\n");
      ++failures;
    }
  }

  // Phantom ports: input a is destroyed, output p created.
  {
    signature signature{{K::phantom, K::real}, {K::real, K::phantom}, 0, 0};
    physical_instruction_definition def(
        "phantom",
        semantic_circuit(
            signature, {{"a", "b"}, {"b", "p"}},
            Nodes{opcode_node(opcode::DestroyPhantom, {{"a"}}),
                  opcode_node(opcode::CreatePhantom, {{}, {"p"}})}),
        signature);
    if (def.get_signature() != signature) {
      std::printf("FAIL: phantom signature\n");
      ++failures;
    }
  }

  return failures;
}
