/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "test_wires.h"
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
      {{K::real, K::real}, {K::real}, 0, 1},
      {{"a0"_w, "b0"_w}, {"b2"_w}, {}, {"m"_w}},
      Nodes{op(opcode::H, {"a0"_w}, {"a1"_w}),
            op(opcode::CX, {"a1"_w, "b0"_w}, {"a2"_w, "b1"_w}),
            op(opcode::MeasureZ, {"a2"_w}, {}, {"m"_w}),
            opcode_node(opcode::ConditionalPauli,
                        {{"b1"_w}, {"b2"_w}, {"m"_w}, {}},
                        conditional_pauli{dense_pauli_string("+X"), 1})});
}

/// A one-qubit circuit a -> out with nodes.
semantic_circuit one_qubit(wire_id out, Nodes nodes) {
  return semantic_circuit({{K::real}, {K::real}}, {{"a"_w}, {out}},
                          std::move(nodes));
}
} // namespace

int main() {
  expect_ok("valid circuit", [] { return bell_correction().check_legal(); });
  {
    semantic_circuit bell = bell_correction();
    circuit<opcode_node> &circuit = bell;
    if (circuit.get_nodes().size() != 4 ||
        circuit.get_nodes()[2].get_wires().bit_outputs != WireList{"m"_w}) {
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
    return op(opcode::PrepareZ, {}, {"a"_w}).trace(0);
  });
  expect_ok("random bit, idle, and reset", [] {
    return semantic_circuit(
               {{K::real}, {K::real}, 0, 1}, {{"a"_w}, {"c"_w}, {}, {"r"_w}},
               Nodes{opcode_node(opcode::RandomBit, {{}, {}, {}, {"r"_w}}),
                     op(opcode::Idle, {"a"_w}, {"b"_w}),
                     op(opcode::Reset, {"b"_w}, {"c"_w})})
        .check_legal();
  });
  expect_throw("boundary does not fit the signature", [] {
    semantic_circuit({{K::real}, {K::real}}, {{"a"_w, "b"_w}, {"c"_w}},
                     Nodes{});
  });

  // Wiring is checked at construction. Each circuit below is sound but for
  // the one flaw named.
  signature split{{K::real}, {K::real, K::real}};
  expect_throw("input not outstanding", [&] {
    semantic_circuit(split, {{"a"_w}, {"a"_w, "y"_w}},
                     Nodes{op(opcode::H, {"x"_w}, {"y"_w})});
  });
  expect_throw("qubit consumed twice", [&] {
    semantic_circuit(split, {{"a"_w}, {"b"_w, "c"_w}},
                     Nodes{op(opcode::CX, {"a"_w, "a"_w}, {"b"_w, "c"_w})});
  });
  expect_throw("wire defined twice", [] {
    one_qubit("a"_w, Nodes{op(opcode::H, {"a"_w}, {"b"_w}),
                           op(opcode::H, {"b"_w}, {"a"_w})});
  });
  expect_throw("bit not defined", [] {
    one_qubit("b"_w,
              Nodes{opcode_node(
                  opcode::ConditionalPauli, {{"a"_w}, {"b"_w}, {"m"_w}, {}},
                  conditional_pauli{dense_pauli_string("+X"), 1})});
  });
  expect_throw("input defined twice", [] {
    semantic_circuit({{K::real}, {K::real}, 1}, {{"a"_w}, {"a"_w}, {"a"_w}},
                     Nodes{});
  });
  expect_throw("outstanding qubit not an output", [] {
    semantic_circuit({{K::real, K::real}, {K::real}}, {{"a"_w, "b"_w}, {"a"_w}},
                     Nodes{});
  });
  expect_throw("output bit not defined", [] {
    semantic_circuit({{K::real}, {K::real}, 0, 1},
                     {{"a"_w}, {"a"_w}, {}, {"m"_w}}, Nodes{});
  });
  // Qubit kinds are checked by check_legal().
  expect_invalid("qubit kind disagrees with node", [] {
    return semantic_circuit(
               {{K::real}, {}}, {{"a"_w}},
               Nodes{opcode_node(opcode::DestroyPhantom, {{"a"_w}})})
        .check_legal();
  });
  expect_invalid("output kind disagrees with signature", [] {
    return semantic_circuit({{K::real}, {K::phantom}}, {{"a"_w}, {"a"_w}},
                            Nodes{})
        .check_legal();
  });
  expect_throw("wire counts", [] { build(op(opcode::CX, {"a"_w}, {"b"_w})); });
  expect_throw("conditional Pauli width", [] {
    build(opcode_node(opcode::ConditionalPauli, {{"a"_w}, {"b"_w}},
                      conditional_pauli{dense_pauli_string("+ZZ")}));
  });
  expect_throw("conditional Pauli bits", [] {
    build(opcode_node(opcode::ConditionalPauli,
                      {{"a"_w}, {"b"_w}, {"m"_w, "n"_w}, {}},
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
  expect_throw("missing param",
               [] { build(op(opcode::RX, {"a"_w}, {"b"_w})); });
  expect_throw("unexpected payload", [] {
    build(opcode_node(opcode::X, {{"a"_w}, {"b"_w}}, param_value(1.0)));
  });
  expect_throw("unitary size", [] {
    build(opcode_node(opcode::Unitary, {{"a"_w}, {"b"_w}},
                      unitary(std::vector<std::complex<double>>(2))));
  });
  expect_ok("payloads", [] {
    build(opcode_node(opcode::RX, {{"a"_w}, {"b"_w}}, param_value("theta")));
    build(opcode_node(
        opcode::Clifford, {{"a"_w, "b"_w}, {"c"_w, "d"_w}},
        clifford_images{{dense_pauli_string("IX"), dense_pauli_string("XI")},
                        {dense_pauli_string("IZ"), dense_pauli_string("ZI")}}));
    build(opcode_node(opcode::PauliMeasurement,
                      {{"a"_w, "b"_w}, {"c"_w, "d"_w}, {}, {"m"_w}},
                      dense_pauli_string("ZZ")));
    build(opcode_node(opcode::DiagonalUnitary, {{"a"_w}, {"b"_w}},
                      diagonal_unitary({1, {0, 1}})));
    build(opcode_node(opcode::ConditionalPauli,
                      {{"a"_w}, {"b"_w}, {"m"_w, "n"_w}, {}},
                      conditional_pauli{dense_pauli_string("+Z"), 2, true}));
  });
  double h = 1 / std::sqrt(2.0);
  expect_ok("unitary", [h] { return unitary({h, h, h, -h}).check_legal(); });
  expect_invalid("non-unitary",
                 [h] { return unitary({h, h, h, h}).check_legal(); });
  expect_invalid("non-unitary node", [h] {
    return semantic_circuit(
               {{K::real}, {K::real}}, {{"a"_w}, {"b"_w}},
               Nodes{opcode_node(opcode::Unitary, {{"a"_w}, {"b"_w}},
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
               {{K::real}, {K::real}}, {{"a"_w}, {"b"_w}},
               Nodes{opcode_node(opcode::Clifford, {{"a"_w}, {"b"_w}},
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
      semantic_circuit(two, {{"a"_w, "b"_w}, {"c"_w, "d"_w}},
                       Nodes{op(opcode::CZ, {"a"_w, "b"_w}, {"c"_w, "d"_w})}),
      two);
  auto native = std::make_shared<physical_instruction_set>(
      "native", std::vector{cz_definition});
  expect_throw("action not valid", [] {
    physical_instruction_definition("lost", one_qubit("b"_w, Nodes{}),
                                    {{K::real}, {K::real}});
  });
  // A pass-through qubit takes the declared kind, real or phantom.
  expect_ok("pass-through phantom", [] {
    physical_instruction_definition(
        "idle",
        semantic_circuit({{K::phantom}, {K::phantom}}, {{"a"_w}, {"a"_w}},
                         Nodes{}),
        {{K::phantom}, {K::phantom}});
  });
  expect_throw("signature counts", [] {
    physical_instruction_definition("idle", one_qubit("a"_w, Nodes{}),
                                    {{K::real}, {}});
  });
  expect_throw("duplicate instruction", [&] {
    physical_instruction_set("native", {cz_definition, cz_definition});
  });
  // A shared set can't be replaced in place, e.g. "pulse" by another "pulse".
  static_assert(!std::is_copy_assignable_v<physical_instruction_set> &&
                !std::is_move_assignable_v<physical_instruction_set>);
  auto physical = [&](std::vector<instruction_call> calls) {
    return instruction_circuit(native, two, {{"a"_w, "b"_w}, {"c"_w, "d"_w}},
                               calls);
  };
  expect_ok("instruction", [&] {
    instruction_circuit circuit =
        physical({{"CZ", {{"a"_w, "b"_w}, {"c"_w, "d"_w}}}});
    return circuit.check_legal() && circuit.trace(1) == 1;
  });
  expect_throw("instruction wire count",
               [&] { physical({{"CZ", {{"a"_w}, {"c"_w}}}}); });
  expect_throw("instruction not in the set",
               [&] { physical({{"T", {{"a"_w, "b"_w}, {"c"_w, "d"_w}}}}); });

  // Ports traced: a -> H -> Reset -> out 1, b measured destructively, c
  // straight to out 2, out 0 prepared.
  {
    signature signature{
        {K::real, K::real, K::real}, {K::real, K::real, K::real}, 0, 1};
    physical_instruction_definition def(
        "composite",
        semantic_circuit(
            signature,
            {{"a"_w, "b"_w, "c"_w}, {"p"_w, "a2"_w, "c"_w}, {}, {"m"_w}},
            Nodes{op(opcode::H, {"a"_w}, {"a1"_w}),
                  op(opcode::Reset, {"a1"_w}, {"a2"_w}),
                  op(opcode::MeasureZ, {"b"_w}, {}, {"m"_w}),
                  op(opcode::PrepareZ, {}, {"p"_w})}),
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
            signature, {{"a"_w, "b"_w}, {"b"_w, "p"_w}},
            Nodes{opcode_node(opcode::DestroyPhantom, {{"a"_w}}),
                  opcode_node(opcode::CreatePhantom, {{}, {"p"_w}})}),
        signature);
    if (def.get_signature() != signature) {
      std::printf("FAIL: phantom signature\n");
      ++failures;
    }
  }

  return failures;
}
