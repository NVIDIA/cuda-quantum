/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/circuit/standard.h"
#include "cudaq/gadgets/gadget/gadget.h"
#include "cudaq/gadgets/noise/noise.h"
#include <cmath>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

using namespace cudaq::gadgets;

int main() {
  auto throws = [](auto make) {
    try {
      make();
    } catch (std::invalid_argument &) {
      return true;
    }
    return false;
  };
  auto rejects = [&](opcode opcode, std::optional<payload> payload) {
    return throws([&] { get_signature(opcode, payload); });
  };
  signature cx = get_signature(opcode::CX);
  signature prep = get_signature(opcode::PrepareZ);
  signature measure = get_signature(opcode::MeasureZ);
  if (cx.qubit_inputs.size() != 2 || cx.qubit_outputs.size() != 2 ||
      cx.bit_outputs != 0 || !prep.qubit_inputs.empty() ||
      prep.qubit_outputs.size() != 1 || !measure.qubit_outputs.empty() ||
      measure.bit_outputs != 1 ||
      get_signature(opcode::RX, param_value(0.5)).qubit_inputs.size() != 1 ||
      !rejects(opcode::RX, std::nullopt) ||
      !rejects(opcode::X, param_value(0.5)) ||
      !rejects(opcode::Unitary, std::nullopt) ||
      !rejects(opcode::Unitary,
               diagonal_unitary(std::vector<std::complex<double>>(4))) ||
      get_signature(opcode::Unitary,
                    unitary(std::vector<std::complex<double>>(16)))
              .qubit_inputs.size() != 2 ||
      get_signature(opcode::PauliMeasurement, dense_pauli_string("ZZZ"))
              .bit_outputs != 1 ||
      get_signature(opcode::CreatePhantom) !=
          signature{{}, {qubit_kind::phantom}, 0, 0} ||
      get_signature(opcode::DestroyPhantom) !=
          signature{{qubit_kind::phantom}, {}, 0, 0} ||
      find_opcode("CNOT") != opcode::CX || to_string(opcode::CX) != "CX" ||
      find_opcode("MPP"))
    return 1;

  using S = sparse_pauli_string;
  auto rep3 = std::make_shared<subsystem_code>(
      subsystem_code("rep3", 3, {S("Z0 Z1"), S("Z1 Z2"), S("Z0 Z2")}, {0, 1},
                     {{S("X0 X1 X2"), S("Z0")}}, {}));

  qubit_kind R = qubit_kind::real;
  using Nodes = std::vector<opcode_node>;
  physical_instruction_definition x(
      "X",
      semantic_circuit({{R}, {R}}, {{"a"}, {"b"}},
                       Nodes{opcode_node(opcode::X, {{"a"}, {"b"}})}),
      {{R}, {R}});
  physical_instruction_definition cz(
      "CZ",
      semantic_circuit(
          {{R, R}, {R, R}}, {{"a", "b"}, {"c", "d"}},
          Nodes{opcode_node(opcode::CZ, {{"a", "b"}, {"c", "d"}})}),
      {{R, R}, {R, R}});
  auto native =
      std::make_shared<physical_instruction_set>("native", std::vector{x, cz});

  // Realization on rep3's three qubits; logical action the identity on one.
  instruction_circuit realization(
      native, {{R, R, R}, {R, R, R}}, {{"q0", "q2", "q5"}, {"q3", "q4", "q5"}},
      {{"X", {{"q0"}, {"q1"}}}, {"CZ", {{"q1", "q2"}, {"q3", "q4"}}}});
  semantic_circuit identity({{R}, {R}}, {{"l"}, {"l"}}, Nodes{});
  instruction_circuit empty(native, {}, {}, {});
  // q0 -> X -> CZ -> q3, q2 -> CZ -> q4, q5 straight through.
  if (realization.trace(0) != 0 || realization.trace(1) != 1 ||
      realization.trace(2) != 2)
    return 1;
  auto rejects_gadget = [&](const semantic_circuit &action,
                            const instruction_circuit &physical) {
    return throws([&] { gadget("bad", {rep3}, {rep3}, action, physical, {}); });
  };
  if (!rejects_gadget(identity, empty) ||
      !rejects_gadget(semantic_circuit({}, {}, Nodes{}), realization))
    return 1;
  auto identity_gadget =
      std::make_shared<gadget>("identity", std::vector{rep3}, std::vector{rep3},
                               identity, realization, outcome_map{});
  // Null pointers are rejected.
  std::shared_ptr<gadget> no_gadget;
  std::shared_ptr<physical_instruction_set> no_set;
  if (!throws([&] {
        gadget("null", {nullptr}, {rep3}, identity, realization, {});
      }) ||
      !throws([&] {
        gadget("null", {rep3}, {nullptr}, identity, realization, {});
      }) ||
      !throws([&] { gadget_node(no_gadget, {}); }) ||
      !throws([&] { gadget_noise(no_gadget, {}, {0, {}}); }) ||
      !throws([&] { instruction_circuit(no_set, {}, {}, {}); }) ||
      !throws([&] { instruction_set_noise_model(no_set, {}); }))
    return 1;

  // Two calls of the identity gadget, joined by a code block.
  gadget_circuit program({{R}, {R}}, {{"b0"}, {"b2"}},
                         {gadget_node(identity_gadget, {{"b0"}, {"b1"}}),
                          gadget_node(identity_gadget, {{"b1"}, {"b2"}})});
  if (identity_gadget->trace(0) != 0 || program.trace(0) != 0 ||
      &program.get_nodes()[0].get_gadget() != identity_gadget.get() ||
      !throws([&] { gadget_node(identity_gadget, {{"b2", "b3"}, {"b4"}}); }))
    return 1;

  // One output syndrome per rep3 generator, including the redundant Z0Z2:
  // the identity passes the input syndromes v0, v1, v2 through.
  std::vector<parity_expr> output_syndromes = {{{"v0"}}, {{"v1"}}, {{"v2"}}};
  gadget_contract contract{identity_gadget,
                           {{{"m0"}, false}},
                           output_syndromes,
                           {},
                           {{{"m0"}, true}}};
  if (!contract.check_legal() || !identity_gadget->get_outcome_map().empty() ||
      gadget_contract{identity_gadget, {}, {{{"v0"}}, {{"v1"}}}}
          .check_legal() ||
      gadget_contract{no_gadget, {}, {}}.check_legal())
    return 1;
  // X on q0 and a correlated ZZ, each independently in its own group.
  std::vector<elementary_fault> faults = {{{"q0", pauli::X}},
                                          {{"q3", pauli::Z}, {"q4", pauli::Z}}};
  gadget_noise noise(identity_gadget, faults,
                     {2, {{{0}, {0.01}}, {{1}, {0.002}}}});
  if (noise.get_faults().size() != 2 ||
      &noise.get_target() != identity_gadget.get())
    return 1;
  elementary_fault x0 = {{"q0", pauli::X}};
  // Sums to 1.0000000000000002 in doubles; within rounding.
  if (!discrete_distribution({0, 1, 2}, {0.33, 0.56, 0.11}).check_legal() ||
      !noise.check_legal() ||
      discrete_distribution({0}, {-0.1}).check_legal() ||         // negative
      discrete_distribution({0}, {std::nan("")}).check_legal() || // NaN
      discrete_distribution({0, 1}, {0.6, 0.6}).check_legal() ||  // sum
      discrete_distribution({0, 1}, {0.5, 0.5 + 1e-9}).check_legal() || // sum
      probability_distribution(1, {{{0}, {1.5}}}).check_legal())        // group
    return 1;
  if (!throws([] { discrete_distribution({0}, {}); }) ||              // sizes
      !throws([] { discrete_distribution({1, 0}, {0.1, 0.1}); }) ||   // order
      !throws([] { probability_distribution(1, {{{1}, {0.1}}}); }) || // range
      !throws([] { probability_distribution(2, {{{0}, {0.1}}}); }) || // gap
      !throws([] {
        probability_distribution(2, {{{0, 1}, {0.1, 0.1}}, {{1}, {0.1}}});
      }) || // twice
      !throws([&] {
        gadget_noise(identity_gadget, {x0}, {2, {{{0, 1}, {0.1, 0.1}}}});
      }) ||
      !throws([&] {
        gadget_noise(identity_gadget, {{{"nowhere", pauli::X}}},
                     {1, {{{0}, {0.1}}}});
      }))
    return 1;
  physical_instruction_noise cz_noise("CZ",
                                      {{{"c", pauli::Z}}, {{"d", pauli::Z}}},
                                      {2, {{{0, 1}, {0.001, 0.001}}}});
  if (cz_noise.get_target() != "CZ" || cz_noise.get_faults().size() != 2 ||
      !throws([] {
        physical_instruction_noise("CZ", {{{"c", pauli::Z}}},
                                   {2, {{{0, 1}, {0.1, 0.1}}}});
      }))
    return 1;
  // The model places CZ's noise on its call's outputs: c, d -> q3, q4.
  instruction_set_noise_model model(native, {cz_noise});
  stochastic_pauli_noise placed =
      model.noise(identity_gadget->get_realization());
  auto &placed_faults = placed.get_faults();
  if (placed_faults.size() != 2 || placed_faults[0][0].first != "q3" ||
      placed_faults[1][0].first != "q4" ||
      placed.get_distribution().get_groups().size() != 1)
    return 1;
  // Getters on a temporary, such as noise()'s result, return values.
  static_assert(!std::is_reference_v<
                decltype(std::declval<stochastic_pauli_noise>().get_faults())>);
  static_assert(
      !std::is_reference_v<
          decltype(std::declval<stochastic_pauli_noise>().get_distribution())>);
  if (!throws([&] {
        instruction_set_noise_model(
            native, {physical_instruction_noise("T", {}, {0, {}})});
      }) ||
      !throws([&] {
        instruction_set_noise_model(
            native, {physical_instruction_noise("CZ", {{{"inside", pauli::X}}},
                                                {1, {{{0}, {0.1}}}})});
      }) ||
      !throws(
          [&] { instruction_set_noise_model(native, {cz_noise, cz_noise}); }))
    return 1;

  // Faults on classical wires must be bit flips: a transversal measurement.
  physical_instruction_definition mz(
      "M",
      semantic_circuit(
          {{R}, {}, 0, 1}, {{"q"}, {}, {}, {"m"}},
          Nodes{opcode_node(opcode::MeasureZ, {{"q"}, {}, {}, {"m"}})}),
      {{R}, {}, 0, 1});
  auto measured =
      std::make_shared<physical_instruction_set>("measured", std::vector{mz});
  std::vector<instruction_call> readout_calls;
  for (std::size_t i = 0; i < 3; ++i)
    readout_calls.push_back(
        {"M", {{"q" + std::to_string(i)}, {}, {}, {"m" + std::to_string(i)}}});
  instruction_circuit readout(measured, {{R, R, R}, {}, 0, 3},
                              {{"q0", "q1", "q2"}, {}, {}, {"m0", "m1", "m2"}},
                              readout_calls);
  semantic_circuit logical_mz(
      {{R}, {}, 0, 1}, {{"l"}, {}, {}, {"o"}},
      Nodes{opcode_node(opcode::MeasureZ, {{"l"}, {}, {}, {"o"}})});
  auto readout_gadget = std::make_shared<gadget>(
      "measure", std::vector{rep3},
      std::vector<std::shared_ptr<subsystem_code>>{}, logical_mz, readout,
      outcome_map{{"o", {{"m0"}}}});
  // Logical Z of rep3 is Z0, so the objective bit o is measurement m0.
  auto readout_map = [&](const outcome_map &map) {
    return gadget("measure", {rep3}, {}, readout_gadget->get_logical_action(),
                  readout_gadget->get_realization(), map);
  };
  readout_map({{"o", {{"m1", "m2"}, true}}});
  if (readout_gadget->trace(0) ||
      readout_gadget->get_signature() !=
          signature{{qubit_kind::real}, {}, 0, 1} ||
      !throws([&] { readout_map({{"o", {{"m7"}}}}); }) || // unmeasured
      !throws([&] { readout_map({{"x", {{"m0"}}}}); }) || // not an output
      !throws([&] { readout_map({}); }) ||                // undefined
      !throws(
          [&] { readout_map({{"o", {{"m0"}}}, {"o", {{"m1"}}}}); })) // twice
    return 1;
  auto readout_noise = [](pauli pauli) {
    return physical_instruction_noise("M", {{{"m", pauli}}},
                                      {1, {{{0}, {0.1}}}});
  };
  if (!gadget_noise(readout_gadget, {{{"m0", pauli::X}}, {{"q0", pauli::Z}}},
                    {2, {{{0}, {0.1}}, {{1}, {0.1}}}})
           .check_legal() ||
      !instruction_set_noise_model(measured, {readout_noise(pauli::X)})
           .check_legal() ||
      gadget_noise(readout_gadget, {{{"m0", pauli::Z}}}, {1, {{{0}, {0.1}}}})
          .check_legal() ||
      instruction_set_noise_model(measured, {readout_noise(pauli::Y)})
          .check_legal() ||
      !identity_gadget->check_legal() || !readout_gadget->check_legal())
    return 1;
  // Each native instruction's action is one semantic operation.
  auto action_opcode = [&](std::size_t i) {
    auto &name =
        identity_gadget->get_realization().get_nodes()[i].get_instruction();
    return native->find(name)->get_action().get_nodes().front().get_opcode();
  };
  return action_opcode(0) == opcode::X && action_opcode(1) == opcode::CZ ? 0
                                                                         : 1;
}
