/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/circuit/Standard.h"
#include "cudaq/gadgets/gadget/Gadget.h"
#include "cudaq/gadgets/noise/Noise.h"
#include <cmath>
#include <memory>
#include <stdexcept>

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
  auto rejects = [&](Opcode opcode, std::optional<Payload> payload) {
    return throws([&] { get_signature(opcode, payload); });
  };
  Signature cx = get_signature(Opcode::CX);
  Signature prep = get_signature(Opcode::PREPARE_Z);
  Signature measure = get_signature(Opcode::MEASURE_Z);
  if (cx.q_in.size() != 2 || cx.q_out.size() != 2 || cx.c_out != 0 ||
      !prep.q_in.empty() || prep.q_out.size() != 1 || !measure.q_out.empty() ||
      measure.c_out != 1 ||
      get_signature(Opcode::RX, ParamValue(0.5)).q_in.size() != 1 ||
      !rejects(Opcode::RX, std::nullopt) ||
      !rejects(Opcode::X, ParamValue(0.5)) ||
      !rejects(Opcode::UNITARY, std::nullopt) ||
      !rejects(Opcode::UNITARY,
               DiagonalUnitary(std::vector<std::complex<double>>(4))) ||
      get_signature(Opcode::UNITARY,
                    Unitary(std::vector<std::complex<double>>(16)))
              .q_in.size() != 2 ||
      get_signature(Opcode::PAULI_MEASUREMENT,
                    DensePauliString::from_string("ZZZ"))
              .c_out != 1 ||
      get_signature(Opcode::CREATE_PHANTOM) !=
          Signature{{}, {QubitKind::Phantom}, 0, 0} ||
      get_signature(Opcode::DESTROY_PHANTOM) !=
          Signature{{QubitKind::Phantom}, {}, 0, 0} ||
      find_opcode("CNOT") != Opcode::CX || to_string(Opcode::CX) != "CX" ||
      find_opcode("MPP"))
    return 1;

  using P = Pauli;
  auto rep3 = std::make_shared<SubsystemCode>(SubsystemCode(
      "rep3", 3,
      {{false, {{P::Z, 0}, {P::Z, 1}}},
       {false, {{P::Z, 1}, {P::Z, 2}}},
       {false, {{P::Z, 0}, {P::Z, 2}}}},
      {0, 1},
      {{{false, {{P::X, 0}, {P::X, 1}, {P::X, 2}}}, {false, {{P::Z, 0}}}}},
      {}));

  QubitKind R = QubitKind::Real;
  using Nodes = std::vector<OpcodeNode>;
  PhysicalInstructionDefinition x(
      "X",
      SemanticCircuit({{R}, {R}}, {{"a"}, {"b"}},
                      Nodes{OpcodeNode(Opcode::X, {{"a"}, {"b"}})}),
      {{R}, {R}});
  PhysicalInstructionDefinition cz(
      "CZ",
      SemanticCircuit({{R, R}, {R, R}}, {{"a", "b"}, {"c", "d"}},
                      Nodes{OpcodeNode(Opcode::CZ, {{"a", "b"}, {"c", "d"}})}),
      {{R, R}, {R, R}});
  auto native =
      std::make_shared<PhysicalInstructionSet>("native", std::vector{x, cz});

  // Realization on rep3's three qubits; logical action the identity on one.
  InstructionCircuit realization(
      native, {{R, R, R}, {R, R, R}}, {{"q0", "q2", "q5"}, {"q3", "q4", "q5"}},
      {InstructionNode(native, "X", {{"q0"}, {"q1"}}),
       InstructionNode(native, "CZ", {{"q1", "q2"}, {"q3", "q4"}})});
  SemanticCircuit identity({{R}, {R}}, {{"l"}, {"l"}}, Nodes{});
  InstructionCircuit empty(native, {}, {}, {});
  // q0 -> X -> CZ -> q3, q2 -> CZ -> q4, q5 straight through.
  if (realization.trace(0) != 0 || realization.trace(1) != 1 ||
      realization.trace(2) != 2)
    return 1;
  auto rejects_gadget = [&](SemanticCircuit action,
                            InstructionCircuit physical) {
    return throws([&] { Gadget("bad", {rep3}, {rep3}, action, physical); });
  };
  if (!rejects_gadget(identity, empty) ||
      !rejects_gadget(SemanticCircuit({}, {}, Nodes{}), realization))
    return 1;
  auto gadget = std::make_shared<Gadget>(
      "identity", std::vector{rep3}, std::vector{rep3}, identity, realization);

  // Two calls of the identity gadget, joined by a code block.
  GadgetCircuit program({{R}, {R}}, {{"b0"}, {"b2"}},
                        {GadgetNode(gadget, {{"b0"}, {"b1"}}),
                         GadgetNode(gadget, {{"b1"}, {"b2"}})});
  if (gadget->trace(0) != 0 || program.trace(0) != 0 ||
      &program.get_nodes()[0].get_gadget() != gadget.get() ||
      !throws([&] { GadgetNode(gadget, {{"b2", "b3"}, {"b4"}}); }))
    return 1;

  // One output syndrome per rep3 generator, including the redundant Z0Z2:
  // the identity passes the input syndromes v0, v1, v2 through.
  std::vector<ParityExpr> output_syndromes = {{{"v0"}}, {{"v1"}}, {{"v2"}}};
  GadgetContract contract(gadget, {{{"m0"}, false}}, {}, {{{"m0"}, true}},
                          output_syndromes);
  if (&contract.get_target() != gadget.get() ||
      contract.get_detectors().size() != 1 ||
      contract.get_heralding_detectors().size() != 1 ||
      contract.get_output_syndromes().size() != 3 ||
      !gadget->get_outcome_map().empty() || !throws([&] {
        GadgetContract(gadget, {}, {}, {}, {{{"v0"}}, {{"v1"}}});
      }))
    return 1;
  // X on q0 and a correlated ZZ, each independently in its own group.
  std::vector<ElementaryFault> faults = {{{"q0", Pauli::X}},
                                         {{"q3", Pauli::Z}, {"q4", Pauli::Z}}};
  GadgetNoise noise(gadget, faults, {2, {{{0}, {0.01}}, {{1}, {0.002}}}});
  if (noise.get_faults().size() != 2 || &noise.get_target() != gadget.get())
    return 1;
  ElementaryFault x0 = {{"q0", Pauli::X}};
  // Sums to 1.0000000000000002 in doubles; within rounding.
  if (!DiscreteDistribution({0, 1, 2}, {0.33, 0.56, 0.11}).validate() ||
      !noise.validate() ||
      DiscreteDistribution({0}, {-0.1}).validate() ||               // negative
      DiscreteDistribution({0}, {std::nan("")}).validate() ||       // NaN
      DiscreteDistribution({0, 1}, {0.6, 0.6}).validate() ||        // sum
      DiscreteDistribution({0, 1}, {0.5, 0.5 + 1e-9}).validate() || // sum
      ProbabilityDistribution(1, {{{0}, {1.5}}}).validate())        // group
    return 1;
  if (!throws([] { DiscreteDistribution({0}, {}); }) ||              // sizes
      !throws([] { DiscreteDistribution({1, 0}, {0.1, 0.1}); }) ||   // order
      !throws([] { ProbabilityDistribution(1, {{{1}, {0.1}}}); }) || // range
      !throws([] { ProbabilityDistribution(2, {{{0}, {0.1}}}); }) || // gap
      !throws([] {
        ProbabilityDistribution(2, {{{0, 1}, {0.1, 0.1}}, {{1}, {0.1}}});
      }) || // twice
      !throws(
          [&] { GadgetNoise(gadget, {x0}, {2, {{{0, 1}, {0.1, 0.1}}}}); }) ||
      !throws([&] {
        GadgetNoise(gadget, {{{"nowhere", Pauli::X}}}, {1, {{{0}, {0.1}}}});
      }))
    return 1;
  PhysicalInstructionNoise cz_noise("CZ",
                                    {{{"c", Pauli::Z}}, {{"d", Pauli::Z}}},
                                    {2, {{{0, 1}, {0.001, 0.001}}}});
  if (cz_noise.get_target() != "CZ" || cz_noise.get_faults().size() != 2 ||
      !throws([] {
        PhysicalInstructionNoise("CZ", {{{"c", Pauli::Z}}},
                                 {2, {{{0, 1}, {0.1, 0.1}}}});
      }))
    return 1;
  // The model places CZ's noise on its call's outputs: c, d -> q3, q4.
  InstructionSetNoiseModel model(native, {cz_noise});
  StochasticPauliNoise placed = model.noise(gadget->get_realization());
  auto &placed_faults = placed.get_faults();
  if (placed_faults.size() != 2 || placed_faults[0][0].first != "q3" ||
      placed_faults[1][0].first != "q4" ||
      placed.get_distribution().get_groups().size() != 1)
    return 1;
  if (!throws([&] {
        InstructionSetNoiseModel(native,
                                 {PhysicalInstructionNoise("T", {}, {0, {}})});
      }) ||
      !throws([&] {
        InstructionSetNoiseModel(
            native, {PhysicalInstructionNoise("CZ", {{{"inside", Pauli::X}}},
                                              {1, {{{0}, {0.1}}}})});
      }) ||
      !throws([&] { InstructionSetNoiseModel(native, {cz_noise, cz_noise}); }))
    return 1;

  // Faults on classical wires must be bit flips: a transversal measurement.
  PhysicalInstructionDefinition mz(
      "M",
      SemanticCircuit(
          {{R}, {}, 0, 1}, {{"q"}, {}, {}, {"m"}},
          Nodes{OpcodeNode(Opcode::MEASURE_Z, {{"q"}, {}, {}, {"m"}})}),
      {{R}, {}, 0, 1});
  auto measured =
      std::make_shared<PhysicalInstructionSet>("measured", std::vector{mz});
  std::vector<InstructionNode> readout_nodes;
  for (std::size_t i = 0; i < 3; ++i)
    readout_nodes.push_back(InstructionNode(
        measured, "M",
        {{"q" + std::to_string(i)}, {}, {}, {"m" + std::to_string(i)}}));
  InstructionCircuit readout(measured, {{R, R, R}, {}, 0, 3},
                             {{"q0", "q1", "q2"}, {}, {}, {"m0", "m1", "m2"}},
                             std::move(readout_nodes));
  SemanticCircuit logical_mz(
      {{R}, {}, 0, 1}, {{"l"}, {}, {}, {"o"}},
      Nodes{OpcodeNode(Opcode::MEASURE_Z, {{"l"}, {}, {}, {"o"}})});
  auto readout_gadget = std::make_shared<Gadget>(
      "measure", std::vector{rep3},
      std::vector<std::shared_ptr<SubsystemCode>>{}, logical_mz, readout,
      OutcomeMap{{"o", {{"m0"}}}});
  // Logical Z of rep3 is Z0, so the objective bit o is measurement m0.
  auto readout_map = [&](OutcomeMap map) {
    return Gadget("measure", {rep3}, {}, readout_gadget->get_logical_action(),
                  readout_gadget->get_realization(), std::move(map));
  };
  readout_map({{"o", {{"m1", "m2"}, true}}});
  if (readout_gadget->trace(0) ||
      readout_gadget->get_signature() !=
          Signature{{QubitKind::Real}, {}, 0, 1} ||
      !throws([&] { readout_map({{"o", {{"m7"}}}}); }) || // unmeasured
      !throws([&] { readout_map({{"x", {{"m0"}}}}); }) || // not an output
      !throws([&] { readout_map({}); }) ||                // undefined
      !throws(
          [&] { readout_map({{"o", {{"m0"}}}, {"o", {{"m1"}}}}); })) // twice
    return 1;
  auto readout_noise = [](Pauli pauli) {
    return PhysicalInstructionNoise("M", {{{"m", pauli}}}, {1, {{{0}, {0.1}}}});
  };
  if (!GadgetNoise(readout_gadget, {{{"m0", Pauli::X}}, {{"q0", Pauli::Z}}},
                   {2, {{{0}, {0.1}}, {{1}, {0.1}}}})
           .validate() ||
      !InstructionSetNoiseModel(measured, {readout_noise(Pauli::X)})
           .validate() ||
      GadgetNoise(readout_gadget, {{{"m0", Pauli::Z}}}, {1, {{{0}, {0.1}}}})
          .validate() ||
      InstructionSetNoiseModel(measured, {readout_noise(Pauli::Y)})
          .validate() ||
      !gadget->validate() || !readout_gadget->validate())
    return 1;
  // Each native instruction's action is one semantic operation.
  auto action_opcode = [&](std::size_t i) {
    std::string &name =
        gadget->get_realization().get_nodes()[i].get_instruction();
    return native->find(name)->get_action().get_nodes().front().get_opcode();
  };
  return action_opcode(0) == Opcode::X && action_opcode(1) == Opcode::CZ ? 0
                                                                         : 1;
}
