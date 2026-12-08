/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/gadget/gadget.h"
#include "cudaq/gadgets/circuit/standard.h"
#include "cudaq/gadgets/noise/noise.h"

#include <stdexcept>

using namespace cudaq::gadgets;

int main() {
  auto throws = [](auto make) {
    try {
      make();
    } catch (const std::invalid_argument &) {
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
  SubsystemCode rep3(
      "rep3", 3,
      {{false, {{P::Z, 0}, {P::Z, 1}}}, {false, {{P::Z, 1}, {P::Z, 2}}}},
      {0, 1},
      {{{false, {{P::X, 0}, {P::X, 1}, {P::X, 2}}}, {false, {{P::Z, 0}}}}}, {});

  PhysicalInstructionSet native;
  native.name = "native";
  SemanticCircuit x_action({{"a"}, {"b"}});
  x_action.append(OpcodeNode(Opcode::X, {{"a"}, {"b"}}));
  native.append(PhysicalInstructionDefinition("X", std::move(x_action)));
  SemanticCircuit cz_action({{"a", "b"}, {"c", "d"}});
  cz_action.append(OpcodeNode(Opcode::CZ, {{"a", "b"}, {"c", "d"}}));
  native.append(PhysicalInstructionDefinition("CZ", std::move(cz_action)));

  // Realization on rep3's three qubits; logical action the identity on one.
  InstructionCircuit realization(native,
                                 {{"q0", "q2", "q5"}, {"q3", "q4", "q5"}});
  realization.append(InstructionNode(*native.index_of("X"), {{"q0"}, {"q1"}}));
  realization.append(
      InstructionNode(*native.index_of("CZ"), {{"q1", "q2"}, {"q3", "q4"}}));
  SemanticCircuit identity({{"l"}, {"l"}});
  InstructionCircuit empty(native);
  auto rejects_gadget = [&](const SemanticCircuit &action,
                            const InstructionCircuit &physical) {
    return throws([&] { Gadget("bad", {&rep3}, {&rep3}, action, physical); });
  };
  if (!rejects_gadget(identity, empty) ||
      !rejects_gadget(SemanticCircuit(), realization))
    return 1;
  Gadget gadget("identity", {&rep3}, {&rep3}, identity, std::move(realization),
                {{"o0", {{"m0", "v0"}, true}}});

  // Two calls of the identity gadget, joined by a code block.
  GadgetCircuit program({{"b0"}, {"b2"}});
  program.append(&gadget, {{"b0"}, {"b1"}});
  if (program.append(&gadget, {{"b1"}, {"b2"}}) != 1 ||
      program.get_nodes()[0].get_gadget() != &gadget ||
      !throws([&] { program.append(&gadget, {{"b2", "b3"}, {"b4"}}); }))
    return 1;

  GadgetContract contract(gadget, {{{"m0"}, false}}, {}, {{{"m0"}, true}});
  if (&contract.get_target() != &gadget ||
      contract.get_detectors().size() != 1 ||
      contract.get_heralding_detectors().size() != 1 ||
      gadget.get_outcome_map().size() != 1)
    return 1;
  // X on q0 and a correlated ZZ, each independently in its own group.
  std::vector<ElementaryFault> faults = {{{"q0", Pauli::X}},
                                         {{"q3", Pauli::Z}, {"q4", Pauli::Z}}};
  GadgetNoise noise(gadget, faults, {2, {{{0}, {0.01}}, {{1}, {0.002}}}});
  if (noise.get_faults().size() != 2 || &noise.get_target() != &gadget)
    return 1;
  ElementaryFault x0 = {{"q0", Pauli::X}};
  if (!throws([] { DiscreteDistribution({0}, {}); }) ||              // sizes
      !throws([] { DiscreteDistribution({0}, {-0.1}); }) ||          // negative
      !throws([] { DiscreteDistribution({0, 1}, {0.6, 0.6}); }) ||   // sum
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
  StochasticPauliNoise placed = model.noise(gadget.get_realization());
  const auto &placed_faults = placed.get_faults();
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
  // Each native instruction's action is one semantic operation.
  auto action_opcode = [&](std::size_t i) {
    std::size_t index =
        gadget.get_realization().get_nodes()[i].get_instruction();
    return native.get_instructions()[index]
        .get_action()
        .get_nodes()
        .front()
        .get_opcode();
  };
  return action_opcode(0) == Opcode::X && action_opcode(1) == Opcode::CZ ? 0
                                                                         : 1;
}
