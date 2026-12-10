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
  auto rejects = [&](Opcode opcode, std::optional<Payload> payload) {
    return throws([&] { getSignature(opcode, payload); });
  };
  Signature cx = getSignature(Opcode::CX);
  Signature prep = getSignature(Opcode::PREPARE_Z);
  Signature measure = getSignature(Opcode::MEASURE_Z);
  if (cx.qIn.size() != 2 || cx.qOut.size() != 2 || cx.cOut != 0 ||
      !prep.qIn.empty() || prep.qOut.size() != 1 || !measure.qOut.empty() ||
      measure.cOut != 1 ||
      getSignature(Opcode::RX, ParamValue(0.5)).qIn.size() != 1 ||
      !rejects(Opcode::RX, std::nullopt) ||
      !rejects(Opcode::X, ParamValue(0.5)) ||
      !rejects(Opcode::UNITARY, std::nullopt) ||
      !rejects(Opcode::UNITARY,
               DiagonalUnitary(std::vector<std::complex<double>>(4))) ||
      getSignature(Opcode::UNITARY,
                   Unitary(std::vector<std::complex<double>>(16)))
              .qIn.size() != 2 ||
      getSignature(Opcode::PAULI_MEASUREMENT, DensePauliString("ZZZ")).cOut !=
          1 ||
      getSignature(Opcode::CREATE_PHANTOM) !=
          Signature{{}, {QubitKind::Phantom}, 0, 0} ||
      getSignature(Opcode::DESTROY_PHANTOM) !=
          Signature{{QubitKind::Phantom}, {}, 0, 0} ||
      findOpcode("CNOT") != Opcode::CX || toString(Opcode::CX) != "CX" ||
      findOpcode("MPP"))
    return 1;

  using S = SparsePauliString;
  auto rep3 = std::make_shared<SubsystemCode>(
      SubsystemCode("rep3", 3, {S("Z0 Z1"), S("Z1 Z2"), S("Z0 Z2")}, {0, 1},
                    {{S("X0 X1 X2"), S("Z0")}}, {}));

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
      {{"X", {{"q0"}, {"q1"}}}, {"CZ", {{"q1", "q2"}, {"q3", "q4"}}}});
  SemanticCircuit identity({{R}, {R}}, {{"l"}, {"l"}}, Nodes{});
  InstructionCircuit empty(native, {}, {}, {});
  // q0 -> X -> CZ -> q3, q2 -> CZ -> q4, q5 straight through.
  if (realization.trace(0) != 0 || realization.trace(1) != 1 ||
      realization.trace(2) != 2)
    return 1;
  auto rejectsGadget = [&](const SemanticCircuit &action,
                           const InstructionCircuit &physical) {
    return throws([&] { Gadget("bad", {rep3}, {rep3}, action, physical, {}); });
  };
  if (!rejectsGadget(identity, empty) ||
      !rejectsGadget(SemanticCircuit({}, {}, Nodes{}), realization))
    return 1;
  auto gadget =
      std::make_shared<Gadget>("identity", std::vector{rep3}, std::vector{rep3},
                               identity, realization, OutcomeMap{});
  // Null pointers are rejected.
  std::shared_ptr<Gadget> noGadget;
  std::shared_ptr<PhysicalInstructionSet> noSet;
  if (!throws([&] {
        Gadget("null", {nullptr}, {rep3}, identity, realization, {});
      }) ||
      !throws([&] {
        Gadget("null", {rep3}, {nullptr}, identity, realization, {});
      }) ||
      !throws([&] { GadgetNode(noGadget, {}); }) ||
      !throws([&] { GadgetNoise(noGadget, {}, {0, {}}); }) ||
      !throws([&] { InstructionCircuit(noSet, {}, {}, {}); }) ||
      !throws([&] { InstructionSetNoiseModel(noSet, {}); }))
    return 1;

  // Two calls of the identity gadget, joined by a code block.
  GadgetCircuit program({{R}, {R}}, {{"b0"}, {"b2"}},
                        {GadgetNode(gadget, {{"b0"}, {"b1"}}),
                         GadgetNode(gadget, {{"b1"}, {"b2"}})});
  if (gadget->trace(0) != 0 || program.trace(0) != 0 ||
      &program.getNodes()[0].getGadget() != gadget.get() ||
      !throws([&] { GadgetNode(gadget, {{"b2", "b3"}, {"b4"}}); }))
    return 1;

  // One output syndrome per rep3 generator, including the redundant Z0Z2:
  // the identity passes the input syndromes v0, v1, v2 through.
  std::vector<ParityExpr> outputSyndromes = {{{"v0"}}, {{"v1"}}, {{"v2"}}};
  GadgetContract contract{
      gadget, {{{"m0"}, false}}, outputSyndromes, {}, {{{"m0"}, true}}};
  if (!contract.validate() || !gadget->getOutcomeMap().empty() ||
      GadgetContract{gadget, {}, {{{"v0"}}, {{"v1"}}}}.validate() ||
      GadgetContract{noGadget, {}, {}}.validate())
    return 1;
  // X on q0 and a correlated ZZ, each independently in its own group.
  std::vector<ElementaryFault> faults = {{{"q0", Pauli::X}},
                                         {{"q3", Pauli::Z}, {"q4", Pauli::Z}}};
  GadgetNoise noise(gadget, faults, {2, {{{0}, {0.01}}, {{1}, {0.002}}}});
  if (noise.getFaults().size() != 2 || &noise.getTarget() != gadget.get())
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
  PhysicalInstructionNoise czNoise("CZ", {{{"c", Pauli::Z}}, {{"d", Pauli::Z}}},
                                   {2, {{{0, 1}, {0.001, 0.001}}}});
  if (czNoise.getTarget() != "CZ" || czNoise.getFaults().size() != 2 ||
      !throws([] {
        PhysicalInstructionNoise("CZ", {{{"c", Pauli::Z}}},
                                 {2, {{{0, 1}, {0.1, 0.1}}}});
      }))
    return 1;
  // The model places CZ's noise on its call's outputs: c, d -> q3, q4.
  InstructionSetNoiseModel model(native, {czNoise});
  StochasticPauliNoise placed = model.noise(gadget->getRealization());
  auto &placedFaults = placed.getFaults();
  if (placedFaults.size() != 2 || placedFaults[0][0].first != "q3" ||
      placedFaults[1][0].first != "q4" ||
      placed.getDistribution().getGroups().size() != 1)
    return 1;
  // Getters on a temporary, such as noise()'s result, return values.
  static_assert(!std::is_reference_v<
                decltype(std::declval<StochasticPauliNoise>().getFaults())>);
  static_assert(
      !std::is_reference_v<
          decltype(std::declval<StochasticPauliNoise>().getDistribution())>);
  if (!throws([&] {
        InstructionSetNoiseModel(native,
                                 {PhysicalInstructionNoise("T", {}, {0, {}})});
      }) ||
      !throws([&] {
        InstructionSetNoiseModel(
            native, {PhysicalInstructionNoise("CZ", {{{"inside", Pauli::X}}},
                                              {1, {{{0}, {0.1}}}})});
      }) ||
      !throws([&] { InstructionSetNoiseModel(native, {czNoise, czNoise}); }))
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
  std::vector<InstructionCall> readoutCalls;
  for (std::size_t i = 0; i < 3; ++i)
    readoutCalls.push_back(
        {"M", {{"q" + std::to_string(i)}, {}, {}, {"m" + std::to_string(i)}}});
  InstructionCircuit readout(measured, {{R, R, R}, {}, 0, 3},
                             {{"q0", "q1", "q2"}, {}, {}, {"m0", "m1", "m2"}},
                             readoutCalls);
  SemanticCircuit logicalMz(
      {{R}, {}, 0, 1}, {{"l"}, {}, {}, {"o"}},
      Nodes{OpcodeNode(Opcode::MEASURE_Z, {{"l"}, {}, {}, {"o"}})});
  auto readoutGadget =
      std::make_shared<Gadget>("measure", std::vector{rep3},
                               std::vector<std::shared_ptr<SubsystemCode>>{},
                               logicalMz, readout, OutcomeMap{{"o", {{"m0"}}}});
  // Logical Z of rep3 is Z0, so the objective bit o is measurement m0.
  auto readoutMap = [&](const OutcomeMap &map) {
    return Gadget("measure", {rep3}, {}, readoutGadget->getLogicalAction(),
                  readoutGadget->getRealization(), map);
  };
  readoutMap({{"o", {{"m1", "m2"}, true}}});
  if (readoutGadget->trace(0) ||
      readoutGadget->getSignature() != Signature{{QubitKind::Real}, {}, 0, 1} ||
      !throws([&] { readoutMap({{"o", {{"m7"}}}}); }) || // unmeasured
      !throws([&] { readoutMap({{"x", {{"m0"}}}}); }) || // not an output
      !throws([&] { readoutMap({}); }) ||                // undefined
      !throws([&] { readoutMap({{"o", {{"m0"}}}, {"o", {{"m1"}}}}); })) // twice
    return 1;
  auto readoutNoise = [](Pauli pauli) {
    return PhysicalInstructionNoise("M", {{{"m", pauli}}}, {1, {{{0}, {0.1}}}});
  };
  if (!GadgetNoise(readoutGadget, {{{"m0", Pauli::X}}, {{"q0", Pauli::Z}}},
                   {2, {{{0}, {0.1}}, {{1}, {0.1}}}})
           .validate() ||
      !InstructionSetNoiseModel(measured, {readoutNoise(Pauli::X)})
           .validate() ||
      GadgetNoise(readoutGadget, {{{"m0", Pauli::Z}}}, {1, {{{0}, {0.1}}}})
          .validate() ||
      InstructionSetNoiseModel(measured, {readoutNoise(Pauli::Y)}).validate() ||
      !gadget->validate() || !readoutGadget->validate())
    return 1;
  // Each native instruction's action is one semantic operation.
  auto actionOpcode = [&](std::size_t i) {
    auto &name = gadget->getRealization().getNodes()[i].getInstruction();
    return native->find(name)->getAction().getNodes().front().getOpcode();
  };
  return actionOpcode(0) == Opcode::X && actionOpcode(1) == Opcode::CZ ? 0 : 1;
}
