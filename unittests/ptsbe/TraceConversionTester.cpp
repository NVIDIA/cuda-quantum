/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CUDAQTestUtils.h"
#include "nvqir/Gates.h"
#include "cudaq/ptsbe/PTSBESample.h"
#include "cudaq/ptsbe/PTSBESamplerImpl.h"
#include <cmath>
#include <cudaq.h>
#include <cudaq/algorithms/draw.h>

using namespace cudaq;

/// Verify basic conversion: gate name, matrix populated, qubit IDs extracted
CUDAQ_TEST(TraceConversionTest, BasicConversion) {
  ptsbe::TraceInstruction inst(ptsbe::TraceInstructionType::Gate, "h", {5}, {},
                               {});
  auto task = cudaq::ptsbe::detail::convertToSimulatorTask<double>(inst);

  EXPECT_EQ(task.operationName, "h");
  EXPECT_EQ(task.matrix.size(), 4u);
  EXPECT_EQ(task.targets.size(), 1u);
  EXPECT_EQ(task.targets[0], 5u);
  EXPECT_TRUE(task.controls.empty());
  EXPECT_TRUE(task.parameters.empty());
}

/// Verify parameterized gate: parameters passed through and cast to ScalarType
CUDAQ_TEST(TraceConversionTest, ParameterizedGate) {
  double angle = M_PI / 3;
  ptsbe::TraceInstruction inst(ptsbe::TraceInstructionType::Gate, "rx", {0}, {},
                               {angle});
  auto task = cudaq::ptsbe::detail::convertToSimulatorTask<double>(inst);

  EXPECT_EQ(task.operationName, "rx");
  EXPECT_EQ(task.parameters.size(), 1u);
  EXPECT_NEAR(task.parameters[0], angle, 1e-12);
}

/// Verify controlled gate: controls and targets extracted correctly
CUDAQ_TEST(TraceConversionTest, ControlledGate) {
  ptsbe::TraceInstruction inst(ptsbe::TraceInstructionType::Gate, "x", {2},
                               {0, 1}, {});
  auto task = cudaq::ptsbe::detail::convertToSimulatorTask<double>(inst);

  EXPECT_EQ(task.controls.size(), 2u);
  EXPECT_EQ(task.controls[0], 0u);
  EXPECT_EQ(task.controls[1], 1u);
  EXPECT_EQ(task.targets.size(), 1u);
  EXPECT_EQ(task.targets[0], 2u);
}

/// Verify unknown gate throws with descriptive error
CUDAQ_TEST(TraceConversionTest, UnknownGateThrows) {
  ptsbe::TraceInstruction inst(ptsbe::TraceInstructionType::Gate,
                               "invalid_gate_xyz", {0}, {}, {});
  try {
    cudaq::ptsbe::detail::convertToSimulatorTask<double>(inst);
    FAIL() << "Expected an exception for unknown gate";
  } catch (...) {
  }
}

/// Verify float precision: parameters cast to float
CUDAQ_TEST(TraceConversionTest, FloatPrecision) {
  ptsbe::TraceInstruction inst(ptsbe::TraceInstructionType::Gate, "rx", {0}, {},
                               {M_PI / 4});
  auto task = cudaq::ptsbe::detail::convertToSimulatorTask<float>(inst);

  EXPECT_EQ(task.parameters.size(), 1u);
  EXPECT_NEAR(task.parameters[0], static_cast<float>(M_PI / 4), 1e-6f);
}

/// Verify multi-target gate (swap)
CUDAQ_TEST(TraceConversionTest, MultiTargetGate) {
  ptsbe::TraceInstruction inst(ptsbe::TraceInstructionType::Gate, "swap",
                               {3, 7}, {}, {});
  auto task = cudaq::ptsbe::detail::convertToSimulatorTask<double>(inst);

  EXPECT_EQ(task.targets.size(), 2u);
  EXPECT_EQ(task.targets[0], 3u);
  EXPECT_EQ(task.targets[1], 7u);
  EXPECT_EQ(task.matrix.size(), 16u);
}

CUDAQ_TEST(TraceConversionTest, OpenControlsRestoreBeforeNoise) {
  cudaq::Trace trace;
  trace.appendInstruction("ry", {0.37}, {{2, 1}}, {{2, 0}}, {0});
  trace.appendMeasurement("mz", {{2, 0}, {2, 1}});

  cudaq::noise_model noise;
  // Register X noise to detect accidental noise on the synthetic conjugations.
  noise.add_channel("x", {1}, cudaq::bit_flip_channel(1.));
  noise.add_channel("ry", {1, 0}, cudaq::depolarization2(0.1));
  const auto converted = cudaq::ptsbe::detail::buildPTSBETrace(trace, noise);

  // One modeled noise event follows the complete ideal X / controlled-Ry / X.
  ASSERT_EQ(converted.size(), 5u);
  for (const auto i : {0, 2}) {
    EXPECT_EQ(converted[i].type, ptsbe::TraceInstructionType::Gate);
    EXPECT_EQ(converted[i].name, "x");
    EXPECT_EQ(converted[i].targets, (std::vector<std::size_t>{1}));
    EXPECT_TRUE(converted[i].controls.empty());
  }
  EXPECT_EQ(converted[1].name, "ry");
  EXPECT_EQ(converted[1].controls, (std::vector<std::size_t>{1}));
  EXPECT_EQ(converted[1].targets, (std::vector<std::size_t>{0}));
  EXPECT_EQ(converted[1].params, (std::vector<double>{0.37}));
  EXPECT_EQ(converted[3].type, ptsbe::TraceInstructionType::Noise);
  // The noise acts on the target then the control, and names the control.
  EXPECT_EQ(converted[3].targets, (std::vector<std::size_t>{0, 1}));
  EXPECT_EQ(converted[3].controls, (std::vector<std::size_t>{1}));
  EXPECT_EQ(converted[4].type, ptsbe::TraceInstructionType::Measurement);
}

CUDAQ_TEST(TraceConversionTest, MixedControlsKeepOrder) {
  cudaq::Trace trace;
  trace.appendInstruction("swap", {}, {{2, 3}, {2, 0}, {2, 2}},
                          {{2, 1}, {2, 4}}, {0, 1, 0});
  trace.appendMeasurement("mz", {{2, 4}});
  const auto converted =
      cudaq::ptsbe::detail::buildPTSBETrace(trace, cudaq::noise_model{});

  // Only q3 and q2 are open: X(q3), X(q2), SWAP, X(q2), X(q3).
  // The central gate retains the original control order, including closed q0.
  ASSERT_EQ(converted.size(), 6u);
  EXPECT_EQ(converted[0].targets, (std::vector<std::size_t>{3}));
  EXPECT_EQ(converted[1].targets, (std::vector<std::size_t>{2}));
  EXPECT_EQ(converted[2].name, "swap");
  EXPECT_EQ(converted[2].controls, (std::vector<std::size_t>{3, 0, 2}));
  EXPECT_EQ(converted[2].targets, (std::vector<std::size_t>{1, 4}));
  EXPECT_EQ(converted[3].targets, (std::vector<std::size_t>{2}));
  EXPECT_EQ(converted[4].targets, (std::vector<std::size_t>{3}));
}

/// A reset is its own instruction type, with one target and no register.
CUDAQ_TEST(TraceConversionTest, AppendResetRecordsResetInstruction) {
  cudaq::Trace trace;
  trace.appendReset({2, 3});

  EXPECT_EQ(trace.getNumQudits(), 4);
  ASSERT_EQ(trace.getNumInstructions(), 1);
  const auto &inst = *trace.begin();
  EXPECT_EQ(inst.type, cudaq::TraceInstructionType::Reset);
  EXPECT_EQ(inst.name, "reset");
  ASSERT_EQ(inst.targets.size(), 1);
  EXPECT_EQ(inst.targets[0].id, 3);
  EXPECT_TRUE(inst.controls.empty());
  EXPECT_FALSE(inst.register_name.has_value());
}

/// Tracing a kernel records `reset` in its place between the gates.
CUDAQ_TEST(TraceConversionTest, KernelResetIsRecordedInOrder) {
  auto kernel = []() {
    cudaq::qvector q(2);
    h(q[0]);
    reset(q[0]);
    x(q[1]);
    reset(q[1]);
    mz(q);
  };
  const auto trace =
      cudaq::contrib::traceFromKernel(kernel, cudaq::get_platform());

  using Type = cudaq::TraceInstructionType;
  std::vector<std::tuple<Type, std::string, std::size_t>> recorded;
  for (const auto &inst : trace)
    recorded.emplace_back(inst.type, inst.name, inst.targets.front().id);

  const std::vector<std::tuple<Type, std::string, std::size_t>> expected{
      {Type::Gate, "h", 0},         {Type::Reset, "reset", 0},
      {Type::Gate, "x", 1},         {Type::Reset, "reset", 1},
      {Type::Measurement, "mz", 0}, {Type::Measurement, "mz", 1}};
  EXPECT_EQ(recorded, expected);
}

/// A reset becomes a Reset entry in the PTSBE trace, in its place, with no
/// noise site and no effect on the measurements that follow.
CUDAQ_TEST(TraceConversionTest, ResetIsConvertedInOrder) {
  cudaq::Trace trace;
  trace.appendInstruction("h", {}, {}, {{2, 0}});
  trace.appendReset({2, 0});
  trace.appendInstruction("x", {}, {}, {{2, 1}});
  trace.appendMeasurement("mz", {{2, 1}});

  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.1));
  const auto converted = cudaq::ptsbe::detail::buildPTSBETrace(trace, noise);

  using Type = ptsbe::TraceInstructionType;
  ASSERT_EQ(converted.size(), 5);
  EXPECT_EQ(converted[0].type, Type::Gate);
  EXPECT_EQ(converted[1].type, Type::Noise);
  EXPECT_EQ(converted[2].type, Type::Reset);
  EXPECT_EQ(converted[2].name, "reset");
  EXPECT_EQ(converted[2].targets, (std::vector<std::size_t>{0}));
  EXPECT_TRUE(converted[2].controls.empty());
  EXPECT_FALSE(converted[2].channel.has_value());
  EXPECT_EQ(converted[3].type, Type::Gate);
  EXPECT_EQ(converted[4].type, Type::Measurement);
  EXPECT_EQ(cudaq::ptsbe::detail::extractMeasureQubits(converted),
            (std::vector<std::size_t>{1}));
}

/// A kernel with a reset and no measurement still measures every qubit.
CUDAQ_TEST(TraceConversionTest, ResetDoesNotCountAsMeasurement) {
  cudaq::Trace trace;
  trace.appendInstruction("x", {}, {}, {{2, 0}});
  trace.appendReset({2, 0});
  trace.appendInstruction("x", {}, {}, {{2, 1}});
  const auto converted =
      cudaq::ptsbe::detail::buildPTSBETrace(trace, cudaq::noise_model{});

  using Type = ptsbe::TraceInstructionType;
  EXPECT_EQ(ptsbe::countInstructions(converted, Type::Reset), 1);
  EXPECT_EQ(ptsbe::countInstructions(converted, Type::Measurement), 2);
}

/// The simulator task list holds gates only: a Reset entry is not a gate.
CUDAQ_TEST(TraceConversionTest, ConvertTraceSkipsReset) {
  const std::vector<ptsbe::TraceInstruction> ptsbeTrace{
      {ptsbe::TraceInstructionType::Gate, "h", {0}, {}, {}},
      {ptsbe::TraceInstructionType::Reset, "reset", {0}, {}, {}},
      {ptsbe::TraceInstructionType::Gate, "x", {0}, {}, {}},
      {ptsbe::TraceInstructionType::Measurement, "mz", {0}, {}, {}}};
  const auto tasks = cudaq::ptsbe::detail::convertTrace<double>(ptsbeTrace);

  ASSERT_EQ(tasks.size(), 2);
  EXPECT_EQ(tasks[0].operationName, "h");
  EXPECT_EQ(tasks[1].operationName, "x");
}

namespace {
/// PTSBE trace of a kernel, with `mz` noise.
template <typename Kernel>
std::vector<ptsbe::TraceInstruction> ptsbeTraceOf(Kernel &&kernel) {
  const auto trace =
      cudaq::contrib::traceFromKernel(kernel, cudaq::get_platform());
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("mz", cudaq::bit_flip_channel(0.1));
  return cudaq::ptsbe::detail::buildPTSBETrace(trace, noise);
}

/// Name and first target of each given entry.
std::vector<std::pair<std::string, std::size_t>>
describe(std::span<const ptsbe::TraceInstruction> trace,
         const std::vector<std::size_t> &indices) {
  std::vector<std::pair<std::string, std::size_t>> out;
  for (auto i : indices)
    out.emplace_back(trace[i].name, trace[i].targets.front());
  return out;
}
} // namespace

/// Final measurements are not mid-circuit, even with `mz` noise after them.
CUDAQ_TEST(TraceConversionTest, FinalMeasurementsAreNotMidCircuit) {
  const auto trace = ptsbeTraceOf([]() {
    cudaq::qvector q(2);
    h(q[0]);
    x(q[1]);
    mz(q);
  });
  ASSERT_EQ(ptsbe::countInstructions(trace, ptsbe::TraceInstructionType::Noise),
            2);
  EXPECT_TRUE(cudaq::ptsbe::detail::findMidCircuitMeasurements(trace).empty());
}

/// Measure, then a gate on the same qubit.
CUDAQ_TEST(TraceConversionTest, MeasureThenGateIsMidCircuit) {
  const auto trace = ptsbeTraceOf([]() {
    cudaq::qvector q(2);
    h(q[0]);
    mz(q[0]);
    mz(q[1]);
    h(q[0]);
    mz(q[0]);
  });
  const auto mid = cudaq::ptsbe::detail::findMidCircuitMeasurements(trace);
  using Entries = std::vector<std::pair<std::string, std::size_t>>;
  EXPECT_EQ(describe(trace, mid), (Entries{{"mz", 0}}));
}

/// Measure, then use the qubit as a control.
CUDAQ_TEST(TraceConversionTest, MeasureThenControlIsMidCircuit) {
  const auto trace = ptsbeTraceOf([]() {
    cudaq::qvector q(2);
    h(q[0]);
    mz(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    mz(q);
  });
  const auto mid = cudaq::ptsbe::detail::findMidCircuitMeasurements(trace);
  using Entries = std::vector<std::pair<std::string, std::size_t>>;
  EXPECT_EQ(describe(trace, mid), (Entries{{"mz", 0}}));
}

/// Measure, then reset.
CUDAQ_TEST(TraceConversionTest, MeasureThenResetIsMidCircuit) {
  const auto trace = ptsbeTraceOf([]() {
    cudaq::qvector q(2);
    h(q[0]);
    mz(q[0]);
    reset(q[0]);
    mz(q[1]);
  });
  const auto mid = cudaq::ptsbe::detail::findMidCircuitMeasurements(trace);
  using Entries = std::vector<std::pair<std::string, std::size_t>>;
  EXPECT_EQ(describe(trace, mid), (Entries{{"mz", 0}}));
}

/// Measure and reset an ancilla in a loop.
CUDAQ_TEST(TraceConversionTest, LoopWithMeasurementIsMidCircuit) {
  const auto trace = ptsbeTraceOf([]() {
    cudaq::qvector data(2);
    cudaq::qubit ancilla;
    h(data[0]);
    for (int round = 0; round < 3; ++round) {
      x<cudaq::ctrl>(data[0], ancilla);
      x<cudaq::ctrl>(data[1], ancilla);
      mz(ancilla);
      reset(ancilla);
    }
    mz(data);
    mz(data[1]);
  });
  const auto mid = cudaq::ptsbe::detail::findMidCircuitMeasurements(trace);
  using Entries = std::vector<std::pair<std::string, std::size_t>>;
  // Ancilla (qubit 2) every round, and the first of the two mz(data[1]).
  EXPECT_EQ(describe(trace, mid),
            (Entries{{"mz", 2}, {"mz", 2}, {"mz", 2}, {"mz", 1}}));
  for (auto i : mid)
    EXPECT_EQ(trace[i].type, ptsbe::TraceInstructionType::Measurement);
}

/// `mz` noise goes before a mid-circuit measurement and after a final one.
CUDAQ_TEST(TraceConversionTest, MzNoiseBeforeMidCircuitMeasurement) {
  const auto trace = ptsbeTraceOf([]() {
    cudaq::qvector q(2);
    mz(q[0]);
    x(q[0]);
    mz(q);
  });

  using Type = ptsbe::TraceInstructionType;
  std::vector<std::pair<Type, std::size_t>> recorded;
  for (const auto &inst : trace)
    recorded.emplace_back(inst.type, inst.targets.front());
  const std::vector<std::pair<Type, std::size_t>> expected{
      {Type::Noise, 0},       {Type::Measurement, 0}, {Type::Gate, 0},
      {Type::Measurement, 0}, {Type::Noise, 0},       {Type::Measurement, 1},
      {Type::Noise, 1}};
  EXPECT_EQ(recorded, expected);
  EXPECT_EQ(trace[0].name, "bit_flip_channel");
}

/// Noise added with `apply_noise` after a mid-circuit measurement stays after
/// it: only the `mz` noise moves.
CUDAQ_TEST(TraceConversionTest, ApplyNoiseAfterMidCircuitMeasurementStays) {
  cudaq::Trace trace;
  trace.appendMeasurement("mz", {{2, 0}});
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("mz", cudaq::bit_flip_channel(0.1));
  trace.appendNoiseInstruction(cudaq::phase_flip_channel::get_key(),
                               "phase_flip_channel", {0.2}, {}, {{2, 0}});
  trace.appendInstruction("h", {}, {}, {{2, 0}});
  trace.appendMeasurement("mz", {{2, 0}});
  const auto converted = cudaq::ptsbe::detail::buildPTSBETrace(trace, noise);

  std::vector<std::string> names;
  for (const auto &inst : converted)
    names.push_back(inst.name);
  const std::vector<std::string> expected{
      "bit_flip_channel", "mz", "phase_flip_channel", "h", "mz",
      "bit_flip_channel"};
  EXPECT_EQ(names, expected);
}

/// `apply_noise` after the last measurement makes it mid-circuit.
CUDAQ_TEST(TraceConversionTest, ApplyNoiseAfterLastMeasurementIsMidCircuit) {
  cudaq::Trace trace;
  trace.appendInstruction("x", {}, {}, {{2, 0}});
  trace.appendMeasurement("mz", {{2, 0}});
  trace.appendNoiseInstruction(cudaq::phase_flip_channel::get_key(),
                               "phase_flip_channel", {0.2}, {}, {{2, 0}});
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("mz", cudaq::bit_flip_channel(0.1));
  const auto converted = cudaq::ptsbe::detail::buildPTSBETrace(trace, noise);

  // Only the `mz` noise moves before the measurement.
  std::vector<std::string> names;
  for (const auto &inst : converted)
    names.push_back(inst.name);
  const std::vector<std::string> expected{"x", "bit_flip_channel", "mz",
                                          "phase_flip_channel"};
  EXPECT_EQ(names, expected);
  EXPECT_FALSE(converted[1].from_apply_noise);
  EXPECT_TRUE(converted[3].from_apply_noise);
  EXPECT_EQ(cudaq::ptsbe::detail::findMidCircuitMeasurements(converted),
            (std::vector<std::size_t>{2}));
}

/// `apply_noise` on another qubit leaves a final measurement final.
CUDAQ_TEST(TraceConversionTest, ApplyNoiseOnOtherQubitKeepsFinalMeasurement) {
  cudaq::Trace trace;
  trace.appendMeasurement("mz", {{2, 0}});
  trace.appendNoiseInstruction(cudaq::phase_flip_channel::get_key(),
                               "phase_flip_channel", {0.2}, {}, {{2, 1}});
  trace.appendMeasurement("mz", {{2, 1}});
  cudaq::noise_model noise;
  const auto converted = cudaq::ptsbe::detail::buildPTSBETrace(trace, noise);
  EXPECT_TRUE(
      cudaq::ptsbe::detail::findMidCircuitMeasurements(converted).empty());
}

/// `mx` and `my` reach the trace as a basis change and `mz`.
CUDAQ_TEST(TraceConversionTest, MxMyAreBasisChangeAndMz) {
  const auto trace = ptsbeTraceOf([]() {
    cudaq::qvector q(2);
    mx(q[0]);
    my(q[1]);
  });

  std::vector<std::string> names;
  for (const auto &inst : trace)
    names.push_back(inst.name + std::to_string(inst.targets.front()));
  const std::vector<std::string> expected{
      "h0", "mz0", "bit_flip_channel0", "r11",
      "h1", "mz1", "bit_flip_channel1"};
  EXPECT_EQ(names, expected);
  EXPECT_DOUBLE_EQ(trace[3].params.at(0), -M_PI_2);
}
