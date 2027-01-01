/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CUDAQTestUtils.h"
#include "cudaq/ptsbe/PTSBESample.h"
#include "cudaq/ptsbe/PTSBESampler.h"
#include "cudaq/ptsbe/PTSBESamplerImpl.h"
#include <type_traits>

using namespace cudaq;

namespace {

struct MockPTSBESimulator {
  mutable bool sampleWithPTSBE_called = false;

  std::vector<cudaq::sample_result>
  sampleWithPTSBE(const ptsbe::PTSBatch &batch) {
    sampleWithPTSBE_called = true;
    return {};
  }
};

struct MockBatchSimulator : ptsbe::BatchSimulator {
  mutable bool sampleWithPTSBE_called = false;

  std::vector<cudaq::sample_result>
  sampleWithPTSBE(const ptsbe::PTSBatch &batch) {
    sampleWithPTSBE_called = true;
    return {};
  }
};

struct NonPTSBESimulator {
  void execute(const ptsbe::PTSBatch &) {}
};

static_assert(std::is_base_of_v<ptsbe::BatchSimulator, MockBatchSimulator>);
static_assert(!std::is_base_of_v<ptsbe::BatchSimulator, MockPTSBESimulator>);

} // namespace

/// Test: ptsbe::PTSBatch compiles and can hold trajectory data
CUDAQ_TEST(PTSBEInterfaceTest, PTSBatchWithTrajectories) {
  ptsbe::PTSBatch batch;

  for (size_t i = 0; i < 5; ++i) {
    KrausTrajectory traj;
    traj.trajectory_id = i;
    traj.num_shots = (i + 1) * 200;
    batch.trajectories.push_back(traj);
  }

  batch.measureQubits = {0, 1, 2};

  EXPECT_EQ(batch.trajectories.size(), 5);
  EXPECT_EQ(batch.measureQubits.size(), 3);
  EXPECT_EQ(batch.trajectories[2].num_shots, 600);
}

/// Test: Trajectory with KrausSelection noise insertions
CUDAQ_TEST(PTSBEInterfaceTest, TrajectoryWithNoise) {
  KrausTrajectory traj;
  traj.trajectory_id = 0;
  traj.num_shots = 1000;

  // Add noise selections
  traj.kraus_selections.push_back(KrausSelection(0, {0}, "h", 0));
  traj.kraus_selections.push_back(KrausSelection(1, {0, 1}, "cx", 2, true));
  traj.kraus_selections.push_back(KrausSelection(2, {1}, "x", 1, true));

  EXPECT_EQ(traj.kraus_selections.size(), 3);
  EXPECT_EQ(traj.kraus_selections[1].qubits.size(), 2);
  EXPECT_EQ(traj.kraus_selections[2].op_name, "x");
}

/// Test: Shot allocation across multiple trajectories
CUDAQ_TEST(PTSBEInterfaceTest, ShotAllocation) {
  ptsbe::PTSBatch batch;

  // Different shot counts per trajectory
  std::vector<size_t> shot_counts = {500, 300, 150, 50};

  for (size_t i = 0; i < shot_counts.size(); ++i) {
    KrausTrajectory traj;
    traj.trajectory_id = i;
    traj.num_shots = shot_counts[i];
    batch.trajectories.push_back(traj);
  }

  size_t total = 0;
  for (const auto &t : batch.trajectories)
    total += t.num_shots;

  EXPECT_EQ(total, 1000);
}

/// Test: Zero-shot trajectory (probability thresholding edge case)
CUDAQ_TEST(PTSBEInterfaceTest, ZeroShotTrajectory) {
  ptsbe::PTSBatch batch;

  KrausTrajectory zero_traj;
  zero_traj.trajectory_id = 0;
  zero_traj.num_shots = 0;
  batch.trajectories.push_back(zero_traj);

  KrausTrajectory normal_traj;
  normal_traj.trajectory_id = 1;
  normal_traj.num_shots = 1000;
  batch.trajectories.push_back(normal_traj);

  EXPECT_EQ(batch.trajectories[0].num_shots, 0);
  EXPECT_EQ(batch.trajectories[1].num_shots, 1000);
}

/// Test: Empty batch (validation edge case)
CUDAQ_TEST(PTSBEInterfaceTest, EmptyBatch) {
  ptsbe::PTSBatch batch;

  EXPECT_TRUE(batch.trajectories.empty());
  EXPECT_TRUE(batch.measureQubits.empty());
}

/// Test: Clean trajectory without noise
CUDAQ_TEST(PTSBEInterfaceTest, CleanTrajectory) {
  KrausTrajectory traj;
  traj.trajectory_id = 0;
  traj.num_shots = 500;

  EXPECT_TRUE(traj.kraus_selections.empty());
  EXPECT_EQ(traj.num_shots, 500);
}

/// Test: Runtime dispatch calls sampleWithPTSBE for ptsbe::BatchSimulator
/// implementers
CUDAQ_TEST(PTSBEInterfaceTest, RuntimeDispatchCallsMock) {
  MockBatchSimulator ptsbe_sim;
  ptsbe::PTSBatch batch;
  batch.measureQubits = {0, 1};

  ptsbe_sim.sampleWithPTSBE(batch);
  EXPECT_TRUE(ptsbe_sim.sampleWithPTSBE_called);

  constexpr bool nonPtsbeIsBatchSimulator =
      std::is_base_of_v<ptsbe::BatchSimulator, NonPTSBESimulator>;
  EXPECT_FALSE(nonPtsbeIsBatchSimulator);
}

/// Test: ptsbe::BatchSimulator inheritance is the dispatch contract
CUDAQ_TEST(PTSBEInterfaceTest, BatchSimulatorDispatchContract) {
  constexpr bool mockBatchIsBatchSimulator =
      std::is_base_of_v<ptsbe::BatchSimulator, MockBatchSimulator>;
  constexpr bool mockPtsbeIsBatchSimulator =
      std::is_base_of_v<ptsbe::BatchSimulator, MockPTSBESimulator>;
  EXPECT_TRUE(mockBatchIsBatchSimulator);
  EXPECT_FALSE(mockPtsbeIsBatchSimulator);
}

/// Test: qubits are split into batches
CUDAQ_TEST(PTSBEInterfaceTest, SplitQubitBatches) {
  using Sizes = std::vector<std::size_t>;
  using ptsbe::detail::splitQubitBatches;
  // One size
  EXPECT_EQ(splitQubitBatches(24, {12}), Sizes({12, 12}));
  EXPECT_EQ(splitQubitBatches(25, {10}), Sizes({10, 10, 5}));
  EXPECT_EQ(splitQubitBatches(4, {30}), Sizes({4}));
  EXPECT_EQ(splitQubitBatches(0, {10}), Sizes{});
  // The last entry repeats
  EXPECT_EQ(splitQubitBatches(20, {2, 4, 6}), Sizes({2, 4, 6, 6, 2}));
  EXPECT_EQ(splitQubitBatches(5, {2, 4, 6}), Sizes({2, 3}));
  // Size of the last batch
  EXPECT_EQ(splitQubitBatches(100, {24}, 28), Sizes({24, 24, 24, 28}));
  EXPECT_EQ(splitQubitBatches(50, {10, 5}, 28), Sizes({10, 5, 5, 2, 28}));
  EXPECT_EQ(splitQubitBatches(28, {10}, 28), Sizes({28}));
  EXPECT_EQ(splitQubitBatches(4, {10}, 28), Sizes({4}));
  EXPECT_EQ(splitQubitBatches(0, {10}, 28), Sizes{});
}

/// Test: invalid batch sizes are rejected
CUDAQ_TEST(PTSBEInterfaceTest, SplitQubitBatchesInvalid) {
  using ptsbe::detail::splitQubitBatches;
  EXPECT_THROW(splitQubitBatches(10, {}), std::invalid_argument);
  EXPECT_THROW(splitQubitBatches(10, {0}), std::invalid_argument);
  EXPECT_THROW(splitQubitBatches(10, {4, 0}), std::invalid_argument);
  EXPECT_THROW(splitQubitBatches(10, {4}, 0), std::invalid_argument);
}

/// Test: new options come last, so positional initializers keep their meaning
CUDAQ_TEST(PTSBEInterfaceTest, OptionsKeepPositionalOrder) {
  const ptsbe::PTSBEOptions options{false, false, 1};
  EXPECT_EQ(options.max_trajectories, 1);
  EXPECT_FALSE(options.explicit_measurements);
}

/// Test: the batch options are checked without a kernel or a target
CUDAQ_TEST(PTSBEInterfaceTest, ValidateQubitBatchOptions) {
  const auto validate = [](std::vector<std::size_t> sizes,
                           std::optional<std::size_t> last = std::nullopt) {
    ptsbe::PTSBEOptions options;
    options.qubit_batch_sizes = std::move(sizes);
    options.last_qubit_batch_size = last;
    ptsbe::detail::validatePTSBEOptions(options);
  };
  // Not set, so the backend chooses.
  EXPECT_NO_THROW(validate({}));
  EXPECT_NO_THROW(validate({12}));
  EXPECT_NO_THROW(validate({2, 4}, 6));
  EXPECT_NO_THROW(validate({30}, 30));
  // A size of 0
  EXPECT_THROW(validate({2, 0}), std::invalid_argument);
  EXPECT_THROW(validate({0, 0}), std::invalid_argument);
  EXPECT_THROW(validate({2}, 0), std::invalid_argument);
  // A single 0 turns the batches off, so there is no last batch.
  EXPECT_NO_THROW(validate({0}));
  EXPECT_THROW(validate({0}, 2), std::invalid_argument);
  // The size of the last batch needs the other sizes.
  EXPECT_THROW(validate({}, 2), std::invalid_argument);
  // A batch can hold at most 30 qubits.
  EXPECT_THROW(validate({31}), std::invalid_argument);
  EXPECT_THROW(validate({2, 31}), std::invalid_argument);
  EXPECT_THROW(validate({2}, 31), std::invalid_argument);
}
