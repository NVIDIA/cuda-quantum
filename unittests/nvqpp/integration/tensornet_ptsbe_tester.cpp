/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CUDAQTestUtils.h"
#include "cudaq/ptsbe/PTSBESample.h"
#include <cmath>
#include <cstdlib>
#include <optional>
#include <vector>

// The tensornet backend samples all the PTSBE trajectories with one sampler.

namespace {
auto noisyKernel = []() __qpu__ {
  cudaq::qvector q(4);
  h(q[0]);
  x<cudaq::ctrl>(q[0], q[1]);
  // Applied as a controlled tensor operator.
  x<cudaq::ctrl>(q[0], q[1], q[2]);
  ry(0.7, q[3]);
  x<cudaq::ctrl>(q[2], q[3]);
  mz(q);
};

// Run PTSBE sampling with an environment variable set (if a name is given).
cudaq::sample_result
runPtsbe(std::size_t shots, const char *envName = nullptr,
         const char *envValue = nullptr,
         const std::vector<std::size_t> &qubitBatchSizes = {},
         std::optional<std::size_t> lastQubitBatchSize = std::nullopt) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.1));
  noise.add_all_qubit_channel("ry", cudaq::depolarization_channel(0.1));
  noise.add_all_qubit_channel("cx", cudaq::depolarization2(0.1));

  cudaq::ptsbe::sample_options options;
  options.shots = shots;
  options.noise = noise;
  options.ptsbe.max_trajectories = 50;
  options.ptsbe.qubit_batch_sizes = qubitBatchSizes;
  options.ptsbe.last_qubit_batch_size = lastQubitBatchSize;

  if (envName)
    setenv(envName, envValue, 1);
  cudaq::set_random_seed(13);
  auto result = cudaq::ptsbe::sample(options, noisyKernel);
  if (envName)
    unsetenv(envName);
  return result;
}
} // namespace

CUDAQ_TEST(TensorNetPTSBETester, checkBatchMatchesGeneric) {
  // With the same seed, the counts are the same as the generic path, which
  // builds a new sampler for each trajectory.
  const auto batch = runPtsbe(2000);
  const auto generic = runPtsbe(2000, "CUDAQ_PTSBE_FORCE_GENERIC", "1");
  EXPECT_EQ(batch.get_total_shots(), 2000u);
  // More than one outcome, i.e., the noise has an effect.
  EXPECT_GT(batch.size(), 2u);
  EXPECT_EQ(batch.to_map(), generic.to_map());
}

CUDAQ_TEST(TensorNetPTSBETester, checkSharedSamplerMatchesGeneric) {
  // Few shots per trajectory, so the trajectories share one sampler.
  const auto batch = runPtsbe(200);
  const auto generic = runPtsbe(200, "CUDAQ_PTSBE_FORCE_GENERIC", "1");
  EXPECT_EQ(batch.get_total_shots(), 200);
  EXPECT_GT(batch.size(), 2);
  EXPECT_EQ(batch.to_map(), generic.to_map());
}

CUDAQ_TEST(TensorNetPTSBETester, checkQubitBatches) {
  // Sampling the qubits batch by batch gives the same distribution. The
  // likely trajectories get their own sampler, the others share one.
  const std::size_t shots = 20000;
  const auto reference = runPtsbe(shots).to_map();
  const auto checkBatches = [&](const std::vector<std::size_t> &sizes,
                                std::optional<std::size_t> last) {
    const auto batched =
        runPtsbe(shots, nullptr, nullptr, sizes, last).to_map();
    std::size_t total = 0;
    double distance = 0.0;
    for (const auto &[bits, count] : batched) {
      total += count;
      const auto iter = reference.find(bits);
      const double refCount = iter == reference.end() ? 0.0 : iter->second;
      distance += std::abs(count - refCount);
    }
    for (const auto &[bits, count] : reference)
      if (!batched.contains(bits))
        distance += count;
    EXPECT_EQ(total, shots);
    // Total variation distance
    EXPECT_LT(0.5 * distance / shots, 0.05);
  };
  checkBatches({3}, std::nullopt);
  checkBatches({1, 2}, std::nullopt);
  checkBatches({1}, 2);
}

CUDAQ_TEST(TensorNetPTSBETester, checkInvalidQubitBatches) {
  EXPECT_ANY_THROW(runPtsbe(100, nullptr, nullptr, {2, 0}));
  EXPECT_ANY_THROW(runPtsbe(100, nullptr, nullptr, {2}, 0));
  // A single 0 turns the batches off, so there is no last batch.
  EXPECT_NO_THROW(runPtsbe(100, nullptr, nullptr, {0}));
  EXPECT_ANY_THROW(runPtsbe(100, nullptr, nullptr, {0}, 2));
  // The size of the last batch needs the other sizes.
  EXPECT_ANY_THROW(runPtsbe(100, nullptr, nullptr, {}, 2));
  // Rejected by the `sample_async` call itself, not only by `get`.
  cudaq::ptsbe::sample_options options;
  options.ptsbe.qubit_batch_sizes = {2, 0};
  EXPECT_ANY_THROW(cudaq::ptsbe::sample_async(options, noisyKernel));
  // A batch can hold at most 30 qubits.
  options.ptsbe.qubit_batch_sizes = {31};
  EXPECT_ANY_THROW(cudaq::ptsbe::sample_async(options, noisyKernel));
  options.ptsbe.qubit_batch_sizes = {2};
  options.ptsbe.last_qubit_batch_size = 31;
  EXPECT_ANY_THROW(cudaq::ptsbe::sample_async(options, noisyKernel));
}
