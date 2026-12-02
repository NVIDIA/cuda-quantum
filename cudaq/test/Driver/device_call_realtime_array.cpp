/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// REQUIRES: device-call-realtime-lib

// clang-format off
// Compile one CUDA-Q app and exercise shared-memory and host-dispatch
// device_call paths for std::vector payloads.
// Use qpp-cpu explicitly because the custatevec simulator calls
// cudaDeviceSynchronize(), which conflicts with the persistent dispatch kernel.
// RUN: rm -rf %t && mkdir -p %t
// RUN: cd %t && nvq++ --target qpp-cpu -frealtime-lowering -I%S/Inputs %s %cudaq_lib_dir/%cudaq_shlibprefixcudaq-test-device-call-realtime-array-gpu-dispatch%cudaq_shlibext -o %t/app-gpu
// RUN: LD_LIBRARY_PATH=%cudaq_lib_dir:${LD_LIBRARY_PATH} %t/app-gpu --cudaq-device-call=shared-memory | FileCheck --check-prefix=SHM %s
// RUN: cd %t && nvq++ --target qpp-cpu -frealtime-lowering -I%S/Inputs %s %cudaq_lib_dir/%cudaq_shlibprefixcudaq-test-device-call-realtime-array-host-dispatch%cudaq_shlibext -o %t/app-host
// RUN: LD_LIBRARY_PATH=%cudaq_lib_dir:${LD_LIBRARY_PATH} %t/app-host --cudaq-device-call=host-dispatch | FileCheck --check-prefix=HOST %s
// clang-format on

#include <cudaq.h>

#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" {
int countTrueBits(const std::vector<bool> &bits, std::uint64_t bias);
int countTrueMeasures(const std::vector<cudaq::measure_result> &bits,
                      std::uint64_t bias);
int sumIntVector(const std::vector<int> &values, int bias);
int sumByteVector(const std::vector<std::uint8_t> &values, int bias);
void incrementIntVector(std::vector<int> &out, const std::vector<int> &values,
                        int delta);
void integerToBinaryVector(std::vector<bool> &out, std::uint64_t value);
float sumFloatVector(const std::vector<float> &values, float bias);
}

__qpu__ void boolVectorKernel(cudaq::EntryPoint<int> &self,
                              std::vector<bool> bits) {
  self.log_output(
      cudaq::device_call(0, countTrueBits, bits, std::uint64_t{15}));
}

__qpu__ int measureVectorKernel() {
  cudaq::qvector q(10);
  x(q[0]);
  x(q[2]);
  x(q[3]);
  x(q[5]);
  x(q[8]);
  x(q[9]);
  auto bits = mz(q);
  return cudaq::device_call(0, countTrueMeasures, bits, std::uint64_t{15});
}

__qpu__ int intVectorKernel(std::vector<int> values) {
  return cudaq::device_call(0, sumIntVector, values, 24);
}

__qpu__ void byteVectorKernel(cudaq::EntryPoint<int> &self,
                              std::vector<std::uint8_t> values) {
  self.log_output(cudaq::device_call(0, sumByteVector, values, 3));
}

__qpu__ void incrementIntVectorKernel(cudaq::EntryPoint<std::vector<int>> &self,
                                      std::vector<int> values) {
  std::vector<int> out(values.size());
  cudaq::device_call(0, incrementIntVector, out, values, 1);
  self.log_output(out);
}

__qpu__ void binaryVectorKernel(cudaq::EntryPoint<std::vector<bool>> &self,
                                std::uint64_t value) {
  std::vector<bool> out(10);
  cudaq::device_call(0, integerToBinaryVector, out, value);
  self.log_output(out);
}

__qpu__ void floatVectorKernel(cudaq::EntryPoint<float> &self,
                               std::vector<float> values) {
  self.log_output(cudaq::device_call(0, sumFloatVector, values, 35.0f));
}

static bool runInputSequenceTests() {
  std::vector<bool> bits = {true, false, true,  true, false,
                            true, false, false, true, true};
  auto boolResults =
      cudaq::launch(cudaq::policy::run<int>{1},
                    cudaq::make_entry_point<int>(boolVectorKernel), bits);
  int boolValue = boolResults.front();
  std::printf("device_call bool sequence input result = %d\n", boolValue);

  int measureValue = measureVectorKernel();
  std::printf("device_call measure sequence input result = %d\n", measureValue);

  std::vector<int> intValues = {3, 4, 5, 6};
  int intValue = intVectorKernel(intValues);
  std::printf("device_call i32 sequence input result = %d\n", intValue);

  std::vector<std::uint8_t> byteValues = {1, 2, 250};
  auto byteResults =
      cudaq::launch(cudaq::policy::run<int>{1},
                    cudaq::make_entry_point<int>(byteVectorKernel), byteValues);
  int byteValue = byteResults.front();
  std::printf("device_call u8 sequence input result = %d\n", byteValue);

  std::vector<float> floatValues = {1.5f, 2.5f, 3.0f};
  auto floatResults = cudaq::launch(
      cudaq::policy::run<float>{1},
      cudaq::make_entry_point<float>(floatVectorKernel), floatValues);
  float floatValue = floatResults.front();
  std::printf("device_call f32 sequence input result = %.1f\n", floatValue);

  return boolValue == 21 && measureValue == 21 && intValue == 42 &&
         byteValue == 256 && floatValue == 42.0f;
}

static bool runByRefOutputSequenceTests() {
  std::vector<int> intValues = {3, 4, 5, 6};
  auto incrementedRuns = cudaq::launch(
      cudaq::policy::run<std::vector<int>>{1},
      cudaq::make_entry_point<std::vector<int>>(incrementIntVectorKernel),
      intValues);
  auto incremented = incrementedRuns.front();
  std::printf("device_call i32 sequence by-ref output =");
  for (auto value : incremented)
    std::printf(" %d", value);
  std::printf("\n");

  auto binaryRuns = cudaq::launch(
      cudaq::policy::run<std::vector<bool>>{1},
      cudaq::make_entry_point<std::vector<bool>>(binaryVectorKernel),
      std::uint64_t{813});
  auto bits = binaryRuns.front();
  std::printf("device_call bool sequence by-ref output =");
  for (bool bit : bits)
    std::printf(" %d", bit ? 1 : 0);
  std::printf("\n");

  return incremented.size() == 4 && incremented[0] == 4 &&
         incremented[1] == 5 && incremented[2] == 6 && incremented[3] == 7 &&
         bits.size() == 10 && bits[0] && !bits[1] && bits[2] && bits[3] &&
         !bits[4] && bits[5] && !bits[6] && !bits[7] && bits[8] && bits[9];
}

int main(int argc, char **argv) {
  cudaq::realtime::initialize(argc, argv);
  bool passed = runInputSequenceTests() && runByRefOutputSequenceTests();

  cudaq::realtime::finalize();
  return passed ? 0 : 1;
}

// SHM: device_call bool sequence input result = 21
// SHM: device_call measure sequence input result = 21
// SHM: device_call i32 sequence input result = 42
// SHM: device_call u8 sequence input result = 256
// SHM: device_call f32 sequence input result = 42.0
// SHM: device_call i32 sequence by-ref output = 4 5 6 7
// SHM: device_call bool sequence by-ref output = 1 0 1 1 0 1 0 0 1 1
// HOST: device_call bool sequence input result = 21
// HOST: device_call measure sequence input result = 21
// HOST: device_call i32 sequence input result = 42
// HOST: device_call u8 sequence input result = 256
// HOST: device_call f32 sequence input result = 42.0
// HOST: device_call i32 sequence by-ref output = 4 5 6 7
// HOST: device_call bool sequence by-ref output = 1 0 1 1 0 1 0 0 1 1
