/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CUDAQTestUtils.h"
#include "common/CompiledModule.h"
#include "common/ExecutionContext.h"
#include "nvqir/Gates.h"
#include "cudaq/algorithms/sample/policy.h"
#include "cudaq/platform.h"
#include "cudaq/qis/execution_manager.h"
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

extern "C" {
extern bool verbose;

// Runtime Init / Finalize
void __quantum__rt__initialize(int argc, std::int8_t **argv);
void __quantum__rt__finalize();

int info(const char *format, ...);
int error(const char *format, ...);

class Array;
class Qubit;
using Result = bool;

using TuplePtr = std::int8_t *;

// Quantum instruction set - quantum intrinsic operations
void __quantum__qis__swap(Qubit *src, Qubit *tgt);
void __quantum__qis__swap__ctl(Array *ctrls, Qubit *q, Qubit *r);
void __quantum__qis__cnot(Qubit *src, Qubit *tgt);
void __quantum__qis__cz(Qubit *src, Qubit *tgt);
void __quantum__qis__cphase(double x, Qubit *src, Qubit *tgt);
void __quantum__qis__h(Qubit *q);
void __quantum__qis__h__ctl(Array *ctls, Qubit *q);

void __quantum__qis__s(Qubit *q);
void __quantum__qis__s__ctl(Array *ctls, Qubit *q);

void __quantum__qis__sdg(Qubit *q);
void __quantum__qis__sdg__ctl(Array *ctls, Qubit *q);
void __quantum__qis__t(Qubit *q);
void __quantum__qis__t__ctl(Array *ctls, Qubit *q);
void __quantum__qis__tdg(Qubit *q);
void __quantum__qis__reset(Qubit *q);
void __quantum__qis__x(Qubit *q);
void __quantum__qis__x__ctl(Array *ctls, Qubit *q);
void __quantum__qis__y(Qubit *q);
void __quantum__qis__y__ctl(Array *ctls, Qubit *q);
void __quantum__qis__z(Qubit *q);
void __quantum__qis__z__ctl(Array *ctls, Qubit *q);
void __quantum__qis__rx(double x, Qubit *q);
void __quantum__qis__rx__ctl(double x, Array *ctrls, Qubit *q);
void __quantum__qis__ry(double x, Qubit *q);
void __quantum__qis__ry__ctl(double x, Array *ctrls, Qubit *q);
void __quantum__qis__rz(double x, Qubit *q);
void __quantum__qis__rz__ctl(double x, Array *ctrls, Qubit *q);
void __quantum__qis__u3(double theta, double phi, double lambda, Qubit *q);
void __quantum__qis__u3__ctl(double theta, double phi, double lambda,
                             Array *controls, Qubit *q);
Result *__quantum__qis__mz(Qubit *q);
std::int64_t __quantum__qis__mz_handle__to__register(Qubit *q,
                                                     const char *name);
void __quantum__rt__clear_result_maps();
Result *__quantum__rt__result_get_one();
Result *__quantum__rt__result_get_zero();
void __quantum__qis__exp__body(Array *paulis, double angle, Array *qubits);
// Utility function used by MLIRGen to map Qubit*... controls to Array*
void invokeWithControlQubits(const std::size_t nControls,
                             void (*QISFunction)(Array *, Qubit *), ...);
void generalizedInvokeWithRotationsControlsTargets(std::size_t numRotations,
                                                   std::size_t numControlArrays,
                                                   std::size_t numControlQubits,
                                                   std::size_t numTargets,
                                                   void (*QISFunction)(...),
                                                   ...);
void generalizedInvokeWithRotationsControlsTargets_v2(
    std::size_t numRotations, std::size_t numControlArrays,
    std::size_t numControlQubits, std::size_t numTargets,
    void (*QISFunction)(...), ...);
void invokeCustomUnitaryWithControlValues(
    std::size_t numControlArrays, std::size_t numControlQubits,
    std::complex<double> *matrix, Array *targets, const char *name,
    void (*callback)(std::complex<double> *, Array *, const std::int32_t *,
                     std::int64_t, Array *, const char *),
    ...);
void invokeExpPauliWithControlValues(std::size_t numControlArrays,
                                     std::size_t numControlQubits, double theta,
                                     Array *targets, char *pauliWord, ...);
void __nvqir__qis__x__ctl_values(Array *controls, const std::int32_t *values,
                                 std::int64_t count, Qubit *target);
void __nvqir__qis__ry__ctl_values(double theta, Array *controls,
                                  const std::int32_t *values,
                                  std::int64_t count, Qubit *target);
void __nvqir__qis__phased_rx__ctl_values(double theta, double phi,
                                         Array *controls,
                                         const std::int32_t *values,
                                         std::int64_t count, Qubit *target);
void __nvqir__qis__u3__ctl_values(double theta, double phi, double lambda,
                                  Array *controls, const std::int32_t *values,
                                  std::int64_t count, Qubit *target);
void __nvqir__qis__swap__ctl_values(Array *controls, const std::int32_t *values,
                                    std::int64_t count, Qubit *first,
                                    Qubit *second);
void __quantum__qis__custom_unitary(std::complex<double> *unitary,
                                    Array *controls, Array *targets,
                                    const char *name);
void __quantum__qis__custom_unitary__adj(std::complex<double> *unitary,
                                         Array *controls, Array *targets,
                                         const char *name);
void __nvqir__qis__custom_unitary__ctl_values(std::complex<double> *unitary,
                                              Array *controls,
                                              const std::int32_t *values,
                                              std::int64_t count,
                                              Array *targets, const char *name);
void __nvqir__qis__custom_unitary__adj__ctl_values(
    std::complex<double> *unitary, Array *controls, const std::int32_t *values,
    std::int64_t count, Array *targets, const char *name);

void __quantum__qis__apply__general_qubit_array(Array *data, Array *qubits);
void __quantum__qis__apply__general(Array *data, std::int64_t n_qubits, ...);

void __quantum__qis__apply_kraus_channel_generalized(
    std::int64_t dataKind, std::int64_t krausChannelKey, std::size_t numSpans,
    std::size_t numParams, std::size_t numTargets, ...);
void __quantum__qis__apply_kraus_channel_double(std::int64_t krausChannelKey,
                                                double *params,
                                                std::size_t numParams,
                                                Array *qubits);
// Qubit array allocation / deallocation
Array *__quantum__rt__qubit_allocate_array(std::uint64_t idx);
Array *__quantum__rt__qubit_allocate_array_with_state_complex64(
    std::uint64_t size, std::complex<double> *data);
Array *__quantum__rt__qubit_allocate_array_with_state_complex32(
    std::uint64_t size, std::complex<float> *data);
Array *__quantum__rt__qubit_allocate_array_with_state_ptr(
    cudaq::SimulationState *state);
void __quantum__rt__qubit_release_array(Array *q);
void __quantum__rt__qubit_release(Qubit *q);
Qubit *__quantum__rt__qubit_allocate();

// I think all variational / nisq tasks can be
// expressed with these functions
// TuplePtr should be a struct that contains a name and
// a void* pointer to result data.

// Array utility functions
Array *__quantum__rt__array_create_1d(std::int32_t itemSizeInBytes,
                                      std::int64_t count_items);
void __quantum__rt__array_release(Array *);
std::int64_t __quantum__rt__array_get_size_1d(Array *array);
std::int8_t *__quantum__rt__array_get_element_ptr_1d(Array *q,
                                                     std::uint64_t idx);
Array *__quantum__rt__array_slice(Array *array, std::int32_t dim,
                                  std::int64_t range_start,
                                  std::int64_t range_step,
                                  std::int64_t range_end);
Array *__quantum__rt__array_slice_1d(Array *array, std::int64_t range_start,
                                     std::int64_t range_step,
                                     std::int64_t range_end);
Array *__quantum__rt__array_copy(Array *array, bool forceNewInstance);
Array *__quantum__rt__array_concatenate(Array *head, Array *tail);
void __nvqir_cleanupArrays();
}

CUDAQ_TEST(NVQIRTester, checkArrayIndexBoundsBeforeByteOffset) {
  const std::vector<std::uint64_t> invalidIndices = {
      2,
      (std::uint64_t{1} << 61) - 1,
      std::uint64_t{1} << 61,
      (std::uint64_t{1} << 61) + 1,
      std::uint64_t{1} << 62,
      (std::uint64_t{1} << 62) + 1,
      std::uint64_t{1} << 63,
      std::numeric_limits<std::uint64_t>::max()};
  for (int elementSize : {1, 2, 3, 4, 8, 16}) {
    SCOPED_TRACE(elementSize);
    auto *array = __quantum__rt__array_create_1d(elementSize, 2);
    auto *first = __quantum__rt__array_get_element_ptr_1d(array, 0);
    auto *last = __quantum__rt__array_get_element_ptr_1d(array, 1);
    EXPECT_EQ(last - first, elementSize);
    *first = 42;
    *last = 43;
    for (auto index : invalidIndices) {
      SCOPED_TRACE(index);
      EXPECT_THROW(__quantum__rt__array_get_element_ptr_1d(array, index),
                   std::runtime_error);
    }
    EXPECT_EQ(*__quantum__rt__array_get_element_ptr_1d(array, 0), 42);
    EXPECT_EQ(*__quantum__rt__array_get_element_ptr_1d(array, 1), 43);
    __quantum__rt__array_release(array);

    auto *empty = __quantum__rt__array_create_1d(elementSize, 0);
    EXPECT_THROW(__quantum__rt__array_get_element_ptr_1d(empty, 0),
                 std::runtime_error);
    __quantum__rt__array_release(empty);
  }
}

CUDAQ_TEST(NVQIRTester, checkArraySliceStepBounds) {
  constexpr auto maxStep = std::numeric_limits<std::int64_t>::max();
  constexpr auto minStep = std::numeric_limits<std::int64_t>::min();
  auto *array = __quantum__rt__array_create_1d(sizeof(Qubit *), 4);
  for (std::uint64_t i = 0; i < 4; ++i)
    *reinterpret_cast<Qubit **>(__quantum__rt__array_get_element_ptr_1d(
        array, i)) = reinterpret_cast<Qubit *>(i + 1);
  const auto elementAt = [](Array *a, std::uint64_t i) {
    return *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(a, i));
  };

  EXPECT_THROW(__quantum__rt__array_slice_1d(array, 0, 0, 3),
               std::invalid_argument);
  EXPECT_THROW(__quantum__rt__array_slice_1d(array, 3, 0, 0),
               std::invalid_argument);

  using Case =
      std::tuple<std::int64_t, std::int64_t, std::int64_t, std::uintptr_t>;
  for (auto [start, step, end, expected] :
       {Case{3, maxStep, 3, 4}, Case{0, maxStep, 3, 1}, Case{0, minStep, 0, 1},
        Case{3, minStep, 0, 4}}) {
    SCOPED_TRACE(step);
    auto *slice = __quantum__rt__array_slice_1d(array, start, step, end);
    ASSERT_EQ(__quantum__rt__array_get_size_1d(slice), 1);
    EXPECT_EQ(elementAt(slice, 0), reinterpret_cast<Qubit *>(expected));
    __quantum__rt__array_release(slice);
  }

  auto *forward = __quantum__rt__array_slice_1d(array, 0, 2, 3);
  ASSERT_EQ(__quantum__rt__array_get_size_1d(forward), 2);
  EXPECT_EQ(elementAt(forward, 1), reinterpret_cast<Qubit *>(3));
  auto *backward = __quantum__rt__array_slice_1d(array, 3, -2, 0);
  ASSERT_EQ(__quantum__rt__array_get_size_1d(backward), 2);
  EXPECT_EQ(elementAt(backward, 1), reinterpret_cast<Qubit *>(2));
  __quantum__rt__array_release(backward);
  __quantum__rt__array_release(forward);
  __quantum__rt__array_release(array);
}

CUDAQ_TEST(NVQIRTester, checkArrayTrackingAcrossReleaseAndCleanup) {
  std::vector<Array *> arrays;
  for (std::int64_t i = 0; i < 64; ++i) {
    auto *array = __quantum__rt__array_create_1d(sizeof(Qubit *), 1);
    // Unique fake qubit pointer; never dereferenced.
    *reinterpret_cast<Qubit **>(__quantum__rt__array_get_element_ptr_1d(
        array, 0)) = reinterpret_cast<Qubit *>(array);
    arrays.push_back(array);
  }

  // Release every other array, then churn allocations to reuse addresses.
  for (std::size_t i = 0; i < arrays.size(); i += 2)
    __quantum__rt__array_release(arrays[i]);
  for (int i = 0; i < 128; ++i) {
    auto *array = __quantum__rt__array_create_1d(sizeof(std::int64_t), 1);
    __quantum__rt__array_release(array);
  }
  for (std::size_t i = 1; i < arrays.size(); i += 2)
    EXPECT_EQ(*reinterpret_cast<Qubit **>(
                  __quantum__rt__array_get_element_ptr_1d(arrays[i], 0)),
              reinterpret_cast<Qubit *>(arrays[i]));

  auto *copy = __quantum__rt__array_copy(arrays[1], true);
  EXPECT_NE(copy, arrays[1]);
  EXPECT_EQ(__quantum__rt__array_copy(copy, false), copy);
  auto *concat = __quantum__rt__array_concatenate(copy, arrays[3]);
  auto *slice = __quantum__rt__array_slice_1d(concat, 1, -1, 0);
  EXPECT_EQ(__quantum__rt__array_get_size_1d(slice), 2);
  EXPECT_EQ(*reinterpret_cast<Qubit **>(
                __quantum__rt__array_get_element_ptr_1d(slice, 0)),
            reinterpret_cast<Qubit *>(arrays[3]));
  EXPECT_EQ(*reinterpret_cast<Qubit **>(
                __quantum__rt__array_get_element_ptr_1d(slice, 1)),
            reinterpret_cast<Qubit *>(arrays[1]));
  __quantum__rt__array_release(concat);
  __quantum__rt__array_release(copy);
  __quantum__rt__array_release(nullptr);

  // Cleanup frees the rest and is safe to repeat.
  __nvqir_cleanupArrays();
  __nvqir_cleanupArrays();
  auto *fresh = __quantum__rt__array_create_1d(1, 4);
  EXPECT_EQ(__quantum__rt__array_get_size_1d(fresh), 4);
  __quantum__rt__array_release(fresh);
  __nvqir_cleanupArrays();
}

CUDAQ_TEST(NVQIRTester, checkArrayTrackingIsThreadLocal) {
  auto *array = __quantum__rt__array_create_1d(sizeof(std::int64_t), 1);
  *reinterpret_cast<std::int64_t *>(
      __quantum__rt__array_get_element_ptr_1d(array, 0)) = 42;
  std::thread worker([] {
    auto *released = __quantum__rt__array_create_1d(1, 8);
    __quantum__rt__array_create_1d(1, 16);
    __quantum__rt__array_release(released);
    __nvqir_cleanupArrays();
    __nvqir_cleanupArrays();
  });
  worker.join();
  EXPECT_EQ(*reinterpret_cast<std::int64_t *>(
                __quantum__rt__array_get_element_ptr_1d(array, 0)),
            42);
  __quantum__rt__array_release(array);
}

CUDAQ_TEST(NVQIRTester, checkArrayTrackingPastScanLimit) {
  // Enough live arrays to switch the tracker to its set.
  for (int round = 0; round < 2; ++round) {
    std::vector<Array *> arrays;
    for (std::size_t i = 0; i < 600; ++i) {
      auto *array = __quantum__rt__array_create_1d(sizeof(std::int64_t), 1);
      *reinterpret_cast<std::int64_t *>(__quantum__rt__array_get_element_ptr_1d(
          array, 0)) = static_cast<std::int64_t>(i);
      arrays.push_back(array);
    }

    // Release two thirds in mixed order; the rest must be intact.
    for (std::size_t i = 0; i < arrays.size(); i += 3)
      __quantum__rt__array_release(arrays[i]);
    for (int i = 0; i < 64; ++i)
      __quantum__rt__array_release(
          __quantum__rt__array_create_1d(sizeof(std::int64_t), 1));
    for (std::size_t i = arrays.size(); i-- > 0;)
      if (i % 3 == 2)
        __quantum__rt__array_release(arrays[i]);
    for (std::size_t i = 1; i < arrays.size(); i += 3)
      EXPECT_EQ(*reinterpret_cast<std::int64_t *>(
                    __quantum__rt__array_get_element_ptr_1d(arrays[i], 0)),
                static_cast<std::int64_t>(i));

    // Cleanup resets the tracker for the next round.
    __nvqir_cleanupArrays();
  }
}

CUDAQ_TEST(NVQIRTester, checkSimple) {
  __quantum__rt__initialize(0, nullptr);
  auto qubits = __quantum__rt__qubit_allocate_array(2);
  Qubit *q1 = *reinterpret_cast<Qubit **>(
      __quantum__rt__array_get_element_ptr_1d(qubits, 0));
  Qubit *q2 = *reinterpret_cast<Qubit **>(
      __quantum__rt__array_get_element_ptr_1d(qubits, 1));

  __quantum__qis__h(q1);
  __quantum__qis__cnot(q1, q2);
  auto r = __quantum__qis__mz(q1);
  auto s = __quantum__qis__mz(q2);
  EXPECT_EQ(*r, *s);

  __quantum__rt__qubit_release_array(qubits);
  __quantum__rt__finalize();
}

CUDAQ_TEST(NVQIRTester, checkAotLaunchClearsResultMaps) {
  // Measures a fresh qubit in handle form. The handle is the number of handles
  // already in NVQIR's result maps.
  static auto measure = [] {
    Qubit *q = __quantum__rt__qubit_allocate();
    auto handle = __quantum__qis__mz_handle__to__register(q, "r");
    __quantum__rt__qubit_release(q);
    return handle;
  };
  // Stands in for an AOT-compiled kernel: one handle-form measurement.
  static std::int64_t launchHandle;
  cudaq::FatQuakeModule::FunctionPtrArtifact kernel(
      [](void *, bool) -> cudaq::KernelThunkResultType {
        launchHandle = measure();
        return {nullptr, 0};
      });
  __quantum__rt__initialize(0, nullptr);
  // A handle from before the launch must not reach it, and the launch's own
  // handle must not outlive it.
  measure();
  [[maybe_unused]] auto unused =
      cudaq::executeFunctionPtrBinary(kernel, cudaq::KernelArgs{});
  EXPECT_EQ(launchHandle, 0);
  EXPECT_EQ(measure(), 0);
  // A launch that throws still clears its handles on the way out.
  cudaq::FatQuakeModule::FunctionPtrArtifact throwing(
      [](void *, bool) -> cudaq::KernelThunkResultType {
        measure();
        throw std::runtime_error("kernel failed");
      });
  EXPECT_ANY_THROW({
    [[maybe_unused]] auto result =
        cudaq::executeFunctionPtrBinary(throwing, cudaq::KernelArgs{});
  });
  EXPECT_EQ(measure(), 0);
  __quantum__rt__clear_result_maps();
  __quantum__rt__finalize();
}

// Stim does not support many of the gates used in these tests.
#ifndef CUDAQ_BACKEND_STIM

CUDAQ_TEST(NVQIRTester, checkQuantumIntrinsics) {
  __quantum__rt__initialize(0, nullptr);
  auto qubits = __quantum__rt__qubit_allocate_array(3);
  Qubit *src = *reinterpret_cast<Qubit **>(
      __quantum__rt__array_get_element_ptr_1d(qubits, 0));
  Qubit *tgt = *reinterpret_cast<Qubit **>(
      __quantum__rt__array_get_element_ptr_1d(qubits, 1));

  auto q = src;
  auto ctls = __quantum__rt__array_slice_1d(qubits, 2, 1, 2);
  __quantum__qis__swap(src, tgt);
  __quantum__qis__swap__ctl(ctls, src, tgt);
  __quantum__qis__cnot(src, tgt);
  __quantum__qis__cphase(2.2, src, tgt);
  __quantum__qis__h(q);
  __quantum__qis__h__ctl(ctls, q);

  __quantum__qis__s(q);
  __quantum__qis__s__ctl(ctls, q);

  __quantum__qis__sdg(q);
  __quantum__qis__t(q);
  __quantum__qis__t__ctl(ctls, q);
  __quantum__qis__tdg(q);
  __quantum__qis__reset(q);
  __quantum__qis__x(q);
  __quantum__qis__x__ctl(ctls, q);
  __quantum__qis__y(q);
  __quantum__qis__y__ctl(ctls, q);
  __quantum__qis__z(q);
  __quantum__qis__z__ctl(ctls, q);
  __quantum__qis__rx(2.2, q);
  __quantum__qis__ry(2.2, q);
  __quantum__qis__rz(2.2, q);
  __quantum__qis__u3(1.1, 2.2, 3.3, q);
  __quantum__rt__qubit_release_array(qubits);
  __quantum__rt__finalize();
}

CUDAQ_TEST(NVQIRTester, checkReset) {
  __quantum__rt__initialize(0, nullptr);
  auto qubits = __quantum__rt__qubit_allocate_array(2);
  Qubit *q0 = *reinterpret_cast<Qubit **>(
      __quantum__rt__array_get_element_ptr_1d(qubits, 0));
  Qubit *q1 = *reinterpret_cast<Qubit **>(
      __quantum__rt__array_get_element_ptr_1d(qubits, 1));

#if defined CUDAQ_BACKEND_TENSORNET
  // Tensornet backends don't have a qubit count limit, just check that it can
  // perform qubit reset in a loop.
  constexpr int N_ITERS = 3;
#else
  constexpr int N_ITERS = 100;
#endif
  // Make sure that the state vector doesn't grow with each additional reset
  for (int i = 0; i < N_ITERS; i++) {
    __quantum__qis__reset(q0);
    __quantum__qis__reset(q1);
    __quantum__qis__x(q1);
    __quantum__qis__swap(q0, q1);
    assert(*__quantum__qis__mz(q0) == 1);
  }
  __quantum__rt__qubit_release_array(qubits);
  __quantum__rt__finalize();
}

// SWAP with a single ctrl qubit in 0 state.
CUDAQ_TEST(NVQIRTester, checkSWAP) {
  // Simple SWAP.
  {
    __quantum__rt__initialize(0, nullptr);
    auto qubits = __quantum__rt__qubit_allocate_array(3);
    Qubit *q0 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(qubits, 0));
    Qubit *q1 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(qubits, 1));

    // Place qubit 0 in the 1-state.
    __quantum__qis__x(q0);

    // Swap qubits 0 and 1.
    __quantum__qis__swap(q0, q1);

    assert(*__quantum__qis__mz(q0) == 0);
    assert(*__quantum__qis__mz(q1) == 1);

    __quantum__rt__qubit_release_array(qubits);
    __quantum__rt__finalize();
  }

  {
    __quantum__rt__initialize(0, nullptr);
    auto ctrls = __quantum__rt__qubit_allocate_array(1);
    auto qubits = __quantum__rt__qubit_allocate_array(2);
    // Qubit *ctrl = *reinterpret_cast<Qubit **>(
    //     __quantum__rt__array_get_element_ptr_1d(ctrls, 0));
    Qubit *q0 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(qubits, 0));
    Qubit *q1 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(qubits, 1));

    // Place qubit 0 in the 1-state.
    __quantum__qis__x(q1);

    // Swap qubits 0 and 1 based on state of the single ctrl.
    __quantum__qis__swap__ctl(ctrls, q0, q1);

    assert(*__quantum__qis__mz(q0) == 0);
    assert(*__quantum__qis__mz(q1) == 1);

    __quantum__rt__qubit_release_array(ctrls);
    __quantum__rt__qubit_release_array(qubits);
    __quantum__rt__finalize();
  }

  // SWAP with three ctrl qubits in 1 state.
  {
    __quantum__rt__initialize(0, nullptr);
    auto ctrls = __quantum__rt__qubit_allocate_array(3);
    Qubit *ctrl0 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(ctrls, 0));
    Qubit *ctrl1 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(ctrls, 1));
    Qubit *ctrl2 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(ctrls, 2));
    auto qubits = __quantum__rt__qubit_allocate_array(2);
    Qubit *q0 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(qubits, 0));
    Qubit *q1 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(qubits, 1));

    // Place controls in 1 state.
    __quantum__qis__x(ctrl0);
    __quantum__qis__x(ctrl1);
    __quantum__qis__x(ctrl2);

    // Place qubit 1 in the 1-state.
    __quantum__qis__x(q1);

    // Swap qubits 0 and 1 based on state of the single ctrl.
    __quantum__qis__swap__ctl(ctrls, q0, q1);

    assert(*__quantum__qis__mz(q0) == 1);
    assert(*__quantum__qis__mz(q1) == 0);

    __quantum__rt__qubit_release_array(ctrls);
    __quantum__rt__qubit_release_array(qubits);
    __quantum__rt__finalize();
  }
}

CUDAQ_TEST(NVQIRTester, checkQubitReset) {
  // Initialize two qubits in the 0-state.
  __quantum__rt__initialize(0, nullptr);
  auto qubits = __quantum__rt__qubit_allocate_array(2);
  Qubit *q1 = *reinterpret_cast<Qubit **>(
      __quantum__rt__array_get_element_ptr_1d(qubits, 0));
  Qubit *q2 = *reinterpret_cast<Qubit **>(
      __quantum__rt__array_get_element_ptr_1d(qubits, 1));

  // Place both qubits in the 1-state with X-gates.
  __quantum__qis__x(q1);
  __quantum__qis__x(q2);
  assert(*__quantum__qis__mz(q1) == 1);
  assert(*__quantum__qis__mz(q2) == 1);

  // Reset just one of the qubits and confirm the other
  // remains untouched.
  __quantum__qis__reset(q1);
  assert(*__quantum__qis__mz(q1) == 0);
  assert(*__quantum__qis__mz(q2) == 1);

  __quantum__rt__qubit_release_array(qubits);
}

Qubit *extract_qubit(Array *a, int idx) {
  auto q_raw_ptr = __quantum__rt__array_get_element_ptr_1d(a, idx);
  return *reinterpret_cast<Qubit **>(q_raw_ptr);
}

CUDAQ_TEST(NVQIRTester, checkValueControlInvoke) {
  __quantum__rt__initialize(0, nullptr);
  auto *qubits = __quantum__rt__qubit_allocate_array(4);
  auto *array = __quantum__rt__array_slice_1d(qubits, 0, 1, 1);
  auto *empty = __quantum__rt__array_create_1d(sizeof(Qubit *), 0);
  static std::vector<Qubit *> expected;
  static unsigned invocations;
  invocations = 0;
  // The callbacks only inspect arguments, so control/target overlap is
  // intentional. Register qubits precede scalar qubits.
  expected = {extract_qubit(qubits, 0), extract_qubit(qubits, 1),
              extract_qubit(qubits, 3), extract_qubit(qubits, 2)};
  using Callback =
      void (*)(double, double, double, Array *, const std::int32_t *,
               std::int64_t, Qubit *, Qubit *);
  Callback callback = [](double theta, double phi, double lambda,
                         Array *controls, const std::int32_t *values,
                         std::int64_t count, Qubit *first, Qubit *second) {
    ++invocations;
    EXPECT_EQ(theta, 0.25);
    EXPECT_EQ(phi, -0.5);
    EXPECT_EQ(lambda, 0.75);
    // Empty and null registers contribute no controls: 0 + 2 + 0 + 1 + 1.
    ASSERT_EQ(count, 4);
    EXPECT_EQ(__quantum__rt__array_get_size_1d(controls), count);
    const std::vector<std::int32_t> expectedValues{1, 1, 0, 1};
    for (std::int64_t i = 0; i < count; ++i) {
      EXPECT_EQ(extract_qubit(controls, i), expected[i]);
      EXPECT_EQ(values[i], expectedValues[i]);
    }
    EXPECT_EQ(first, expected[0]);
    EXPECT_EQ(second, expected[1]);
  };
  generalizedInvokeWithRotationsControlsTargets_v2(
      /*numRotationOperands=*/3, /*numControlArrayOperands=*/3,
      /*numControlQubitOperands=*/2, /*numTargetOperands=*/2,
      reinterpret_cast<void (*)(...)>(callback),
      // Bit k marks control operand k as open: the empty register (bit 0) and
      // q3 (bit 3). A register's bit applies to each of its qubits.
      std::int64_t{0b01001},
      // Rotation parameters.
      0.25, -0.5, 0.75,
      // Registers are (length, Array *).
      std::size_t{0}, reinterpret_cast<Qubit *>(empty), std::size_t{2},
      reinterpret_cast<Qubit *>(array), std::size_t{0},
      static_cast<Qubit *>(nullptr),
      // Qubits q3 and q2.
      expected[2], expected[3],
      // Targets q0 and q1.
      expected[0], expected[1]);

  using PositiveCallback =
      void (*)(double, double, double, Array *, Qubit *, Qubit *);
  PositiveCallback positiveCallback = [](double theta, double phi,
                                         double lambda, Array *controls,
                                         Qubit *first, Qubit *second) {
    ++invocations;
    EXPECT_EQ(theta, 0.25);
    EXPECT_EQ(phi, -0.5);
    EXPECT_EQ(lambda, 0.75);
    ASSERT_EQ(__quantum__rt__array_get_size_1d(controls), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(extract_qubit(controls, i), expected[i]);
    }
    EXPECT_EQ(first, expected[0]);
    EXPECT_EQ(second, expected[1]);
  };
  // The same operands without the mask produce the same control order. Code
  // compiled before control values existed uses this layout, so these calls
  // also pin it.
  generalizedInvokeWithRotationsControlsTargets(
      3, 3, 2, 2, reinterpret_cast<void (*)(...)>(positiveCallback), 0.25, -0.5,
      0.75, std::size_t{0}, reinterpret_cast<Qubit *>(empty), std::size_t{2},
      reinterpret_cast<Qubit *>(array), std::size_t{0},
      static_cast<Qubit *>(nullptr), expected[2], expected[3], expected[0],
      expected[1]);

  using EmptyCallback =
      void (*)(Array *, const std::int32_t *, std::int64_t, Qubit *);
  EmptyCallback emptyCallback = [](Array *controls, const std::int32_t *,
                                   std::int64_t count, Qubit *target) {
    ++invocations;
    EXPECT_EQ(__quantum__rt__array_get_size_1d(controls), 0);
    EXPECT_EQ(count, 0);
    EXPECT_EQ(target, expected[0]);
  };
  generalizedInvokeWithRotationsControlsTargets_v2(
      0, 1, 0, 1, reinterpret_cast<void (*)(...)>(emptyCallback),
      std::int64_t{1}, std::size_t{0}, reinterpret_cast<Qubit *>(empty),
      expected[0]);
  // Without control operands, no mask word follows the gate function.
  generalizedInvokeWithRotationsControlsTargets_v2(
      0, 0, 0, 1, reinterpret_cast<void (*)(...)>(emptyCallback), expected[0]);
  void (*positiveEmptyCallback)(Array *, Qubit *) = [](Array *controls,
                                                       Qubit *target) {
    ++invocations;
    EXPECT_EQ(__quantum__rt__array_get_size_1d(controls), 0);
    EXPECT_EQ(target, expected[0]);
  };
  generalizedInvokeWithRotationsControlsTargets(
      0, 2, 0, 1, reinterpret_cast<void (*)(...)>(positiveEmptyCallback),
      std::size_t{0}, reinterpret_cast<Qubit *>(empty), std::size_t{0},
      static_cast<Qubit *>(nullptr), expected[0]);
  generalizedInvokeWithRotationsControlsTargets(
      0, 0, 0, 1, reinterpret_cast<void (*)(...)>(positiveEmptyCallback),
      expected[0]);
  EXPECT_EQ(invocations, 6u);

  // The custom-unitary wrapper takes the version 2 controls and packs them the
  // same way.
  static std::vector<std::int32_t> expectedValues;
  static std::int64_t expectedCount;
  static Qubit *expectedTarget;
  static unsigned customCalls;
  expectedValues = {1, 1, 0, 1};
  expectedCount = 4;
  expectedTarget = extract_qubit(qubits, 3);
  customCalls = 0;
  auto customCallback = [](std::complex<double> *matrix, Array *controls,
                           const std::int32_t *values, std::int64_t count,
                           Array *targets, const char *name) {
    ++customCalls;
    EXPECT_EQ(matrix[1], std::complex<double>(0., 1.));
    EXPECT_STREQ(name, "packed_custom");
    EXPECT_EQ(extract_qubit(targets, 0), expectedTarget);
    ASSERT_EQ(count, expectedCount);
    EXPECT_EQ(__quantum__rt__array_get_size_1d(controls), count);
    for (std::int64_t i = 0; i < count; ++i) {
      EXPECT_EQ(extract_qubit(controls, i), expected[i]);
      EXPECT_EQ(values[i], expectedValues[i]);
    }
  };
  std::complex<double> matrix[]{0., {0., 1.}, 1., 0.};
  auto *targets = __quantum__rt__array_slice_1d(qubits, 3, 1, 3);
  invokeCustomUnitaryWithControlValues(
      /*numControlArrays=*/3, /*numControlQubits=*/2, matrix, targets,
      "packed_custom", customCallback, std::int64_t{0b01001}, std::size_t{0},
      reinterpret_cast<Qubit *>(empty), std::size_t{2},
      reinterpret_cast<Qubit *>(array), std::size_t{0},
      static_cast<Qubit *>(nullptr), expected[2], expected[3]);
  expectedCount = 0;
  invokeCustomUnitaryWithControlValues(
      2, 0, matrix, targets, "packed_custom", customCallback, std::int64_t{1},
      std::size_t{0}, reinterpret_cast<Qubit *>(empty), std::size_t{0},
      static_cast<Qubit *>(nullptr));
  invokeCustomUnitaryWithControlValues(0, 0, matrix, targets, "packed_custom",
                                       customCallback);
  EXPECT_EQ(customCalls, 3u);
  __quantum__rt__array_release(targets);
  __quantum__rt__array_release(empty);
  __quantum__rt__array_release(array);
  __quantum__rt__qubit_release_array(qubits);
  __quantum__rt__finalize();
}

// Expands the scalar controls into the varargs of one version 2 call.
template <std::size_t... I>
static void
invokeV2WithScalarControls(void (*callback)(...), std::int64_t lowMask,
                           std::int64_t highMask,
                           const std::array<Qubit *, sizeof...(I)> &controls,
                           Qubit *target, std::index_sequence<I...>) {
  generalizedInvokeWithRotationsControlsTargets_v2(0, 0, sizeof...(I), 1,
                                                   callback, lowMask, highMask,
                                                   controls[I]..., target);
}

CUDAQ_TEST(NVQIRTester, checkValueControlInvokeMaskWords) {
  // 65 controls need two mask words. The callback only compares pointers, so
  // the controls need not be allocated qubits.
  constexpr std::size_t numControls = 65;
  static std::array<std::size_t, numControls + 1> storage;
  static std::array<Qubit *, numControls> controls;
  for (std::size_t i = 0; i < numControls; ++i)
    controls[i] = reinterpret_cast<Qubit *>(&storage[i]);
  static unsigned invocations;
  invocations = 0;
  using Callback =
      void (*)(Array *, const std::int32_t *, std::int64_t, Qubit *);
  Callback callback = [](Array *packed, const std::int32_t *values,
                         std::int64_t count, Qubit *target) {
    ++invocations;
    ASSERT_EQ(count, static_cast<std::int64_t>(numControls));
    for (std::size_t i = 0; i < numControls; ++i) {
      EXPECT_EQ(extract_qubit(packed, i), controls[i]);
      // Bits 0, 63 (the first word's sign bit), and 64 are open.
      EXPECT_EQ(values[i], (i == 0 || i == 63 || i == 64) ? 0 : 1) << i;
    }
    EXPECT_EQ(target, reinterpret_cast<Qubit *>(&storage[numControls]));
  };
  invokeV2WithScalarControls(reinterpret_cast<void (*)(...)>(callback),
                             std::numeric_limits<std::int64_t>::min() | 1, 1,
                             controls,
                             reinterpret_cast<Qubit *>(&storage[numControls]),
                             std::make_index_sequence<numControls>{});
  EXPECT_EQ(invocations, 1u);
}

CUDAQ_TEST(NVQIRTester, checkValueControlInvokeExecution) {
  for (bool withControlValues : {false, true}) {
    SCOPED_TRACE(withControlValues);
    for (unsigned inputs = 0; inputs < 4; ++inputs) {
      SCOPED_TRACE(inputs);
      __quantum__rt__initialize(0, nullptr);
      auto *qubits = __quantum__rt__qubit_allocate_array(7);
      auto *scalar = extract_qubit(qubits, 0);
      auto *array = reinterpret_cast<Qubit *>(
          __quantum__rt__array_slice_1d(qubits, 1, 1, 1));
      auto *empty = reinterpret_cast<Qubit *>(
          __quantum__rt__array_create_1d(sizeof(Qubit *), 0));
      if (inputs & 1)
        __quantum__qis__x(scalar);
      if (inputs & 2)
        __quantum__qis__x(extract_qubit(qubits, 1));
      __quantum__qis__x(extract_qubit(qubits, 6));

      // Every gate requires q0 == 0 and q1 == 1 (input 2). The callbacks cover
      // zero through three parameters and both target counts.
      if (withControlValues) {
        // The mask opens the empty register (bit 1) and the scalar (bit 2).
        constexpr std::int64_t openMask = 0b110;
        generalizedInvokeWithRotationsControlsTargets_v2(
            1, 2, 1, 1,
            reinterpret_cast<void (*)(...)>(__nvqir__qis__ry__ctl_values),
            openMask, M_PI, std::size_t{1}, array, std::size_t{0}, empty,
            scalar, extract_qubit(qubits, 2));
        generalizedInvokeWithRotationsControlsTargets_v2(
            2, 2, 1, 1,
            reinterpret_cast<void (*)(...)>(
                __nvqir__qis__phased_rx__ctl_values),
            openMask, M_PI, 0.37, std::size_t{1}, array, std::size_t{0}, empty,
            scalar, extract_qubit(qubits, 3));
        generalizedInvokeWithRotationsControlsTargets_v2(
            3, 2, 1, 1,
            reinterpret_cast<void (*)(...)>(__nvqir__qis__u3__ctl_values),
            openMask, M_PI, 0.31, -0.53, std::size_t{1}, array, std::size_t{0},
            empty, scalar, extract_qubit(qubits, 4));
        generalizedInvokeWithRotationsControlsTargets_v2(
            0, 2, 1, 2,
            reinterpret_cast<void (*)(...)>(__nvqir__qis__swap__ctl_values),
            openMask, std::size_t{1}, array, std::size_t{0}, empty, scalar,
            extract_qubit(qubits, 5), extract_qubit(qubits, 6));
      } else {
        void (*twoParameterCallback)(double, double, Array *, Qubit *) =
            [](double theta, double phi, Array *controls, Qubit *target) {
              EXPECT_EQ(phi, 0.37);
              __quantum__qis__ry__ctl(theta, controls, target);
            };
        // These callbacks act on |1> controls, so conjugate the scalar.
        __quantum__qis__x(scalar);
        generalizedInvokeWithRotationsControlsTargets(
            1, 2, 1, 1,
            reinterpret_cast<void (*)(...)>(__quantum__qis__ry__ctl), M_PI,
            std::size_t{1}, array, std::size_t{0}, empty, scalar,
            extract_qubit(qubits, 2));
        generalizedInvokeWithRotationsControlsTargets(
            2, 2, 1, 1, reinterpret_cast<void (*)(...)>(twoParameterCallback),
            M_PI, 0.37, std::size_t{1}, array, std::size_t{0}, empty, scalar,
            extract_qubit(qubits, 3));
        generalizedInvokeWithRotationsControlsTargets(
            3, 2, 1, 1,
            reinterpret_cast<void (*)(...)>(__quantum__qis__u3__ctl), M_PI,
            0.31, -0.53, std::size_t{1}, array, std::size_t{0}, empty, scalar,
            extract_qubit(qubits, 4));
        generalizedInvokeWithRotationsControlsTargets(
            0, 2, 1, 2,
            reinterpret_cast<void (*)(...)>(__quantum__qis__swap__ctl),
            std::size_t{1}, array, std::size_t{0}, empty, scalar,
            extract_qubit(qubits, 5), extract_qubit(qubits, 6));
        __quantum__qis__x(scalar);
      }

      EXPECT_EQ(*__quantum__qis__mz(scalar), static_cast<bool>(inputs & 1));
      EXPECT_EQ(*__quantum__qis__mz(extract_qubit(qubits, 1)),
                static_cast<bool>(inputs & 2));
      const bool active = inputs == 2;
      for (int target = 2; target < 6; ++target)
        EXPECT_EQ(*__quantum__qis__mz(extract_qubit(qubits, target)), active);
      EXPECT_EQ(*__quantum__qis__mz(extract_qubit(qubits, 6)), !active);
      __quantum__rt__array_release(reinterpret_cast<Array *>(empty));
      __quantum__rt__array_release(reinterpret_cast<Array *>(array));
      __quantum__rt__qubit_release_array(qubits);
      __quantum__rt__finalize();
    }
  }
}

CUDAQ_TEST(NVQIRTester, checkValueControlOwnership) {
  __quantum__rt__initialize(0, nullptr);
  auto *qubits = __quantum__rt__qubit_allocate_array(3);
  auto *controls = __quantum__rt__array_slice_1d(qubits, 0, 1, 1);
  auto *target = extract_qubit(qubits, 2);
  std::int32_t values[]{0, 1};
  EXPECT_ANY_THROW(__nvqir__qis__x__ctl_values(controls, values, -1, target));
  EXPECT_ANY_THROW(__nvqir__qis__x__ctl_values(controls, values, 1, target));
  EXPECT_ANY_THROW(__nvqir__qis__x__ctl_values(controls, nullptr, 2, target));
  values[0] = 2;
  EXPECT_ANY_THROW(__nvqir__qis__x__ctl_values(controls, values, 2, target));
  values[0] = 0;
  __quantum__qis__x(extract_qubit(qubits, 1));
  __nvqir__qis__x__ctl_values(controls, values, 2, target);
  // Change both caller buffers before measurement flushes the queued gate.
  // Releasing the temporary array leaves the underlying qubits allocated.
  values[0] = 1;
  *reinterpret_cast<Qubit **>(
      __quantum__rt__array_get_element_ptr_1d(controls, 0)) = target;
  __quantum__rt__array_release(controls);
  EXPECT_FALSE(*__quantum__qis__mz(extract_qubit(qubits, 0)));
  EXPECT_TRUE(*__quantum__qis__mz(extract_qubit(qubits, 1)));
  EXPECT_TRUE(*__quantum__qis__mz(target));
  __nvqir__qis__x__ctl_values(nullptr, nullptr, 0, target);
  EXPECT_FALSE(*__quantum__qis__mz(target));
  __quantum__rt__qubit_release_array(qubits);
  __quantum__rt__finalize();
}

CUDAQ_TEST(NVQIRTester, checkValueControlCustomAdjoint) {
  enum class Invocation { Legacy, ExplicitValues, Wrapper };
  for (bool adjoint : {false, true}) {
    for (const auto api : {Invocation::Legacy, Invocation::ExplicitValues,
                           Invocation::Wrapper}) {
      SCOPED_TRACE(::testing::Message() << "adjoint=" << adjoint
                                        << ", api=" << static_cast<int>(api));
      constexpr int shots = 100;
      cudaq::ExecutionContext ctx("sample", shots);
      cudaq::sample_policy policy;
      policy.options.shots = shots;
      auto counts = cudaq::detail::with_policy_and_ctx(policy, ctx, [&]() {
        return cudaq::ExecutionManager::with_default_em(policy, [&]() {
          __quantum__rt__initialize(0, nullptr);
          auto *qubits = __quantum__rt__qubit_allocate_array(2);
          auto *control = extract_qubit(qubits, 0);
          auto *target = extract_qubit(qubits, 1);
          auto *controls = __quantum__rt__array_slice_1d(qubits, 0, 1, 0);
          auto *targets = __quantum__rt__array_slice_1d(qubits, 1, 1, 1);
          // U = X S is asymmetric and complex. The coherent control makes
          // the phase from its adjoint observable after uncomputation.
          std::complex<double> matrix[]{0., {0., 1.}, 1., 0.};
          const std::int32_t value = 0;
          __quantum__qis__h(control);
          if (api == Invocation::Wrapper) {
            auto apply = adjoint ? __nvqir__qis__custom_unitary__adj__ctl_values
                                 : __nvqir__qis__custom_unitary__ctl_values;
            invokeCustomUnitaryWithControlValues(0, 1, matrix, targets,
                                                 "test_custom", apply,
                                                 std::int64_t{1}, control);
            // The queued operation must retain the original matrix.
            matrix[0] = matrix[3] = 1.;
            matrix[1] = matrix[2] = 0.;
          } else if (api == Invocation::ExplicitValues) {
            auto apply = adjoint ? __nvqir__qis__custom_unitary__adj__ctl_values
                                 : __nvqir__qis__custom_unitary__ctl_values;
            apply(matrix, controls, &value, 1, targets, "test_custom");
          } else {
            __quantum__qis__x(control);
            auto apply = adjoint ? __quantum__qis__custom_unitary__adj
                                 : __quantum__qis__custom_unitary;
            apply(matrix, controls, targets, "test_custom");
            __quantum__qis__x(control);
          }
          // Undo with standard gates, independently of custom adjoint handling:
          // X then S-dagger inverts U, while S then X inverts U-dagger.
          __quantum__qis__x(control);
          if (adjoint)
            __quantum__qis__s__ctl(controls, target);
          __quantum__qis__x__ctl(controls, target);
          if (!adjoint)
            __quantum__qis__sdg__ctl(controls, target);
          __quantum__qis__x(control);
          __quantum__qis__h(control);
          __quantum__qis__mz(control);
          __quantum__qis__mz(target);
          __quantum__rt__array_release(controls);
          __quantum__rt__array_release(targets);
          __quantum__rt__qubit_release_array(qubits);
        });
      });
      EXPECT_EQ(counts.count("00"), shots);
      EXPECT_EQ(counts.get_total_shots(), shots);
      __quantum__rt__finalize();
    }
  }
}

CUDAQ_TEST(NVQIRTester, checkValueControlExpPauliInvoke) {
  for (unsigned inputs = 0; inputs < 4; ++inputs) {
    SCOPED_TRACE(inputs);
    constexpr int shots = 100;
    cudaq::ExecutionContext ctx("sample", shots);
    cudaq::sample_policy policy;
    policy.options.shots = shots;
    auto counts = cudaq::detail::with_policy_and_ctx(policy, ctx, [&]() {
      return cudaq::ExecutionManager::with_default_em(policy, [&]() {
        __quantum__rt__initialize(0, nullptr);
        auto *qubits = __quantum__rt__qubit_allocate_array(4);
        auto *scalar = extract_qubit(qubits, 0);
        auto *controls = __quantum__rt__array_slice_1d(qubits, 1, 1, 1);
        auto *targets = __quantum__rt__array_slice_1d(qubits, 2, 1, 2);
        auto *empty = __quantum__rt__array_create_1d(sizeof(Qubit *), 0);
        if (inputs & 1) {
          __quantum__qis__x(scalar);
        }
        if (inputs & 2) {
          __quantum__qis__x(extract_qubit(qubits, 1));
        }
        struct PauliWord {
          char *data;
          std::int64_t length;
        };
        char word[] = "X";
        PauliWord pauli{word, 1};
        // The registers come first, so bit 1 opens the empty register and bit
        // 3 opens the scalar.
        invokeExpPauliWithControlValues(
            3, 1, M_PI / 2., targets, reinterpret_cast<char *>(&pauli),
            std::int64_t{0b1010}, std::size_t{1},
            reinterpret_cast<Qubit *>(controls), std::size_t{0},
            reinterpret_cast<Qubit *>(empty), std::size_t{0},
            static_cast<Qubit *>(nullptr), scalar);
        // Change caller buffers before measurement flushes queued work.
        word[0] = 'Z';
        *reinterpret_cast<Qubit **>(__quantum__rt__array_get_element_ptr_1d(
            controls, 0)) = extract_qubit(qubits, 2);
        __quantum__rt__array_release(controls);
        __quantum__rt__array_release(targets);
        __quantum__rt__array_release(empty);

        auto *uncontrolled = __quantum__rt__array_slice_1d(qubits, 3, 1, 3);
        word[0] = 'Y';
        invokeExpPauliWithControlValues(0, 0, M_PI / 4., uncontrolled,
                                        reinterpret_cast<char *>(&pauli));
        word[0] = 'Z';
        __quantum__rt__array_release(uncontrolled);
        // exp(i theta Y) is Ry(-2 theta), so this also checks the angle sign.
        __quantum__qis__ry(M_PI / 2., extract_qubit(qubits, 3));
        for (int i = 0; i < 4; ++i) {
          __quantum__qis__mz(extract_qubit(qubits, i));
        }
        __quantum__rt__qubit_release_array(qubits);
      });
    });
    const char expected[]{inputs & 1 ? '1' : '0', inputs & 2 ? '1' : '0',
                          inputs == 2 ? '1' : '0', '0', '\0'};
    EXPECT_EQ(counts.count(expected), shots);
    EXPECT_EQ(counts.get_total_shots(), shots);
    __quantum__rt__finalize();
  }
}

void iqft(Array *q) {
  auto nbQubits = __quantum__rt__array_get_size_1d(q);

  // Swap qubits
  for (int qIdx = 0; qIdx < nbQubits / 2; ++qIdx) {
    auto first = extract_qubit(q, qIdx);
    auto second = extract_qubit(q, nbQubits - qIdx - 1);
    __quantum__qis__swap(first, second);
  }

  for (int qIdx = 0; qIdx < nbQubits - 1; ++qIdx) {
    auto tmp = extract_qubit(q, qIdx);
    __quantum__qis__h(tmp);
    int j = qIdx + 1;
    for (int y = qIdx; y >= 0; --y) {
      const double theta = -M_PI / std::pow(2.0, j - y);
      auto first = extract_qubit(q, j);
      auto second = extract_qubit(q, y);
      __quantum__qis__cphase(theta, first, second);
    }
  }

  auto last = extract_qubit(q, nbQubits - 1);
  __quantum__qis__h(last);
}

CUDAQ_TEST(NVQIRTester, checkQPE) {
  __quantum__rt__initialize(0, nullptr);
  auto qreg = __quantum__rt__qubit_allocate_array(4);

  auto input_size = __quantum__rt__array_get_size_1d(qreg);

  // Extract the counting qubits and the state qubit
  Array *counting_qubits =
      __quantum__rt__array_slice_1d(qreg, 0, 1, input_size - 2);
  auto n_counting = __quantum__rt__array_get_size_1d(counting_qubits);
  auto state_qubit = extract_qubit(qreg, input_size - 1);

  // Put it in |1> eigenstate
  __quantum__qis__x(state_qubit);

  for (int i = 0; i < n_counting; i++) {
    auto tmp_qubit = extract_qubit(counting_qubits, i);
    __quantum__qis__h(tmp_qubit);
  }

  // run ctr-oracle operations
  for (int i = 0; i < n_counting; i++) {
    const int nbCalls = 1 << i;
    for (int j = 0; j < nbCalls; j++) {
      auto ctrl_qubit_arr =
          __quantum__rt__array_slice_1d(counting_qubits, i, 1, i);
      __quantum__qis__t__ctl(ctrl_qubit_arr, state_qubit);
    }
  }

  // Run Inverse QFT on counting qubits
  iqft(counting_qubits);

  // Measure the counting qubits
  std::vector<int> expected{1, 0, 0}, actual;
  for (int i = 0; i < n_counting; i++) {
    auto r = *__quantum__qis__mz(extract_qubit(counting_qubits, i));
    actual.push_back(r);
  }
  EXPECT_EQ(expected, actual);

  __quantum__rt__qubit_release_array(qreg);

  __quantum__rt__finalize();
}

CUDAQ_TEST(NVQIRTester, checkNisqMechanics) {
  // Library code...
  __quantum__rt__initialize(0, nullptr);

  const int shots = 100;
  cudaq::ExecutionContext ctx("sample", shots);
  cudaq::sample_policy policy;
  policy.options.shots = shots;

  // Quantum Kernel Code at the QIR level
  cudaq::sample_result counts =
      cudaq::detail::with_policy_and_ctx(policy, ctx, [&]() {
        return cudaq::ExecutionManager::with_default_em(policy, []() {
          auto qubits = __quantum__rt__qubit_allocate_array(2);
          Qubit *q1 = extract_qubit(qubits, 0);
          Qubit *q2 = extract_qubit(qubits, 1);
          __quantum__qis__h(q1);
          __quantum__qis__cnot(q1, q2);
          __quantum__qis__mz(q1);
          __quantum__qis__mz(q2);
          __quantum__rt__qubit_release_array(qubits);
        });
      });
  // Back to library code

  int counter = 0;
  for (auto &[bits, count] :
       counts) { // std::size_t i = 0; i < counts_data.size(); i += 3) {
    EXPECT_TRUE(bits == "00" || bits == "11");
    counter += count; // counts_data[i + 2];
  }

  EXPECT_EQ(shots, counter);

  __quantum__rt__finalize();
}

CUDAQ_TEST(NVQIRTester, checkGates) {

  double oneOverSqrt2 = 1. / std::sqrt(2.0);
  std::vector<double> expectedHadamard{oneOverSqrt2, oneOverSqrt2, oneOverSqrt2,
                                       -oneOverSqrt2};
  const auto mat =
      nvqir::getGateByName<double>(nvqir::GateName::U2, {0., M_PI});
  for (std::size_t i = 0; auto m : mat) {
    EXPECT_NEAR(expectedHadamard[i++], m.real(), 1e-12);
    EXPECT_NEAR(0.0, m.imag(), 1e-12);
    std::cout << m.real() << ", " << m.imag() << "\n";
  }
  std::vector<double> expectedX{0, 1, 1, 0};
  const auto mat2 =
      nvqir::getGateByName<double>(nvqir::GateName::U3, {M_PI, 0., M_PI});

  for (std::size_t i = 0; auto m : mat2) {
    EXPECT_NEAR(expectedX[i++], m.real(), 1e-12);
    EXPECT_NEAR(0.0, m.imag(), 1e-12);
    std::cout << m.real() << ", " << m.imag() << "\n";
  }
}

CUDAQ_TEST(NVQIRTester, checkQubitAllocationFromStateVec) {
  // Library code...
  __quantum__rt__initialize(0, nullptr);

  const int shots = 1000;
  cudaq::ExecutionContext ctx("sample", shots);
  cudaq::sample_policy policy;
  policy.options.shots = shots;

  // Quantum Kernel Code at the QIR level
  cudaq::sample_result counts =
      cudaq::detail::with_policy_and_ctx(policy, ctx, [&]() {
        return cudaq::ExecutionManager::with_default_em(policy, []() {
          std::vector<cudaq::complex> bellState{M_SQRT1_2, 0.0, 0.0, M_SQRT1_2};
          Array *qubits = [](auto &state) {
            if constexpr (std::is_same_v<cudaq::complex, std::complex<double>>)
              return __quantum__rt__qubit_allocate_array_with_state_complex64(
                  2, state.data());
            else
              return __quantum__rt__qubit_allocate_array_with_state_complex32(
                  2, state.data());
          }(bellState);
          Qubit *q1 = extract_qubit(qubits, 0);
          Qubit *q2 = extract_qubit(qubits, 1);
          __quantum__qis__mz(q1);
          __quantum__qis__mz(q2);
          __quantum__rt__qubit_release_array(qubits);
        });
      });
  // Back to library code

  counts.dump();
  int counter = 0;
  for (auto &[bits, count] : counts) {
    EXPECT_TRUE(bits == "00" || bits == "11");
    counter += count;
  }

  EXPECT_EQ(shots, counter);

  __quantum__rt__finalize();
}

CUDAQ_TEST(NVQIRTester, checkQubitAllocationFromRetrievedStateSimple) {
  // Library code...
  __quantum__rt__initialize(0, nullptr);
  cudaq::ExecutionContext ctx("extract-state");

  // Quantum Kernel Code at the QIR level
  cudaq::get_platform().with_execution_context(ctx, []() {
    auto qubits = __quantum__rt__qubit_allocate_array(2);
    Qubit *q1 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(qubits, 0));
    Qubit *q2 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(qubits, 1));

    __quantum__qis__h(q1);
    __quantum__qis__cnot(q1, q2);
    __quantum__rt__qubit_release_array(qubits);
  });
  // Back to library code

  // Get the state from the context since we're about change the context.
  // Note: this is similar to passing the ctx.simulationState to the `state`
  // result in a `get_state`.
  std::unique_ptr<cudaq::SimulationState> state =
      std::move(ctx.simulationState);
  // Let's do some sampling
  const int shots = 1000;
  cudaq::ExecutionContext sampleCtx("sample", shots);
  cudaq::sample_policy policy;
  policy.options.shots = shots;

  cudaq::sample_result counts =
      cudaq::detail::with_policy_and_ctx(policy, sampleCtx, [&]() {
        return cudaq::ExecutionManager::with_default_em(policy, [&]() {
          auto *qubits =
              __quantum__rt__qubit_allocate_array_with_state_ptr(state.get());
          Qubit *q1 = extract_qubit(qubits, 0);
          Qubit *q2 = extract_qubit(qubits, 1);
          __quantum__qis__mz(q1);
          __quantum__qis__mz(q2);
          __quantum__rt__qubit_release_array(qubits);
        });
      });

  counts.dump();
  int counter = 0;
  for (auto &[bits, count] : counts) {
    EXPECT_TRUE(bits == "00" || bits == "11");
    counter += count;
  }

  EXPECT_EQ(shots, counter);

  __quantum__rt__finalize();
}

CUDAQ_TEST(NVQIRTester, checkQubitAllocationFromRetrievedStateExpand) {
  // Library code...
  __quantum__rt__initialize(0, nullptr);
  cudaq::ExecutionContext ctx("extract-state");

  // Quantum Kernel Code at the QIR level
  cudaq::get_platform().with_execution_context(ctx, []() {
    auto qubits = __quantum__rt__qubit_allocate_array(2);
    Qubit *q1 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(qubits, 0));
    Qubit *q2 = *reinterpret_cast<Qubit **>(
        __quantum__rt__array_get_element_ptr_1d(qubits, 1));

    __quantum__qis__h(q1);
    __quantum__qis__cnot(q1, q2);
    __quantum__rt__qubit_release_array(qubits);
  });
  // Back to library code

  // Get the state from the context since we're about change the context.
  // Note: this is similar to passing the ctx.simulationState to the `state`
  // result in a `get_state`.
  std::unique_ptr<cudaq::SimulationState> state =
      std::move(ctx.simulationState);
  // Let's do some sampling
  const int shots = 1000;
  cudaq::ExecutionContext sampleCtx("sample", shots);
  cudaq::sample_policy policy;
  policy.options.shots = shots;

  cudaq::sample_result counts =
      cudaq::detail::with_policy_and_ctx(policy, sampleCtx, [&]() {
        return cudaq::ExecutionManager::with_default_em(policy, [&]() {
          // Allocate some qubits in 0 state
          auto *someQubits = __quantum__rt__qubit_allocate_array(2);
          // Allocate some more in a specific state
          auto *qubits =
              __quantum__rt__qubit_allocate_array_with_state_ptr(state.get());
          Qubit *q1 = extract_qubit(someQubits, 0);
          Qubit *q2 = extract_qubit(someQubits, 1);
          Qubit *q3 = extract_qubit(qubits, 0);
          Qubit *q4 = extract_qubit(qubits, 1);
          // Spread the entanglement...
          __quantum__qis__cnot(q3, q1);
          __quantum__qis__cnot(q4, q2);
          __quantum__qis__mz(q1);
          __quantum__qis__mz(q2);
          __quantum__qis__mz(q3);
          __quantum__qis__mz(q4);
          __quantum__rt__qubit_release_array(qubits);
          __quantum__rt__qubit_release_array(someQubits);
        });
      });

  counts.dump();
  int counter = 0;
  // We should have a bigger GHZ state: |0000> + |1111>
  for (auto &[bits, count] : counts) {
    EXPECT_TRUE(bits == "0000" || bits == "1111");
    counter += count;
  }

  EXPECT_EQ(shots, counter);

  __quantum__rt__finalize();
}

#endif

#ifdef CUDAQ_BACKEND_DM

CUDAQ_TEST(NVQIRTester, checkValueControlNoiseRestoration) {
  for (bool initialControl : {false, true}) {
    constexpr int shots = 100;
    cudaq::ExecutionContext ctx("sample", shots);
    cudaq::noise_model noise;
    // This channel exposes accidental noise on the fallback's synthetic Xs.
    noise.add_channel<cudaq::types::x>({0},
                                       cudaq::amplitude_damping_channel(1.0));
    // This joint channel resets the control after the controlled operation.
    std::vector<cudaq::kraus_op> controlDamping{
        cudaq::kraus_op(std::vector<cudaq::complex>{
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.}),
        cudaq::kraus_op(std::vector<cudaq::complex>{
            0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0.})};
    noise.add_channel<cudaq::types::x>(
        {0, 1}, cudaq::kraus_channel(std::move(controlDamping)));
    cudaq::sample_policy policy;
    policy.options.shots = shots;
    policy.noiseModel = &noise;
    auto counts = cudaq::detail::with_policy_and_ctx(policy, ctx, [&]() {
      return cudaq::ExecutionManager::with_default_em(policy, [&]() {
        __quantum__rt__initialize(0, nullptr);
        auto *qubits = __quantum__rt__qubit_allocate_array(2);
        auto *controls = __quantum__rt__array_slice_1d(qubits, 0, 1, 0);
        auto *control = extract_qubit(qubits, 0);
        auto *target = extract_qubit(qubits, 1);
        // Y prepares control one without triggering the configured X noise.
        if (initialControl)
          __quantum__qis__y(control);
        const std::int32_t openValue = 0;
        __nvqir__qis__x__ctl_values(controls, &openValue, 1, target);
        __quantum__qis__mz(control);
        __quantum__qis__mz(target);
        __quantum__rt__array_release(controls);
        __quantum__rt__qubit_release_array(qubits);
      });
    });
    EXPECT_EQ(counts.get_total_shots(), shots);
    // The target flips only for control zero. Gate noise then resets the
    // restored control, including when the ideal controlled X was inactive.
    EXPECT_EQ(counts.count(initialControl ? "00" : "01"), shots);
    __quantum__rt__finalize();
  }
}

namespace test::hello {
struct hello_world : public ::cudaq::kraus_channel {
  hello_world(const std::vector<double> &params) {
    cudaq::real p = params[0];
    std::vector<cudaq::complex> k0v{std::sqrt(1 - p), 0, 0, std::sqrt(1 - p)},
        k1v{0, std::sqrt(p), std::sqrt(p), 0};
    push_back(cudaq::kraus_op(k0v));
    push_back(cudaq::kraus_op(k1v));
  }
  REGISTER_KRAUS_CHANNEL("test::hello::world")
};

struct adios : public ::cudaq::kraus_channel {
  constexpr static std::size_t num_parameters = 2;
  constexpr static std::size_t num_targets = 2;
  adios(const std::vector<double> &params) {
    cudaq::real p = params[0];
    cudaq::real q = params[0];
    std::vector<cudaq::complex> k0v{std::sqrt(1 - p),
                                    0,
                                    0,
                                    std::sqrt(1 - q),
                                    std::sqrt(1 - p),
                                    0,
                                    0,
                                    std::sqrt(1 - q),
                                    0,
                                    std::sqrt(p),
                                    std::sqrt(q),
                                    0,
                                    0,
                                    std::sqrt(p),
                                    std::sqrt(q),
                                    0};
    std::vector<cudaq::complex> k1v{0,
                                    std::sqrt(p),
                                    std::sqrt(q),
                                    0,
                                    0,
                                    std::sqrt(p),
                                    std::sqrt(q),
                                    0,
                                    std::sqrt(1 - p),
                                    0,
                                    0,
                                    std::sqrt(1 - q),
                                    std::sqrt(1 - p),
                                    0,
                                    0,
                                    std::sqrt(1 - q)};
    push_back(cudaq::kraus_op(k0v));
    push_back(cudaq::kraus_op(k1v));
  }
  REGISTER_KRAUS_CHANNEL("test::hello::adios")
};
} // namespace test::hello

CUDAQ_TEST(NVQIRTester, checkKrausApply) {

  const int shots = 100;
  cudaq::ExecutionContext ctx("sample", shots);
  cudaq::noise_model noise;
  noise.register_channel<test::hello::hello_world>();
  cudaq::sample_policy policy;
  policy.options.shots = shots;
  policy.noiseModel = &noise;

  std::vector<double> params{0.2};

  cudaq::sample_result counts =
      cudaq::detail::with_policy_and_ctx(policy, ctx, [&]() {
        return cudaq::ExecutionManager::with_default_em(policy, [&]() {
          __quantum__rt__initialize(0, nullptr);
          auto qubits = __quantum__rt__qubit_allocate_array(1);
          Qubit *q = *reinterpret_cast<Qubit **>(
              __quantum__rt__array_get_element_ptr_1d(qubits, 0));

          __quantum__qis__x(q);
          __quantum__qis__apply_kraus_channel_double(
              test::hello::hello_world::get_key(), params.data(), params.size(),
              qubits);

          __quantum__rt__qubit_release_array(qubits);
        });
      });

  counts.dump();
  __quantum__rt__finalize();
}

CUDAQ_TEST(NVQIRTester, checkKrausApplyGeneralUno) {

  const int shots = 100;
  cudaq::ExecutionContext ctx("sample", shots);
  cudaq::noise_model noise;
  noise.register_channel<test::hello::hello_world>();
  cudaq::sample_policy policy;
  policy.options.shots = shots;
  policy.noiseModel = &noise;

  std::vector<double> params{0.2};

  cudaq::sample_result counts =
      cudaq::detail::with_policy_and_ctx(policy, ctx, [&]() {
        return cudaq::ExecutionManager::with_default_em(policy, [&]() {
          __quantum__rt__initialize(0, nullptr);
          auto qubits = __quantum__rt__qubit_allocate_array(1);
          Qubit *q = *reinterpret_cast<Qubit **>(
              __quantum__rt__array_get_element_ptr_1d(qubits, 0));

          __quantum__qis__x(q);
          __quantum__qis__apply_kraus_channel_generalized(
              1, test::hello::hello_world::get_key(), 1, 0, 1, params.data(),
              params.size(), qubits);

          __quantum__rt__qubit_release_array(qubits);
        });
      });

  counts.dump();
  __quantum__rt__finalize();
}

CUDAQ_TEST(NVQIRTester, checkKrausApplyGeneralDue) {

  const int shots = 100;
  cudaq::ExecutionContext ctx("sample", shots);
  cudaq::noise_model noise;
  noise.register_channel<test::hello::hello_world>();
  cudaq::sample_policy policy;
  policy.options.shots = shots;
  policy.noiseModel = &noise;

  std::vector<double> params{0.2};

  cudaq::sample_result counts =
      cudaq::detail::with_policy_and_ctx(policy, ctx, [&]() {
        return cudaq::ExecutionManager::with_default_em(policy, [&]() {
          __quantum__rt__initialize(0, nullptr);
          auto qubits = __quantum__rt__qubit_allocate_array(1);
          Qubit *q = *reinterpret_cast<Qubit **>(
              __quantum__rt__array_get_element_ptr_1d(qubits, 0));

          __quantum__qis__x(q);
          __quantum__qis__apply_kraus_channel_generalized(
              1, test::hello::hello_world::get_key(), 0, 1, 1, params.data(),
              qubits);

          __quantum__rt__qubit_release_array(qubits);
        });
      });

  counts.dump();
  __quantum__rt__finalize();
}

CUDAQ_TEST(NVQIRTester, checkKrausApplyGeneralTre) {

  const int shots = 100;
  cudaq::ExecutionContext ctx("sample", shots);
  cudaq::noise_model noise;
  noise.register_channel<test::hello::adios>();
  cudaq::sample_policy policy;
  policy.options.shots = shots;
  policy.noiseModel = &noise;

  std::vector<double> params{0.2, 0.4};

  cudaq::sample_result counts =
      cudaq::detail::with_policy_and_ctx(policy, ctx, [&]() {
        return cudaq::ExecutionManager::with_default_em(policy, [&]() {
          __quantum__rt__initialize(0, nullptr);
          auto qubits = __quantum__rt__qubit_allocate_array(2);
          Qubit *q = *reinterpret_cast<Qubit **>(
              __quantum__rt__array_get_element_ptr_1d(qubits, 0));
          Qubit *r = *reinterpret_cast<Qubit **>(
              __quantum__rt__array_get_element_ptr_1d(qubits, 0));

          __quantum__qis__x(q);
          __quantum__qis__x(r);
          __quantum__qis__apply_kraus_channel_generalized(
              1, test::hello::adios::get_key(), 1, 0, 2, params.data(),
              params.size(), qubits);

          __quantum__rt__qubit_release_array(qubits);
        });
      });

  counts.dump();
  __quantum__rt__finalize();
}

#endif
