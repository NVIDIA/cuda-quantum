/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "quantum_lib.h"

__qpu__ void cudaq::read_one(cudaq::EntryPoint<bool> &self) {
  cudaq::qubit q;
  x(q);
  bool bit = mz(q);
  self.log_output(bit);
}

__qpu__ void
cudaq::entryPoint(const std::function<void(cudaq::qvector<> &)> &statePrep) {
  cudaq::qvector q(2);
  statePrep(q);
}

__qpu__ void cudaq::qft(cudaq::qview<> qubits) {
  // not really qft, just for testing
  h(qubits);
}

__qpu__ void cudaq::qft(cudaq::qview<> qubits, const std::vector<double> &x,
                        std::size_t k) {
  h(qubits[k]);
  ry(x[0], qubits[k]);
}

__qpu__ void cudaq::another(cudaq::qview<> qubits, std::size_t i) {
  x(qubits[i]);
}

__qpu__ void cudaq::uccsd(cudaq::qview<> qubits, std::size_t) { h(qubits[0]); }

//===----------------------------------------------------------------------===//
// Callback tests.
//
// These are C++ kernels that were called from the Python interpreter that call
// back to Python kernel decorators.
//===----------------------------------------------------------------------===//

__qpu__ void cudaq::sit_and_spin_test(cudaq::qkernel<void()> &&qern) {
  // Arguments to qern were all synthesized.
  qern();
}

__qpu__ void cudaq::marshal_test(cudaq::qkernel<void(std::size_t)> &&qern,
                                 std::size_t qnum) {
  qern(qnum);
  qern(qnum + 4);
}

__qpu__ void cudaq::plug_and_chug_test(cudaq::qkernel<void()> &&qern) {
  // qern had no arguments; base case.
  qern();
}

__qpu__ void
cudaq::brain_bend_test(cudaq::qkernel<void(cudaq::qvector<> &)> &&qern) {
  // qern takes a quantum argument.
  cudaq::qvector qs(5);
  qern(qs);
}

__qpu__ void cudaq::most_curious_test(
    cudaq::qkernel<void(cudaq::qvector<> &, std::size_t)> &&qern) {
  // qern takes a quantum argument and a classical argument.
  cudaq::qvector qs(5);
  qern(qs, 4);
}

__qpu__ std::size_t cudaq::callback_test(
    cudaq::qkernel<std::size_t(cudaq::qvector<> &, std::size_t)> &&qern) {
  cudaq::qvector qs(5);
  return qern(qs, 4);
}

// Returning with no args
__qpu__ void cudaq::py_ret_test1(cudaq::qkernel<std::vector<float>()> &&qern) {
  auto rots = qern();
  cudaq::qvector qs(3);
  rz(rots[0], qs[0]);
  rz(rots[1], qs[1]);
  rz(rots[2], qs[2]);
  mz(qs);
}

// Returning with an arg
__qpu__ void
cudaq::py_ret_test2(cudaq::qkernel<std::vector<float>(std::size_t)> &&qern) {
  auto rots = qern(3);
  cudaq::qvector qs(3);
  rz(rots[0], qs[0]);
  rz(rots[1], qs[1]);
  rz(rots[2], qs[2]);
  mz(qs);
}

__qpu__ bool cudaq::measure_handle_lifetime_test(
    cudaq::qkernel<void(cudaq::qvector<> &)> &&qern) {
  cudaq::qvector retained(1), callbackQubits(1);
  x(retained);
  auto retainedResult = mz(retained[0]);

  qern(callbackQubits);

  // A nested callable shares the surrounding execution's result maps.
  // Reading a handle created before that call must still produce |1>.
  return retainedResult;
}

__qpu__ void cudaq::measure_handle_callback_test(
    const cudaq::qkernel<std::vector<cudaq::measure_handle>(cudaq::qvector<> &)>
        &qern) {
  cudaq::qvector stable(1), random(1);
  auto stableResult = qern(stable);

  h(random);
  auto randomResult = mz(random);

  // The two random measurements cancel, leaving a detector on the stable
  // measurement returned by the nested Python kernel.
  std::vector<cudaq::measure_handle> support{stableResult[0], randomResult[0],
                                             randomResult[0]};
  cudaq::detector(support);
}
