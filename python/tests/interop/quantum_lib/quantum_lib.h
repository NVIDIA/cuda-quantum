/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/qis/qubit_qis.h"

namespace cudaq {

void read_one(cudaq::EntryPoint<bool> &self);

void entryPoint(const std::function<void(cudaq::qvector<> &)> &statePrep);

void qft(cudaq::qview<> qubits);
void qft(cudaq::qview<> qubits, const std::vector<double> &x, std::size_t k);

void another(cudaq::qview<> qubits, std::size_t);

void uccsd(cudaq::qview<> qubits, std::size_t);

void sit_and_spin_test(qkernel<void()> &&);
void marshal_test(qkernel<void(std::size_t)> &&, std::size_t);
void plug_and_chug_test(qkernel<void()> &&);
void brain_bend_test(qkernel<void(cudaq::qvector<> &)> &&);
void most_curious_test(qkernel<void(cudaq::qvector<> &, std::size_t)> &&);
std::size_t
callback_test(qkernel<std::size_t(cudaq::qvector<> &, std::size_t)> &&);
void py_ret_test1(cudaq::qkernel<std::vector<float>()> &&qern);
void py_ret_test2(cudaq::qkernel<std::vector<float>(std::size_t)> &&qern);
bool measure_handle_lifetime_test(
    cudaq::qkernel<void(cudaq::qvector<> &)> &&qern);
void measure_handle_callback_test(
    const cudaq::qkernel<std::vector<cudaq::measure_handle>(cudaq::qvector<> &)>
        &qern);

} // namespace cudaq
