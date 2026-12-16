/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: not cudaq-quake %s 2>&1 | FileCheck %s

#include <cudaq.h>

// The output type is part of the type of the kernel, and `log_output` takes a
// value of that type. A value that does not convert to it is an ordinary C++
// error. Measurement and output are orthogonal, so a qubit is never an output:
// it is measured with `mz` and the resulting bit is logged.

struct LogQubit : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    log_output(q);
  }
};

struct LogRegister : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    log_output(q);
  }
};

// A vector of measurement handles does not convert to a vector of bits.
struct LogHandles : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    log_output(mz(q));
  }
};

// clang-format off
// CHECK-DAG: error: no matching function for call to 'log_output'
// CHECK-DAG: note: candidate function not viable: no known conversion from 'cudaq::qubit' (aka 'qudit<2>') to 'const output_type' (aka 'const bool')
// CHECK-DAG: note: candidate function not viable: no known conversion from 'cudaq::qvector<>' to 'const output_type' (aka 'const std::vector<bool>')
// CHECK-DAG: note: candidate function not viable: no known conversion from 'vector<measure_result{{.*}}' to 'const vector<bool{{.*}}'
// clang-format on
