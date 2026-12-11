/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// A vector of bits that a kernel builds element by element is read off
// position by position, in the order of its elements, so a kernel can log the
// bits it measured in any order. The kernel is inlined and its classical memory
// promoted to registers, as it is when it is launched.

// clang-format off
// RUN: cudaq-quake %s | cudaq-opt --pass-pipeline='builtin.module(func.func(memtoreg{quantum=0}),canonicalize,cse,inline,canonicalize,cse,output-provenance)' 2>&1 | FileCheck %s
// clang-format on

#include <cudaq.h>
// register via to_bools
struct Reg : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    h(q[0]);
    log_output(cudaq::to_bools(mz(q)));
  }
};
// single qubit, the codemod form
struct One : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    h(q);
    bool bits_0 = mz(q);
    std::vector<bool> bits(1);
    bits[0] = bits_0;
    log_output(bits);
  }
};
// reordered, element by element
struct Rev : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    x(q[0]);
    bool b0 = mz(q[0]);
    bool b1 = mz(q[1]);
    bool b2 = mz(q[2]);
    std::vector<bool> bits(3);
    bits[0] = b2;
    bits[1] = b1;
    bits[2] = b0;
    log_output(bits);
  }
};
struct Loop : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    std::vector<bool> bits(3);
    for (int i = 0; i < 3; i++)
      bits[i] = mz(q[i]);
    log_output(bits);
  }
};
struct Overwrite : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    bool a = mz(q[0]);
    bool b = mz(q[1]);
    std::vector<bool> bits(2);
    bits[0] = a;
    bits[1] = b;
    bits[0] = b;
    log_output(bits);
  }
};
struct Reuse : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    bool a = mz(q);
    x(q);
    std::vector<bool> bits(1);
    bits[0] = a;
    log_output(bits);
  }
};
struct Mixed : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    bool a = mz(q[0]);
    bool b = mz(q[1]);
    std::vector<bool> bits(2);
    bits[0] = a;
    bits[1] = !b;
    log_output(bits);
  }
};

// clang-format off
// CHECK: remark: output: static, 3 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0[0], terminal
// CHECK: remark: position 1: direct, qubit alloca#0[1], terminal
// CHECK: remark: position 2: direct, qubit alloca#0[2], terminal
// CHECK: remark: output: static, 1 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0, terminal
// CHECK: remark: output: static, 3 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0[2], terminal
// CHECK: remark: position 1: direct, qubit alloca#0[1], terminal
// CHECK: remark: position 2: direct, qubit alloca#0[0], terminal
// A loop writes a vector at an index that is not a constant.
// CHECK: remark: output: static, 3 position(s)
// CHECK: remark: position 0: not from a measurement
// CHECK: remark: position 1: not from a measurement
// CHECK: remark: position 2: not from a measurement
// An element that is written twice.
// CHECK: remark: output: static, 2 position(s)
// CHECK: remark: position 0: not from a measurement
// CHECK: remark: position 1: not from a measurement
// The qubit is used again after its measurement.
// CHECK: remark: output: static, 1 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0, not terminal (the qubit is used by quake.x after its measurement)
// A bit that is computed from a measurement is derived.
// CHECK: remark: output: static, 2 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0[0], terminal
// CHECK: remark: position 1: derived from 1 measurement(s), terminal
// clang-format on
