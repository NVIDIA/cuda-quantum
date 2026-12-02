/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// clang-format on

#include <cstdio>
#include <cudaq.h>

// A kernel that has an output derives from `cudaq::EntryPoint<Output>` and logs
// one record per execution. The launcher calls the kernel as it is written and
// reads the records, so there is no separate run entry point.

// A coin that is always heads: the measurement is part of the program and its
// bit is the output.
struct Heads : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    bool b = mz(q);
    log_output(b);
  }
};

// The output and the return value are orthogonal. `run` collects the records,
// and the return value is the caller's.
struct Count : cudaq::EntryPoint<int> {
  int operator()(int n) __qpu__ {
    cudaq::qvector q(2);
    x(q);
    bool a = mz(q[0]);
    bool b = mz(q[1]);
    log_output(static_cast<int>(a) + static_cast<int>(b) + n);
    return -1;
  }
};

// A measurement that is not logged is not output.
struct Silent : cudaq::EntryPoint<double> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    bool b = mz(q);
    (void)b;
    log_output(2.5);
  }
};

// Bits: the output `sample` needs. The order is the order of the logged bits,
// not the order of the qubits.
struct Bits : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    x(q[0]);
    x(q[2]);
    std::vector<bool> bits(3);
    bits[0] = mz(q[2]);
    bits[1] = mz(q[1]);
    bits[2] = mz(q[0]);
    log_output(bits);
  }
};

// A vector has no size that its type knows, so it is logged whole, in one call:
// its length is logged with it.
struct Ten : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(10);
    for (int i = 0; i < 10; i += 2)
      x(q[i]);
    std::vector<bool> bits(10);
    for (int i = 0; i < 10; ++i)
      bits[i] = mz(q[i]);
    log_output(bits);
  }
};

// The length of a vector need not be known when the kernel is compiled: each
// shot logs a vector of its own length.
struct Counter : cudaq::EntryPoint<std::vector<int>> {
  void operator()(int n) __qpu__ {
    cudaq::qubit q;
    mz(q);
    std::vector<int> squares(n);
    for (int i = 0; i < n; ++i)
      squares[i] = i * i;
    log_output(squares);
  }
};

int main() {
  auto heads = cudaq::launch(cudaq::policy::run<bool>{4}, Heads{});
  printf("heads: %zu", heads.size());
  for (bool b : heads)
    printf(" %d", static_cast<int>(b));
  printf("\n");

  auto counts = cudaq::launch(cudaq::policy::run<int>{3}, Count{}, 10);
  printf("count: %zu", counts.size());
  for (int c : counts)
    printf(" %d", c);
  printf("\n");

  auto silent = cudaq::launch(cudaq::policy::run<double>{2}, Silent{});
  printf("silent: %zu", silent.size());
  for (double d : silent)
    printf(" %.1f", d);
  printf("\n");

  auto bits = cudaq::launch(cudaq::policy::run<std::vector<bool>>{2}, Bits{});
  printf("bits: %zu", bits.size());
  for (const auto &v : bits) {
    printf(" ");
    for (bool b : v)
      printf("%d", static_cast<int>(b));
  }
  printf("\n");

  auto result = cudaq::launch(cudaq::policy::sample{50}, Bits{});
  printf("sample: %zu %zu\n", result.size(), result.count("101"));
  auto ten = cudaq::launch(cudaq::policy::run<std::vector<bool>>{2}, Ten{});
  printf("ten: %zu", ten.size());
  for (const auto &v : ten) {
    printf(" ");
    for (bool b : v)
      printf("%d", static_cast<int>(b));
  }
  printf("\n");

  auto squares =
      cudaq::launch(cudaq::policy::run<std::vector<int>>{2}, Counter{}, 4);
  printf("squares: %zu", squares.size());
  for (const auto &v : squares) {
    printf(" [");
    for (int i : v)
      printf(" %d", i);
    printf(" ]");
  }
  printf("\n");

  auto sampled = cudaq::launch(cudaq::policy::sample{20}, Ten{});
  printf("ten sampled: %zu %zu\n", sampled.size(), sampled.count("1010101010"));

  return 0;
}

// clang-format off
// CHECK: heads: 4 1 1 1 1
// CHECK: count: 3 12 12 12
// CHECK: silent: 2 2.5 2.5
// CHECK: bits: 2 101 101
// CHECK: sample: 1 50
// CHECK: ten: 2 1010101010 1010101010
// CHECK: squares: 2 [ 0 1 4 9 ] [ 0 1 4 9 ]
// CHECK: ten sampled: 1 20
// clang-format on
