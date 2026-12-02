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

#include <cstdint>
#include <cstdio>
#include <cudaq.h>
#include <tuple>

// A struct output takes one call of `log_output` for each member, in the order
// of the members: the order of the constructor, not the order of the layout of
// the type in memory. The members have different types, so a call out of order
// is an error the compiler reports. A tuple cannot be constructed in a kernel,
// so its members are logged one at a time, and no layout is ever read.

struct Point {
  bool flag;
  std::int64_t count;
  double weight;
};

struct AsAggregate : cudaq::EntryPoint<Point> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    bool b = mz(q);
    log_output(b);
    log_output(static_cast<std::int64_t>(654));
    log_output(9.5);
  }
};

struct AsTuple : cudaq::EntryPoint<std::tuple<bool, std::int64_t, double>> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    bool b = mz(q);
    log_output(b);
    log_output(static_cast<std::int64_t>(7));
    log_output(1.25);
  }
};

struct AsPair : cudaq::EntryPoint<std::pair<int, double>> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    mz(q);
    log_output(3);
    log_output(0.5);
  }
};

// A struct is also a whole value, logged in one call.
struct Whole : cudaq::EntryPoint<Point> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    mz(q);
    log_output(Point{true, 11, 2.5});
  }
};

int main() {
  for (const Point &p :
       cudaq::launch(cudaq::policy::run<Point>{2}, AsAggregate{}))
    printf("aggregate: %d %lld %.2f\n", p.flag, static_cast<long long>(p.count),
           p.weight);
  for (const auto &t : cudaq::launch(
           cudaq::policy::run<std::tuple<bool, std::int64_t, double>>{2},
           AsTuple{}))
    printf("tuple: %d %lld %.2f\n", std::get<0>(t),
           static_cast<long long>(std::get<1>(t)), std::get<2>(t));
  for (const auto &p :
       cudaq::launch(cudaq::policy::run<std::pair<int, double>>{2}, AsPair{}))
    printf("pair: %d %.2f\n", p.first, p.second);
  for (const Point &p : cudaq::launch(cudaq::policy::run<Point>{2}, Whole{}))
    printf("whole: %d %lld %.2f\n", p.flag, static_cast<long long>(p.count),
           p.weight);
  return 0;
}

// CHECK: aggregate: 1 654 9.50
// CHECK: aggregate: 1 654 9.50
// CHECK: tuple: 1 7 1.25
// CHECK: tuple: 1 7 1.25
// CHECK: pair: 3 0.50
// CHECK: pair: 3 0.50
// CHECK: whole: 1 11 2.50
// CHECK: whole: 1 11 2.50
