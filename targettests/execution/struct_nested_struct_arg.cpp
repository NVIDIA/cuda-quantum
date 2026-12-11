/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --quantinuum-machine Helios-1SC --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include <cudaq.h>

// A small struct with a struct member is passed in registers. Every member
// must reach the kernel intact.

struct Inner {
  int a;
  int v;
};

struct Outer {
  int x;
  Inner in;
  int y;
};

struct sample_outer {
  void operator()(Outer o) __qpu__ {
    cudaq::qvector q(2);
    if (o.x == 1 && o.in.a == 2 && o.in.v == 3 && o.y == 6)
      x(q);
    mz(q);
  }
};

struct run_outer : cudaq::EntryPoint<int> {
  void operator()(Outer o) __qpu__ {
    int result = 1000 * o.x + 100 * o.in.a + 10 * o.in.v + o.y;
    log_output(result);
  }
};

// Arguments after the struct.
struct run_outer_then_args : cudaq::EntryPoint<double> {
  void operator()(Outer o, int i, double d) __qpu__ {
    double result = 100000. * o.x + 10000. * o.in.a + 1000. * o.in.v +
                    100. * o.y + 10. * i + d;
    log_output(result);
  }
};

// The two registers have different sizes.
struct CharInt {
  char c;
  int i;
};
struct Padded {
  char c;
  CharInt in;
};
struct run_padded : cudaq::EntryPoint<int> {
  void operator()(Padded s) __qpu__ {
    int result = 100 * s.c + 10 * s.in.c + s.in.i;
    log_output(result);
  }
};

struct Wide {
  double d;
};
struct WideFirst {
  Wide in;
  int i;
};
struct run_wide_first : cudaq::EntryPoint<double> {
  void operator()(WideFirst s) __qpu__ {
    double result = 10. * s.in.d + s.i;
    log_output(result);
  }
};

// Floating-point members.
struct Floats {
  float f;
  float g;
};
struct DoubleFloats {
  double d;
  Floats in;
};
struct run_double_floats : cudaq::EntryPoint<double> {
  void operator()(DoubleFloats s) __qpu__ {
    double result = 100. * s.d + 10. * s.in.f + s.in.g;
    log_output(result);
  }
};

struct TwoFloats {
  Floats p;
  Floats q;
};
struct run_two_floats : cudaq::EntryPoint<double> {
  void operator()(TwoFloats s) __qpu__ {
    double result = 1000. * s.p.f + 100. * s.p.g + 10. * s.q.f + s.q.g;
    log_output(result);
  }
};

// Integer and floating-point members.
struct Mixed {
  float f;
  Inner in;
  float g;
};
struct run_mixed : cudaq::EntryPoint<double> {
  void operator()(Mixed s) __qpu__ {
    double result = 1000. * s.f + 100. * s.in.a + 10. * s.in.v + s.g;
    log_output(result);
  }
};

// The nested struct is wider than the member before it.
struct Long {
  long l;
};
struct WideLast {
  int i;
  Long in;
};
struct run_wide_last : cudaq::EntryPoint<long> {
  void operator()(WideLast s) __qpu__ {
    long result = 10 * s.i + s.in.l;
    log_output(result);
  }
};

// Two levels of nesting.
struct One {
  int i;
};
struct Pair {
  One p;
  One q;
};
struct Deep {
  int x;
  Pair mid;
  int y;
};
struct run_deep : cudaq::EntryPoint<int> {
  void operator()(Deep s) __qpu__ {
    int result = 1000 * s.x + 100 * s.mid.p.i + 10 * s.mid.q.i + s.y;
    log_output(result);
  }
};

// The struct fits in one register.
struct run_pair : cudaq::EntryPoint<int> {
  void operator()(Pair s) __qpu__ {
    int result = 10 * s.p.i + s.q.i;
    log_output(result);
  }
};

// The struct is smaller than its register.
struct Chars {
  char a, b, c, d, e;
};
struct Small {
  Chars in;
};
struct run_small : cudaq::EntryPoint<int> {
  void operator()(Small s, char next) __qpu__ {
    int result = 100 * s.in.a + 10 * s.in.e + next;
    log_output(result);
  }
};

int main() {
  Outer o{1, {2, 3}, 6};
  cudaq::sample(sample_outer{}, o).dump();
  // CHECK: { 11:1000 }

  printf("outer: %d\n",
         cudaq::launch(cudaq::policy::run<int>{1}, run_outer{}, o)[0]);
  // CHECK: outer: 1236

  printf("outer then args: %g\n",
         cudaq::launch(cudaq::policy::run<double>{1}, run_outer_then_args{}, o,
                       7, 8.)[0]);
  // CHECK: outer then args: 123678

  printf("padded: %d\n", cudaq::launch(cudaq::policy::run<int>{1}, run_padded{},
                                       Padded{1, {2, 3}})[0]);
  // CHECK: padded: 123

  printf("wide first: %g\n",
         cudaq::launch(cudaq::policy::run<double>{1}, run_wide_first{},
                       WideFirst{{1.}, 2})[0]);
  // CHECK: wide first: 12

  printf("double floats: %g\n",
         cudaq::launch(cudaq::policy::run<double>{1}, run_double_floats{},
                       DoubleFloats{1., {2.f, 3.f}})[0]);
  // CHECK: double floats: 123

  printf("two floats: %g\n",
         cudaq::launch(cudaq::policy::run<double>{1}, run_two_floats{},
                       TwoFloats{{1.f, 2.f}, {3.f, 4.f}})[0]);
  // CHECK: two floats: 1234

  printf("mixed: %g\n", cudaq::launch(cudaq::policy::run<double>{1},
                                      run_mixed{}, Mixed{1.f, {2, 3}, 4.f})[0]);
  // CHECK: mixed: 1234

  printf("wide last: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_wide_last{},
                       WideLast{1, {2}})[0]);
  // CHECK: wide last: 12

  printf("deep: %d\n", cudaq::launch(cudaq::policy::run<int>{1}, run_deep{},
                                     Deep{1, {{2}, {3}}, 4})[0]);
  // CHECK: deep: 1234

  printf("pair: %d\n", cudaq::launch(cudaq::policy::run<int>{1}, run_pair{},
                                     Pair{{1}, {2}})[0]);
  // CHECK: pair: 12

  printf("small: %d\n", cudaq::launch(cudaq::policy::run<int>{1}, run_small{},
                                      Small{{1, 2, 3, 4, 5}}, char(7))[0]);
  // CHECK: small: 157

  return 0;
}
