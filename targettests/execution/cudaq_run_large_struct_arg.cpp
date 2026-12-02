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

// A struct larger than 16 bytes is passed in memory on x86_64 and by reference
// on aarch64. Every member must reach the kernel intact with the `run` policy.

struct Large {
  int a;
  int b;
  long c;
  long d;
};

struct run_large : cudaq::EntryPoint<long> {
  void operator()(Large s) __qpu__ {
    long result = 1000 * s.a + 100 * s.b + 10 * s.c + s.d;
    log_output(result);
  }
};

// The result is returned through a hidden argument.
struct run_large_vector : cudaq::EntryPoint<std::vector<long>> {
  void operator()(Large s) __qpu__ {
    std::vector<long> result = {s.a, s.d};
    log_output(result);
  }
};

struct Inner {
  int a;
  int b;
};

struct LargeNested {
  long x;
  Inner in;
  long y;
};

struct run_large_nested : cudaq::EntryPoint<long> {
  void operator()(LargeNested s) __qpu__ {
    long result = 1000 * s.x + 100 * s.in.a + 10 * s.in.b + s.y;
    log_output(result);
  }
};

// With many arguments, the argument registers run out. A struct is passed in
// registers only if all of its registers are free. The entry point of
// the `run` policy has no `this` argument. x86_64 has 6 integer and 8
// floating-point argument registers. aarch64 has 8 of each.

// A struct passed in two integer registers.
struct Two {
  long x;
  Inner in;
};

// A struct passed in one integer register.
struct One {
  Inner in;
};

// A struct passed in two floating-point registers.
struct Reals {
  double x;
  double y;
};

// A struct of 4 doubles. On aarch64 it is passed in four floating-point
// registers. On x86_64 it is larger than 16 bytes and passed in memory.
struct Quad {
  Reals lo;
  Reals hi;
};

struct run_many_large : cudaq::EntryPoint<long> {
  void operator()(int a, int b, int c, int d, int e, Large s, int f) __qpu__ {
    long result =
        a + b + c + d + e + f + 1000 * s.a + 100 * s.b + 10 * s.c + s.d;
    log_output(result);
  }
};

struct run_two_after_4 : cudaq::EntryPoint<long> {
  void operator()(int a, int b, int c, int d, Two s, int e) __qpu__ {
    long result = a + b + c + d + e + 1000 * s.x + 100 * s.in.a + 10 * s.in.b;
    log_output(result);
  }
};

struct run_two_after_5 : cudaq::EntryPoint<long> {
  void operator()(int a, int b, int c, int d, int e, Two s, int f) __qpu__ {
    long result =
        a + b + c + d + e + f + 1000 * s.x + 100 * s.in.a + 10 * s.in.b;
    log_output(result);
  }
};

struct run_two_after_6 : cudaq::EntryPoint<long> {
  void operator()(int a, int b, int c, int d, int e, int f, Two s,
                  int g) __qpu__ {
    long result =
        a + b + c + d + e + f + g + 1000 * s.x + 100 * s.in.a + 10 * s.in.b;
    log_output(result);
  }
};

// The pointer to the struct is passed on the stack on aarch64.
struct run_large_after_8 : cudaq::EntryPoint<long> {
  void operator()(int a, int b, int c, int d, int e, int f, int g, int h,
                  Large s, int i) __qpu__ {
    long result = a + b + c + d + e + f + g + h + i + 1000 * s.a + 100 * s.b +
                  10 * s.c + s.d;
    log_output(result);
  }
};

// Fills the last two integer registers on aarch64.
struct run_two_after_6_fill : cudaq::EntryPoint<long> {
  void operator()(int a, int b, int c, int d, int e, int f, Two s) __qpu__ {
    long result =
        a + b + c + d + e + f + 1000 * s.x + 100 * s.in.a + 10 * s.in.b;
    log_output(result);
  }
};

// Only one integer register is free on aarch64, so the struct is passed on the
// stack.
struct run_two_after_7 : cudaq::EntryPoint<long> {
  void operator()(int a, int b, int c, int d, int e, int f, int g, Two s,
                  int h) __qpu__ {
    long result =
        a + b + c + d + e + f + g + h + 1000 * s.x + 100 * s.in.a + 10 * s.in.b;
    log_output(result);
  }
};

struct run_one_after_8 : cudaq::EntryPoint<long> {
  void operator()(int a, int b, int c, int d, int e, int f, int g, int h, One s,
                  int i) __qpu__ {
    long result =
        a + b + c + d + e + f + g + h + i + 100 * s.in.a + 10 * s.in.b;
    log_output(result);
  }
};

struct run_one_after_5 : cudaq::EntryPoint<long> {
  void operator()(int a, int b, int c, int d, int e, One s, int f) __qpu__ {
    long result = a + b + c + d + e + f + 100 * s.in.a + 10 * s.in.b;
    log_output(result);
  }
};

struct run_reals_after_6 : cudaq::EntryPoint<double> {
  void operator()(double a, double b, double c, double d, double e, double f,
                  Reals s, double g) __qpu__ {
    double result = a + b + c + d + e + f + g + 1000. * s.x + 100. * s.y;
    log_output(result);
  }
};

struct run_reals_after_7 : cudaq::EntryPoint<double> {
  void operator()(double a, double b, double c, double d, double e, double f,
                  double g, Reals s, double h) __qpu__ {
    double result = a + b + c + d + e + f + g + h + 1000. * s.x + 100. * s.y;
    log_output(result);
  }
};

// Fills the last four floating-point registers on aarch64.
struct run_quad_after_4 : cudaq::EntryPoint<double> {
  void operator()(double a, double b, double c, double d, Quad s,
                  double e) __qpu__ {
    double result = a + b + c + d + e + 1000. * s.lo.x + 100. * s.lo.y +
                    10. * s.hi.x + s.hi.y;
    log_output(result);
  }
};

// Only three floating-point registers are free on aarch64, so the struct is
// passed on the stack.
struct run_quad_after_5 : cudaq::EntryPoint<double> {
  void operator()(double a, double b, double c, double d, double e, Quad s,
                  double f) __qpu__ {
    double result = a + b + c + d + e + f + 1000. * s.lo.x + 100. * s.lo.y +
                    10. * s.hi.x + s.hi.y;
    log_output(result);
  }
};

int main() {
  Large s{1, 2, 3, 4};
  printf("large: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_large{}, s)[0]);
  // CHECK: large: 1234

  auto v = cudaq::launch(cudaq::policy::run<std::vector<long>>{1},
                         run_large_vector{}, s)[0];
  printf("large vector: %ld %ld\n", v[0], v[1]);
  // CHECK: large vector: 1 4

  printf("large nested: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_large_nested{},
                       LargeNested{1, {2, 3}, 4})[0]);
  // CHECK: large nested: 1234

  printf("many large: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_many_large{}, 1, 1, 1,
                       1, 1, s, 4)[0]);
  // CHECK: many large: 1243

  Two t{1, {2, 3}};
  printf("two after 4: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_two_after_4{}, 1, 1, 1,
                       1, t, 5)[0]);
  // CHECK: two after 4: 1239

  printf("two after 5: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_two_after_5{}, 1, 1, 1,
                       1, 1, t, 4)[0]);
  // CHECK: two after 5: 1239

  printf("two after 6: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_two_after_6{}, 1, 1, 1,
                       1, 1, 1, t, 3)[0]);
  // CHECK: two after 6: 1239

  One o{{2, 3}};
  printf("one after 5: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_one_after_5{}, 1, 1, 1,
                       1, 1, o, 4)[0]);
  // CHECK: one after 5: 239

  Reals r{1., 2.};
  printf("reals after 6: %.0f\n",
         cudaq::launch(cudaq::policy::run<double>{1}, run_reals_after_6{}, 1.,
                       1., 1., 1., 1., 1., r, 3.)[0]);
  // CHECK: reals after 6: 1209

  printf("reals after 7: %.0f\n",
         cudaq::launch(cudaq::policy::run<double>{1}, run_reals_after_7{}, 1.,
                       1., 1., 1., 1., 1., 1., r, 2.)[0]);
  // CHECK: reals after 7: 1209

  printf("large after 8: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_large_after_8{}, 1, 1,
                       1, 1, 1, 1, 1, 1, s, 1)[0]);
  // CHECK: large after 8: 1243

  printf("two after 6 fill: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_two_after_6_fill{}, 1,
                       1, 1, 1, 1, 4, t)[0]);
  // CHECK: two after 6 fill: 1239

  printf("two after 7: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_two_after_7{}, 1, 1, 1,
                       1, 1, 1, 1, t, 2)[0]);
  // CHECK: two after 7: 1239

  printf("one after 8: %ld\n",
         cudaq::launch(cudaq::policy::run<long>{1}, run_one_after_8{}, 1, 1, 1,
                       1, 1, 1, 1, 1, o, 1)[0]);
  // CHECK: one after 8: 239

  Quad q{{1., 2.}, {3., 4.}};
  printf("quad after 4: %.0f\n",
         cudaq::launch(cudaq::policy::run<double>{1}, run_quad_after_4{}, 1.,
                       1., 1., 1., q, 5.)[0]);
  // CHECK: quad after 4: 1243

  printf("quad after 5: %.0f\n",
         cudaq::launch(cudaq::policy::run<double>{1}, run_quad_after_5{}, 1.,
                       1., 1., 1., 1., q, 4.)[0]);
  // CHECK: quad after 5: 1243

  return 0;
}
