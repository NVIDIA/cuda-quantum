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

#include <cudaq.h>

struct Large {
  int a;
  int b;
  long c;
  long d;
};

struct Inner {
  int a;
  int b;
};

// With many arguments, the argument registers run out. A struct is passed in
// registers only if all of its registers are free. A direct
// call has a `this` argument, which uses one integer register.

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

struct run_many_large {
  long operator()(int a, int b, int c, int d, int e, Large s, int f) __qpu__ {
    return a + b + c + d + e + f + 1000 * s.a + 100 * s.b + 10 * s.c + s.d;
  }
};

struct run_two_after_4 {
  long operator()(int a, int b, int c, int d, Two s, int e) __qpu__ {
    return a + b + c + d + e + 1000 * s.x + 100 * s.in.a + 10 * s.in.b;
  }
};

struct run_two_after_5 {
  long operator()(int a, int b, int c, int d, int e, Two s, int f) __qpu__ {
    return a + b + c + d + e + f + 1000 * s.x + 100 * s.in.a + 10 * s.in.b;
  }
};

struct run_two_after_6 {
  long operator()(int a, int b, int c, int d, int e, int f, Two s,
                  int g) __qpu__ {
    return a + b + c + d + e + f + g + 1000 * s.x + 100 * s.in.a + 10 * s.in.b;
  }
};

struct run_one_after_5 {
  long operator()(int a, int b, int c, int d, int e, One s, int f) __qpu__ {
    return a + b + c + d + e + f + 100 * s.in.a + 10 * s.in.b;
  }
};

struct run_reals_after_6 {
  double operator()(double a, double b, double c, double d, double e, double f,
                    Reals s, double g) __qpu__ {
    return a + b + c + d + e + f + g + 1000. * s.x + 100. * s.y;
  }
};

struct run_reals_after_7 {
  double operator()(double a, double b, double c, double d, double e, double f,
                    double g, Reals s, double h) __qpu__ {
    return a + b + c + d + e + f + g + h + 1000. * s.x + 100. * s.y;
  }
};

int main() {
  Large s{1, 2, 3, 4};
  printf("many large: %ld\n", run_many_large{}(1, 1, 1, 1, 1, s, 4));
  // CHECK: many large: 1243

  Two t{1, {2, 3}};
  printf("two after 4: %ld\n", run_two_after_4{}(1, 1, 1, 1, t, 5));
  // CHECK: two after 4: 1239

  printf("two after 5: %ld\n", run_two_after_5{}(1, 1, 1, 1, 1, t, 4));
  // CHECK: two after 5: 1239

  printf("two after 6: %ld\n", run_two_after_6{}(1, 1, 1, 1, 1, 1, t, 3));
  // CHECK: two after 6: 1239

  One o{{2, 3}};
  printf("one after 5: %ld\n", run_one_after_5{}(1, 1, 1, 1, 1, o, 4));
  // CHECK: one after 5: 239

  Reals r{1., 2.};
  printf("reals after 6: %.0f\n",
         run_reals_after_6{}(1., 1., 1., 1., 1., 1., r, 3.));
  // CHECK: reals after 6: 1209

  printf("reals after 7: %.0f\n",
         run_reals_after_7{}(1., 1., 1., 1., 1., 1., 1., r, 2.));
  // CHECK: reals after 7: 1209

  return 0;
}
