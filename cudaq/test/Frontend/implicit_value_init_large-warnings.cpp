/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// An initializer list builds its aggregate on the stack. A large aggregate is
// worth a warning, and is still lowered.

// clang-format off
// RUN: cudaq-quake -verify %s -o /dev/null
// clang-format on

#include <cudaq.h>

struct Big {
  int v[1000];
  double d;
};

struct K0 {
  int operator()() __qpu__ {
    // clang-format off
    // expected-warning@+2 {{initializing an aggregate with more than 512 elements on the stack; consider a smaller aggregate}}
    // clang-format on
    int a[600] = {};
    return a[5];
  }
};

struct K1 {
  int operator()() __qpu__ {
    // clang-format off
    // expected-warning@+2 {{initializing an aggregate with more than 512 elements on the stack; consider a smaller aggregate}}
    // clang-format on
    Big s{};
    return s.v[3];
  }
};

struct K2 {
  int operator()() __qpu__ {
    // No warning: this is small.
    int a[100] = {};
    return a[5];
  }
};
