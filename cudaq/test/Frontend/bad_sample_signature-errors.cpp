/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: cudaq-quake %s -verify

#include <cudaq.h>

struct bad {
  int operator()(int i) __qpu__ {
    cudaq::qvector q(i);
    h(q);
    mz(q);
    return i;
  }
};

// The candidates: the kernel overloads of `sample` (including those of a
// kernel that declares its output) and the broadcast forms.
// expected-note@* 18 {{}}

int main() {
  // expected-error@+1{{no matching function for call to}}
  cudaq::sample(bad{}, 5);
}
