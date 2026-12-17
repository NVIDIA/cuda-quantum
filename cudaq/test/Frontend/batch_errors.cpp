/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: cudaq-quake --Xcudaq=-ferror-limit=0 -verify %s

#include <cudaq.h>

__qpu__ void experiment(int n) { cudaq::record(n); }
__qpu__ int returning(int n) { return n; }

// The kernel is named at the call, so it is a symbol.
__qpu__ void direct(std::size_t shots) { cudaq::batch(experiment, shots, 1); }

// A lambda that is local to the kernel is a value, not a kernel with a name.
__qpu__ void indirect() {
  auto local = [](int n) {};
  // expected-error@+2{{statement not supported in qpu kernel}}
  // expected-error@+1{{the kernel of cudaq::batch must be a direct reference}}
  cudaq::batch(local, 2, 1);
}

// What a kernel returns is not published.
__qpu__ void discards() {
  // expected-warning@+1{{discards the value that the kernel returns}}
  cudaq::batch(returning, 2, 1);
}
