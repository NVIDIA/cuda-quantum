/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Value initialization that is not supported is diagnosed. It must not abort or
// leave the memory uninitialized.

// Diagnostic verification treats the expected Clang errors as success, so
// cudaq-quake continues Quake AST traversal on the invalid AST. Ignore the
// resulting secondary traversal errors.
// clang-format off
// RUN: cudaq-quake -verify -Xcudaq -Xclang \
// RUN:   -Xcudaq -verify-ignore-unexpected=error %s -o /dev/null
// clang-format on

#include <cudaq.h>

// A vector member is default constructed, which is not possible on the QPU.
struct WithVector {
  std::vector<int> v;
  int x;
};

struct K0 {
  int operator()() __qpu__ {
    // expected-error@* {{initializer of this type is not yet supported}}
    WithVector s{};
    return s.x;
  }
};

// A raw pointer member has no implicit value.
struct WithPointer {
  int *p;
  int x;
};

struct K1 {
  int operator()() __qpu__ {
    // clang-format off
    // expected-error@* {{implicit value initialization of this type is not yet supported}}
    // clang-format on
    WithPointer s{};
    return s.x;
  }
};
