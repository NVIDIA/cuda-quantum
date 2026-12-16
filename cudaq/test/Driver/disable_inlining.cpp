/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Verify that nvq++ forwards --disable-inlining to cudaq-quake, cudaq-opt and
// cudaq-translate when inlining is turned off.

// clang-format off
// RUN: nvq++ -c %s -v -fno-inlining -o %t.o | FileCheck %s --check-prefix=OFF

// -fno-aggressive-inline is the same option.
// RUN: nvq++ -c %s -v -fno-aggressive-inline -o %t.o | FileCheck %s --check-prefix=OFF

// Inlining is on by default, and the last option wins.
// RUN: nvq++ -c %s -v -o %t.o | FileCheck %s --check-prefix=ON
// RUN: nvq++ -c %s -v -fno-inlining -finlining -o %t.o | FileCheck %s --check-prefix=ON
// clang-format on

// OFF: cudaq-quake {{.*}}--disable-inlining
// OFF: cudaq-opt {{.*}}--disable-inlining
// OFF: cudaq-translate {{.*}}--disable-inlining

// ON: cudaq-quake
// ON-NOT: --disable-inlining
// ON: cudaq-translate

#include "cudaq.h"

__qpu__ void kernel() {
  cudaq::qubit q;
  h(q);
}
