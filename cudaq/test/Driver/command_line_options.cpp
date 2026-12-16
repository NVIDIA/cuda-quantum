/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Verify that nvq++ records the options that the program must honor at run
// time. The table has (code, value) pairs: 1 is -O, 2 is the quantum
// optimization level and 3 is no inlining.

// clang-format off
// RUN: nvq++ -c %s -v -o %t.o | FileCheck %s --check-prefix=DEFAULT
// RUN: nvq++ -c %s -v -fno-inlining -o %t.o | FileCheck %s --check-prefix=NOINL
// RUN: nvq++ -c %s -v -O2 -o %t.o | FileCheck %s --check-prefix=O2
// RUN: nvq++ -c %s -v -Os -o %t.o | FileCheck %s --check-prefix=OS
// RUN: nvq++ -c %s -v -fno-inlining -O0 -fquantum-opt-level=2 -o %t.o | FileCheck %s --check-prefix=ALL
// clang-format on

// DEFAULT: NVQPP_COMMAND_LINE_OPTIONS=3,0 {{.*}}
// NOINL: NVQPP_COMMAND_LINE_OPTIONS=3,1 {{.*}}
// O2: NVQPP_COMMAND_LINE_OPTIONS=3,0,1,2 {{.*}}
// OS: NVQPP_COMMAND_LINE_OPTIONS=3,0,1,4 {{.*}}
// ALL: NVQPP_COMMAND_LINE_OPTIONS=3,1,1,0,2,2 {{.*}}

#include "cudaq.h"

__qpu__ void kernel() {
  cudaq::qubit q;
  h(q);
}
