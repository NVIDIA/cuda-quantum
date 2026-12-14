/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Verify that nvq++ passes the optimization level to the tool that optimizes
// the LLVM code (cudaq-translate) and to llc. Without a level, they keep their
// own defaults (the translator's level 3 and llc's level 2).

// clang-format off
// RUN: nvq++ -c %s -v -o %t.o | FileCheck %s --check-prefix=DEFAULT
// RUN: nvq++ -c %s -v -O0 -o %t.o | FileCheck %s --check-prefix=O0
// RUN: nvq++ -c %s -v -O1 -o %t.o | FileCheck %s --check-prefix=O1
// RUN: nvq++ -c %s -v -O3 -o %t.o | FileCheck %s --check-prefix=O3
// RUN: nvq++ -c %s -v -Os -o %t.o | FileCheck %s --check-prefix=OS
// RUN: nvq++ -c %s -v -Oz -o %t.o | FileCheck %s --check-prefix=OZ
// clang-format on

#include "cudaq.h"

__qpu__ void kernel() {
  cudaq::qubit q;
  h(q);
}

// clang-format off
// DEFAULT: cudaq-translate
// DEFAULT-NOT: --opt-level
// DEFAULT-NOT: --size-level
// DEFAULT: llc{{[^ ]*}} --relocation-model=pic --filetype=obj -O2

// O0: cudaq-translate {{.*}}--opt-level=0
// O0: llc{{[^ ]*}} --relocation-model=pic --filetype=obj -O0

// O1: cudaq-translate {{.*}}--opt-level=1
// O1: llc{{[^ ]*}} --relocation-model=pic --filetype=obj -O1

// O3: cudaq-translate {{.*}}--opt-level=3
// O3: llc{{[^ ]*}} --relocation-model=pic --filetype=obj -O3

// -Os and -Oz are level 2 with a size level. llc has no size levels.
// OS: cudaq-translate {{.*}}--opt-level=2 --size-level=1
// OS: llc{{[^ ]*}} --relocation-model=pic --filetype=obj -O2

// OZ: cudaq-translate {{.*}}--opt-level=2 --size-level=2
// OZ: llc{{[^ ]*}} --relocation-model=pic --filetype=obj -O2
// clang-format on
