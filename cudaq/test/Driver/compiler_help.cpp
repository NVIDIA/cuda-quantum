/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// The default invocation and both help aliases show only the common options.
// RUN: nvq++ --help > %t.help
// RUN: nvq++ -h > %t.short
// RUN: nvq++ > %t.default
// RUN: diff %t.help %t.short
// RUN: diff %t.help %t.default
// RUN: FileCheck %s --check-prefix=COMMON --implicit-check-not=--help-all \
// RUN:   --implicit-check-not=-fkernel-exec-kind < %t.help

// Extended help includes common options but still omits unstable flags.
// RUN: nvq++ --help-all > %t.all
// RUN: FileCheck %s --check-prefixes=COMMON,ALL \
// RUN:   --implicit-check-not=disable-qubit-mapping < %t.all

// COMMON: --target=<target>
// COMMON: -h | --help
// ALL: --help-all
// ALL: --target-option <options>
// ALL: -fkernel-exec-kind=<N>
// ALL: -f[no-]variable-coalesce
// ALL: -MD | -MMD
// ALL: --save-temps
