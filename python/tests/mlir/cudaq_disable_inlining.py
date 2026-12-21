# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# Verify that `--cudaq-disable-inlining` on the command line keeps the calls
# between kernels, and that they are inlined without it.

# RUN: PYTHONPATH=../../ python3 %s --cudaq-disable-inlining | FileCheck %s -check-prefix=KEPT
# RUN: PYTHONPATH=../../ python3 %s | FileCheck %s -check-prefix=INLINED

import cudaq

cudaq.parse_args()


@cudaq.kernel
def callee(q: cudaq.qubit):
    x(q)


@cudaq.kernel
def caller():
    q = cudaq.qubit()
    callee(q)
    mz(q)


print("inlining enabled:", cudaq.is_inlining_enabled())
qir = cudaq.translate(caller, format="qir")
print("callee kept:", "define void @__nvqpp__mlirgen__callee" in qir)

# KEPT: inlining enabled: False
# KEPT: callee kept: True

# INLINED: inlining enabled: True
# INLINED: callee kept: False
