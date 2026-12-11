# ============================================================================ #
# Copyright (c) 2025 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# RUN: PYTHONPATH=../../ python3 %s --cudaq-full-stack-trace 2> %t; cat %t | FileCheck %s -check-prefix=FAIL

import cudaq

cudaq.parse_args()


@cudaq.kernel(output=int)
def simple(numQubits: int):
    qubits = cudaq.qvector(numQubits)
    _cudaq_result = 1
    cudaq.log_output(_cudaq_result)
    return


cudaq.run(simple, [2])

# FAIL: Invalid runtime argument type.
