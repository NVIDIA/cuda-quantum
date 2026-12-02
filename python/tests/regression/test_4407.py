# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import cudaq
import pytest


@pytest.fixture(autouse=True)
def run_and_clear_registries():
    yield
    cudaq.__clearKernelRegistries()


# Qubit scoping test from
# https://github.com/NVIDIA/cuda-quantum/issues/4407
def test_issue_4407():

    @cudaq.kernel
    def test_kernel() -> int:
        q = cudaq.qvector(5)
        h(q[0])
        return mz(q[0])

    @cudaq.kernel(output=int)
    def main_kernel():

        a = test_kernel()
        b = test_kernel()
        c = test_kernel()
        _cudaq_result = a + b + c
        cudaq.log_output(_cudaq_result)
        return

    cudaq.run(main_kernel, shots_count=10)
