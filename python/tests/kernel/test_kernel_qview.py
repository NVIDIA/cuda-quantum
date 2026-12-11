# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import pytest
import cudaq
from cudaq.kernel_types import KernelTypeError


def test_qview_zero_length():

    @cudaq.kernel(output=list[bool])
    def kernel1(N: int):
        q = cudaq.qvector(N + N)
        qv = q[N:]
        x(qv[0:1])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(kernel1, 2)
    print(counts)
    assert '0010' in counts


def test_qview_non_zero_length():

    @cudaq.kernel(output=list[bool])
    def kernel1(N: int):
        q = cudaq.qvector(N + N)
        qv = q[N:]
        x(qv[0:2])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    counts = cudaq.sample(kernel1, 2)
    print(counts)
    assert '0011' in counts


def test_qview_init_outside_of_kernel():
    # cannot instantiate a qview outside a kernel
    with pytest.raises(KernelTypeError):
        cudaq.qview()
