# ============================================================================ #
# Copyright (c) 2025 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import cudaq
import numpy as np
import pytest


# bool <-> int32
def testBoolInt32():

    @cudaq.kernel(output=np.int32)
    def kernelBoolInt32():
        _cudaq_result = True
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelBoolInt32, shots_count=1) == [1]

    @cudaq.kernel(output=bool)
    def kernelInt32Bool(i: np.int32):
        _cudaq_result = i
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelInt32Bool, -1, shots_count=1) == [True]


# bool <-> int64
def testBoolInt64():

    @cudaq.kernel(output=int)
    def kernelBoolInt64():
        _cudaq_result = True
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelBoolInt64, shots_count=1) == [1]

    @cudaq.kernel(output=bool)
    def kernelInt64Bool():
        _cudaq_result = -1
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelInt64Bool, shots_count=1) == [True]


# bool <-> float32
def testBoolFloat32():

    @cudaq.kernel(output=np.float32)
    def kernelBoolFloat64():
        _cudaq_result = True
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelBoolFloat64, shots_count=1) == [1.0]

    @cudaq.kernel(output=bool)
    def kernelFloat32Bool(f: np.float32):
        _cudaq_result = 1.2
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelFloat32Bool, -1.2, shots_count=1) == [True]


# bool <-> float64
def testBoolFloat64():

    @cudaq.kernel(output=float)
    def kernelBoolFloat64():
        _cudaq_result = True
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelBoolFloat64, shots_count=1) == [1.0]

    @cudaq.kernel(output=bool)
    def kernelFloat64Bool():
        _cudaq_result = 1.2
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelFloat64Bool, shots_count=1) == [True]


# int32 <-> int64
def testInt32Int64():

    @cudaq.kernel(output=int)
    def kernelInt32Int64(i: np.int32):
        _cudaq_result = i
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelInt32Int64, -2, shots_count=1) == [-2]

    @cudaq.kernel(output=np.int32)
    def kernelInt64Int32():
        _cudaq_result = -2
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelInt64Int32, shots_count=1) == [-2]


# int32 <-> float32
def testInt32Float32():

    @cudaq.kernel(output=np.float32)
    def kernelInt32Float32(i: np.int32):
        _cudaq_result = i
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelInt32Float32, -2, shots_count=1) == [-2.0]

    @cudaq.kernel(output=np.int32)
    def kernelFloat32Int32(f: np.float32):
        _cudaq_result = f
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelFloat32Int32, -1.2, shots_count=1) == [-1]


# int32 <-> float64
def testInt32Float64():

    @cudaq.kernel(output=float)
    def kernelInt32Float64(i: np.int32):
        _cudaq_result = -2
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelInt32Float64, -2, shots_count=1) == [-2.0]

    @cudaq.kernel(output=np.int32)
    def kernelFloat64Int32():
        _cudaq_result = -1.2
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelFloat64Int32, shots_count=1) == [-1]


# int64 <-> float32
def testInt64Float32():

    @cudaq.kernel(output=np.float32)
    def kernelInt64Float32():
        _cudaq_result = -3
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelInt64Float32, shots_count=1) == [-3]

    @cudaq.kernel(output=int)
    def kernelFloat32Int64(f: np.float32):
        _cudaq_result = f
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelFloat32Int64, -2.3, shots_count=1) == [-2]


# int64 <-> float64
def testInt64Float64():

    @cudaq.kernel(output=float)
    def kernelInt64Float64():
        _cudaq_result = -2
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelInt64Float64, shots_count=1) == [-2.0]

    @cudaq.kernel(output=int)
    def kernelFloat64Int64():
        _cudaq_result = -1.2
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelFloat64Int64, shots_count=1) == [-1]


# float32 <-> float64
def testFloat32Float64():

    @cudaq.kernel(output=float)
    def kernelFloat32Float64(f: np.float32):
        _cudaq_result = f
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelFloat32Float64, -2.0, shots_count=1) == [-2.0]

    @cudaq.kernel(output=np.float32)
    def kernelFloat64Float32(f: float):
        _cudaq_result = f
        cudaq.log_output(_cudaq_result)
        return

    assert cudaq.run(kernelFloat64Float32, -2.0, shots_count=1) == [-2.0]


def test_multiplication():

    @cudaq.kernel(output=float)
    def mult_check(angle: float):
        M_PI = 3.1415926536
        phase = 2 * M_PI * angle
        _cudaq_result = phase
        cudaq.log_output(_cudaq_result)
        return

    result = cudaq.run(mult_check, 0.1, shots_count=1)
    assert result[0] == pytest.approx(0.6283185307179586)
