# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# [Begin PTSBE_General_Noise]
import cudaq


@cudaq.kernel
def kernel():
    q = cudaq.qvector(2)
    x(q[0])
    cx(q[0], q[1])
    mz(q)


# Amplitude damping after `x(q[0])`: the qubit decays to 0 with probability 0.2.
noise = cudaq.NoiseModel()
noise.add_channel("x", [0], cudaq.AmplitudeDampingChannel(0.2))

result = cudaq.ptsbe.sample(kernel, shots_count=10_000, noise_model=noise)
print(result)
# [End PTSBE_General_Noise]
