# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# [Begin PTSBE_Mid_Circuit]
import cudaq


# Two rounds of a parity check, with the ancilla measured and reset each round.
@cudaq.kernel
def kernel():
    data = cudaq.qvector(2)
    ancilla = cudaq.qubit()
    x(data[0])
    for _ in range(2):
        cx(data[0], ancilla)
        cx(data[1], ancilla)
        mz(ancilla)
        reset(ancilla)
    mz(data)


# Bit flip after `x(data[0])` with probability 0.2.
noise = cudaq.NoiseModel()
noise.add_channel("x", [0], cudaq.BitFlipChannel(0.2))

result = cudaq.ptsbe.sample(kernel,
                            shots_count=10_000,
                            noise_model=noise,
                            explicit_measurements=True)
print(result)
# [End PTSBE_Mid_Circuit]
