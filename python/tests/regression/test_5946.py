# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""`cudaq.set_noise` must keep the registered `NoiseModel` alive.

https://github.com/NVIDIA/cuda-quantum/issues/5946

The runtime stores a borrowed pointer to the noise model
(`cudaq::set_noise` -> `QPU::setNoiseModel`), so a model that only lives in a
local scope used to be freed while it was still registered. The next kernel
execution then read freed memory: a segmentation fault, or silently noiseless
sampling. Each case runs in a fresh interpreter so that a regression shows up as
a failing child process rather than as a crashed test session.
"""

import subprocess
import sys
import textwrap

import pytest

# `x` followed by a bit flip with probability 1 always measures 0; with a phase
# flip (or no noise at all) it always measures 1.
PRELUDE = textwrap.dedent("""
    import gc
    import warnings

    import cudaq

    warnings.simplefilter("ignore")
    cudaq.set_target("density-matrix-cpu")

    @cudaq.kernel
    def k():
        q = cudaq.qubit()
        x(q)
        mz(q)

    def bit_flip_model():
        model = cudaq.NoiseModel()
        model.add_all_qubit_channel("x", cudaq.BitFlipChannel(1.0))
        return model

    def phase_flip_model():
        model = cudaq.NoiseModel()
        model.add_all_qubit_channel("x", cudaq.PhaseFlipChannel(1.0))
        return model

    def counts(shots=1000):
        return dict(cudaq.sample(k, shots_count=shots).items())
""")

CASES = {
    # The reproducer from the issue: the model only lives inside `install`.
    "model_in_local_scope":
        """
        def install():
            cudaq.set_noise(bit_flip_model())

        install()
        gc.collect()
        assert counts() == {"0": 1000}, counts()

        cudaq.unset_noise()
        assert counts() == {"1": 1000}, counts()
        """,
    # Registering a second model must not release the first one, and the new
    # model must take effect.
    "model_replaced":
        """
        old = bit_flip_model()
        cudaq.set_noise(old)
        assert counts() == {"0": 1000}, counts()

        new = phase_flip_model()
        cudaq.set_noise(new)
        del old, new
        gc.collect()
        assert counts() == {"1": 1000}, counts()
        assert any(m is not None for m in cudaq._noise_model_refs)
        """,
    # Replacing keeps the previous model alive until `unset_noise` clears it.
    "previous_model_retained_until_unset":
        """
        first = bit_flip_model()
        cudaq.set_noise(first)
        cudaq.set_noise(phase_flip_model())

        assert len(cudaq._noise_model_refs) == 2
        assert any(m is first for m in cudaq._noise_model_refs)

        cudaq.unset_noise()
        assert cudaq._noise_model_refs == []
        assert counts() == {"1": 1000}, counts()
        """,
    # Registering the same object again must not retain it twice.
    "same_model_registered_twice":
        """
        model = bit_flip_model()
        cudaq.set_noise(model)
        cudaq.set_noise(model)
        assert len(cudaq._noise_model_refs) == 1

        cudaq.unset_noise()
        assert cudaq._noise_model_refs == []
        """,
    # A failed registration must leave the working model registered and alive.
    "failed_registration_keeps_state":
        """
        model = bit_flip_model()
        cudaq.set_noise(model)

        try:
            cudaq.set_noise("not a noise model")
        except TypeError:
            pass
        else:
            raise AssertionError("set_noise accepted a non-NoiseModel")

        assert len(cudaq._noise_model_refs) == 1
        assert cudaq._noise_model_refs[0] is model
        assert counts() == {"0": 1000}, counts()

        cudaq.unset_noise()
        assert cudaq._noise_model_refs == []
        assert counts() == {"1": 1000}, counts()
        """,
    # Repeated registration/unregistration must not accumulate stale state.
    "repeated_register_unregister":
        """
        for _ in range(50):
            cudaq.set_noise(bit_flip_model())
            assert len(cudaq._noise_model_refs) == 1
            assert counts(shots=10) == {"0": 10}, counts(shots=10)
            cudaq.unset_noise()
            assert cudaq._noise_model_refs == []

        gc.collect()
        assert counts() == {"1": 1000}, counts()
        """,
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_noise_model_lifetime(case, tmp_path):
    # Kernels need inspectable source, so the child runs from a file.
    child = tmp_path / f"child_{case}.py"
    child.write_text(PRELUDE + textwrap.dedent(CASES[case]))
    result = subprocess.run([sys.executable, "-X", "faulthandler",
                             str(child)],
                            capture_output=True,
                            text=True,
                            timeout=600)
    assert result.returncode == 0, (f"exit code {result.returncode}\n"
                                    f"--- stdout ---\n{result.stdout}\n"
                                    f"--- stderr ---\n{result.stderr}")
