# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Exercise the standalone decoded memory with the CUDA-Q QEC runtime."""

import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import cudaq
import pytest


@pytest.mark.parametrize("target", ["stim", "quantinuum"])
def test_memory_corrects_a_terminal_data_fault(target):
    """Replay the same fault with and without the model's logical correction.

    The prepared logical zero reads as one with the flip prediction suppressed.
    Enabling that prediction must restore zero in the bit returned by the kernel.
    """
    pytest.importorskip("cudaq_qec")
    # Quantinuum emulation selects its simulator when CUDA-Q is imported.
    # Start Python with Stim so the injected measurement noise is applied.
    subprocess.run([sys.executable, __file__, target],
                   env={
                       **os.environ, "CUDAQ_DEFAULT_SIMULATOR": "stim"
                   },
                   check=True)


def _check_terminal_data_fault(target):
    import cudaq_qec as qec

    examples = Path(__file__).resolve().parents[4] / "examples" / "standalone"
    sys.path.insert(0, str(examples))
    memory = import_module("09_realtime_surface_memory")
    if target == "quantinuum":
        cudaq.set_target(target, emulate=True, machine="Helios-1SC")
    else:
        cudaq.set_target(target)
    try:
        build, profiles = memory.compile_memory(3, 4)
        # Carrier 0 belongs to the selected logical-Z representative. A
        # readout flip there changes its raw parity and fires a final detector.
        noise = cudaq.NoiseModel()
        noise.add_channel("mz", [0], cudaq.XError(.999999))
        for correct in (False, True):
            session_id, = build.decoder_sessions.values()
            config = memory.decoder_config(profiles,
                                           .001,
                                           session_id=session_id)
            if not correct:
                # Retain the detectors and fault probabilities but suppress
                # the logical flip prediction for each error mechanism.
                decoder, = config.decoders
                decoder.O_sparse = qec.d_sparse([[]])
                config.decoders = [decoder]
            try:
                assert qec.configure_decoders(config) == 0
                cudaq.set_random_seed(42)
                bits = cudaq.run(build, shots_count=32, noise_model=noise)
                assert bits == [not correct] * 32
            finally:
                qec.finalize_decoders()
    finally:
        cudaq.reset_target()


def test_noisy_stim_memory(monkeypatch):
    pytest.importorskip("cudaq_qec")
    examples = Path(__file__).resolve().parents[4] / "examples" / "standalone"
    monkeypatch.syspath_prepend(str(examples))
    memory = import_module("09_realtime_surface_memory")
    try:
        args = memory.parse_args([
            "--target", "stim", "--distance", "3", "--rounds", "4", "--shots",
            "200", "--seed", "42"
        ])
        # CUDA-Q QEC's realtime memory demo allows one residual failure per 50 shots.
        assert memory.run(args) <= args.shots // 50
    finally:
        cudaq.reset_target()


@pytest.mark.parametrize("distance", [3, 5])
def test_noiseless_quantinuum_emulation(distance):
    pytest.importorskip("cudaq_qec")
    example = (Path(__file__).resolve().parents[4] / "examples" / "standalone" /
               "09_realtime_surface_memory.py")
    result = subprocess.run([
        sys.executable,
        str(example), "--target", "quantinuum", "--emulate", "--distance",
        str(distance), "--rounds",
        str(distance), "--shots", "100"
    ],
                            env={
                                **os.environ, "CUDAQ_DEFAULT_SIMULATOR": "stim"
                            },
                            capture_output=True,
                            text=True,
                            check=True)
    assert f"Logical Z failures: 0/100 (d={distance}, rounds={distance})" in result.stdout


def test_two_memories_have_independent_decoders(monkeypatch):
    """The same surface measurement circuit can drive two different models."""
    import cudaq.logical as cql
    from cudaq.logical.architectures import surface

    qec = pytest.importorskip("cudaq_qec")
    examples = Path(__file__).resolve().parents[4] / "examples" / "standalone"
    monkeypatch.syspath_prepend(str(examples))
    memory = import_module("09_realtime_surface_memory")
    names = ("left", "right/0")
    recipes = [
        surface.interleaved_nz_definitions(3, decoder=cql.qec.DecoderSpec(name))
        for name in names
    ]
    code = recipes[0].code
    protocol = cql.compiler.ProtocolBuilder("two_memories",
                                            signature=(),
                                            results=(bool, bool))
    patches = [
        protocol.call(recipe.prepare_zero,
                      protocol.allocate_patch(code, region="compute"))
        for recipe in recipes
    ]
    bits = [
        protocol.call(recipe.measure_z_with_syndrome, patch)
        for recipe, patch in zip(recipes, patches)
    ]
    encoded = protocol.finish(*bits)
    builder = cql.devices.DeviceBuilder("two_blocks", source_module=None)
    architecture = cql.devices.QECArchitecture("surface",
                                               code.default_encoding,
                                               link_roots=())
    region = builder.qec.bind(builder.logical.add_compute(capacity=2),
                              architecture=architecture)
    builder.physical.bind(
        region,
        to=builder.physical.add_qubits(
            2 * code.block.size,
            native_actions=cql.architecture.physical_actions.clifford_set(),
            native_instruments=(cql.architecture.physical_instruments.MZ,)))
    physical = cql.compile(encoded,
                           device=builder.build(),
                           pipeline=cql.compiler.pipelines.physical())
    ids = physical.decoder_sessions
    assert set(ids) == set(names) and len(set(ids.values())) == 2

    models = []
    for name, recipe in zip(names, recipes):
        contracts = tuple(
            surface.gadget_contract(g)
            for g in (recipe.prepare_zero, recipe.measure_z_with_syndrome))
        model, = memory.decoder_config(contracts, .001,
                                       session_id=ids[name]).decoders
        if name == names[1]:
            model.O_sparse = qec.d_sparse([[]])
        models.append(model)
    configuration = qec.multi_decoder_config()
    configuration.decoders = models
    try:
        cudaq.set_target("stim")
        noise = cudaq.NoiseModel()
        for carrier in (0, code.block.size):
            noise.add_channel("mz", [carrier], cudaq.XError(.999999))
        cudaq.set_random_seed(42)
        assert qec.configure_decoders(configuration) == 0
        assert cudaq.run(physical, shots_count=16,
                         noise_model=noise) == [[False, True]] * 16
    finally:
        qec.finalize_decoders()
        cudaq.reset_target()


if __name__ == "__main__":
    _check_terminal_data_fault(sys.argv[1])
