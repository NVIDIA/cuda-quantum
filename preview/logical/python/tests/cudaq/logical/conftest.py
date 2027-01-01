# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Shared surface-memory fixtures and helpers for tutorial integration tests."""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from cudaq.logical.architecture.geometry import rotated_surface_lattice
from cudaq.logical.architectures import surface

import pytest

import cudaq.logical as cql

EXAMPLES = Path(__file__).resolve().parents[4] / "examples/gadgets"


@pytest.fixture(scope="module")
def run_memory_example(tmp_path_factory):

    def run(name, **parameters):
        parameters.setdefault("shots", 0)
        if name in ("01_surface_memory.py", "03_custom_noise.py",
                    "04_surface_memory_reference.py"):
            parameters.setdefault("output",
                                  tmp_path_factory.mktemp("memory-edem"))
        path = EXAMPLES / name
        namespace = {"__name__": "__main__", "__file__": str(path)}
        lineno = 0
        for cell in path.read_text().split("# %%\n"):
            # Preserve source locations for authoring introspection/tracebacks.
            exec(compile("\n" * lineno + cell, str(path), "exec"), namespace)
            if cell.startswith("# Configure the memory experiment."):
                namespace.update(parameters)
            lineno += cell.count("\n") + 1
        return namespace

    return run


@pytest.fixture(scope="module")
def make_memory():
    """Build ideal-MPP memory directly through the public library APIs."""

    def make(distance=3, rounds=3):
        recipe = surface.definitions(distance)
        prep, sec, readout = map(
            surface.gadget_contract,
            (recipe.prepare_zero, recipe.memory_round, recipe.measure_z))
        profiles = (prep, *((sec,) * (rounds - 1)), readout)
        projections = {
            contract.gadget:
                cql.compiler.project_clifford(cql.compile(contract),
                                              gadget=contract.gadget.name)
            for contract in (prep, sec)
        }
        coordinates = "\n".join(f"QUBIT_COORDS({x}, {y}) {q}"
                                for q, (x, y) in enumerate(recipe.coordinates))

        def depolarizations(probability):
            return {
                index:
                    surface.data_depol(contract, projections[contract.gadget],
                                       probability)
                for index, contract in enumerate(profiles[:-1])
            }

        def to_stim(noise=None, *, data_depolarization=0.0):
            return coordinates + "\n" + cql.compiler.emit_stim(
                profiles,
                noise=noise,
                depolarizations=depolarizations(data_depolarization))

        return SimpleNamespace(profiles=profiles,
                               coordinates=recipe.coordinates,
                               extraction_entries=tuple(
                                   (p[0].before, p[0].carriers)
                                   for p in depolarizations(0).values()),
                               depolarizations=depolarizations,
                               to_stim=to_stim)

    return make


def _surface_memory_reference(stim, distance, rounds, probability):
    code = cql.codes.Surface[distance]
    lattice = rotated_surface_lattice(distance)
    checks = [("X", i, support) for i, support in enumerate(code.hx)
             ] + [("Z", i, support) for i, support in enumerate(code.hz)]
    lines = [
        f"QUBIT_COORDS({x}, {y}) {i}"
        for i, (x, y) in enumerate(lattice.coordinates)
    ]
    lines.append("R " + " ".join(map(str, range(code.n))))
    previous, detectors, measured = {}, [], 0
    for round_index in range(rounds):
        if probability:
            lines.append(f"DEPOLARIZE1({probability}) " +
                         " ".join(map(str, range(code.n))))
        current = {}
        for basis, i, support in checks:
            lines.append("MPP " + "*".join(f"{basis}{q}" for q in support))
            current[basis, i] = measured
            measured += 1
        if round_index == 0:
            detectors.extend((current["Z", i],) for i in range(len(code.hz)))
        else:
            detectors.extend((previous[basis, i], current[basis, i])
                             for basis, i, _ in checks)
        previous = current
    lines.append("MPP " + "*".join(f"Z{q}" for q in code.lz[0]))
    measured += 1
    for row in detectors:
        lines.append("DETECTOR " + " ".join(f"rec[{r-measured}]" for r in row))
    lines.append("OBSERVABLE_INCLUDE(0) rec[-1]")
    return stim.Circuit("\n".join(lines))


@pytest.fixture(scope="module")
def surface_memory_reference():
    return _surface_memory_reference


@lru_cache(maxsize=None)
def _surface_program(layers, gate=None, distance=3):
    recipe = surface.interleaved_nz_definitions(distance)
    prep, sec, readout = map(surface.gadget_contract,
                             (recipe.prepare_zero, recipe.syndrome_extraction,
                              recipe.measure_z_with_syndrome))
    cx = surface.gadget_contract(surface.definitions(distance).transversal_cx)
    blocks = ((0,), (1,)) if gate is not None else ((0,),)
    calls = []
    for layer in range(layers):
        if layer == gate:
            calls.append((cx, (0, 1)))
            continue
        contract = prep if layer == 0 else readout if layer == layers - 1 \
            else sec
        calls += [(contract, block) for block in blocks]
    depolarizations = {
        index:
            surface.data_depol(
                contract,
                cql.compiler.project_clifford(cql.compile(contract),
                                              gadget=contract.gadget.name),
                .004)
        for index, (contract, _) in enumerate(calls)
        if contract is not cx
    }
    noise = cql.compiler.StandardDepolarizingNoise(
        after_clifford_depolarization=.001,
        before_measure_flip_probability=.002,
        after_reset_flip_probability=.003)
    arguments = {"noise": noise, "depolarizations": depolarizations}
    plan = cql.decoding.program_only(calls, **arguments)
    return tuple(calls), arguments, plan, cql.decoding.ProgramDem.of(plan)


@pytest.fixture(scope="session")
def surface_program():
    """Closed surface-code programs for the decoding tests.

    ``surface_program(layers, gate=None, distance=3)`` is a patch that is
    prepared, extracted and read out, or two such patches with a
    transversal CX in layer ``gate``, under circuit noise with data
    depolarization. Returns ``(calls, arguments, plan, program_dem)``: the
    calls and noise arguments of ``decoding.program_only``, its plan, and
    the DEM of the whole program contracted in one piece. Programs are
    built once per session.
    """
    return _surface_program
