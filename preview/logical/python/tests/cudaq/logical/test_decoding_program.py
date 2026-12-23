# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Programs on several code blocks: layout, Stim export and program bundle."""

from functools import lru_cache
import json

import pytest

import cudaq.logical as cql
from cudaq.logical.architectures import surface
import cudaq_edem as edem

stim = pytest.importorskip("stim", minversion="1.16")
np = pytest.importorskip("numpy")

NOISE = cql.compiler.StandardDepolarizingNoise(
    after_clifford_depolarization=.001,
    before_measure_flip_probability=.002,
    after_reset_flip_probability=.003)


@lru_cache(maxsize=None)
def gadgets(distance):
    recipe = surface.interleaved_nz_definitions(distance)
    prep, sec, readout = map(surface.gadget_contract,
                             (recipe.prepare_zero, recipe.syndrome_extraction,
                              recipe.measure_z_with_syndrome))
    return prep, sec, readout, surface.gadget_contract(
        surface.definitions(distance).transversal_cx)


@lru_cache(maxsize=None)
def two_blocks(distance, layers=6, gate=2):
    """Two patches, each prepared, extracted and read out, with a transversal
    CX from block 0 to block 1 in layer ``gate``."""
    prep, sec, readout, cx = gadgets(distance)
    calls = []
    for layer in range(layers):
        if layer == gate:
            calls.append((cx, (0, 1)))
            continue
        contract = prep if layer == 0 else readout if layer == layers - 1 \
            else sec
        calls += [(contract, (0,)), (contract, (1,))]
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
    arguments = {"noise": NOISE, "depolarizations": depolarizations}
    circuit = stim.Circuit(cql.compiler.emit_stim(calls, **arguments))
    return tuple(calls), arguments, circuit, cql.decoding.program_only(
        calls, **arguments)


def parities(rows, bits):
    return np.stack([bits[:, list(row)].sum(axis=1) % 2 for row in rows],
                    axis=1).astype(bool)


def test_a_chain_is_a_program_on_block_zero():
    prep, sec, readout, _ = gadgets(3)
    contracts = (prep, sec, sec, readout)
    chain = cql.compiler.resolve_chain(contracts)
    program = cql.compiler.resolve_program(contracts)
    assert isinstance(program, cql.compiler.ResolvedProgram)
    assert isinstance(program, cql.compiler.ResolvedChain)
    assert (program.blocks, program.layers) == (1, 4)
    assert program.occurrences == chain.occurrences
    assert [(o.blocks, o.layer) for o in chain.occurrences
           ] == [((0,), layer) for layer in range(4)]
    assert program.observables == chain.observables
    assert program.measurement_count == chain.measurement_count
    assert program.constant_index is None
    paired = [(contract, (0,)) for contract in contracts]
    assert cql.compiler.resolve_program(paired) == program
    assert cql.compiler.emit_stim(paired, noise=NOISE) == \
        cql.compiler.emit_stim(contracts, noise=NOISE)


@pytest.mark.parametrize("distance", [3, 5])
def test_two_block_program_matches_its_circuit(distance):
    calls, _, circuit, plan = two_blocks(distance)
    program = cql.compiler.resolve_program(calls)
    assert (program.blocks, program.layers) == (2, 6)
    assert [(o.blocks, o.layer) for o in program.occurrences] == [((0,), 0),
                                                                  ((1,), 0),
                                                                  ((0,), 1),
                                                                  ((1,), 1),
                                                                  ((0, 1), 2),
                                                                  ((0,), 3),
                                                                  ((1,), 3),
                                                                  ((0,), 4),
                                                                  ((1,), 4),
                                                                  ((0,), 5),
                                                                  ((1,), 5)]
    gate = program.occurrences[4]
    assert gate.measurement_count == 0 and gate.detectors == ()
    # The two patches use disjoint carriers, and the gate acts on both.
    first, second = (
        set(program.occurrences[i].carriers.values()) for i in (0, 1))
    assert not first & second
    assert set(gate.carriers.values()) <= first | second
    assert [index for index, _ in program.observables] == [0, 1]

    # With no noise every detector and observable is deterministic.
    quiet = stim.Circuit(cql.compiler.emit_stim(calls))
    detectors, observables = quiet.compile_detector_sampler(seed=3).sample(
        64, separate_observables=True)
    assert not detectors.any() and not observables.any()
    assert quiet.num_observables == 2

    # The plan's measurement maps reproduce Stim's detectors and observables
    # from raw measurement samples of the noisy circuit.
    assert plan.tasks == () and plan.constant_measurement is None
    assert plan.measurement_count == circuit.num_measurements
    rows = tuple(row for o in plan.occurrences for row in o.detectors)
    assert len(rows) == circuit.num_detectors
    measurements = circuit.compile_sampler(seed=7).sample(2000)
    detectors, observables = circuit.compile_m2d_converter().convert(
        measurements=measurements, separate_observables=True)
    assert detectors.any() and observables.any(axis=0).all()
    assert (parities(rows, measurements) == detectors).all()
    assert (parities(plan.observables, measurements) == observables).all()

    # Occurrences tile the stream and carry their blocks and layers.
    assert [o.gadget for o in plan.occurrences
           ] == [contract.gadget.name for contract, _ in calls]
    counts = [o.measurement_count for o in plan.occurrences]
    assert [o.measurement_offset for o in plan.occurrences
           ] == [sum(counts[:i]) for i in range(len(counts))]
    assert [(o.blocks, o.layer) for o in plan.occurrences
           ] == [(o.blocks, o.layer) for o in program.occurrences]
    assert len(plan.edems) == 4
    for occurrence in plan.occurrences:
        gadget_edem = plan.edems[occurrence.edem]
        assert sum(gadget_edem.detectors) == len(occurrence.detectors)
        assert {len(gadget_edem.inputs),
                len(gadget_edem.outputs)} <= {0, len(occurrence.blocks)}


@pytest.mark.skipif(not hasattr(edem, "Diagram"),
                    reason="this cudaq-edem has no diagram contraction")
@pytest.mark.parametrize("distance", [3, 5])
def test_two_block_edems_compose_to_the_circuits_dem(distance):
    """The gadget EDEMs, wired block by block, contract to Stim's DEM."""
    _, _, circuit, plan = two_blocks(distance)
    diagram, last = edem.Diagram(), {}
    for node, occurrence in enumerate(plan.occurrences):
        gadget_edem = plan.edems[occurrence.edem]
        diagram.add(gadget_edem)
        for bundle, block in enumerate(occurrence.blocks):
            if gadget_edem.inputs:
                diagram.connect(*last.pop(block), node, bundle)
            if gadget_edem.outputs:
                last[block] = (node, bundle)
    assert not last
    reduced, _ = edem.coalesce_dem_columns(
        edem.factorize_dem(edem.project_DEM(diagram.contract())))
    task = cql.decoding.Task.from_dem(
        reduced, (row for o in plan.occurrences for row in o.detectors))
    supports = [[] for _ in task.priors]
    for prefix, rows in (("D", task.checks), ("L", task.observables)):
        for index, row in enumerate(rows):
            for column in row:
                supports[column].append(f"{prefix}{index}")
    found = {
        tuple(sorted(support)): prior
        for support, prior in zip(supports, task.priors)
    }
    assert len(found) == len(supports)
    expected = {}
    for instruction in circuit.detector_error_model().flattened():
        if instruction.type == "error":
            support = tuple(sorted(str(t) for t in instruction.targets_copy()))
            assert support not in expected
            expected[support] = instruction.args_copy()[0]
    assert found == pytest.approx(expected, abs=1e-12, rel=0)


def test_emit_program_writes_the_grid_bundle(tmp_path):
    calls, arguments, _, plan = two_blocks(3)
    written = cql.decoding.emit_program(calls, tmp_path, **arguments)
    assert written.program() == plan.program()
    program = json.loads((tmp_path / "program.json").read_text())
    assert program["schema"] == cql.decoding.PROGRAM_GRID_SCHEMA
    assert (program["layers"], program["blocks"]) == (6, 2)
    assert program["constant_measurement"] is None
    assert program["measurement_count"] == plan.measurement_count
    assert [(o["layer"], o["blocks"]) for o in program["occurrences"]
           ] == [(o.layer, list(o.blocks)) for o in plan.occurrences]
    assert program["observables"] == [list(row) for row in plan.observables]
    assert program["models"] == [f"gadget-{i}.edemb" for i in range(4)]
    for name, gadget_edem in zip(program["models"], plan.edems):
        assert (tmp_path / name).read_bytes() == gadget_edem.to_bytes()
    # Data only: the bundle names no decoder.
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [*program["models"], "program.json"])

    # A single-block chain keeps the earlier form.
    prep, sec, readout, _ = gadgets(3)
    chain = cql.decoding.monolithic((prep, sec, readout)).program()
    assert chain["schema"] == cql.decoding.PROGRAM_SCHEMA
    assert "layers" not in chain and "blocks" not in chain
    assert all(
        "layer" not in o and "blocks" not in o for o in chain["occurrences"])
    # A chain given block by block is a program on one block.
    grid = cql.decoding.program_only([(prep, (0,)), (sec, (0,)),
                                      (readout, (0,))]).program()
    assert (grid["schema"], grid["layers"],
            grid["blocks"]) == (cql.decoding.PROGRAM_GRID_SCHEMA, 3, 1)
    assert [o["detectors"] for o in grid["occurrences"]
           ] == [o["detectors"] for o in chain["occurrences"]]


def test_programs_that_are_refused():
    prep, sec, readout, cx = gadgets(3)
    resolve = cql.compiler.resolve_program
    closed = [(prep, (0,)), (prep, (1,)), (cx, (0, 1)), (readout, (0,)),
              (readout, (1,))]
    assert resolve(closed).layers == 3
    # The gate's ports are bound in the order its blocks are named.
    swapped = resolve([*closed[:2], (cx, (1, 0)), *closed[3:]])
    assert swapped.occurrences[2].blocks == (1, 0)
    assert swapped.occurrences[2].carriers != resolve(
        closed).occurrences[2].carriers
    for calls, message in (
        ([], "GadgetContract"),
        ([(prep.gadget, (0,))], "GadgetContract"),
        ([(prep, ())], "distinct blocks"),
        ([(prep, (0,)), (prep, (1,)), (cx, (0, 0))], "distinct blocks"),
        ([(prep, (-1,))], "distinct blocks"),
        ([(prep, (True,))], "distinct blocks"),
        ([(prep, (0,)), (cx, (0,))], "one block per encoded port"),
        ([(prep, (0, 1))], "one block per encoded port"),
        ([(prep, (0,)), (cx, (0, 1))], "block 1, which is not live"),
        ([(sec, (0,))], "block 0, which is not live"),
        ([(prep, (0,)), (prep, (0,))], "block 0, which is already live"),
        ([(prep, (0,)), (readout, (0,)), (readout, (0,))], "not live"),
        ([(prep, (0,)), (prep, (1,)), (readout, (0,))], "[1] are live"),
    ):
        with pytest.raises((TypeError, ValueError),
                           match=message.replace("[",
                                                 r"\[").replace("]", r"\]")):
            resolve(calls)
    # A block may be prepared again once it has been read out.
    again = resolve([(prep, (0,)), (readout, (0,)), (prep, (0,)),
                     (readout, (0,))])
    assert [o.layer for o in again.occurrences] == [0, 1, 2, 3]
    assert [index for index, _ in again.observables] == [0, 1]

    occurrence = cql.decoding.Occurrence("g", 0, 0, 0, (), 0, (0,))
    plain = cql.decoding.Occurrence("g", 0, 0, 0, ())
    gadget_edem = edem.EDEM()
    with pytest.raises(ValueError, match="names its blocks"):
        cql.decoding.DecodingPlan((gadget_edem,), (occurrence, plain), (), 0,
                                  None, ())
    with pytest.raises(ValueError, match="names its blocks"):
        cql.decoding.DecodingPlan(
            (gadget_edem,),
            (occurrence, cql.decoding.Occurrence("g", 0, 0, 0, (), None,
                                                 (0,))), (), 0, None, ())
