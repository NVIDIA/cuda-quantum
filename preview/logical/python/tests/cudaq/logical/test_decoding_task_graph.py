# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Check emitted decoding plans against the Stim circuit of the same chain."""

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
def memory(distance, rounds):
    recipe = surface.interleaved_nz_definitions(distance)
    prep, sec, readout = map(surface.gadget_contract,
                             (recipe.prepare_zero, recipe.syndrome_extraction,
                              recipe.measure_z_with_syndrome))
    contracts = (prep, *((sec,) * (rounds - 2)), readout)
    depolarizations = {
        index:
            surface.data_depol(
                contract,
                cql.compiler.project_clifford(cql.compile(contract),
                                              gadget=contract.gadget.name),
                .004) for index, contract in enumerate(contracts)
    }
    arguments = {"noise": NOISE, "depolarizations": depolarizations}
    circuit = stim.Circuit(cql.compiler.emit_stim(contracts, **arguments))
    return contracts, arguments, circuit, cql.decoding.monolithic(
        contracts, **arguments)


def parities(rows, bits):
    return np.stack([bits[:, list(row)].sum(axis=1) % 2 for row in rows],
                    axis=1).astype(bool)


def circuit_errors(circuit):
    errors = {}
    for instruction in circuit.detector_error_model().flattened():
        if instruction.type == "error":
            support = tuple(sorted(str(t) for t in instruction.targets_copy()))
            assert support not in errors
            errors[support] = instruction.args_copy()[0]
    return errors


def task_errors(task):
    supports = [[] for _ in task.priors]
    for prefix, rows in (("D", task.checks), ("L", task.observables)):
        for index, row in enumerate(rows):
            for column in row:
                supports[column].append(f"{prefix}{index}")
    errors = {tuple(sorted(support)): 0.0 for support in supports}
    assert len(errors) == len(supports)
    for support, probability in zip(supports, task.priors):
        errors[tuple(sorted(support))] = probability
    return errors


@pytest.mark.parametrize("distance, rounds", [(3, 2), (3, 4), (5, 3)])
def test_monolithic_plan_matches_stim_circuit(distance, rounds):
    contracts, _, circuit, plan = memory(distance, rounds)
    task, = plan.tasks
    assert plan.constant_measurement is None
    assert plan.measurement_count == circuit.num_measurements
    assert task.measurement_count <= plan.measurement_count
    assert len(task.checks) == circuit.num_detectors
    assert len(plan.observables) == circuit.num_observables == 1

    # The measurement maps reproduce Stim's detectors and observables from
    # raw measurement samples of the noisy circuit.
    measurements = circuit.compile_sampler(seed=7).sample(2000)
    detectors, observables = circuit.compile_m2d_converter().convert(
        measurements=measurements, separate_observables=True)
    assert detectors.any()
    assert (parities(task.detectors, measurements) == detectors).all()
    assert (parities(plan.observables, measurements) == observables).all()

    # The fault columns reproduce the circuit's detector error gadget_edem.
    assert task_errors(task) == pytest.approx(circuit_errors(circuit),
                                              abs=1e-12,
                                              rel=0)

    # Occurrences tile the stream and own their detectors in EDEM order.
    assert [o.gadget for o in plan.occurrences
           ] == [contract.gadget.name for contract in contracts]
    offsets = [o.measurement_offset for o in plan.occurrences]
    counts = [o.measurement_count for o in plan.occurrences]
    assert offsets == [sum(counts[:i]) for i in range(len(counts))]
    assert sum(counts) == plan.measurement_count
    assert tuple(
        row for o in plan.occurrences for row in o.detectors) == task.detectors
    assert len(plan.edems) == (3 if rounds > 2 else 2)


def test_qec_config_encodes_task_matrices():
    task = cql.decoding.Task(detectors=((0, 1), (1, 2), ()),
                             checks=((0,), (0, 1), (1,)),
                             observables=((1,),),
                             priors=(.25, .125))
    plan = cql.decoding.DecodingPlan(edems=(),
                                     occurrences=(),
                                     observables=((2,),),
                                     measurement_count=3,
                                     constant_measurement=None,
                                     tasks=(task,))
    assert task.measurement_count == 3
    assert cql.decoding.to_qec_config(
        plan,
        decoder="pymatching",
        decoder_args={"merge_strategy": "smallest_weight"}) == """\
decoders:
  - id: 0
    block_size: 2
    syndrome_size: 3
    H_sparse: [0, -1, 0, 1, -1, 1, -1]
    O_sparse: [1, -1]
    D_sparse: [0, 1, -1, 1, 2, -1, -1]
    task_graph:
      type: single_window
      inner_type: "pymatching"
    decoder_custom_args:
      error_rate_vec: [0.25, 0.125]
      merge_strategy: "smallest_weight"
"""
    with pytest.raises(ValueError, match="single-task"):
        cql.decoding.to_qec_config(cql.decoding.DecodingPlan(
            (), (), ((2,),), 3, None, (task, task)),
                                   decoder="pymatching")
    with pytest.raises(ValueError, match="missing measurement"):
        cql.decoding.DecodingPlan((), (), ((3,),), 3, None, (task,))
    with pytest.raises(ValueError, match="missing fault column"):
        cql.decoding.Task(((0,),), ((2,),), (), (.5, .5))
    with pytest.raises(ValueError, match="per detector"):
        cql.decoding.Task(((0,),), (), (), ())


def test_bundle_regenerates_the_decoder_problem(tmp_path):
    contracts, arguments, _, expected = memory(3, 4)
    plan = cql.decoding.emit_task_graph(contracts,
                                        tmp_path,
                                        decoder="single_error_lut",
                                        **arguments)
    assert (plan.tasks, plan.occurrences) == (expected.tasks,
                                              expected.occurrences)
    assert [gadget_edem.to_bytes() for gadget_edem in plan.edems
           ] == [gadget_edem.to_bytes() for gadget_edem in expected.edems]

    program = json.loads((tmp_path / "program.json").read_text())
    assert program["schema"] == cql.decoding.PROGRAM_SCHEMA
    assert program == json.loads(json.dumps(plan.program()))
    edems = [
        edem.EDEM.from_bytes((tmp_path / name).read_bytes())
        for name in program["models"]
    ]
    occurrences = program["occurrences"]
    assert [o["model"] for o in occurrences] == [0, 1, 1, 2]
    reduced, mapping = edem.coalesce_dem_columns(
        edem.factorize_dem(
            edem.project_DEM(
                edem.compose_chain([edems[o["model"]] for o in occurrences]))))
    assert json.loads(
        (tmp_path /
         "column-map.json").read_text())["column_map"] == list(mapping)
    assert plan.column_map == tuple(mapping)
    first, second = (list(plan.mechanisms(i)) for i in (1, 2))
    assert first and len(first) == len(second)
    assert set(first).isdisjoint(second)
    assert any(ref.group is not None for ref in first)
    assert [r.indicator for r in first] == [r.indicator for r in second]
    for model, tables in zip(plan.edems, program["fault_sources"]):
        for port, table in zip(model.faults, tables, strict=True):
            assert len(table["faults"]) == port.size
            assert len({source["id"] for source in table["faults"]
                       }) == port.size
            assert all(
                s["insertions"] or s["record_flips"] for s in table["faults"])
    task = cql.decoding.Task.from_dem(
        reduced, (tuple(row) for o in occurrences for row in o["detectors"]))
    assert (task,) == plan.tasks

    # The configuration holds the same matrices in CUDA-Q QEC's row encoding.
    fields = dict(line.strip().split(": ", 1)
                  for line in (tmp_path /
                               "decoders.yaml").read_text().splitlines()
                  if ": " in line)

    def rows(key):
        result, row = [], []
        for value in json.loads(fields[key]):
            if value == -1:
                result.append(tuple(row))
                row = []
            else:
                row.append(value)
        assert not row
        return tuple(result)

    assert rows("H_sparse") == task.checks
    assert rows("O_sparse") == task.observables
    assert rows("D_sparse") == task.detectors
    assert json.loads(fields["error_rate_vec"]) == list(task.priors)
    assert int(fields["block_size"]) == len(task.priors)
    assert int(fields["syndrome_size"]) == len(task.checks)
    assert fields["inner_type"] == '"single_error_lut"'


def test_affine_detector_constant_reserves_a_stream_bit():
    prepare = cql.gadgets.prepare_zero(cql.codes.BareQubit)

    @cql.gadget(implements=cql.logical.measure_z)
    def negative_readout(block: cql.patch[cql.codes.BareQubit]) -> bool:
        block, outcome = cql.ops.measure_pauli(block.data,
                                               paulis="-Z",
                                               record="negative")
        cql.discard(block)
        return cql.ops.parity(outcome)

    record = negative_readout.record("negative.outcome")
    graph = cql.gadgets.GadgetContractBuilder(negative_readout.interface)
    graph.detector(cql.gadgets.ProfileParity(records=(record,), constant=True))
    contracts = (cql.gadgets.GadgetContract(prepare), graph.freeze())

    chain = cql.compiler.resolve_chain(contracts)
    assert chain.measurement_count == 1
    assert chain.constant_index == 1
    assert chain.detectors == ((frozenset({0}), True),)
    assert chain.measurements(chain.detectors[0]) == (0, 1)
    # emit_stim realizes the same layout: MPAD supplies stream bit 1.
    circuit = stim.Circuit(cql.compiler.emit_stim(contracts))
    assert circuit.num_measurements == 2
    measurements = circuit.compile_sampler().sample(4)
    assert measurements[:, chain.constant_index].all()
    assert not parities([chain.measurements(chain.detectors[0])],
                        measurements).any()
