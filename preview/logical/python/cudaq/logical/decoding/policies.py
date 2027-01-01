# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Policies that split a closed gadget chain into decoder problems, and the
program part of a plan on its own."""

from __future__ import annotations

import cudaq_edem as edem

from cudaq.logical.analysis.chain import _derive_occurrences
from cudaq.logical.compiler.chain import resolve_chain, resolve_program
from .plan import DecodingPlan, MeasurementMaps, Occurrence, Task


def _measurement_maps(resolved) -> MeasurementMaps:
    """The measurement maps of one resolved occurrence's gadget, before the
    virtual outcomes of its input bundles are substituted."""
    profile, projection = resolved.contract, resolved.projection
    gadget = profile.gadget
    bundle = {
        id(endpoint): index for index, (endpoint, _) in enumerate(
            zip(gadget.inputs.blocks, projection.interface.inputs))
    }

    def local(parity):
        measurements, virtual = set(), set()
        for record in parity.records:
            measurements ^= {projection.record_indices[record.name]}
        for term in parity.input_syndromes:
            virtual ^= {(bundle[id(term.endpoint)], term.index)}
        return (tuple(sorted(measurements)), tuple(sorted(virtual)),
                bool(parity.constant))

    outputs = []
    for endpoint, _ in zip(gadget.outputs.blocks, projection.interface.outputs):
        width = profile.output_profiles[endpoint].effective_stabilizers.nrows
        rows = {
            row.index: local(row.parity)
            for row in profile.output_syndromes
            if row.endpoint is endpoint
        }
        if set(rows) != set(range(width)):
            raise ValueError("every output virtual syndrome must be bound")
        outputs.append(tuple(rows[index] for index in range(width)))
    return MeasurementMaps(
        detectors=tuple(local(row.parity) for row in profile.detectors),
        observables=tuple(local(row.parity) for row in profile.observables),
        outputs=tuple(outputs),
        measurements=resolved.measurement_count)


def monolithic(contracts,
               *,
               noise=None,
               depolarizations=None,
               fault_factory=None) -> DecodingPlan:
    """Plan one decoder problem covering the whole chain.

    ``contracts`` and the noise arguments are those of
    ``analysis.derive_edem_chain``. The task holds the chain's projected DEM
    after exact factorization to independent mechanisms and coalescing of
    columns with equal responses; unsupported fault laws raise ``ValueError``.
    """
    contracts = tuple(contracts)
    chain = resolve_chain(contracts)
    edems, sources = _derive_occurrences(contracts,
                                         noise=noise,
                                         depolarizations=depolarizations,
                                         fault_factory=fault_factory)
    if [index for index, _ in chain.observables
       ] != list(range(len(chain.observables))):
        raise ValueError("observable indices must be 0, 1, ... in order")
    distinct = {id(gadget_edem): gadget_edem for gadget_edem in edems}
    position = {identity: i for i, identity in enumerate(distinct)}
    occurrences = tuple(
        Occurrence(resolved.contract.gadget.name, position[id(gadget_edem)],
                   resolved.measurement_offset, resolved.measurement_count,
                   tuple(map(chain.measurements, resolved.detectors)))
        for resolved, gadget_edem in zip(chain.occurrences, edems))
    reduced, column_map = edem.coalesce_dem_columns(
        edem.factorize_dem(edem.project_DEM(edem.compose_chain(edems))))
    constant = chain.constant_index
    return DecodingPlan(
        edems=tuple(distinct.values()),
        sources=tuple(
            (sources[key],) if sources[key].faults else () for key in distinct),
        occurrences=occurrences,
        observables=tuple(
            chain.measurements(row) for _, row in chain.observables),
        measurement_count=chain.measurement_count + (constant is not None),
        constant_measurement=constant,
        column_map=tuple(column_map),
        tasks=(Task.from_dem(reduced, (row for occurrence in occurrences
                                       for row in occurrence.detectors)),))


def program_only(calls,
                 *,
                 noise=None,
                 depolarizations=None,
                 fault_factory=None) -> DecodingPlan:
    """Describe a closed program on several code blocks, with no task.

    ``calls`` lists the occurrences in stream order as pairs ``(contract,
    blocks)``, with the rules of ``compiler.resolve_program``. The noise
    arguments are those of ``analysis.derive_edem_chain`` and are indexed by
    occurrence. The plan holds one gadget EDEM per distinct contract and
    fault set, the measurement maps of each EDEM's gadget, and each
    occurrence's measurements, detector rows, blocks and layer: what a
    composer needs to build the DEM of any decoding window.
    No DEM of the whole program is composed here.
    """
    calls = tuple(calls)
    program = resolve_program(calls)
    edems, sources = _derive_occurrences(
        [resolved.contract for resolved in program.occurrences],
        noise=noise,
        depolarizations=depolarizations,
        fault_factory=fault_factory)
    distinct = {id(gadget_edem): gadget_edem for gadget_edem in edems}
    position = {identity: i for i, identity in enumerate(distinct)}
    constant = program.constant_index
    maps = {}
    for resolved, gadget_edem in zip(program.occurrences, edems):
        found = _measurement_maps(resolved)
        if maps.setdefault(position[id(gadget_edem)], found) != found:
            raise ValueError("two occurrences share a gadget EDEM but not its "
                             "measurement maps")
    return DecodingPlan(
        edems=tuple(distinct.values()),
        sources=tuple(
            (sources[key],) if sources[key].faults else () for key in distinct),
        occurrences=tuple(
            Occurrence(resolved.contract.gadget.name, position[id(gadget_edem)],
                       resolved.measurement_offset, resolved.measurement_count,
                       tuple(map(program.measurements, resolved.detectors)),
                       resolved.layer, resolved.blocks)
            for resolved, gadget_edem in zip(program.occurrences, edems)),
        observables=tuple(
            program.measurements(row) for _, row in program.observables),
        measurement_count=program.measurement_count + (constant is not None),
        constant_measurement=constant,
        tasks=(),
        maps=tuple(maps[index] for index in range(len(distinct))))


__all__ = ["monolithic", "program_only"]
