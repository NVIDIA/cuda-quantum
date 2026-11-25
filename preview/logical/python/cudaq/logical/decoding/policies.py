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
from .plan import DecodingPlan, Occurrence, Task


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
    models = _derive_occurrences(contracts,
                                 noise=noise,
                                 depolarizations=depolarizations,
                                 fault_factory=fault_factory)
    if [index for index, _ in chain.observables] != list(
            range(len(chain.observables))):
        raise ValueError("observable indices must be 0, 1, ... in order")
    distinct = {id(model): model for model in models}
    position = {identity: i for i, identity in enumerate(distinct)}
    occurrences = tuple(
        Occurrence(resolved.contract.gadget.name, position[id(model)],
                   resolved.measurement_offset, resolved.measurement_count,
                   tuple(map(chain.measurements, resolved.detectors)))
        for resolved, model in zip(chain.occurrences, models))
    reduced, _ = edem.coalesce_dem_columns(
        edem.factorize_dem(edem.project_DEM(edem.compose_chain(models))))
    constant = chain.constant_index
    return DecodingPlan(
        models=tuple(distinct.values()),
        occurrences=occurrences,
        observables=tuple(chain.measurements(row)
                          for _, row in chain.observables),
        measurement_count=chain.measurement_count + (constant is not None),
        constant_measurement=constant,
        tasks=(Task.from_dem(
            reduced, (row for occurrence in occurrences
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
    occurrence. The plan holds one gadget model per distinct contract and
    fault set, and each occurrence's measurements, detector rows, blocks and
    layer: what a composer needs to build the model of any decoding window.
    No model of the whole program is composed here.
    """
    calls = tuple(calls)
    program = resolve_program(calls)
    models = _derive_occurrences(
        [resolved.contract for resolved in program.occurrences],
        noise=noise,
        depolarizations=depolarizations,
        fault_factory=fault_factory)
    distinct = {id(model): model for model in models}
    position = {identity: i for i, identity in enumerate(distinct)}
    constant = program.constant_index
    return DecodingPlan(
        models=tuple(distinct.values()),
        occurrences=tuple(
            Occurrence(resolved.contract.gadget.name, position[id(model)],
                       resolved.measurement_offset, resolved.measurement_count,
                       tuple(map(program.measurements, resolved.detectors)),
                       resolved.layer, resolved.blocks)
            for resolved, model in zip(program.occurrences, models)),
        observables=tuple(
            program.measurements(row) for _, row in program.observables),
        measurement_count=program.measurement_count + (constant is not None),
        constant_measurement=constant,
        tasks=())


__all__ = ["monolithic", "program_only"]
