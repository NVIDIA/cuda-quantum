# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Measurement layout of closed, sequential single-block contract chains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .clifford import CliffordProjection, project_clifford
from .compile import compile

# One parity over the chain's measurement stream: the measurement indices in
# its support, and an affine constant.
MeasurementRow = tuple[frozenset[int], bool]


@dataclass(frozen=True, slots=True)
class ResolvedOccurrence:
    """One gadget occurrence placed on the chain's carriers and measurements.

    ``carriers`` maps realization-local carriers to chain carriers. Local
    measurement ``i`` is chain measurement ``measurement_offset + i``.
    ``detectors`` follows the contract's detector order, with incoming virtual
    syndromes substituted by the measurements that define them.
    """

    contract: "GadgetContract"
    projection: CliffordProjection
    carriers: Mapping[int, int]
    measurement_offset: int
    measurement_count: int
    detectors: tuple[MeasurementRow, ...]


@dataclass(frozen=True, slots=True)
class ResolvedChain:
    """Carrier and measurement layout shared by every chain emitter.

    Measurements are ordered by occurrence, then by realization-local
    measurement index. Rows with an affine constant additionally reference
    ``constant_index``: one synthetic bit, always one, that follows the
    physical measurements.
    """

    occurrences: tuple[ResolvedOccurrence, ...]
    observables: tuple[tuple[int, MeasurementRow], ...]
    measurement_count: int

    @property
    def detectors(self) -> tuple[MeasurementRow, ...]:
        return tuple(row for occurrence in self.occurrences
                     for row in occurrence.detectors)

    @property
    def constant_index(self) -> int | None:
        rows = (*self.detectors, *(row for _, row in self.observables))
        return self.measurement_count if any(row[1] for row in rows) else None

    def measurements(self, row: MeasurementRow) -> tuple[int, ...]:
        """Sorted stream indices of one row, including the constant bit."""
        support, constant = row
        indices = sorted(support)
        if constant:
            indices.append(self.measurement_count)
        return tuple(indices)


def resolve_chain(profiles) -> ResolvedChain:
    """Lay out a closed single-block chain of ``GadgetContract`` values.

    The first occurrence prepares one encoded block, interior occurrences
    preserve it, and the last destroys it. Adjacent boundaries must use the
    same code presentation. Output virtual syndromes are substituted into the
    next occurrence's detector rows. Only the last occurrence may declare
    observables; postselection is unsupported. Construction checks structure,
    not ideal detector-contract correctness.
    """
    from cudaq.logical.gadgets import GadgetContract

    profiles = tuple(profiles)
    if len(profiles) < 2 or any(
            not isinstance(profile, GadgetContract) for profile in profiles):
        raise TypeError("a closed chain of GadgetContract values is required")

    measurement_count = 0
    next_carrier = 0
    previous_port = None
    previous_presentation = None
    virtual = ()
    projections = {}
    occurrences = []
    observables = []

    for occurrence, profile in enumerate(profiles):
        if profile.success:
            raise ValueError("chain export does not support postselection")
        if profile.observables and occurrence != len(profiles) - 1:
            raise ValueError("only the final profile may declare observables")
        if id(profile) not in projections:
            projections[id(profile)] = project_clifford(
                compile(profile), gadget=profile.gadget.name)
        projection = projections[id(profile)]
        inputs, outputs = projection.interface.inputs, projection.interface.outputs
        expected_inputs = 0 if occurrence == 0 else 1
        expected_outputs = 0 if occurrence == len(profiles) - 1 else 1
        if len(inputs) != expected_inputs or len(outputs) != expected_outputs:
            raise ValueError("profiles must form a closed single-block chain")
        carriers = {}
        if inputs:
            presentation, = profile.input_profiles.values()
            if presentation is not previous_presentation:
                raise ValueError(
                    "adjacent profiles must use the same code presentation")
            current = dict(inputs[0].partitions)
            if set(current) != set(previous_port) or any(
                    len(current[name]) != len(previous_port[name])
                    for name in current):
                raise ValueError(
                    "adjacent physical carrier partitions do not match")
            for name, local in current.items():
                carriers.update(zip(local, previous_port[name]))
        for local in range(projection.interface.carrier_count):
            if local not in carriers:
                carriers[local] = next_carrier
                next_carrier += 1

        measurement_offset = measurement_count
        measurement_count += sum(
            1 if op.kind == "MPP" else len(op.carriers)
            for op in projection.instructions if op.kind in ("MPP", "M", "MX"))

        def lower(parity):
            support = set()
            constant = parity.constant
            for record in parity.records:
                index = measurement_offset + projection.record_indices[
                    record.name]
                support.symmetric_difference_update((index,))
            for term in parity.input_syndromes:
                incoming, offset = virtual[term.index]
                support.symmetric_difference_update(incoming)
                constant ^= offset
            return frozenset(support), constant

        occurrences.append(
            ResolvedOccurrence(
                profile, projection, carriers, measurement_offset,
                measurement_count - measurement_offset,
                tuple(lower(row.parity) for row in profile.detectors)))
        observables.extend(
            (row.index, lower(row.parity)) for row in profile.observables)
        if outputs:
            previous_presentation, = profile.output_profiles.values()
            width = previous_presentation.effective_stabilizers.nrows
            rows = {
                row.index: lower(row.parity) for row in profile.output_syndromes
            }
            if set(rows) != set(range(width)):
                raise ValueError("every output virtual syndrome must be bound")
            virtual = tuple(rows[i] for i in range(width))
            previous_port = {
                name: tuple(carriers[q] for q in values)
                for name, values in outputs[0].partitions
            }

    return ResolvedChain(tuple(occurrences), tuple(observables),
                         measurement_count)


__all__ = ["MeasurementRow", "ResolvedChain", "ResolvedOccurrence",
           "resolve_chain"]
