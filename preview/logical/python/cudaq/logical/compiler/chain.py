# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Measurement layout of closed contract chains and multi-block programs."""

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
    syndromes substituted by the measurements that define them. ``blocks``
    names the code blocks of its encoded ports, in port order, and ``layer``
    is its depth: one more than the latest layer among the occurrences that
    last acted on those blocks. A chain is on block zero, one layer each.
    """

    contract: "GadgetContract"
    projection: CliffordProjection
    carriers: Mapping[int, int]
    measurement_offset: int
    measurement_count: int
    detectors: tuple[MeasurementRow, ...]
    blocks: tuple[int, ...] = (0,)
    layer: int = 0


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


@dataclass(frozen=True, slots=True)
class ResolvedProgram(ResolvedChain):
    """The layout of a program on several code blocks.

    Everything a ``ResolvedChain`` has, in the same order. ``blocks`` is the
    number of code blocks and ``layers`` the number of layers.
    """

    blocks: int = 1
    layers: int = 0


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
        measurement_count += sum(1 if op.kind == "MPP" else len(op.carriers)
                                 for op in projection.instructions
                                 if op.kind in ("MPP", "M", "MX"))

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
                tuple(lower(row.parity) for row in profile.detectors), (0,),
                occurrence))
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


def resolve_program(calls) -> ResolvedProgram:
    """Lay out a closed program of ``GadgetContract`` values on code blocks.

    ``calls`` lists the occurrences in stream order. Each is a pair
    ``(contract, blocks)``, where ``blocks`` names the program's code blocks
    of the gadget's encoded ports, in port order; a bare contract is on block
    zero. Blocks are numbered from zero. An occurrence has one input port per
    named block, or none and prepares them; it has one output port per named
    block, or none and destroys them. It may consume a block only while the
    block is live, and prepare it only while it is not; no block may be live
    at the end.

    A block's carriers and virtual syndromes pass from the occurrence that
    last produced it to the next that consumes it, and connected boundaries
    must use the same code presentation, as in ``resolve_chain``. Observables
    are numbered by occurrence, then by the contract's own index.
    Postselection is unsupported. Construction checks structure, not ideal
    detector-contract correctness.
    """
    from cudaq.logical.gadgets import GadgetContract

    normalized = []
    for call in calls:
        profile, blocks = call if isinstance(call, tuple) else (call, (0,))
        if not isinstance(profile, GadgetContract):
            raise TypeError("a program of GadgetContract values is required")
        blocks = tuple(blocks)
        if not blocks or len(set(blocks)) != len(blocks) or any(
                not isinstance(block, int) or isinstance(block, bool) or
                block < 0 for block in blocks):
            raise ValueError(
                "an occurrence names distinct blocks, numbered from zero")
        normalized.append((profile, blocks))
    if not normalized:
        raise TypeError("a program of GadgetContract values is required")

    measurement_count = 0
    next_carrier = 0
    # Per live block: its carrier partitions, code presentation and the
    # measurement rows of its virtual syndromes.
    live = {}
    depth = {}
    projections = {}
    occurrences = []
    observables = []

    for occurrence, (profile, blocks) in enumerate(normalized):
        if profile.success:
            raise ValueError("program export does not support postselection")
        if id(profile) not in projections:
            projections[id(profile)] = project_clifford(
                compile(profile), gadget=profile.gadget.name)
        projection = projections[id(profile)]
        inputs, outputs = projection.interface.inputs, projection.interface.outputs
        gadget = profile.gadget
        if len(inputs) not in (0, len(blocks)) or len(outputs) not in (
                0, len(blocks)):
            raise ValueError(
                f"occurrence {occurrence} ({gadget.name}) needs one block per "
                "encoded port")
        for block in blocks:
            if (block in live) != bool(inputs):
                raise ValueError(f"occurrence {occurrence} ({gadget.name}) " + (
                    f"consumes block {block}, which is not live" if inputs else
                    f"prepares block {block}, which is already live"))
        source = {
            id(endpoint): block
            for endpoint, block in zip(gadget.inputs.blocks, blocks)
        }
        carriers = {}
        for endpoint, port, block in zip(gadget.inputs.blocks, inputs, blocks):
            previous_port, previous_presentation, _ = live[block]
            if profile.input_profiles[endpoint] is not previous_presentation:
                raise ValueError(
                    "connected boundaries must use the same code presentation")
            current = dict(port.partitions)
            if set(current) != set(previous_port) or any(
                    len(current[name]) != len(previous_port[name])
                    for name in current):
                raise ValueError(
                    "connected physical carrier partitions do not match")
            for name, local in current.items():
                carriers.update(zip(local, previous_port[name]))
        for local in range(projection.interface.carrier_count):
            if local not in carriers:
                carriers[local] = next_carrier
                next_carrier += 1

        measurement_offset = measurement_count
        measurement_count += sum(1 if op.kind == "MPP" else len(op.carriers)
                                 for op in projection.instructions
                                 if op.kind in ("MPP", "M", "MX"))

        def lower(parity):
            support = set()
            constant = parity.constant
            for record in parity.records:
                index = measurement_offset + projection.record_indices[
                    record.name]
                support.symmetric_difference_update((index,))
            for term in parity.input_syndromes:
                incoming, offset = live[source[id(
                    term.endpoint)]][2][term.index]
                support.symmetric_difference_update(incoming)
                constant ^= offset
            return frozenset(support), constant

        layer = 1 + max(depth.get(block, -1) for block in blocks)
        occurrences.append(
            ResolvedOccurrence(
                profile, projection, carriers, measurement_offset,
                measurement_count - measurement_offset,
                tuple(lower(row.parity) for row in profile.detectors), blocks,
                layer))
        indices = [row.index for row in profile.observables]
        if indices != list(range(len(indices))):
            raise ValueError("observable indices must be 0, 1, ... in order")
        first = len(observables)
        observables.extend((first + row.index, lower(row.parity))
                           for row in profile.observables)

        # Every row above reads the blocks as they arrived; only now do the
        # outputs replace them.
        produced = {}
        for endpoint, port, block in zip(gadget.outputs.blocks, outputs,
                                         blocks):
            presentation = profile.output_profiles[endpoint]
            width = presentation.effective_stabilizers.nrows
            rows = {
                row.index: lower(row.parity)
                for row in profile.output_syndromes
                if row.endpoint is endpoint
            }
            if set(rows) != set(range(width)):
                raise ValueError("every output virtual syndrome must be bound")
            produced[block] = ({
                name: tuple(carriers[q] for q in values)
                for name, values in port.partitions
            }, presentation, tuple(rows[i] for i in range(width)))
        for block in blocks:
            live.pop(block, None)
            depth[block] = layer
        live.update(produced)

    if live:
        raise ValueError(
            f"a closed program destroys every block; {sorted(live)} are live "
            "at the end")
    return ResolvedProgram(tuple(occurrences), tuple(observables),
                           measurement_count, 1 + max(depth),
                           1 + max(depth.values()))


__all__ = [
    "MeasurementRow", "ResolvedChain", "ResolvedOccurrence", "ResolvedProgram",
    "resolve_chain", "resolve_program"
]
