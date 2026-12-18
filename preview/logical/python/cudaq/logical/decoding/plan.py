# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Decoder-independent decoding plans for closed gadget chains."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cudaq_edem as edem

from ..analysis.edem import FaultSet

PROGRAM_SCHEMA = "cudaq.logical.decoding-program/v1"
# A program on several code blocks: each occurrence also names its blocks and
# its layer.
PROGRAM_GRID_SCHEMA = "cudaq.logical.decoding-program/v1+grid"

# One sparse GF(2) row: its sorted nonzero column indices.
Row = tuple[int, ...]

# One parity in a gadget's own coordinates: the gadget's measurements in it,
# the virtual outcomes in it that arrive on the gadget's input bundles, as
# ``(bundle, generator)``, and whether it is flipped by a constant.
Parity = tuple[tuple[int, ...], tuple[tuple[int, int], ...], bool]


@dataclass(frozen=True, slots=True)
class MechanismRef:
    """One independent decoder coordinate in a particular occurrence.

    For a factorized exclusive law, group identifies the original law;
    indicator indexes its response and does not identify the realized event.
    For an originally independent indicator, group is None.
    """
    occurrence: int
    port: int
    indicator: int
    group: int | None = None

    def __post_init__(self):
        coordinates = (self.occurrence, self.port, self.indicator)
        if self.group is not None:
            coordinates += (self.group,)
        if any(type(i) is not int or i < 0 for i in coordinates):
            raise ValueError("mechanism coordinates must be nonnegative integers")


@dataclass(frozen=True, slots=True)
class Task:
    """One decoder problem over the plan's measurement stream.

    ``detectors`` maps measurements to this task's detection events, one row
    per detector. ``checks`` and ``observables`` are the detector and
    observable responses of its fault columns, which are independent
    mechanisms with probabilities ``priors``.
    """

    detectors: tuple[Row, ...]
    checks: tuple[Row, ...]
    observables: tuple[Row, ...]
    priors: tuple[float, ...]

    def __post_init__(self):
        if len(self.detectors) != len(self.checks):
            raise ValueError("a task needs one measurement row per detector")
        if any(not 0 <= column < len(self.priors)
               for row in (*self.checks, *self.observables)
               for column in row):
            raise ValueError("a response references a missing fault column")

    @property
    def measurement_count(self) -> int:
        """Length of the measurement prefix its detectors read."""
        return 1 + max((i for row in self.detectors for i in row), default=-1)

    @classmethod
    def from_dem(cls, dem: edem.DEM, detectors) -> Task:
        """Flatten a closed DEM of independent mechanisms.

        Run ``cudaq_edem.factorize_dem`` first. Fault columns and global
        detector and observable rows keep the DEM's order.
        """
        if not dem.is_dem:
            raise ValueError("a task requires closed code boundaries")
        if any(dem.successes):
            raise ValueError("decoding tasks do not support postselection")
        offsets, priors = [], []
        for fault in dem.faults:
            offsets.append(len(priors))
            priors.extend([0.0] * fault.size)
            for group in fault.groups:
                if group.kind != edem.GroupKind.INDEPENDENT:
                    raise ValueError(
                        "run edem.factorize_dem before building a task")
                for column, probability in zip(group.fault_ids,
                                               group.probabilities):
                    priors[offsets[-1] + column] = probability
        rows, starts = {}, {}
        for kind, sizes in ((edem.PortKind.DETECTOR, dem.detectors),
                            (edem.PortKind.OBSERVABLE, dem.observables)):
            rows[kind] = [[] for _ in range(sum(sizes))]
            start = 0
            for index, size in enumerate(sizes):
                starts[kind, index] = start
                start += size
        for block in dem.blocks:
            kind, offset = block.output.kind, offsets[block.input.index]
            for row, column in block.matrix.entries:
                rows[kind][starts[kind, block.output.index] +
                           row].append(offset + column)

        def freeze(kind):
            return tuple(tuple(sorted(row)) for row in rows[kind])

        return cls(tuple(detectors), freeze(edem.PortKind.DETECTOR),
                   freeze(edem.PortKind.OBSERVABLE), tuple(priors))


@dataclass(frozen=True, slots=True)
class MeasurementMaps:
    """What the measurements of one gadget say, in the gadget's coordinates.

    ``detectors`` and ``observables`` follow the order of the gadget's EDEM.
    ``outputs`` has, per output bundle, the virtual outcome of each generator
    that the gadget hands to the next one on that bundle. ``measurements`` is
    the number of the gadget's measurements.
    """

    detectors: tuple[Parity, ...]
    observables: tuple[Parity, ...]
    outputs: tuple[tuple[Parity, ...], ...]
    measurements: int


@dataclass(frozen=True, slots=True)
class Occurrence:
    """One gadget occurrence: its EDEM, measurements, and detector rows.

    ``edem`` indexes ``DecodingPlan.edems``. Local measurement ``i`` is
    stream measurement ``measurement_offset + i``. ``detectors`` lists the
    stream measurements of each detector, in the EDEM's detector order.

    In a program on several code blocks, ``blocks`` names the blocks of the
    occurrence's code bundles, in bundle order, and ``layer`` is its depth.
    A block is wired from the occurrence that last produced it to the next
    that consumes it. Both are ``None`` in a single-block chain.
    """

    gadget: str
    edem: int
    measurement_offset: int
    measurement_count: int
    detectors: tuple[Row, ...]
    layer: int | None = None
    blocks: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class DecodingPlan:
    """A gadget program and the decoder problems that cover it.

    The program part (``edems``, ``occurrences``, ``observables`` and the
    measurement layout) is independent of how decoding is split. ``tasks`` is
    one such split; it can be regenerated from the program part. A plan may
    hold the program part alone, with no task.

    The measurement stream orders physical measurements by occurrence, then by
    realization-local index. If ``constant_measurement`` is set, the stream
    carries one more bit at that index, which is always one. Raw observable
    values are the parities of the ``observables`` rows.

    ``maps``, when present, has the measurement maps of each EDEM's gadget,
    in the gadget's own coordinates; the rows above are what they give once
    the virtual outcomes of the program's wires are substituted.
    """

    edems: tuple[edem.EDEM, ...]
    occurrences: tuple[Occurrence, ...]
    observables: tuple[Row, ...]
    measurement_count: int
    constant_measurement: int | None
    tasks: tuple[Task, ...]
    maps: tuple[MeasurementMaps, ...] = ()
    sources: tuple[tuple[FaultSet, ...], ...] = ()
    # For a monolithic task: native input mechanism -> task column, or None.
    column_map: tuple[int | None, ...] | None = None

    def __post_init__(self):
        rows = (*self.observables, *(row for occurrence in self.occurrences
                                     for row in occurrence.detectors),
                *(row for task in self.tasks for row in task.detectors))
        if any(not 0 <= i < self.measurement_count
               for row in rows
               for i in row):
            raise ValueError("a row references a missing measurement")
        if any(
                len(task.observables) != len(self.observables)
                for task in self.tasks):
            raise ValueError("every task must respond to every observable")
        grid = [o.blocks is not None for o in self.occurrences]
        if any(grid) and not all(o.blocks and o.layer is not None
                                 for o in self.occurrences):
            raise ValueError(
                "every occurrence of a multi-block program names its blocks "
                "and its layer")
        if self.maps and len(self.maps) != len(self.edems):
            raise ValueError("a plan has measurement maps for every EDEM or "
                             "for none")

        if self.sources:
            for model, tables in zip(self.edems, self.sources, strict=True):
                for port, table in zip(model.faults, tables, strict=True):
                    exclusive = {
                        tuple(g.fault_ids)
                        for g in port.groups
                        if g.kind == edem.GroupKind.EXCLUSIVE
                    }
                    if (len(table.faults) != port.size or
                            exclusive != set(table.exclusive_groups) or
                            any(table.faults[i].probability != p
                                for g in port.groups
                                for i, p in zip(g.fault_ids, g.probabilities))):
                        raise ValueError(
                            "source table disagrees with EDEM fault law")
        if self.column_map is not None:
            size = sum(
                sum(p.size
                    for p in self.edems[o.edem].faults)
                for o in self.occurrences)
            if (len(self.tasks) != 1 or len(self.column_map) != size or
                {i for i in self.column_map if i is not None} != set(
                    range(len(self.tasks[0].priors)))):
                raise ValueError(
                    "coalescing map disagrees with the monolithic task")

    def mechanisms(self, occurrence: int):
        """Yield factorization coordinates in the order used by Composition."""
        if type(occurrence) is not int or not 0 <= occurrence < len(
                self.occurrences):
            raise ValueError("unknown occurrence")
        model = self.edems[self.occurrences[occurrence].edem]
        for port, law in enumerate(model.faults):
            groups = {
                indicator: index for index, group in enumerate(law.groups)
                if group.kind == edem.GroupKind.EXCLUSIVE
                for indicator in group.fault_ids
            }
            for indicator in range(law.size):
                yield MechanismRef(occurrence, port, indicator,
                                   groups.get(indicator))

    def program(self) -> dict:
        """The program part as JSON data; EDEMs are named by file.

        A program whose occurrences name their blocks is written in the grid
        form: each occurrence carries ``layer`` and ``blocks``, and the
        numbers of layers and of blocks are given once.
        """
        grid = any(o.blocks is not None for o in self.occurrences)

        def occurrence_data(occurrence):
            data = {
                "gadget": occurrence.gadget,
                "model": occurrence.edem,
                "measurement_offset": occurrence.measurement_offset,
                "measurement_count": occurrence.measurement_count,
                "detectors": occurrence.detectors,
            }
            if grid:
                data.update(layer=occurrence.layer, blocks=occurrence.blocks)
            return data

        shape = {
            "layers": 1 + max(o.layer for o in self.occurrences),
            "blocks": 1 + max(b for o in self.occurrences for b in o.blocks),
        } if grid else {}
        return {
            "schema": PROGRAM_GRID_SCHEMA if grid else PROGRAM_SCHEMA,
            "measurement_count": self.measurement_count,
            "constant_measurement": self.constant_measurement,
            **shape,
            **({
                "fault_sources": [[table.data() for table in model] for model in self.sources]
            } if self.sources else {}),
            "models": [f"gadget-{i}.edemb" for i in range(len(self.edems))],
            "occurrences": [
                occurrence_data(occurrence) for occurrence in self.occurrences
            ],
            "observables": self.observables,
        }

    def program_text(self) -> str:
        """The text of ``program.json``, as ``write_program`` writes it."""
        return json.dumps(self.program(), indent=1) + "\n"

    def write_program(self, directory) -> Path:
        """Write ``program.json`` and one packed EDEM per distinct gadget."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        program = self.program()
        for name, gadget_edem in zip(program["models"], self.edems):
            (directory / name).write_bytes(gadget_edem.to_bytes())
        path = directory / "program.json"
        path.write_text(self.program_text())
        return path


__all__ = [
    "PROGRAM_GRID_SCHEMA", "PROGRAM_SCHEMA", "DecodingPlan", "MeasurementMaps",
    "Occurrence", "Parity", "Row", "Task"
]
