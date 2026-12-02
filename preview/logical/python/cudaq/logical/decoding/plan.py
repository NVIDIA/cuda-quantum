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
               for row in (*self.checks, *self.observables) for column in row):
            raise ValueError("a response references a missing fault column")

    @property
    def measurement_count(self) -> int:
        """Length of the measurement prefix its detectors read."""
        return 1 + max((i for row in self.detectors for i in row), default=-1)

    @classmethod
    def from_dem(cls, model: edem.DEM, detectors) -> Task:
        """Flatten a closed model of independent mechanisms.

        Run ``cudaq_edem.factorize_dem`` first. Fault columns and global
        detector and observable rows keep the model's order.
        """
        if not model.is_dem:
            raise ValueError("a task requires closed code boundaries")
        if any(model.successes):
            raise ValueError("decoding tasks do not support postselection")
        offsets, priors = [], []
        for fault in model.faults:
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
        for kind, sizes in ((edem.PortKind.DETECTOR, model.detectors),
                            (edem.PortKind.OBSERVABLE, model.observables)):
            rows[kind] = [[] for _ in range(sum(sizes))]
            start = 0
            for index, size in enumerate(sizes):
                starts[kind, index] = start
                start += size
        for block in model.blocks:
            kind, offset = block.output.kind, offsets[block.input.index]
            for row, column in block.matrix.entries:
                rows[kind][starts[kind, block.output.index] + row].append(
                    offset + column)

        def freeze(kind):
            return tuple(tuple(sorted(row)) for row in rows[kind])

        return cls(tuple(detectors), freeze(edem.PortKind.DETECTOR),
                   freeze(edem.PortKind.OBSERVABLE), tuple(priors))


@dataclass(frozen=True, slots=True)
class MeasurementMaps:
    """What the measurements of one gadget say, in the gadget's coordinates.

    ``detectors`` and ``observables`` follow the order of the gadget's model.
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
    """One gadget occurrence: its model, measurements, and detector rows.

    ``model`` indexes ``DecodingPlan.models``. Local measurement ``i`` is
    stream measurement ``measurement_offset + i``. ``detectors`` lists the
    stream measurements of each detector, in the model's detector order.

    In a program on several code blocks, ``blocks`` names the blocks of the
    occurrence's code bundles, in bundle order, and ``layer`` is its depth.
    A block is wired from the occurrence that last produced it to the next
    that consumes it. Both are ``None`` in a single-block chain.
    """

    gadget: str
    model: int
    measurement_offset: int
    measurement_count: int
    detectors: tuple[Row, ...]
    layer: int | None = None
    blocks: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class DecodingPlan:
    """A gadget program and the decoder problems that cover it.

    The program part (``models``, ``occurrences``, ``observables`` and the
    measurement layout) is independent of how decoding is split. ``tasks`` is
    one such split; it can be regenerated from the program part. A plan may
    hold the program part alone, with no task.

    The measurement stream orders physical measurements by occurrence, then by
    realization-local index. If ``constant_measurement`` is set, the stream
    carries one more bit at that index, which is always one. Raw observable
    values are the parities of the ``observables`` rows.

    ``maps``, when present, has the measurement maps of each model's gadget,
    in the gadget's own coordinates; the rows above are what they give once
    the virtual outcomes of the program's wires are substituted.
    """

    models: tuple[edem.EDEM, ...]
    occurrences: tuple[Occurrence, ...]
    observables: tuple[Row, ...]
    measurement_count: int
    constant_measurement: int | None
    tasks: tuple[Task, ...]
    maps: tuple[MeasurementMaps, ...] = ()

    def __post_init__(self):
        rows = (*self.observables,
                *(row for occurrence in self.occurrences
                  for row in occurrence.detectors),
                *(row for task in self.tasks for row in task.detectors))
        if any(not 0 <= i < self.measurement_count for row in rows
               for i in row):
            raise ValueError("a row references a missing measurement")
        if any(len(task.observables) != len(self.observables)
               for task in self.tasks):
            raise ValueError("every task must respond to every observable")
        grid = [o.blocks is not None for o in self.occurrences]
        if any(grid) and not all(
                o.blocks and o.layer is not None for o in self.occurrences):
            raise ValueError(
                "every occurrence of a multi-block program names its blocks "
                "and its layer")
        if self.maps and len(self.maps) != len(self.models):
            raise ValueError("a plan has measurement maps for every model or "
                             "for none")

    def program(self) -> dict:
        """The program part as JSON data; models are named by file.

        A program whose occurrences name their blocks is written in the grid
        form: each occurrence carries ``layer`` and ``blocks``, and the
        numbers of layers and of blocks are given once.
        """
        grid = any(o.blocks is not None for o in self.occurrences)

        def occurrence_data(occurrence):
            data = {
                "gadget": occurrence.gadget,
                "model": occurrence.model,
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
            "schema":
                PROGRAM_GRID_SCHEMA if grid else PROGRAM_SCHEMA,
            "measurement_count":
                self.measurement_count,
            "constant_measurement":
                self.constant_measurement,
            **shape,
            "models": [f"gadget-{i}.edemb" for i in range(len(self.models))],
            "occurrences": [
                occurrence_data(occurrence) for occurrence in self.occurrences
            ],
            "observables":
                self.observables,
        }

    def program_text(self) -> str:
        """The text of ``program.json``, as ``write_program`` writes it."""
        return json.dumps(self.program(), indent=1) + "\n"

    def write_program(self, directory) -> Path:
        """Write ``program.json`` and one packed EDEM per distinct gadget."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        program = self.program()
        for name, model in zip(program["models"], self.models):
            (directory / name).write_bytes(model.to_bytes())
        path = directory / "program.json"
        path.write_text(self.program_text())
        return path


__all__ = [
    "PROGRAM_GRID_SCHEMA", "PROGRAM_SCHEMA", "DecodingPlan", "MeasurementMaps",
    "Occurrence", "Parity", "Row", "Task"
]
