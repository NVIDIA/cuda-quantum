# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Decoding windows, a registry of them, and a way to build them by hand.

A window is a small detector error model and the part of it that the window
answers for: ``checks`` over its rows and columns, one prior per column, the
number of ``committed`` columns, which come first, and the ``logical`` effect
of those. It names nothing of a program. A placed window binds it: the
program detector of each row, the program observables that each logical row
flips, and the program faults that each column stands for. A registry holds
the distinct windows and their placements, and nothing about the order in
which they are decoded or what one task hands to another. That is the
business of the task graph that wraps them.

Three conditions make the committed parts add up, and ``check`` compares the
placed windows with the detector error model of the program for them: every fault that
flips a detector is committed by exactly one placed window; a committed
column does in the program what the window says and nothing else; and a
fault that flips a row of a placed window without being one of its columns
is committed by a placed window that is decoded before it.

The rest of this module builds windows from gadget EDEMs. A window is then
described as a small diagram of gadget EDEMs, its parts, wired as the
program wires them. An open code bundle of the diagram is a port,
``past[i]`` for an input and ``future[i]`` for an output, and is rough or
smooth: what lies beyond a rough port is unknown to the window, and what lies
beyond a smooth port is decided by other windows before this one is decoded.

The rows of such a window are the detectors of its parts, except those that
answer to an open input: such a detector compares a measurement with one from
before the window. The part in front is there for its faults. The columns are
faults of the parts that flip a row. A column that also flips
something beyond a port, a detector that is not a row or an open detector of
an output, crosses that port: at a rough port it is a boundary column, kept
on the rows only and never committed, and at a smooth port it is left out,
because another window commits it. The open detector of a generator on a wire
is its syndrome coordinate plus its virtual outcome. Rough and smooth say
only what is done, when the window is built, with a fault that straddles a
port. They are apart from buffers: a port of either kind may lie next to a
commit part.

Which of the remaining columns a window commits is decided by a commit rule,
a named pass over the columns. For it each part lies in a zone of the
window: ``commit``, or a buffer, which the window reads but does not answer
for. A ``buffer``
is outgoing: its faults are columns that the window does not commit, and
what the window commits may reach into it and is handed on there. An
``incoming-buffer`` is a part whose faults other windows commit before this
window is decoded: they are not columns, and what they do arrives as a
delta. The direction is that of the deltas and not of time.

* ``by-detector``: a column is committed if it flips a detector of a commit
  part. This is the rule of parallel window decoding (arXiv:2209.08552).
* ``by-source``: a column is committed if it is a fault of a commit part.
  This is the rule that uses incoming buffers.

A window built this way needs no gadget EDEM from outside its own diagram,
and is placed by naming the occurrence of each part. The diagram, the
zones, the ports and the rule are how the window was made; they are kept
in the registry's ``structures`` and are not part of the window.

Nothing here chooses windows. ``WindowRegistry.window`` builds the window that
the caller describes and ``place`` binds it. A window made in another way is
appended to ``windows``, and its placement to ``placed``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import cudaq_edem as edem

from .compose import Composition, _Gadget, program_diagram
from .plan import DecodingPlan, Row

WINDOWS_SCHEMA = "cudaq.logical.window-registry/v1"

_DETECTOR, _OBSERVABLE = edem.PortKind.DETECTOR, edem.PortKind.OBSERVABLE
_SYNDROME, _VIRTUAL = edem.PortKind.SYNDROME, edem.PortKind.VIRTUAL
_LOGICAL = edem.PortKind.LOGICAL

ZONES = ("commit", "buffer", "incoming-buffer")
KINDS = ("rough", "smooth")


@dataclass(frozen=True, slots=True)
class Fault:
    """What a commit rule is told about one fault of a window.

    ``zone`` is that of the fault's part. ``rows`` are the rows it flips
    and ``commit_rows`` whether one of them is a detector of a commit part.
    ``rough`` and ``smooth`` say whether it crosses a port of that kind.
    """

    zone: str
    rows: Row
    commit_rows: bool
    rough: bool
    smooth: bool


def _by_detector(fault: Fault) -> str:
    """Commit what flips a detector of a commit part.

    A column that crosses a smooth port is left to the window beyond it; one
    that crosses a rough port is a boundary column and may flip no detector
    of a commit part.
    """
    if fault.zone == "incoming-buffer" or not fault.rows or fault.smooth:
        return "leave"
    if fault.rough:
        if fault.commit_rows:
            raise ValueError(
                "a column that crosses a rough port flips a detector of a "
                "commit part; the window needs more buffer")
        return "keep"
    return "commit" if fault.commit_rows else "keep"


def _by_source(fault: Fault) -> str:
    """Commit the faults of the commit parts.

    Such a fault may flip nothing beyond the window. The faults of an
    incoming buffer are left to the windows that commit them, and no other
    column may cross a smooth port.
    """
    if fault.zone == "incoming-buffer":
        return "leave"
    if fault.zone == "commit":
        if fault.rough or fault.smooth:
            raise ValueError(
                "a fault of a commit part reaches beyond the window; it "
                "needs more buffer")
        return "commit" if fault.rows else "leave"
    if not fault.rows:
        return "leave"
    if fault.smooth:
        raise ValueError("a column crosses a port that is declared smooth")
    return "keep"


# The commit rules: per fault, ``commit`` it, ``keep`` it as a column that is
# not committed, or ``leave`` it out of the window.
COMMIT_RULES = {"by-detector": _by_detector, "by-source": _by_source}


@dataclass(frozen=True, slots=True)
class Part:
    """One gadget EDEM in a window's diagram and the zone of the window it
    lies in.

    ``edem`` indexes the EDEMs of the registry's program.
    """

    edem: int
    zone: str


@dataclass(frozen=True, slots=True)
class Port:
    """An open code bundle of a window's diagram.

    ``side`` is ``past`` for an open input bundle and ``future`` for an
    open output bundle. ``label`` is ``past[i]`` for the ``i``-th open input
    bundle and ``future[i]`` for the ``i``-th open output bundle, counted by
    part and then by bundle. ``kind`` is ``rough`` or ``smooth``.
    """

    label: str
    part: int
    bundle: int
    kind: str
    side: str


@dataclass(frozen=True, slots=True)
class WindowStructure:
    """What a window built from gadget EDEMs is made of, without its noise.

    ``wires`` are ``(part, output bundle, part, input bundle)``. ``rule``
    names the commit rule. ``rows`` are the detectors the window reads, as
    ``(part, detector)``. ``logical_rows`` are the rows of its logical
    effect: ``("observable", part, index)`` for every observable that a
    commit part declares, then ``("wire", part, output bundle, coordinate)``
    for every logical coordinate of an output bundle of a commit part that is
    not wired into another commit part, each in the order of parts.
    """

    parts: tuple[Part, ...]
    wires: tuple[tuple[int, int, int, int], ...]
    ports: tuple[Port, ...]
    rule: str
    rows: tuple[tuple[int, int], ...]
    logical_rows: tuple[tuple, ...]


@dataclass(frozen=True, slots=True)
class Window:
    """A small detector error model and the columns it answers for.

    Columns are events a decoder may choose. ``checks`` lists, per row, the
    columns that flip it, and ``priors`` has the probability of each column.
    The first ``committed`` columns are the ones the window answers for, and
    ``logical`` lists, per logical row, the committed columns that flip it; a
    row may have none.

    A decoding task needs nothing else of a window. With an estimate ``e``
    over the columns, the committed part of it flips the logical rows by
    ``logical`` and the window's own rows by the committed columns of
    ``checks``; the latter is what the window hands to other tasks.
    """

    checks: tuple[Row, ...]
    priors: tuple[float, ...]
    logical: tuple[Row, ...]
    committed: int

    @property
    def columns(self) -> int:
        return len(self.priors)


@dataclass(frozen=True, slots=True)
class PlacedWindow:
    """A window of a registry bound to a program.

    ``detectors`` has the program detector of each row, ``observables`` the
    program observables that a flip of each logical row flips, and ``faults``
    the program faults that each column stands for; a fault is in at most
    one column. ``measurements``, if given, has the program measurement of
    each measurement that the window's detector map names (see
    ``WindowRegistry.detector_maps``).
    """

    window: int
    detectors: Row
    observables: tuple[Row, ...]
    faults: tuple[Row, ...]
    measurements: Row | None = None


class _Flow:
    """What wire coordinates do inside a window's diagram.

    ``allowed`` limits the parts a coordinate is followed into; a wire that
    leaves them counts as open.
    """

    def __init__(self, gadgets, wires, allowed=None):
        self.gadgets = gadgets
        self.source = {(q, b): (p, o) for p, o, q, b in wires}
        self.target = {(p, o): (q, b) for p, o, q, b in wires}
        self.allowed = allowed
        self._forward, self._pushed, self._pulled = {}, {}, {}

    def flat(self, part, kind, port, row) -> int:
        gadget = self.gadgets[part]
        sizes = gadget.detectors if kind == _DETECTOR else gadget.observables
        return sum(sizes[:port]) + row

    def _targets(self, part) -> dict:
        """Per input coordinate ``(bundle, kind, column)`` of a part, the
        rows ``(kind, port, row)`` of its EDEM that the coordinate flips."""
        gadget = self.gadgets[part]
        if id(gadget) not in self._forward:
            found = {}
            for (kind, port), rows in gadget.rows.items():
                for row, (_, wires) in rows.items():
                    for wire in wires:
                        found.setdefault(wire, []).append((kind, port, row))
            self._forward[id(gadget)] = found
        return self._forward[id(gadget)]

    def push(self, part, output, coordinate) -> tuple:
        """What a coordinate ``(kind, row)`` on an output bundle flips after
        it: detectors and observables, as ``(part, index)``, and coordinates
        of open outputs, as ``(part, bundle, kind, row)``."""
        key = (part, output, coordinate)
        if key in self._pushed:
            return self._pushed[key]
        target = self.target.get((part, output))
        if target is None or (self.allowed is not None and
                              target[0] not in self.allowed):
            found = (frozenset(), frozenset(),
                     frozenset({(part, output, *coordinate)}))
        else:
            later, bundle = target
            detectors, observables, opened = set(), set(), set()
            for kind, port, row in self._targets(later).get(
                (bundle, *coordinate), ()):
                if kind == _DETECTOR:
                    detectors ^= {(later, self.flat(later, kind, port, row))}
                elif kind == _OBSERVABLE:
                    observables ^= {(later, self.flat(later, kind, port, row))}
                else:
                    flipped = self.push(later, port, (kind, row))
                    detectors ^= flipped[0]
                    observables ^= flipped[1]
                    opened ^= flipped[2]
            found = (frozenset(detectors), frozenset(observables),
                     frozenset(opened))
        self._pushed[key] = found
        return found

    def effect(self, part, fault) -> tuple:
        """Everything a fault ``(fault port, column)`` of a part flips, in the
        form of ``push``."""
        gadget = self.gadgets[part]
        detectors, observables, opened = set(), set(), set()
        for kind, port, row in gadget.direct.get(fault, ()):
            flipped = {(part, self.flat(part, kind, port, row))}
            if kind == _DETECTOR:
                detectors ^= flipped
            else:
                observables ^= flipped
        for output, kind, row in gadget.leaves.get(fault, ()):
            flipped = self.push(part, output, (kind, row))
            detectors ^= flipped[0]
            observables ^= flipped[1]
            opened ^= flipped[2]
        return detectors, observables, opened

    def pull(self, part, bundle, kind, column) -> frozenset:
        """An input coordinate of a part as a function of the diagram's open
        inputs, as ``(part, bundle, kind, column)``."""
        key = (part, bundle, kind, column)
        if key in self._pulled:
            return self._pulled[key]
        source = self.source.get((part, bundle))
        if source is None:
            found = frozenset({key})
        else:
            earlier, output = source
            inputs = set()
            for wire in self.gadgets[earlier].pull(output, (kind, column)):
                inputs ^= self.pull(earlier, *wire)
            found = frozenset(inputs)
        self._pulled[key] = found
        return found

    def answers(self, part) -> dict:
        """Per detector of a part, the open input coordinates it depends on."""
        gadget, found, first = self.gadgets[part], {}, 0
        for port, size in enumerate(gadget.detectors):
            for row, (_, wires) in gadget.rows.get((_DETECTOR, port),
                                                   {}).items():
                inputs = set()
                for wire in wires:
                    inputs ^= self.pull(part, *wire)
                if inputs:
                    found[first + row] = inputs
            first += size
        return found


def _open_detectors(coordinates) -> dict:
    """The open detectors among wire coordinates ``(part, bundle, kind,
    row)``: per ``(part, bundle)``, the generators whose syndrome coordinate
    and virtual outcome do not cancel."""
    found = {}
    for part, bundle, kind, row in coordinates:
        if kind in (_SYNDROME, _VIRTUAL):
            found.setdefault((part, bundle),
                             set()).symmetric_difference_update({row})
    return {port: rows for port, rows in found.items() if rows}


def _either(first: float, second: float) -> float:
    """The probability that exactly one of two independent events occurs."""
    return first * (1 - second) + second * (1 - first)


def _program_data(plan, composition, **coordinates):
    """Signed program coordinates and identity shared by both registry formats."""
    constant = plan.constant_measurement
    if constant is not None and constant != plan.measurement_count - 1:
        raise ValueError("the constant measurement is not the last of "
                         "the stream")
    digest = hashlib.sha256(plan.program_text().encode()).hexdigest()

    def parity(row):
        row = set(row)
        return [sorted(row - {constant}), constant in row]

    return {
        "measurement_count":
            plan.measurement_count - (constant is not None),
        "detector_count":
            composition.detector_count,
        **coordinates,
        "detectors": [
            parity(row)
            for occurrence in plan.occurrences
            for row in occurrence.detectors
        ],
        "observables": [parity(row) for row in plan.observables],
        "digest":
            f"sha256:{digest}",
    }


class WindowRegistry:
    """The windows of a program: defined once, placed many times.

    ``windows`` are the distinct windows and ``placed`` their placements.

    For a window built from gadget EDEMs, ``structures`` has what it was
    built from and ``decompositions`` the faults each of its columns stands
    for, as ``(part, fault)`` with faults numbered through the fault ports of
    the part's EDEM; both are keyed by the window's index. The EDEMs of the
    program carry their noise, so a part that names an EDEM names its noise
    as well.

    ``detector_maps`` is optional and is keyed by the window's index too. A
    window's detector map gives each of its rows as a parity of
    measurements, ``(measurements, constant)``, with the measurements
    numbered within the window; a placement binds them with its
    ``measurements``. A task graph can then find the detector values of a
    placed window from the measurements of that window alone. ``place``
    writes both for a window built from gadget EDEMs, numbering the
    measurements of its parts in order. The maps are written to the file
    when every window has one.
    """

    def __init__(self, plan: DecodingPlan):
        self.plan = plan
        self.windows: list[Window] = []
        self.placed: list[PlacedWindow] = []
        self.structures: dict[int, WindowStructure] = {}
        self.decompositions: dict[int, tuple] = {}
        self.detector_maps: dict[int, tuple] = {}
        self._gadgets = {}
        self._wired = {
            (node, output): (target, bundle)
            for node, output, target, bundle in program_diagram(plan).wires
        }
        self._composition = None

    def _gadget(self, edem: int) -> _Gadget:
        if edem not in self._gadgets:
            self._gadgets[edem] = _Gadget(self.plan.edems[edem])
        return self._gadgets[edem]

    def structure(self,
                  parts,
                  *,
                  wires=None,
                  past="rough",
                  future="rough",
                  rule="by-detector") -> WindowStructure:
        """A window structure from ``(edem, zone)`` pairs.

        Without ``wires`` the parts are a chain: bundle zero of each part
        feeds bundle zero of the next. ``past`` and ``future`` give the kinds
        of the open input and output bundles, one kind for all of them or one
        per bundle in the order of their labels. ``rule`` names the commit
        rule, one of ``COMMIT_RULES``. The zone ``incoming-buffer``
        needs the ``by-source`` rule, and a window needs at least one commit
        part.
        """
        if rule not in COMMIT_RULES:
            raise ValueError(f"unknown commit rule {rule!r}")
        parts = tuple(Part(edem, zone) for edem, zone in parts)
        if not parts:
            raise ValueError("a window needs at least one part")
        for part in parts:
            if part.zone not in ZONES:
                raise ValueError(f"unknown zone {part.zone!r}")
            if not 0 <= part.edem < len(self.plan.edems):
                raise ValueError("a part names an EDEM the program lacks")
            if part.zone == "incoming-buffer" and rule != "by-source":
                raise ValueError(
                    "the zone 'incoming-buffer' needs the by-source "
                    "rule")
        if not any(part.zone == "commit" for part in parts):
            raise ValueError("a window needs at least one commit part")
        gadgets = [self._gadget(part.edem) for part in parts]
        if wires is None:
            if any(g.inputs > 1 or g.outputs > 1 for g in gadgets):
                raise ValueError(
                    "a chain needs parts with one code bundle; give wires")
            wires = [(i, 0, i + 1, 0) for i in range(len(parts) - 1)]
        wires = tuple(sorted(tuple(wire) for wire in wires))
        fed, feeding = set(), set()
        for part, output, later, bundle in wires:
            if not (0 <= part < later < len(parts) and output
                    < gadgets[part].outputs and bundle < gadgets[later].inputs):
                raise ValueError(f"wire {(part, output, later, bundle)} joins "
                                 "no bundles of earlier and later parts")
            if (part, output) in feeding or (later, bundle) in fed:
                raise ValueError("a code bundle is wired twice")
            feeding.add((part, output))
            fed.add((later, bundle))
        ports = []
        for side, kinds, wired, count in (("past", past, fed, "inputs"),
                                          ("future", future, feeding,
                                           "outputs")):
            opened = [(part, bundle)
                      for part, gadget in enumerate(gadgets)
                      for bundle in range(getattr(gadget, count))
                      if (part, bundle) not in wired]
            if isinstance(kinds, str):
                kinds = [kinds] * len(opened)
            if len(kinds) != len(opened):
                raise ValueError(
                    f"the window has {len(opened)} {side} ports, not "
                    f"{len(kinds)}")
            for index, ((part, bundle), kind) in enumerate(zip(opened, kinds)):
                if kind not in KINDS:
                    raise ValueError(f"unknown port kind {kind!r}")
                ports.append(Port(f"{side}[{index}]", part, bundle, kind, side))

        rows, _ = self._read(gadgets, _Flow(gadgets, wires))
        # The logical rows are the observables of the commit parts and the
        # logical coordinates of the wires that leave them, whether or not a
        # column flips them.
        commit = [
            index for index, part in enumerate(parts) if part.zone == "commit"
        ]
        target = {(part, output): later for part, output, later, _ in wires}
        logical_rows = [("observable", part, index)
                        for part in commit
                        for index in range(sum(gadgets[part].observables))]
        for part in commit:
            for output, size in enumerate(gadgets[part].logicals):
                if target.get((part, output)) not in commit:
                    logical_rows += [("wire", part, output, coordinate)
                                     for coordinate in range(size)]
        return WindowStructure(parts, wires, tuple(ports), rule, tuple(rows),
                               tuple(logical_rows))

    @staticmethod
    def _read(gadgets, flow) -> tuple[list, dict]:
        """The rows of a diagram, and per detector that is not a row the
        open input bundles ``(part, bundle)`` it answers to. A detector is a
        row unless it answers to an open input."""
        rows, behind = [], {}
        for part, gadget in enumerate(gadgets):
            answers = flow.answers(part)
            for detector in range(sum(gadget.detectors)):
                inputs = answers.get(detector, ())
                # A detector reads generator k of a wire as its syndrome
                # coordinate plus its virtual outcome, so the two cancel here.
                if any(coordinate[2] == _LOGICAL
                       for coordinate in inputs) or _open_detectors(inputs):
                    raise ValueError(
                        "a detector reads an input wire other than through "
                        "its open detectors")
                if inputs:
                    behind[part,
                           detector] = {(wire[0], wire[1]) for wire in inputs}
                else:
                    rows.append((part, detector))
        return rows, behind

    def window(self, parts, **arguments) -> int:
        """The index of the window that ``parts`` describe, built once.

        Arguments are those of ``structure``. Raises if the commit rule
        refuses a column, for example one that a window with more buffer
        would hold whole.
        """
        structure = self.structure(parts, **arguments)
        for index, known in self.structures.items():
            if known == structure:
                return index
        window, decomposition = self._bind(structure)
        self.windows.append(window)
        index = len(self.windows) - 1
        self.structures[index] = structure
        self.decompositions[index] = decomposition
        return index

    def _bind(self, structure: WindowStructure) -> tuple[Window, tuple]:
        """The window of a structure, and the faults of each of its columns
        as ``(part, fault)``."""
        parts = structure.parts
        gadgets = [self._gadget(part.edem) for part in parts]
        flow = _Flow(gadgets, structure.wires)
        kind = {
            (port.side, port.part, port.bundle): port.kind
            for port in structure.ports
        }
        rows, logical_rows = structure.rows, structure.logical_rows
        behind = {
            detector: {kind["past", *bundle] for bundle in bundles}
            for detector, bundles in self._read(gadgets, flow)[1].items()
        }
        row_of = {row: index for index, row in enumerate(rows)}
        commit = frozenset(
            index for index, part in enumerate(parts) if part.zone == "commit")
        commit_rows = {
            index for (part, _), index in row_of.items() if part in commit
        }

        # What a committed column does to logical values is followed through
        # the commit parts only.
        inside = _Flow(gadgets, structure.wires, allowed=commit)
        logical_of = {entry: index for index, entry in enumerate(logical_rows)}

        # The columns, as the commit rule decides them.
        decide = COMMIT_RULES[structure.rule]
        columns = {}
        for part, gadget in enumerate(gadgets):
            fault = 0
            for port, priors in enumerate(gadget.priors):
                for column, prior in enumerate(priors):
                    detectors, _, opened = flow.effect(part, (port, column))
                    flipped = tuple(
                        sorted(row_of[d] for d in detectors if d in row_of))
                    crossed = {
                        crossing
                        for detector in detectors if detector not in row_of
                        for crossing in behind[detector]
                    } | {
                        kind["future", *wire]
                        for wire in _open_detectors(opened)
                    }
                    try:
                        decision = decide(
                            Fault(zone=parts[part].zone,
                                  rows=flipped,
                                  commit_rows=any(
                                      row in commit_rows for row in flipped),
                                  rough="rough" in crossed,
                                  smooth="smooth" in crossed))
                    except ValueError as error:
                        raise ValueError(
                            f"part {part}, fault {fault}: {error}") from None
                    if decision != "leave":
                        logical = ()
                        if decision == "commit":
                            _, observables, leaving = inside.effect(
                                part, (port, column))
                            logical = tuple(
                                sorted([("observable", *o)
                                        for o in observables] +
                                       [("wire", p, b, row)
                                        for p, b, coordinate, row in leaving
                                        if coordinate == _LOGICAL]))
                            if any(entry not in logical_of
                                   for entry in logical):
                                raise ValueError(
                                    f"part {part}, fault {fault}: a committed "
                                    "column flips a logical value that is not "
                                    "a logical row of the window")
                        key = (decision == "commit", flipped, logical)
                        probability, faults = columns.get(key, (0.0, []))
                        faults.append((part, fault))
                        columns[key] = (_either(probability, prior), faults)
                    fault += 1

        # Committed columns first; then by what they flip.
        order = sorted(columns, key=lambda key: (not key[0], key[1], key[2]))
        checks = [[] for _ in rows]
        logical = [[] for _ in logical_rows]
        for index, (_, flipped, entries) in enumerate(order):
            for row in flipped:
                checks[row].append(index)
            for entry in entries:
                logical[logical_of[entry]].append(index)
        window = Window(checks=tuple(tuple(row) for row in checks),
                        priors=tuple(columns[key][0] for key in order),
                        logical=tuple(tuple(row) for row in logical),
                        committed=sum(1 for key in order if key[0]))
        return window, tuple(tuple(columns[key][1]) for key in order)

    def place(self, window: int, occurrences) -> PlacedWindow:
        """Place a window built from gadget EDEMs, by the occurrence of
        each of its parts.

        The placement says, in the program, which detector each row is, which
        observables each logical row flips and which faults each column
        stands for. A window that was not built here has no parts; append its
        ``PlacedWindow`` to ``placed`` instead.
        """
        if window not in self.structures:
            raise ValueError("the window was not built from gadget EDEMs, so "
                             "it has no parts to bind")
        structure = self.structures[window]
        binding = tuple(occurrences)
        if len(binding) != len(structure.parts) or len(
                set(binding)) != len(binding):
            raise ValueError("a binding names one occurrence per part")
        for part, occurrence in zip(structure.parts, binding):
            if not 0 <= occurrence < len(self.plan.occurrences):
                raise ValueError("a binding names an occurrence the program "
                                 "lacks")
            if self.plan.occurrences[occurrence].edem != part.edem:
                raise ValueError(
                    f"occurrence {occurrence} is not a use of EDEM "
                    f"{part.edem}")
        for part, output, later, bundle in structure.wires:
            if self._wired.get(
                (binding[part], output)) != (binding[later], bundle):
                raise ValueError("the program does not wire the occurrences "
                                 "as the window wires its parts")
        part_of = {occurrence: part for part, occurrence in enumerate(binding)}
        wires = set(structure.wires)
        for (node, output), (later, bundle) in self._wired.items():
            if (node in part_of and later in part_of and
                (part_of[node], output, part_of[later], bundle) not in wires):
                raise ValueError("the program wires two bound occurrences "
                                 "that the window does not wire")
        composition = self.composition
        measurements, detector_map = self._measurements(structure, binding)
        if self.detector_maps.setdefault(window, detector_map) != detector_map:
            raise ValueError(
                "the rows of the window read other measurements here than "
                "where it was placed before")
        placed = PlacedWindow(
            window=window,
            measurements=measurements,
            detectors=tuple(composition.detector_start[binding[part]] + detector
                            for part, detector in structure.rows),
            observables=tuple(
                self._observables(binding[part], entry, where)
                for entry, part, *where in structure.logical_rows),
            faults=tuple(
                tuple(composition.fault_start[binding[part]] + fault
                      for part, fault in column)
                for column in self.decompositions[window]))
        self.placed.append(placed)
        return placed

    def _measurements(self, structure: WindowStructure,
                      binding) -> tuple[Row, tuple]:
        """The program measurements of a built window's parts, in the order
        of parts, and the window's rows as parities of them."""
        plan, local = self.plan, {}
        for occurrence in binding:
            found = plan.occurrences[occurrence]
            for measurement in range(
                    found.measurement_offset,
                    found.measurement_offset + found.measurement_count):
                local[measurement] = len(local)
        constant, rows = plan.constant_measurement, []
        for part, detector in structure.rows:
            row = set(plan.occurrences[binding[part]].detectors[detector])
            if not row - {constant} <= local.keys():
                raise ValueError(
                    "a row of the window reads a measurement outside its "
                    "parts")
            rows.append(
                (tuple(sorted(local[m] for m in row - {constant})), constant
                 in row))
        return tuple(local), tuple(rows)

    def _observables(self, occurrence: int, entry: str, where) -> Row:
        """The program observables that a logical row of a built window
        flips, for the occurrence of the row's part."""
        composition = self.composition
        if entry == "observable":
            return (composition.observable_start[occurrence] + where[0],)
        output, coordinate = where
        return tuple(
            sorted(
                composition.wire_observables(occurrence, output).get(
                    (_LOGICAL, coordinate), ())))

    @property
    def composition(self) -> Composition:
        """The program put together from single gadgets, for placing built
        windows and for ``check``."""
        if self._composition is None:
            self._composition = Composition(self.plan)
        return self._composition

    def unsettled(self) -> tuple[int, ...]:
        """The program detectors that no placed window settles.

        A placed window settles a detector if it reads it and commits every
        one of its columns that flips it. Whatever else flips the detector
        then reaches the window as a delta, so once it has explained its
        syndrome the committed faults of all windows account for the
        detector. A detector that no window settles may keep a residual:
        each window that reads it can explain it with a column that it does
        not commit.
        """
        settled = set()
        for placed in self.placed:
            window = self.windows[placed.window]
            settled.update(
                detector
                for detector, columns in zip(placed.detectors, window.checks)
                if all(column < window.committed for column in columns))
        return tuple(
            sorted(set(range(self.composition.detector_count)) - settled))

    def _program_rows(self) -> list[tuple[frozenset, bool]]:
        """Each program detector as measurements and a constant."""
        constant = self.plan.constant_measurement
        return [(frozenset(row) - {constant}, constant in row)
                for occurrence in self.plan.occurrences
                for row in occurrence.detectors]

    def _validate(self):
        """Raise unless the windows and placements are well formed.

        A window commits no more columns than it has, its rows name its
        columns and its logical rows its committed columns, each once, and
        its priors are probabilities. A placed window names a detector per
        row, the observables of each logical row and the faults of each
        column; the detectors are distinct, a fault is in at most one
        column, and a committed column names at least one fault. If the registry has detector maps, the map of a window
        has a parity per row, and through the measurements of each of its
        placements it gives the program's parity of each detector.
        ``check`` and ``data`` call this.
        """
        composition = self.composition
        for index, window in enumerate(self.windows):
            columns = window.columns
            if not 0 <= window.committed <= columns:
                raise ValueError(
                    f"window {index} commits more columns than it has")
            if any(not 0 <= prior <= 1 for prior in window.priors):
                raise ValueError(
                    f"a prior of window {index} is not a probability")
            for rows, size, what in ((window.checks, columns, "a column"),
                                     (window.logical, window.committed,
                                      "a committed column")):
                for row in rows:
                    if len(set(row)) != len(row) or any(
                            not 0 <= column < size for column in row):
                        raise ValueError(
                            f"a row of window {index} does not name {what} "
                            "of the window, or names one twice")
        if self.detector_maps.keys() - set(range(len(self.windows))):
            raise ValueError("a detector map is of a window the registry "
                             "lacks")
        program = None
        for index, placed in enumerate(self.placed):
            if not 0 <= placed.window < len(self.windows):
                raise ValueError(f"placed window {index} names a window the "
                                 "registry lacks")
            window = self.windows[placed.window]
            if (len(placed.detectors) != len(window.checks) or
                    len(placed.observables) != len(window.logical) or
                    len(placed.faults) != window.columns):
                raise ValueError(
                    f"placed window {index} does not name a detector per "
                    "row, the observables of each logical row and the faults "
                    "of each column")
            if len(set(placed.detectors)) != len(placed.detectors) or any(
                    not 0 <= detector < composition.detector_count
                    for detector in placed.detectors):
                raise ValueError(f"the rows of placed window {index} are not "
                                 "distinct detectors of the program")
            if any(not 0 <= observable < len(self.plan.observables)
                   for entry in placed.observables
                   for observable in entry):
                raise ValueError(f"a logical row of placed window {index} "
                                 "names an observable the program lacks")
            faults = [fault for column in placed.faults for fault in column]
            if any(not 0 <= fault < composition.fault_count
                   for fault in faults):
                raise ValueError(f"a column of placed window {index} "
                                 "names a fault the program lacks")
            if len(set(faults)) != len(faults):
                raise ValueError(f"placed window {index} has a fault in two "
                                 "of its columns")
            if any(not column for column in placed.faults[:window.committed]):
                raise ValueError(
                    f"a committed column of placed window {index} names no "
                    "fault of the program; only a column that is not "
                    "committed may stand for something outside the program")
            detector_map = self.detector_maps.get(placed.window)
            if detector_map is None or placed.measurements is None:
                continue
            measurements = placed.measurements
            stream = self.plan.measurement_count
            if len(set(measurements)) != len(measurements) or any(
                    not 0 <= measurement < stream or
                    measurement == self.plan.constant_measurement
                    for measurement in measurements):
                raise ValueError(
                    f"the measurements of placed window {index} are not "
                    "distinct measurements of the program")
            if len(detector_map) != len(window.checks):
                raise ValueError(f"the detector map of window "
                                 f"{placed.window} needs a parity per row")
            if program is None:
                program = self._program_rows()
            for detector, (row, constant) in zip(placed.detectors,
                                                 detector_map):
                if len(set(row)) != len(row) or any(
                        not 0 <= measurement < len(measurements)
                        for measurement in row):
                    raise ValueError(
                        f"the detector map of window {placed.window} names "
                        f"a measurement that placed window {index} lacks, "
                        "or names one twice")
                if (frozenset(measurements[measurement] for measurement in row),
                        bool(constant)) != program[detector]:
                    raise ValueError(
                        f"the detector map of placed window {index} does "
                        f"not give the program's detector {detector}")

    def check(self, *, zero_residual: bool = True) -> tuple[frozenset, ...]:
        """Compare the placed windows with the detector error model of the program.

        Raises unless every fault of the program that flips a detector is
        committed by exactly one placed window; every column of a placed
        window does, on its rows, what its faults do in the program, has the
        probability that an odd number of them occur, and, if committed,
        does nothing else and flips the observables its logical rows say;
        a column that is not committed may name no fault, and then stands
        for something outside the program with the prior it was given; no
        two columns of a placed window flip the same rows unless a
        decoder's choice between them changes neither what the window
        commits nor the observables it flips;
        every other fault that flips a row which a placed window settles is
        committed by a placed window that commits no fault this window
        holds as a column; and those dependencies have an order. A window
        settles a row if it commits every one of its columns that flips the
        row; a row it does not settle it can explain with a column it does
        not commit, so it does not wait for what flips that row. Returns,
        per placed window, the placed windows it depends on.

        With ``zero_residual``, raises as well if a detector is left that no
        placed window settles (see ``unsettled``). Windows that are decoded
        without waiting for each other leave such detectors where they
        overlap; pass ``False`` to accept them.

        Every fault of the program is visited once, to find which window
        commits it. Per placed window, only the faults that flip one of its
        rows are visited, with those it holds as columns.
        """
        self._validate()
        composition = self.composition
        effects, flipping = {}, {}
        for occurrence in range(len(self.plan.occurrences)):
            for fault, detectors, observables, prior in composition.columns(
                    occurrence):
                effects[fault] = (detectors, set(observables), prior)
                for detector in detectors:
                    flipping.setdefault(detector, []).append(fault)
        owner, held = {}, []
        for index, placed in enumerate(self.placed):
            window = self.windows[placed.window]
            columns = {}
            for column, faults in enumerate(placed.faults):
                for fault in faults:
                    columns[fault] = column
                    if column < window.committed:
                        if fault in owner:
                            raise ValueError(
                                f"windows {owner[fault]} and {index} both "
                                "commit a fault")
                        owner[fault] = index
            held.append(columns)
        if any(detectors and fault not in owner
               for fault, (detectors, _, _) in effects.items()):
            raise ValueError("a fault that flips a detector is committed by "
                             "no window")

        depends = []
        for index, placed in enumerate(self.placed):
            window = self.windows[placed.window]
            row_of = {
                detector: row for row, detector in enumerate(placed.detectors)
            }
            flips = [[] for _ in range(window.columns)]
            for row, columns in enumerate(window.checks):
                for column in columns:
                    flips[column].append(row)
            said = [set() for _ in range(window.columns)]
            for entry, columns in zip(placed.observables, window.logical):
                for column in columns:
                    said[column].symmetric_difference_update(entry)
            for column, faults in enumerate(placed.faults):
                if not faults:
                    # A column that stands for something outside the
                    # program, such as an unknown neighbor: its prior is
                    # taken as given.
                    continue
                odd = 0.0
                for fault in faults:
                    odd = _either(odd, effects[fault][2])
                if not math.isclose(window.priors[column], odd,
                                    rel_tol=1e-9,
                                    abs_tol=0.0):
                    raise ValueError(
                        f"a column of window {index} does not have the "
                        "probability that its faults give in the program")
            # Columns with the same rows look alike to a decoder. Which of
            # them it picks must change neither what the window commits nor
            # the observables it flips. A column that is not committed and
            # does in the program exactly what a committed one does is the
            # same event under another name, and is no conflict.
            alike = {}
            for column in range(window.columns):
                if flips[column]:
                    alike.setdefault(tuple(flips[column]), []).append(column)
            for rows, columns in alike.items():
                first = columns[0]
                if first >= window.committed:
                    continue
                detectors = [placed.detectors[row] for row in rows]
                for other in columns[1:]:
                    if other < window.committed:
                        if said[first] == said[other]:
                            continue
                        raise ValueError(
                            f"placed window {index}: committed columns "
                            f"{first} and {other} flip the same rows "
                            f"(detectors {detectors} of the program) but "
                            f"different observables ({sorted(said[first])} "
                            f"and {sorted(said[other])}). A decoder cannot "
                            "tell them apart, so the logical result would "
                            "depend on which one it picks. Give the window "
                            "rows that tell them apart")
                    if placed.faults[other] and all(
                            set(effects[fault][0]) == set(detectors) and
                            effects[fault][1] == said[first]
                            for fault in placed.faults[other]):
                        continue
                    beyond = sorted(set().union(*(
                        effects[fault][0] for fault in placed.faults[other])) -
                                    set(detectors))
                    flipped = sorted(set().union(
                        *(effects[fault][1] for fault in placed.faults[other])))
                    does = ("stands for something outside the program"
                            if not placed.faults[other] else
                            f"also flips detectors {beyond} outside the "
                            f"window and flips observables {flipped}, where "
                            f"column {first} flips {sorted(said[first])}")
                    raise ValueError(
                        f"placed window {index}: columns {first} and "
                        f"{other} flip the same rows (detectors "
                        f"{detectors} of the program), but column {first} "
                        f"is committed and column {other} is not, and "
                        f"column {other} {does}. A decoder cannot tell "
                        "them apart, so what the window commits would "
                        "depend on which one it picks. Give the window "
                        "rows that tell them apart, or commit both or "
                        "neither")
            # Only these faults can flip a row or be a column of the window.
            near = set(held[index]).union(
                *(flipping.get(detector, ()) for detector in placed.detectors))
            needed = set()
            tentative = {
                row for column in range(window.committed, window.columns)
                for row in flips[column]
            }
            for fault in sorted(near):
                detectors, observables, _ = effects[fault]
                hit = sorted(row_of[d] for d in detectors if d in row_of)
                column = held[index].get(fault)
                if column is None:
                    # The window waits only for what flips a row it settles.
                    if any(row not in tentative for row in hit):
                        needed.add(owner[fault])
                    continue
                if flips[column] != hit:
                    raise ValueError(
                        f"a column of window {index} does not do on its "
                        "rows what its fault does in the program")
                if column < window.committed and (len(hit) != len(detectors) or
                                                  said[column] != observables):
                    raise ValueError(
                        f"a committed column of window {index} does more "
                        "in the program than the window says")
            for fault in held[index]:
                if owner.get(fault) in needed:
                    raise ValueError(
                        f"window {index} depends on window {owner[fault]}, "
                        "which commits a fault it still holds as a column")
            depends.append(frozenset(needed))

        done = set()
        while len(done) < len(depends):
            ready = {
                index for index, needed in enumerate(depends)
                if index not in done and needed <= done
            }
            if not ready:
                raise ValueError("the windows depend on each other in a cycle")
            done |= ready
        if zero_residual:
            unsettled = self.unsettled()
            if unsettled:
                raise ValueError(
                    f"no placed window settles detector {unsettled[0]} (a "
                    "window must read it and commit every one of its columns "
                    "that flips it); pass zero_residual=False to accept "
                    "windows that leave a residual")
        return tuple(depends)

    def data(self) -> dict:
        """The registry as JSON data.

        ``windows`` and ``placed`` are the registry. ``program`` is what a
        task graph needs of the program to use them: the numbers of its
        measurements, detectors, observables and faults, and the measurement
        maps, ``detectors`` and ``observables``, which give each detector
        and the raw value of each observable as a parity of the measurement
        stream, ``[measurements, constant]``. It also has ``digest``, the
        SHA-256 of ``program.json`` as ``DecodingPlan.write_program`` writes
        it, so that a reader can tell that the two files belong together.

        If every window has a detector map and every placement its
        measurements, ``detector_maps`` has the maps in the order of
        ``windows`` and each placement its ``measurements``; otherwise
        neither is written. Raises if the registry is not well formed.

        Windows that are equal, and have equal detector maps if those are
        written, are written once: the later one takes the index of the
        first, and the windows after it move up. A placement keeps its own
        detectors, observables, faults and measurements. The registry
        itself is not changed, so an index in the file may differ from the
        one in ``windows``.
        """
        self._validate()
        composition, plan = self.composition, self.plan
        mapped = bool(self.windows) and all(
            index in self.detector_maps
            for index in range(len(self.windows))) and all(
                placed.measurements is not None for placed in self.placed)
        # Equal windows share an index in the file.
        kept, written = [], {}
        for index, window in enumerate(self.windows):
            key = (tuple(map(tuple, window.checks)), tuple(window.priors),
                   tuple(map(tuple, window.logical)), window.committed,
                   tuple((tuple(row), bool(flip))
                         for row, flip in self.detector_maps[index])
                   if mapped else None)
            if key not in written:
                written[key] = len(kept)
                kept.append(index)
            written[index] = written[key]
        return {
            "schema": WINDOWS_SCHEMA,
            "windows": [{
                "checks": self.windows[index].checks,
                "priors": self.windows[index].priors,
                "logical": self.windows[index].logical,
                "committed": self.windows[index].committed,
            } for index in kept],
            **({
                "detector_maps": [[[row, bool(flip)] for row, flip in self.detector_maps[index]] for index in kept]
            } if mapped else {}),
            "placed": [{
                "window": written[placed.window],
                "detectors": placed.detectors,
                "observables": placed.observables,
                "faults": placed.faults,
                **({
                    "measurements": placed.measurements
                } if mapped else {}),
            } for placed in self.placed],
            "program": _program_data(plan, composition,
                                     observable_count=len(plan.observables),
                                     fault_count=composition.fault_count),
        }

    def write(self, directory) -> Path:
        """Write ``windows.json`` next to the program bundle."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "windows.json"
        path.write_text(json.dumps(self.data(), indent=1) + "\n")
        return path


__all__ = [
    "COMMIT_RULES", "KINDS", "WINDOWS_SCHEMA", "ZONES", "Fault", "Part",
    "PlacedWindow", "Port", "Window", "WindowRegistry", "WindowStructure"
]
