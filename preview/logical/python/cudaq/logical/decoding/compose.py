# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""The DEM of a program from its gadgets, a few at a time.

A detector is a linear function of its gadget's faults and of what arrives
on the gadget's input wires. Seen from the gadget before, it is a function
of that gadget's faults and of its input wires, and so on. A gadget is
opaque where every such function vanishes on its inputs: nothing after it
sees what came before it. Which gadgets are opaque is found from the pairs
of gadget definitions that follow each other in the program.

So the columns of one occurrence, with everything they flip, are known from
the occurrence and the few gadgets after it, up to the next opaque ones. No
diagram of more than one gadget is contracted, and nothing of the size of
the program is built, except two things that are small: the numbering of
the program's faults and detectors, and what a wire's state does to the
program's observables. That last part does not stay local, because a
logical flip travels to the measurement.
"""

from __future__ import annotations

from collections import OrderedDict

import cudaq_edem as edem

from .plan import DecodingPlan

_DETECTOR, _OBSERVABLE = edem.PortKind.DETECTOR, edem.PortKind.OBSERVABLE
_FAULT = edem.PortKind.FAULT


def program_diagram(plan: DecodingPlan) -> edem.Diagram:
    """The plan's occurrences as a diagram of its gadget EDEMs.

    A code block is wired from the occurrence that last produced it to the
    next that consumes it. A single-block chain is a program on block zero.
    """
    diagram, last = edem.Diagram(), {}
    for node, occurrence in enumerate(plan.occurrences):
        gadget_edem = plan.edems[occurrence.edem]
        diagram.add(gadget_edem)
        for bundle, block in enumerate(occurrence.blocks or (0,)):
            if gadget_edem.inputs:
                diagram.connect(*last.pop(block), node, bundle)
            if gadget_edem.outputs:
                last[block] = (node, bundle)
    if last:
        raise ValueError("a program must close every code block")
    return diagram


def _add(basis: dict, vector: set) -> bool:
    """Add a vector over GF(2), a set of coordinates, to a basis keyed by
    each member's smallest coordinate. Whether it was new."""
    vector = set(vector)
    while vector:
        pivot = min(vector, key=lambda c: (c[0].value, c[1]))
        if pivot not in basis:
            basis[pivot] = vector
            return True
        vector ^= basis[pivot]
    return False


class _Gadget:
    """A gadget EDEM as sparse maps.

    ``rows[kind, port][row]`` is ``(faults, wires)``: the faults, as
    ``(fault port, column)``, and the input wire coordinates, as ``(input
    bundle, kind, column)``, that flip the row. ``kind`` is a detector, an
    observable, or a component of an output bundle, whose index is then
    ``port``. ``direct`` and ``leaves`` are the same seen from a fault:
    the detector and observable rows it flips, as ``(kind, port, row)``,
    and the output wire coordinates it flips, as ``(bundle, kind, row)``.
    ``logicals`` has, per output bundle, its number of logical coordinates.
    """

    def __init__(self, gadget_edem: edem.EDEM, *, program_faults=None):
        if any(gadget_edem.successes):
            raise ValueError("decoding windows do not support postselection")
        self.inputs, self.outputs = len(gadget_edem.inputs), len(
            gadget_edem.outputs)
        self.logicals = [
            2 * gadget_edem.codes[code].logical_qubit_count
            for code in gadget_edem.outputs
        ]
        self.detectors = list(gadget_edem.detectors)
        self.observables = list(gadget_edem.observables)
        self.rows, self.direct, self.leaves = {}, {}, {}
        for block in gadget_edem.blocks:
            kind, port = block.output.kind, block.output.index
            rows = self.rows.setdefault((kind, port), {})
            for row, column in block.matrix.entries:
                faults, wires = rows.setdefault(row, (set(), set()))
                if block.input.kind != _FAULT:
                    wires.add((block.input.index, block.input.kind, column))
                    continue
                fault = (block.input.index, column)
                faults.add(fault)
                if kind in (_DETECTOR, _OBSERVABLE):
                    self.direct.setdefault(fault, []).append((kind, port, row))
                else:
                    self.leaves.setdefault(fault, []).append((port, kind, row))
        # A downstream gadget can read any outgoing code coordinate. Expose
        # each fault response block to the native law checker, including
        # virtual, syndrome and logical outputs. Dropping those rows can
        # certify independence on a projection where it fails on the wire.
        faults = gadget_edem.faults
        if program_faults is not None:
            faults = program_faults
        elif any(group.kind == edem.GroupKind.EXCLUSIVE
                 for fault in faults
                 for group in fault.groups):
            ports, widths, blocks = {}, [], []
            for block in gadget_edem.blocks:
                if block.input.kind != _FAULT:
                    continue
                key = (block.output.kind, block.output.index)
                if key not in ports:
                    ports[key] = len(widths)
                    widths.append(block.matrix.shape[0])
                blocks.append(
                    edem.MatrixBlock(edem.Endpoint(_DETECTOR, ports[key]),
                                     block.input, block.matrix))
            response = edem.EDEM(faults=faults, detectors=widths, blocks=blocks)
            faults = edem.factorize_dem(edem.project_DEM(response)).faults
        self.priors = []
        for fault in faults:
            priors = [0.0] * fault.size
            for group in fault.groups:
                if group.kind != edem.GroupKind.INDEPENDENT:
                    raise ValueError("a fault law is not independent")
                for column, probability in zip(group.fault_ids,
                                               group.probabilities):
                    priors[column] = probability
            self.priors.append(priors)
        self._pulled = {}

    def pull(self, bundle: int, coordinate) -> frozenset:
        """A coordinate ``(kind, row)`` of output bundle ``bundle`` as a
        function of this gadget's input wires."""
        key = (bundle, coordinate)
        if key not in self._pulled:
            found = self.rows.get((coordinate[0], bundle),
                                  {}).get(coordinate[1])
            self._pulled[key] = frozenset(found[1]) if found else frozenset()
        return self._pulled[key]


class Composition:
    """The columns of a program's DEM, an occurrence at a time.

    ``columns(node)`` are the faults of one occurrence with everything they
    flip, in the program's numbering: faults and detectors are numbered by
    occurrence, then in the order of the occurrence's EDEM, as in
    ``ProgramDem``. ``upstream(nodes)`` are the occurrences whose faults can
    flip a detector of ``nodes``.
    """

    def __init__(self, plan: DecodingPlan, *, keep: int = 256):
        self.plan = plan
        gadgets = {}
        closed_faults = None
        port_offset = 0
        for occurrence in plan.occurrences:
            model = plan.edems[occurrence.edem]
            if occurrence.edem not in gadgets:
                try:
                    gadget = _Gadget(model)
                except ValueError as exc:
                    if "unsupported fault distribution" not in str(exc):
                        raise
                    # Some programs discard the very interface coordinates
                    # that prevented local factorization. Qualify the closed
                    # joint response before reusing its per-group rates.
                    if closed_faults is None:
                        closed = program_diagram(plan).contract()
                        closed_faults = edem.factorize_dem(
                            edem.project_DEM(closed)).faults
                    ports = closed_faults[port_offset:port_offset +
                                          len(model.faults)]
                    gadget = _Gadget(model, program_faults=ports)
                gadgets[occurrence.edem] = gadget
            port_offset += len(model.faults)
        self._edems = [occurrence.edem for occurrence in plan.occurrences]
        self._of = [gadgets[index] for index in self._edems]
        self._source, self._target = {}, {}
        for node, output, target, bundle in program_diagram(plan).wires:
            self._source[target, bundle] = (node, output)
            self._target[node, output] = (target, bundle)

        # The program's numbering.
        self.fault_start, self.detector_start = [], []
        self.observable_start = []
        faults = detectors = observables = 0
        for node, gadget in enumerate(self._of):
            self.fault_start.append(faults)
            self.detector_start.append(detectors)
            self.observable_start.append(observables)
            faults += sum(len(priors) for priors in gadget.priors)
            detectors += sum(gadget.detectors)
            observables += sum(gadget.observables)
            if sum(gadget.detectors) != len(plan.occurrences[node].detectors):
                raise ValueError(
                    "the program's DEM and its measurement layout disagree")
        self.fault_count, self.detector_count = faults, detectors
        if observables != len(plan.observables):
            raise ValueError(
                "the program's DEM and its measurement layout disagree")

        # What can be asked of each input bundle of each gadget definition:
        # its own detectors, and what the gadgets that follow it in this
        # program ask of its outputs. A fixed point over the pairs of
        # definitions that follow each other.
        self._pairs = {(self._edems[node], output, self._edems[target], bundle)
                       for (node, output), (target,
                                            bundle) in self._target.items()}
        self._asked = {}
        for which, gadget in gadgets.items():
            for (kind, _), rows in gadget.rows.items():
                if kind == _DETECTOR:
                    for _, wires in rows.values():
                        self._ask(which, wires)
        self._gadgets = gadgets
        changed = True
        while changed:
            changed = False
            for first, output, second, bundle in self._pairs:
                for function in list(
                        self._asked.get((second, bundle), {}).values()):
                    changed |= self._ask(first,
                                         self._through(first, output, function))
        self._passes = {}
        self._seen, self._observed = {}, None
        self._columns, self._keep = OrderedDict(), keep

    def _ask(self, which, wires) -> bool:
        by_bundle = {}
        for bundle, kind, column in wires:
            by_bundle.setdefault(bundle, set()).add((kind, column))
        return any([
            _add(self._asked.setdefault((which, bundle), {}), function)
            for bundle, function in by_bundle.items()
        ])

    def _through(self, which, output, function) -> set:
        """A function on an output bundle, in terms of the inputs."""
        wires = set()
        for coordinate in function:
            wires ^= self._gadgets[which].pull(output, coordinate)
        return wires

    def sees_past(self, first: int, output: int, second: int,
                  bundle: int) -> frozenset:
        """The input bundles of definition ``first`` that a detector at or
        after definition ``second`` can depend on, where output bundle
        ``output`` of the first is wired to input bundle ``bundle`` of the
        second. Empty where the first gadget is opaque."""
        key = (first, output, second, bundle)
        if key not in self._passes:
            self._passes[key] = frozenset(
                wire[0]
                for function in self._asked.get((second, bundle), {}).values()
                for wire in self._through(first, output, function))
        return self._passes[key]

    def bundles(self, node: int) -> tuple[int, int]:
        """How many input and output code bundles occurrence ``node`` has."""
        return self._of[node].inputs, self._of[node].outputs

    def wire_into(self, node: int, bundle: int):
        """``(occurrence, output bundle)`` wired to an input bundle."""
        return self._source.get((node, bundle))

    def wire_out_of(self, node: int, output: int):
        """``(occurrence, input bundle)`` an output bundle is wired to."""
        return self._target.get((node, output))

    def before(self, node: int, bundle: int) -> set:
        """The occurrences behind input bundle ``bundle`` of ``node``, back
        to the first opaque one on every path: those whose faults a
        detector at or after ``node`` can see through that wire."""
        found, pending, visited = set(), [(node, bundle)], set()
        while pending:
            node, bundle = pending.pop()
            if (node, bundle) in visited:
                continue
            visited.add((node, bundle))
            earlier, output = self._source[node, bundle]
            found.add(earlier)
            pending.extend((earlier, further) for further in self.sees_past(
                self._edems[earlier], output, self._edems[node], bundle))
        return found

    def after(self, node: int, output: int) -> set:
        """The occurrences past output bundle ``output`` of ``node``, up to
        the first opaque one on every path: those with a detector that can
        see, through that wire, what ``node`` puts on it."""
        found, pending, visited = set(), [(node, output)], set()
        while pending:
            key = pending.pop()
            if key in visited or key not in self._target:
                continue
            visited.add(key)
            later, bundle = self._target[key]
            found.add(later)
            for further in range(self._of[later].outputs):
                beyond = self._target.get((later, further))
                if beyond is not None and bundle in self.sees_past(
                        self._edems[later], further, self._edems[beyond[0]],
                        beyond[1]):
                    pending.append((later, further))
        return found

    def upstream(self, nodes) -> set:
        """``nodes`` and the occurrences before them, back to the first
        opaque one on every path."""
        found = set(nodes)
        for node in set(nodes):
            for bundle in range(self._of[node].inputs):
                found |= self.before(node, bundle)
        return found

    def _detectors(self, node, output) -> dict:
        """Per coordinate of an output bundle of ``node``, the detectors
        after it that the coordinate flips."""
        key = (node, output)
        if key in self._seen:
            return self._seen[key]
        found = {}
        if key in self._target:
            after, bundle = self._target[key]
            gadget = self._of[after]
            first = self.detector_start[after]
            for port, size in enumerate(gadget.detectors):
                for row, (_, wires) in gadget.rows.get((_DETECTOR, port),
                                                       {}).items():
                    for wire in wires:
                        if wire[0] == bundle:
                            found.setdefault(wire[1:], set()).add(first + row)
                first += size
            for further in range(gadget.outputs):
                later = self._target.get((after, further))
                if later is None or bundle not in self.sees_past(
                        self._edems[after], further, self._edems[later[0]],
                        later[1]):
                    continue
                for coordinate, flipped in self._detectors(after,
                                                           further).items():
                    for wire in gadget.pull(further, coordinate):
                        if wire[0] == bundle:
                            found.setdefault(
                                wire[1:],
                                set()).symmetric_difference_update(flipped)
        self._seen[key] = {
            c: flipped for c, flipped in found.items() if flipped
        }
        return self._seen[key]

    def _observables(self, node, output) -> dict:
        """Per coordinate of an output bundle of ``node``, the program
        observables it flips. One pass over the program, from its end."""
        if self._observed is None:
            self._observed = {}
            for after in reversed(range(len(self._of))):
                gadget = self._of[after]
                for bundle in range(gadget.inputs):
                    found = {}
                    first = self.observable_start[after]
                    for port, size in enumerate(gadget.observables):
                        for row, (_, wires) in gadget.rows.get(
                            (_OBSERVABLE, port), {}).items():
                            for wire in wires:
                                if wire[0] == bundle:
                                    found.setdefault(wire[1:],
                                                     set()).add(first + row)
                        first += size
                    for further in range(gadget.outputs):
                        for coordinate, flipped in self._observed.get(
                            (after, further), {}).items():
                            for wire in gadget.pull(further, coordinate):
                                if wire[0] == bundle:
                                    found.setdefault(
                                        wire[1:],
                                        set()).symmetric_difference_update(
                                            flipped)
                    self._observed[self._source[after, bundle]] = {
                        c: flipped for c, flipped in found.items() if flipped
                    }
        return self._observed.get((node, output), {})

    def wire_observables(self, node: int, output: int) -> dict:
        """Per coordinate ``(kind, row)`` of an output bundle of ``node``,
        the program observables it flips."""
        return self._observables(node, output)

    def columns(self, node: int) -> tuple:
        """The faults of occurrence ``node`` as ``(fault, detectors,
        observables, prior)``, with ``detectors`` and ``observables``
        sorted."""
        if node in self._columns:
            self._columns.move_to_end(node)
            return self._columns[node]
        gadget = self._of[node]
        starts = {_DETECTOR: [], _OBSERVABLE: []}
        for kind, sizes, first in ((_DETECTOR, gadget.detectors,
                                    self.detector_start[node]),
                                   (_OBSERVABLE, gadget.observables,
                                    self.observable_start[node])):
            for size in sizes:
                starts[kind].append(first)
                first += size
        found, fault = [], self.fault_start[node]
        for port, priors in enumerate(gadget.priors):
            for column, prior in enumerate(priors):
                flipped = {_DETECTOR: set(), _OBSERVABLE: set()}
                for kind, index, row in gadget.direct.get((port, column), ()):
                    flipped[kind].add(starts[kind][index] + row)
                for output, *coordinate in gadget.leaves.get((port, column),
                                                             ()):
                    coordinate = tuple(coordinate)
                    flipped[_DETECTOR] ^= self._detectors(node, output).get(
                        coordinate, set())
                    flipped[_OBSERVABLE] ^= self._observables(node, output).get(
                        coordinate, set())
                found.append((fault, tuple(sorted(flipped[_DETECTOR])),
                              tuple(sorted(flipped[_OBSERVABLE])), prior))
                fault += 1
        self._columns[node] = tuple(found)
        if len(self._columns) > self._keep:
            self._columns.popitem(last=False)
        return self._columns[node]


__all__ = ["Composition", "program_diagram"]
