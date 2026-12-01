# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""The model of a whole program: every fault with everything it flips.

It can be had in two ways that give the same result: by contracting the
program's gadget models in one piece, or by putting it together from single
gadgets (``compose``). The first is the reference the second is held
against; the second does not need anything of the size of the program to
be contracted.
"""

from __future__ import annotations

from dataclasses import dataclass

import cudaq_edem as edem

from .compose import Composition, program_diagram
from .plan import DecodingPlan, Row


@dataclass(frozen=True, slots=True)
class ProgramDem:
    """The whole program as one model of independent mechanisms.

    Columns are faults, ordered by occurrence. ``checks[c]`` are the program
    detectors column ``c`` flips and ``observables[c]`` the program
    observables; both are sorted. Program detectors are numbered by
    occurrence, then in the order of the occurrence's model, which is the
    order of ``Occurrence.detectors``. ``occurrence[c]`` is the occurrence
    of column ``c`` and ``detector_occurrence[d]`` that of detector ``d``.
    """

    priors: tuple[float, ...]
    checks: tuple[Row, ...]
    observables: tuple[Row, ...]
    occurrence: tuple[int, ...]
    detector_occurrence: tuple[int, ...]

    @classmethod
    def of(cls, plan: DecodingPlan) -> ProgramDem:
        """Contract the plan's gadget models and flatten the result.

        Fault laws are factorized exactly to independent mechanisms;
        unsupported laws raise ``ValueError``. Columns are not merged, so
        each is one fault of one occurrence.
        """
        model = edem.factorize_dem(
            edem.project_DEM(program_diagram(plan).contract()))
        if any(model.successes):
            raise ValueError("decoding windows do not support postselection")
        ports = [(node, port)
                 for node, occurrence in enumerate(plan.occurrences)
                 for port in range(len(plan.models[occurrence.model].faults))]
        if len(ports) != len(model.faults):
            raise ValueError("the program's model lost a fault port")
        offsets, priors, source = [], [], []
        for (node, _), fault in zip(ports, model.faults):
            offsets.append(len(priors))
            priors.extend([0.0] * fault.size)
            source.extend([node] * fault.size)
            for group in fault.groups:
                if group.kind != edem.GroupKind.INDEPENDENT:
                    raise ValueError("a fault law is not independent")
                for column, probability in zip(group.fault_ids,
                                               group.probabilities):
                    priors[offsets[-1] + column] = probability
        owners = [
            node for node, occurrence in enumerate(plan.occurrences)
            for _ in occurrence.detectors
        ]
        if len(owners) != sum(model.detectors) or len(
                plan.observables) != sum(model.observables):
            raise ValueError(
                "the program's model and its measurement layout disagree")
        starts = {}
        for kind, sizes in ((edem.PortKind.DETECTOR, model.detectors),
                            (edem.PortKind.OBSERVABLE, model.observables)):
            start = 0
            for index, size in enumerate(sizes):
                starts[kind, index] = start
                start += size
        flips = {
            edem.PortKind.DETECTOR: [[] for _ in priors],
            edem.PortKind.OBSERVABLE: [[] for _ in priors],
        }
        for block in model.blocks:
            kind, offset = block.output.kind, offsets[block.input.index]
            first = starts[kind, block.output.index]
            for row, column in block.matrix.entries:
                flips[kind][offset + column].append(first + row)

        def freeze(kind):
            return tuple(tuple(sorted(rows)) for rows in flips[kind])

        return cls(tuple(priors), freeze(edem.PortKind.DETECTOR),
                   freeze(edem.PortKind.OBSERVABLE), tuple(source),
                   tuple(owners))

    @classmethod
    def composed(cls, plan: DecodingPlan) -> ProgramDem:
        """The same model, put together from single gadgets.

        Nothing is contracted beyond one gadget at a time; see ``compose``.
        Equal to ``of(plan)``.
        """
        composition = Composition(plan)
        columns = [
            column for node in range(len(plan.occurrences))
            for column in composition.columns(node)
        ]
        return cls(
            tuple(prior for *_, prior in columns),
            tuple(detectors for _, detectors, _, _ in columns),
            tuple(observables for _, _, observables, _ in columns),
            tuple(node for node in range(len(plan.occurrences))
                  for _ in composition.columns(node)),
            tuple(node for node, occurrence in enumerate(plan.occurrences)
                  for _ in occurrence.detectors))


__all__ = ["ProgramDem"]
