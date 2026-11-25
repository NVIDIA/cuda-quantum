# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Annotated Stim export for closed profile chains and multi-block programs."""

from __future__ import annotations

from typing import Mapping, Sequence

from .chain import resolve_chain, resolve_program
from .noise import (Depolarize1Placement, StandardDepolarizingNoise,
                    _standard_noise_placement)


def emit_stim(
    profiles,
    *,
    noise: StandardDepolarizingNoise | None = None,
    depolarizations: Mapping[int, Sequence[Depolarize1Placement]] | None = None
) -> str:
    """Export a closed single-block chain of ``GadgetContract`` values.

    The first occurrence prepares one encoded block, interior occurrences
    preserve it, and the last destroys it. Adjacent boundaries must use the
    same code presentation. Output virtual syndromes are substituted into the
    next occurrence's detector rows. Only the last occurrence may declare
    observables; postselection is unsupported. Construction checks structure,
    not ideal detector-contract correctness.

    A program on several code blocks is given as pairs ``(contract, blocks)``
    in stream order, with the rules of ``resolve_program``: a block passes
    from the occurrence that last produced it to the next that consumes it,
    and observables are numbered by occurrence.

    ``depolarizations`` maps occurrence indices to explicit one-qubit noise
    placements, with realization-local sites and carriers. Gate, reset and
    measurement noise is attached to physical operations, not encoded calls.
    The source profiles and their compiled realizations remain unchanged.

    Known limitation: ``fabric.permute`` projects as ordinary SWAPs, which
    receive depolarization when after-Clifford noise is enabled despite
    representing a noiseless relabeling. Preserving this distinction through
    projection and noise policies is future work.

    Returns annotated circuit text directly, without a simulator dependency.
    """
    if noise is None:
        noise = StandardDepolarizingNoise()
    if not isinstance(noise, StandardDepolarizingNoise):
        raise TypeError("noise must be StandardDepolarizingNoise")
    profiles = tuple(profiles)
    placements = dict(depolarizations or {})
    if any(not isinstance(i, int) or isinstance(i, bool) or
           not 0 <= i < len(profiles) for i in placements):
        raise ValueError("depolarization occurrence index is out of range")
    chain = (resolve_program(profiles) if any(
        isinstance(profile, tuple) for profile in profiles) else
             resolve_chain(profiles))

    lines = []

    def append(kind, targets=(), argument=None):
        head = kind if argument is None else f"{kind}({argument})"
        lines.append(" ".join([head, *(str(target) for target in targets)]))

    for occurrence, resolved in enumerate(chain.occurrences):
        projection, carriers = resolved.projection, resolved.carriers
        before, after = _standard_noise_placement(
            projection, noise, placements.get(occurrence, ()))

        def append_noise(channel):
            append(channel.kind, [carriers[q] for q in channel.carriers],
                   channel.probability)

        for index, op in enumerate(projection.instructions):
            for channel in before[index]:
                append_noise(channel)
            targets = [carriers[q] for q in op.carriers]
            if op.kind == "MPP":
                product = "*".join(
                    f"{pauli}{carriers[q]}" for q, pauli in op.paulis)
                append("MPP", [("!" if op.inverted else "") + product])
            elif op.kind in ("M", "MX"):
                append(op.kind, targets)
            elif op.kind in ("R", "RX"):
                append(op.kind, targets)
                for channel in after[index]:
                    append_noise(channel)
            else:
                binary = op.kind in ("CX", "CZ", "SWAP")
                width = 2 if binary else 1
                for start in range(0, len(targets), width):
                    group = targets[start:start + width]
                    append(op.kind, group)
                    if after[index]:
                        append_noise(after[index][start // width])

    measurement_count = chain.measurement_count
    if chain.constant_index is not None:
        append("MPAD", [1])
        measurement_count += 1

    def targets(row):
        return [
            f"rec[{i - measurement_count}]" for i in chain.measurements(row)
        ]

    for row in chain.detectors:
        append("DETECTOR", targets(row))
    for index, row in chain.observables:
        append("OBSERVABLE_INCLUDE", targets(row), index)
    return "\n".join(lines) + "\n"


__all__ = ["emit_stim"]
