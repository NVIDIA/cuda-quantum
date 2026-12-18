# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Project a program's grouped fault columns into component-owned windows."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from .compose import Composition
from .plan import MechanismRef
from .window_registry import _program_data


@dataclass(frozen=True)
class FaultComponent:
    """One part of a fault's effect, in program detector/observable coordinates."""

    detectors: tuple[int, ...]
    observables: tuple[int, ...]


@dataclass(frozen=True)
class ComponentWindow:
    """Ordered program detector rows and owned (mechanism, ordinal) pairs."""

    detectors: tuple[int, ...]
    owns: tuple[tuple[MechanismRef, int], ...]


def _coordinates(values, size):
    if (any(type(i) is not int or not 0 <= i < size for i in values) or
            len(set(values)) != len(values)):
        raise ValueError("coordinates must be distinct and in range")


def _encode_window(events, detector_count, decomposition):
    # v2 tags local output indices with bit 31 and separates components of
    # one event with UINT32_MAX. The parent supplies the only prior.
    targets, offsets, priors = [], [0], []
    ids, ordinals, owned = [], [], []
    output_rows = {}
    for identity, (prior, components) in events.items():
        ids.append(identity)
        priors.append(prior)
        for index, (ordinal, rows, outputs, owner) in enumerate(components):
            if index:
                targets.append(0xffffffff)
            targets.extend(rows)
            for output in outputs:
                local = output_rows.setdefault(output, len(output_rows))
                targets.append(0x80000000 | local)
            ordinals.append(ordinal)
            owned.append(int(owner))
        offsets.append(len(targets))
    definition = dict(detector_count=detector_count,
                      output_count=len(output_rows),
                      decomposition=decomposition,
                      errors=dict(probabilities=priors,
                                  offsets=offsets,
                                  targets=targets))
    placement = dict(outputs=[[i] for i in output_rows],
                     event_ids=ids,
                     component_ordinals=ordinals)
    return definition, placement, owned


def component_window_data(plan, windows, *, components, decomposition):
    """Build a proposed v2 registry in program-observable coordinates.

    `components` maps a MechanismRef from plan.mechanisms(occurrence) to an ordered sequence of
    FaultComponent. Unlisted nontrivial faults have one component. Every
    component needs one owner that sees all its detectors. Other windows
    see its local detector projection and carry no output for it.
    """
    composition = Composition(plan)
    windows = tuple(windows)
    if not windows or not plan.observables or not isinstance(
            decomposition, str) or not decomposition:
        raise ValueError(
            "component decoding needs windows, outputs and a decomposition name"
        )
    remaining = dict(components)
    if max(len(plan.observables), composition.detector_count) >= 2**31:
        raise ValueError("program coordinates exceed the v2 target range")
    owners, readers = {}, defaultdict(dict)
    for index, window in enumerate(windows):
        _coordinates(window.detectors, composition.detector_count)
        for local, detector in enumerate(window.detectors):
            readers[detector][index] = local
        for fault, ordinal in window.owns:
            if (not isinstance(fault, MechanismRef) or
                    type(ordinal) is not int or ordinal < 0 or
                (fault, ordinal) in owners):
                raise ValueError("invalid or duplicate component owner")
            owners[fault, ordinal] = index

    events = [{} for _ in windows]
    expected = []
    for node in range(len(plan.occurrences)):
        columns = zip(plan.mechanisms(node),
                      composition.columns(node),
                      strict=True)
        for local, (fault, (_, detectors, outputs,
                            prior)) in enumerate(columns):
            if not 0 <= prior <= 1:
                raise ValueError(
                    f"invalid probability for program fault {fault}")
            if fault in remaining:
                parts = remaining.pop(fault)
            elif detectors or outputs:
                parts = (FaultComponent(detectors, outputs),)
            else:
                continue
            detector_sum, output_sum = set(), set()
            for ordinal, part in enumerate(parts):
                _coordinates(part.detectors, composition.detector_count)
                _coordinates(part.observables, len(plan.observables))
                detector_sum.symmetric_difference_update(part.detectors)
                output_sum.symmetric_difference_update(part.observables)
                if (fault, ordinal) not in owners:
                    raise ValueError(
                        f"missing owner for component {(fault, ordinal)}")
                owner = owners.pop((fault, ordinal))
                expected.append((node, local, ordinal))
                rows = defaultdict(list)
                for detector in part.detectors:
                    for index, row in readers[detector].items():
                        rows[index].append(row)
                if len(rows[owner]) != len(part.detectors):
                    raise ValueError(
                        "owner does not see the complete component")
                for index, visible in rows.items():
                    _, group = events[index].setdefault((node, local),
                                                        (prior, []))
                    group.append((ordinal, sorted(visible),
                                  part.observables if index == owner else
                                  (), index == owner))
            if detector_sum != set(detectors) or output_sum != set(outputs):
                raise ValueError(
                    f"components do not XOR to program fault {fault}")
    if remaining:
        raise ValueError(
            "decomposition names an unknown mechanism or law group")
    if owners:
        raise ValueError("ownership names a nonexistent component")

    definitions, placed, ownership = [], [], []
    by_model = {}
    for index, window in enumerate(windows):
        model, placement, owned = _encode_window(events[index],
                                                 len(window.detectors),
                                                 decomposition)
        key = json.dumps(model)
        if key not in by_model:
            by_model[key] = len(definitions)
            definitions.append(model)
        placed.append(
            dict(placement,
                 window=by_model[key],
                 target=index,
                 detectors=window.detectors))
        ownership.append(owned)

    program = _program_data(plan,
                            composition,
                            coordinate_space="program_observables",
                            output_count=len(plan.observables),
                            detector_ids=list(range(
                                composition.detector_count)))
    return dict(schema="cudaq.logical.window-registry/v2",
                program=program,
                windows=definitions,
                placed=placed,
                strategy=dict(kind="component_contributions",
                              ownership_unit="component",
                              output_semantics="owner_filtered",
                              combination="xor_contributions",
                              handoff="none",
                              residual="accepted",
                              required_result="observables",
                              owned_components=ownership,
                              expected_components=expected))


def emit_component_windows(plan, directory, *, windows, components,
                           decomposition):
    """Check the component decomposition and write the program and windows.json."""
    data = component_window_data(plan,
                                 windows,
                                 components=components,
                                 decomposition=decomposition)
    plan.write_program(directory)
    path = Path(directory) / "windows.json"
    path.write_text(json.dumps(data, indent=1) + "\n")
    return path
