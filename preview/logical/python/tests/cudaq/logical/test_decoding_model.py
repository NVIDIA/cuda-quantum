# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""The model of a whole program, contracted and put together.

The model contracted in one piece is checked against Stim's. The model put
together from single gadgets is checked against that one.
"""

import pytest

import cudaq.logical as cql
import cudaq_edem as edem

stim = pytest.importorskip("stim", minversion="1.16")

pytestmark = pytest.mark.skipif(
    not hasattr(edem, "Diagram"),
    reason="this cudaq-edem has no diagram contraction")


def either(p, q):
    return p * (1 - q) + q * (1 - p)


def test_the_programs_model_is_the_circuits_error_model(surface_program):
    """One contraction of the gadget models gives Stim's error model, with
    every column still belonging to one occurrence."""
    calls, arguments, plan, model = surface_program(6, gate=2)
    circuit = stim.Circuit(cql.compiler.emit_stim(calls, **arguments))
    assert len(model.detector_occurrence) == circuit.num_detectors
    assert list(model.occurrence) == sorted(model.occurrence)
    assert list(model.detector_occurrence) == [
        node for node, occurrence in enumerate(plan.occurrences)
        for _ in occurrence.detectors
    ]
    found = {}
    for rows, observables, prior in zip(model.checks, model.observables,
                                        model.priors):
        support = tuple(
            sorted([f"D{d}" for d in rows] + [f"L{o}" for o in observables]))
        if support:
            found[support] = either(found.get(support, 0.0), prior)
    expected = {}
    for instruction in circuit.detector_error_model().flattened():
        if instruction.type == "error":
            support = tuple(sorted(str(t) for t in instruction.targets_copy()))
            expected[support] = instruction.args_copy()[0]
    assert found == pytest.approx(expected, abs=1e-12, rel=0)
    # A fault flips detectors of its own occurrence or of later ones.
    assert all(
        model.detector_occurrence[d] >= node
        for node, rows in zip(model.occurrence, model.checks) for d in rows)


@pytest.mark.parametrize("layers, gate", [(18, None), (9, 4), (6, 2)])
def test_the_model_put_together_from_single_gadgets_is_the_same(
        surface_program, layers, gate):
    _, _, plan, model = surface_program(layers, gate)
    composed = cql.decoding.ProgramDem.composed(plan)
    assert (composed.checks, composed.observables, composed.occurrence,
            composed.detector_occurrence) == (model.checks, model.observables,
                                              model.occurrence,
                                              model.detector_occurrence)
    assert composed.priors == pytest.approx(model.priors, abs=1e-15, rel=0)


def test_what_a_gadget_lets_through(surface_program):
    """A gadget is opaque if no detector at or after the next gadget
    depends on what came into it. Extraction is; the transversal CX, which
    has no detectors, is not. So the faults that can flip the detectors of
    an occurrence lie in it and in the occurrences before it, back to the
    first opaque one."""
    _, _, plan, _ = surface_program(6, gate=2)
    names = [
        occurrence.gadget.split("_")[-1] for occurrence in plan.occurrences
    ]
    assert names == ["zero", "zero", "sec", "sec", "cx", "sec", "sec", "sec",
                     "sec", "z", "z"]
    composition = cql.decoding.Composition(plan)
    model = [occurrence.model for occurrence in plan.occurrences]
    past = composition.sees_past
    assert past(model[2], 0, model[5], 0) == frozenset()
    assert past(model[0], 0, model[2], 0) == frozenset()
    assert past(model[7], 0, model[9], 0) == frozenset()
    assert past(model[2], 0, model[4], 0) == frozenset()
    assert past(model[4], 0, model[5], 0) == {0, 1} == past(
        model[4], 1, model[6], 0)
    assert composition.upstream({7}) == {5, 7}
    assert composition.upstream({9}) == {7, 9}
    assert composition.upstream({0}) == {0}
    # Through the gate, an extraction sees both patches before it.
    assert composition.upstream({5}) == {2, 3, 4, 5}
    # The columns of an occurrence are those of the program's model.
    whole = cql.decoding.ProgramDem.of(plan)
    for node in (0, 3, 4, 10):
        assert [(detectors, observables)
                for _, detectors, observables, _ in composition.columns(node)
               ] == [(whole.checks[c], whole.observables[c])
                     for c, at in enumerate(whole.occurrence) if at == node]
        assert [fault for fault, *_ in composition.columns(node)
               ] == [c for c, at in enumerate(whole.occurrence) if at == node]
