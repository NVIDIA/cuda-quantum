# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""The DEM of a whole program, contracted and put together.

The DEM contracted in one piece is checked against Stim's. The DEM put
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


def test_the_programs_dem_is_the_circuits_dem(surface_program):
    """One contraction of the gadget EDEMs gives Stim's DEM, with
    every column still belonging to one occurrence."""
    calls, arguments, plan, program_dem = surface_program(6, gate=2)
    circuit = stim.Circuit(cql.compiler.emit_stim(calls, **arguments))
    assert len(program_dem.detector_occurrence) == circuit.num_detectors
    assert list(program_dem.occurrence) == sorted(program_dem.occurrence)
    assert list(program_dem.detector_occurrence) == [
        node for node, occurrence in enumerate(plan.occurrences)
        for _ in occurrence.detectors
    ]
    found = {}
    for rows, observables, prior in zip(program_dem.checks,
                                        program_dem.observables,
                                        program_dem.priors):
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
    assert all(program_dem.detector_occurrence[d] >= node
               for node, rows in zip(program_dem.occurrence, program_dem.checks)
               for d in rows)


@pytest.mark.parametrize("layers, gate", [(18, None), (9, 4), (6, 2)])
def test_the_dem_put_together_from_single_gadgets_is_the_same(
        surface_program, layers, gate):
    _, _, plan, program_dem = surface_program(layers, gate)
    composed = cql.decoding.ProgramDem.composed(plan)
    assert (composed.checks, composed.observables, composed.occurrence,
            composed.detector_occurrence) == (program_dem.checks,
                                              program_dem.observables,
                                              program_dem.occurrence,
                                              program_dem.detector_occurrence)
    assert composed.priors == pytest.approx(program_dem.priors,
                                            abs=1e-15,
                                            rel=0)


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
    assert names == [
        "zero", "zero", "sec", "sec", "cx", "sec", "sec", "sec", "sec", "z", "z"
    ]
    composition = cql.decoding.Composition(plan)
    edems = [occurrence.edem for occurrence in plan.occurrences]
    past = composition.sees_past
    assert past(edems[2], 0, edems[5], 0) == frozenset()
    assert past(edems[0], 0, edems[2], 0) == frozenset()
    assert past(edems[7], 0, edems[9], 0) == frozenset()
    assert past(edems[2], 0, edems[4], 0) == frozenset()
    assert past(edems[4], 0, edems[5], 0) == {0, 1} == past(
        edems[4], 1, edems[6], 0)
    assert composition.upstream({7}) == {5, 7}
    assert composition.upstream({9}) == {7, 9}
    assert composition.upstream({0}) == {0}
    # Through the gate, an extraction sees both patches before it.
    assert composition.upstream({5}) == {2, 3, 4, 5}
    # The columns of an occurrence are those of the program's DEM.
    whole = cql.decoding.ProgramDem.of(plan)
    for node in (0, 3, 4, 10):
        assert [(detectors, observables)
                for _, detectors, observables, _ in composition.columns(node)
               ] == [(whole.checks[c], whole.observables[c])
                     for c, at in enumerate(whole.occurrence)
                     if at == node]
        assert [fault for fault, *_ in composition.columns(node)
               ] == [c for c, at in enumerate(whole.occurrence) if at == node]


@pytest.mark.parametrize("read_interface", [True, False])
def test_factorization_checks_propagated_code_coordinates(read_interface):
    P = edem.PortKind
    code = edem.CodePresentation("boundary", 2, 1, 1)

    def block(out, source, rows, columns, entries):
        return edem.MatrixBlock(edem.Endpoint(out, 0), edem.Endpoint(source, 0),
                                edem.SparseMatrix(rows, columns, entries))

    law = edem.FaultDistribution(3, [
        edem.FaultGroup(edem.GroupKind.EXCLUSIVE, [0, 1, 2], [.05] * 3)])
    first = edem.EDEM(codes=[code], outputs=[0], detectors=[2], faults=[law],
                      blocks=[block(P.DETECTOR, P.FAULT, 2, 3,
                                    [(0, 0), (1, 1), (0, 2), (1, 2)]),
                              block(P.LOGICAL, P.FAULT, 2, 3, [(0, 2)])])
    last = edem.EDEM(codes=[code], inputs=[0], detectors=[1],
                     blocks=[block(P.DETECTOR, P.LOGICAL, 1, 2, [(0, 0)])]
                     if read_interface else [])
    plan = cql.decoding.DecodingPlan(
        (first, last), (cql.decoding.Occurrence("first", 0, 0, 2, ((0,), (1,))),
                        cql.decoding.Occurrence("last", 1, 2, 1, ((2,),))),
        (), 3, None, ())
    if read_interface:
        for build in (cql.decoding.ProgramDem.of, cql.decoding.ProgramDem.composed):
            with pytest.raises(ValueError, match="unsupported fault distribution"):
                build(plan)
    else:
        assert cql.decoding.ProgramDem.composed(plan) == cql.decoding.ProgramDem.of(plan)
