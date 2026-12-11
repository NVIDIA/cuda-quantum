# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Windows, their registry and its check, and windows built from gadget
EDEMs."""

import dataclasses
import hashlib
import json
import random

import pytest

import cudaq.logical as cql

LAYERS = 18


def zones():
    """One function per zone, from an EDEM to a part."""
    return (
        (lambda edem, zone=zone: (edem, zone)) for zone in cql.decoding.ZONES)


def memory_edems(plan):
    return tuple(plan.occurrences[layer].edem for layer in (0, 1, LAYERS - 1))


def two_layers(plan, rule="by-detector"):
    """Two-layer parallel windows for an 18-layer memory, written out.

    Three layers are committed at a time. Every other group, starting with
    the first, is a layer A window with buffer on both sides and rough
    ports. The groups in between are layer B windows with smooth ports. The
    part in front of a window gives faults, not rows.

    With the ``by-detector`` rule a layer B window is that part and its
    three layers, all committed. With the ``by-source`` rule the layers next
    to it are incoming buffers.
    """
    prepare, extract, measure = memory_edems(plan)
    commit, buffer, incoming = zones()
    registry = cql.decoding.WindowRegistry(plan)
    first = registry.window(
        [commit(prepare), commit(extract),
         commit(extract)] + [buffer(extract)] * 3,
        rule=rule)
    middle = registry.window([buffer(extract)] * 4 + [commit(extract)] * 3 +
                             [buffer(extract)] * 3,
                             rule=rule)
    last = registry.window([buffer(extract)] * 4 + [commit(extract)] * 3 +
                           [buffer(extract)] * 2 + [buffer(measure)],
                           rule=rule)
    registry.place(first, range(0, 6))
    registry.place(middle, range(2, 12))
    registry.place(last, range(8, 18))
    if rule == "by-detector":
        between = registry.window([buffer(extract)] + [commit(extract)] * 3,
                                  past="smooth",
                                  future="smooth")
        end = registry.window([buffer(extract)] + [commit(extract)] * 2 +
                              [commit(measure)],
                              past="smooth")
        registry.place(between, range(2, 6))
        registry.place(between, range(8, 12))
    else:
        between = registry.window([incoming(extract)] + [commit(extract)] * 3 +
                                  [incoming(extract)],
                                  past="smooth",
                                  future="smooth",
                                  rule=rule)
        end = registry.window([incoming(extract)] + [commit(extract)] * 2 +
                              [commit(measure)],
                              past="smooth",
                              rule=rule)
        registry.place(between, range(2, 7))
        registry.place(between, range(8, 13))
    registry.place(end, range(14, 18))
    return registry


def sliding(plan, rule="by-detector"):
    """Sliding windows for an 18-layer memory: each commits three layers and
    has three layers of buffer after them. Under the ``by-source`` rule the
    part in front of a window is an incoming buffer; the window before
    commits it."""
    prepare, extract, measure = memory_edems(plan)
    front = "buffer" if rule == "by-detector" else "incoming-buffer"
    registry = cql.decoding.WindowRegistry(plan)
    first = registry.window([(prepare, "commit")] + [(extract, "commit")] * 2 +
                            [(extract, "buffer")] * 3,
                            rule=rule)
    later = registry.window([(extract, front)] + [(extract, "commit")] * 3 +
                            [(extract, "buffer")] * 3,
                            past="smooth",
                            rule=rule)
    fifth = registry.window([(extract, front)] + [(extract, "commit")] * 3 +
                            [(extract, "buffer")] * 2 + [(measure, "buffer")],
                            past="smooth",
                            rule=rule)
    last = registry.window([(extract, front)] + [(extract, "commit")] * 2 +
                           [(measure, "commit")],
                           past="smooth",
                           rule=rule)
    registry.place(first, range(0, 6))
    for start in (3, 6, 9):
        registry.place(later, range(start - 1, start + 6))
    registry.place(fifth, range(11, 18))
    registry.place(last, range(14, 18))
    return registry


@pytest.fixture(scope="module")
def registry(surface_program):
    return two_layers(surface_program(LAYERS)[2])


def committed_reach(registry, index):
    """For a window built from parts: the parts whose rows the committed
    columns flip, and the parts whose faults they are."""
    window = registry.windows[index]
    rows = registry.structures[index].rows
    flipped = {
        rows[row][0]
        for row, columns in enumerate(window.checks)
        if any(column < window.committed for column in columns)
    }
    sources = {
        part for faults in registry.decompositions[index][:window.committed]
        for part, _ in faults
    }
    return flipped, sources


def tamper(registry, placed, **fields):
    """Replace fields of the window that a placed window uses."""
    index = registry.placed[placed].window
    registry.windows[index] = dataclasses.replace(registry.windows[index],
                                                  **fields)
    return registry.windows[index]


def test_a_window_is_a_small_dem_and_what_it_answers_for(registry):
    window = registry.windows[registry.placed[1].window]
    assert {field.name for field in dataclasses.fields(window)
           } == {"checks", "priors", "logical", "committed"}
    assert len(window.checks) == 72
    assert (window.columns, window.committed) == (939, 417)
    assert len(window.priors) == window.columns
    assert len(window.logical) == 2
    assert all(
        column < window.committed for row in window.logical for column in row)


def test_a_layer_a_window_reads_all_but_its_first_round(registry):
    index = registry.placed[1].window
    structure = registry.structures[index]
    assert structure.rule == "by-detector"
    assert [(port.label, port.side, port.kind) for port in structure.ports
           ] == [("past[0]", "past", "rough"), ("future[0]", "future", "rough")]
    # Eight detectors a round at distance 3; the detectors of the first part
    # answer to the input and are not rows.
    assert len(structure.rows) == 72
    assert {part for part, _ in structure.rows} == set(range(1, 10))
    # A committed column flips a detector of the commit parts. It may be a
    # fault of the part before them, and may also flip the rows next to them.
    assert committed_reach(registry, index) == ({3, 4, 5, 6, 7}, {3, 4, 5, 6})
    # What the committed columns do to logical values is said on the wire
    # leaving the last commit part: both of its logical coordinates are rows,
    # whether or not a column flips them.
    assert structure.logical_rows == (("wire", 6, 0, 0), ("wire", 6, 0, 1))


def test_a_layer_b_window_commits_every_column_it_has(registry):
    assert len(registry.windows) == 5
    assert len(registry.placed) == 6
    # A window is defined once and placed many times.
    assert registry.placed[3].window == registry.placed[4].window
    index = registry.placed[3].window
    between, structure = registry.windows[index], registry.structures[index]
    assert [part.zone for part in structure.parts
           ] == ["buffer", "commit", "commit", "commit"]
    assert [port.kind for port in structure.ports] == ["smooth"] * 2
    assert len(structure.rows) == len(between.checks) == 24
    assert between.columns == between.committed
    # Some are faults of the part in front that flip only its rows; none
    # flips anything outside it.
    assert committed_reach(registry, index) == ({1, 2, 3}, {0, 1, 2, 3})


def test_a_placed_window_says_where_it_is_in_the_program(registry):
    composition = registry.composition
    placed = registry.placed[1]
    index = placed.window
    binding = range(2, 12)
    assert placed.detectors == tuple(
        composition.detector_start[binding[part]] + detector
        for part, detector in registry.structures[index].rows)
    assert placed.faults == tuple(
        tuple(composition.fault_start[binding[part]] + fault
              for part, fault in column)
        for column in registry.decompositions[index])
    # The same window placed twice names other detectors and faults.
    first, second = registry.placed[3], registry.placed[4]
    assert not set(first.detectors) & set(second.detectors)
    assert not {f for column in first.faults for f in column
               } & {f for column in second.faults for f in column}
    # The last window's logical row is the observable of the readout.
    assert registry.placed[5].observables == ((0,),)


def test_a_column_has_the_probability_of_an_odd_number_of_its_faults(registry):
    composition = registry.composition
    priors = {
        fault: prior for occurrence in range(LAYERS)
        for fault, _, _, prior in composition.columns(occurrence)
    }
    for placed in registry.placed[1:4]:
        window = registry.windows[placed.window]
        for probability, faults in zip(window.priors, placed.faults):
            even = 1.0
            for fault in faults:
                even *= 1 - 2 * priors[fault]
            assert probability == pytest.approx((1 - even) / 2, rel=1e-12)


def test_layer_b_windows_depend_on_the_layer_a_windows_beside_them(registry):
    assert registry.check() == (frozenset(), frozenset(), frozenset(),
                                frozenset({0,
                                           1}), frozenset({1,
                                                           2}), frozenset({2}))


def topological(depends):
    """The placed windows in an order in which each comes after the windows
    it depends on."""
    order, done = [], set()
    while len(order) < len(depends):
        ready = [
            index for index, needed in enumerate(depends)
            if index not in done and needed <= done
        ]
        assert ready
        order += ready
        done.update(ready)
    return order


def replay(registry):
    """Each window, given the detector values and the deltas of the windows
    it depends on, sees what its own columns explain; with every window
    committing the true faults among its committed columns, every detector
    ends at zero and the logical flips add up to the program's."""
    composition, depends = registry.composition, registry.check()
    effects = {}
    for occurrence in range(len(registry.plan.occurrences)):
        for fault, detectors, observables, _ in composition.columns(occurrence):
            effects[fault] = (set(detectors), set(observables))
    order = topological(depends)
    rng = random.Random(3)
    for _ in range(20):
        truth = {fault for fault in effects if rng.random() < 0.004}
        values, flips = set(), set()
        for fault in truth:
            values ^= effects[fault][0]
            flips ^= effects[fault][1]
        deltas, corrections = {}, set()
        for index in order:
            placed = registry.placed[index]
            window = registry.windows[placed.window]
            detectors = placed.detectors
            seen = set(values)
            for other in depends[index]:
                seen ^= deltas[other]
            estimate = [
                sum(fault in truth
                    for fault in faults) % 2
                for faults in placed.faults
            ]
            delta = set()
            for row, columns in enumerate(window.checks):
                assert (detectors[row] in seen) == (
                    sum(estimate[column] for column in columns) % 2 == 1)
                if sum(estimate[column]
                       for column in columns
                       if column < window.committed) % 2:
                    delta.add(detectors[row])
            deltas[index] = delta
            for observables, columns in zip(placed.observables, window.logical):
                if sum(estimate[column] for column in columns) % 2:
                    corrections ^= set(observables)
        for delta in deltas.values():
            values ^= delta
        assert not values
        assert corrections == flips


def test_committing_the_true_faults_settles_every_detector(registry):
    replay(registry)


def test_the_commit_rule_is_a_pass_that_can_be_exchanged(surface_program):
    """The same layout under the by-source rule: a window commits the faults
    of its commit parts, and a layer B window holds the layers next to it as
    incoming buffers."""
    registry = two_layers(surface_program(LAYERS)[2], rule="by-source")
    assert registry.check() == (frozenset(), frozenset(), frozenset(),
                                frozenset({0,
                                           1}), frozenset({1,
                                                           2}), frozenset({2}))
    index = registry.placed[1].window
    middle, structure = registry.windows[index], registry.structures[index]
    assert structure.rule == "by-source"
    assert (len(structure.rows), middle.columns, middle.committed) == (72, 985,
                                                                       359)
    assert committed_reach(registry, index) == ({4, 5, 6, 7}, {4, 5, 6})
    index = registry.placed[3].window
    between, structure = registry.windows[index], registry.structures[index]
    assert [part.zone for part in structure.parts] == [
        "incoming-buffer", "commit", "commit", "commit", "incoming-buffer"
    ]
    # It reads the layer after its commit parts, where their faults land.
    assert len(structure.rows) == 32
    assert between.columns == between.committed
    assert committed_reach(registry, index) == ({1, 2, 3, 4}, {1, 2, 3})
    replay(registry)
    with pytest.raises(ValueError, match="unknown commit rule"):
        registry.window([(0, "commit")], rule="by-guess")


def test_the_measurement_maps_belong_to_the_program(registry):
    """A window has none. The registry's data gives each program detector
    and each observable as a parity of the measurement stream."""
    plan = registry.plan
    program = registry.data()["program"]
    assert plan.constant_measurement is None
    rows = [
        row for occurrence in plan.occurrences for row in occurrence.detectors
    ]
    assert program["detectors"] == [[sorted(row), False] for row in rows]
    assert program["observables"] == [
        [sorted(row), False] for row in plan.observables
    ]
    assert len(program["detectors"]) == program["detector_count"]
    assert len(program["observables"]) == program["observable_count"]


def test_a_built_window_has_a_detector_map_of_its_own_measurements(registry):
    """The map of a window numbers the measurements of its parts in order;
    a placement names the program's. Through them every row is the
    program's parity of its detector, and the map is the same wherever the
    window is placed."""
    plan = registry.plan
    rows = [
        row for occurrence in plan.occurrences for row in occurrence.detectors
    ]
    assert set(registry.detector_maps) == set(range(len(registry.windows)))
    for placed in registry.placed:
        found = registry.detector_maps[placed.window]
        assert len(found) == len(placed.detectors)
        for detector, (local, constant) in zip(placed.detectors, found):
            assert not constant
            assert sorted(placed.measurements[m] for m in local) == sorted(
                rows[detector])
    # The two layer B windows of the bulk are one window, placed twice.
    first, second = registry.placed[3], registry.placed[4]
    assert first.window == second.window
    assert first.measurements != second.measurements
    # A window reads no measurement of a round it has no part in.
    binding = set(registry.placed[1].measurements)
    occurrence = plan.occurrences[0]
    assert not binding & set(
        range(occurrence.measurement_offset,
              occurrence.measurement_offset + occurrence.measurement_count))

    data = registry.data()
    assert plain(data["detector_maps"]) == plain(
        [registry.detector_maps[i] for i in range(len(registry.windows))])
    assert [list(placed["measurements"]) for placed in data["placed"]
           ] == [list(placed.measurements) for placed in registry.placed]


def test_detector_maps_must_give_the_programs_detectors(surface_program):
    plan = surface_program(LAYERS)[2]

    def refused(match, alter):
        registry = two_layers(plan)
        alter(registry)
        with pytest.raises(ValueError, match=match):
            registry.check()
        with pytest.raises(ValueError, match=match):
            registry.data()

    def measurements(change):

        def alter(registry):
            placed = registry.placed[1]
            registry.placed[1] = dataclasses.replace(placed,
                                                     measurements=change(
                                                         placed.measurements))

        return alter

    refused("not distinct measurements of the program",
            measurements(lambda found: (found[1], *found[1:])))
    refused("not distinct measurements of the program",
            measurements(lambda found: (plan.measurement_count, *found[1:])))
    # The measurements of the window one round on.
    refused(
        "the detector map of placed window 3 does not give the program's "
        "detector", lambda registry: registry.placed.__setitem__(
            3,
            dataclasses.replace(registry.placed[3],
                                measurements=registry.placed[4].measurements)))

    def rows(change):

        def alter(registry):
            index = registry.placed[1].window
            registry.detector_maps[index] = change(
                registry.detector_maps[index])

        return alter

    refused("needs a parity per row", rows(lambda found: found[1:]))
    refused("names a measurement that placed window 1 lacks",
            rows(lambda found: (((*found[0][0], 10**6), False), *found[1:])))
    refused("does not give the program's detector",
            rows(lambda found: ((found[0][0], True), *found[1:])))
    refused("does not give the program's detector",
            rows(lambda found: ((found[0][0][1:], False), *found[1:])))
    refused("a detector map is of a window the registry lacks",
            lambda registry: registry.detector_maps.__setitem__(99, ()))


def test_detector_maps_are_written_for_every_window_or_for_none(
        surface_program):
    plan = surface_program(LAYERS)[2]
    registry = two_layers(plan)
    del registry.detector_maps[0]
    registry.check()
    data = registry.data()
    assert "detector_maps" not in data
    assert all("measurements" not in placed for placed in data["placed"])


def test_a_fault_is_in_at_most_one_column_of_a_placed_window(surface_program):
    """Otherwise only one of the two columns would be compared with the
    fault, and a committed column could say anything."""
    plan = surface_program(LAYERS)[2]
    registry = two_layers(plan)
    placed = registry.placed[1]
    window = registry.windows[placed.window]
    assert window.committed < window.columns
    # A fault of the first committed column is also given to the last
    # column, which is not committed, and the committed column then lies
    # about its logical effect.
    faults = list(placed.faults)
    faults[-1] = (*faults[-1], faults[0][0])
    registry.placed[1] = dataclasses.replace(placed, faults=tuple(faults))
    with pytest.raises(ValueError,
                       match="placed window 1 has a fault in two of its "
                       "columns"):
        registry.check()
    with pytest.raises(ValueError, match="a fault in two of its columns"):
        registry.data()


def test_columns_that_a_decoder_cannot_tell_apart_are_refused(surface_program):
    """Two columns with the same rows look alike to a decoder. That is
    accepted only if its choice changes nothing."""
    plan = surface_program(LAYERS)[2]
    priors = {
        fault: prior for occurrence in range(LAYERS) for fault, _, _, prior in
        cql.decoding.WindowRegistry(plan).composition.columns(occurrence)
    }

    def split():
        """The whole program as one window, with one fault of a column
        that has several moved to a new last column with the same rows and
        the same logical effect."""
        registry = cql.decoding.WindowRegistry(plan)
        registry.place(
            registry.window([
                (occurrence.edem, "commit") for occurrence in plan.occurrences
            ]), range(LAYERS))
        window, placed = registry.windows[0], registry.placed[0]
        assert window.committed == window.columns
        column = next(
            column for column, faults in enumerate(placed.faults)
            if len(faults) > 1 and any(column in row for row in window.checks))
        moved, kept = placed.faults[column][0], placed.faults[column][1:]
        even = 1.0
        for fault in kept:
            even *= 1 - 2 * priors[fault]
        new = window.columns

        def twin(rows):
            return tuple((*row, new) if column in row else row for row in rows)

        registry.windows[0] = dataclasses.replace(
            window,
            checks=twin(window.checks),
            logical=twin(window.logical),
            priors=(*window.priors[:column], (1 - even) / 2,
                    *window.priors[column + 1:], priors[moved]),
            committed=new + 1)
        registry.placed[0] = dataclasses.replace(
            placed,
            faults=(*placed.faults[:column], kept, *placed.faults[column + 1:],
                    (moved,)))
        return registry, new

    # Two committed columns that flip the same observables: no conflict.
    registry, new = split()
    assert registry.check() == (frozenset(),)

    # They flip different observables: the logical result would depend on
    # the decoder's choice.
    registry, new = split()
    window = registry.windows[0]
    row = next(row for row, entry in enumerate(registry.placed[0].observables)
               if entry)
    logical = list(window.logical)
    logical[row] = (tuple(
        c for c in logical[row] if c != new) if new in logical[row] else
                    (*logical[row], new))
    tamper(registry, 0, logical=tuple(logical))
    with pytest.raises(ValueError,
                       match="placed window 0: committed columns .* flip "
                       "the same rows .* but different observables .* A "
                       "decoder cannot tell them apart"):
        registry.check()


def test_a_column_may_stand_for_something_outside_the_program(surface_program):
    """A column that is not committed may name no fault. It stands for
    what the window does not know, such as a neighbor that is not there
    yet, and its prior is taken as given."""
    plan = surface_program(LAYERS)[2]

    def with_column(rows, placed=0):
        registry = two_layers(plan)
        window = registry.windows[registry.placed[placed].window]
        new = window.columns
        tamper(registry,
               placed,
               checks=tuple((*row, new) if index in rows else row
                            for index, row in enumerate(window.checks)),
               priors=(*window.priors, 0.01))
        registry.placed[placed] = dataclasses.replace(
            registry.placed[placed],
            faults=(*registry.placed[placed].faults, ()))
        return registry

    # On the last row of the first window, which is buffer.
    window = two_layers(plan).windows[0]
    last = len(window.checks) - 1
    assert any(column >= window.committed for column in window.checks[last])
    registry = with_column({last})
    assert registry.check() == two_layers(plan).check()
    assert list(registry.data()["placed"][0]["faults"][-1]) == []

    # A window waits only for what flips a row it settles. With such a
    # column on every row, a window that waited settles none and waits for
    # nothing; the detectors it alone settled are then left unsettled.
    depends = two_layers(plan).check()
    shared = [placed.window for placed in registry.placed]
    waiting = next(index for index, needed in enumerate(depends)
                   if needed and shared.count(shared[index]) == 1)
    every = range(len(registry.windows[registry.placed[waiting].window].checks))
    registry = with_column(set(every), placed=waiting)
    with pytest.raises(ValueError, match="no placed window settles"):
        registry.check()
    relaxed = registry.check(zero_residual=False)
    assert relaxed[waiting] == frozenset()
    assert all(relaxed[index] == depends[index]
               for index in range(len(depends))
               if index != waiting)

    # Not with the rows of a committed column: the decoder could not tell
    # the two apart.
    rows = {row for row, columns in enumerate(window.checks) if 0 in columns}
    with pytest.raises(ValueError,
                       match="column 0 is committed and column .* is not, "
                       "and column .* stands for something outside the "
                       "program"):
        with_column(rows).check()

    # A committed column names a fault.
    registry = two_layers(plan)
    placed = registry.placed[0]
    registry.placed[0] = dataclasses.replace(placed,
                                             faults=((), *placed.faults[1:]))
    for refused in (registry.check, registry.data):
        with pytest.raises(ValueError,
                           match="a committed column of placed window 0 "
                           "names no fault of the program"):
            refused()


def test_a_window_must_be_well_formed_to_be_checked_or_written(
        surface_program, tmp_path):
    plan = surface_program(LAYERS)[2]

    def refused(match, **fields):
        registry = two_layers(plan)
        window = registry.windows[registry.placed[1].window]
        tamper(
            registry, 1, **{
                name: change(getattr(window, name))
                for name, change in fields.items()
            })
        with pytest.raises(ValueError, match=match):
            registry.check()
        with pytest.raises(ValueError, match=match):
            cql.decoding.emit_windows(registry, tmp_path)
        with pytest.raises(ValueError, match=match):
            registry.write(tmp_path)
        assert not (tmp_path / "windows.json").exists()

    refused("commits more columns than it has", committed=lambda _: 10**6)
    refused("commits more columns than it has", committed=lambda _: -1)
    refused("a prior of window 1 is not a probability",
            priors=lambda priors: (1.5, *priors[1:]))
    refused("a prior of window 1 is not a probability",
            priors=lambda priors: (float("nan"), *priors[1:]))
    refused("does not name a column of the window",
            checks=lambda checks: ((*checks[0], 10**6), *checks[1:]))
    refused("does not name a column of the window, or names one twice",
            checks=lambda checks: ((*checks[0], checks[0][0]), *checks[1:]))
    refused("does not name a committed column of the window",
            logical=lambda logical: ((10**5,), *logical[1:]))


def test_equal_windows_are_written_once(surface_program):
    """The whole program as one window is the same window under either
    commit rule, since every part is committed. The registry keeps the two,
    which were built differently; the file has one."""
    plan = surface_program(4)[2]
    registry = cql.decoding.WindowRegistry(plan)
    parts = [(occurrence.edem, "commit") for occurrence in plan.occurrences]
    first = registry.window(parts)
    front = registry.window(
        [parts[0], (parts[1][0], "buffer"), (parts[2][0], "buffer")])
    second = registry.window(parts, rule="by-source")
    assert (first, front, second) == (0, 1, 2)
    assert registry.windows[first] == registry.windows[second]
    assert registry.windows[front] != registry.windows[first]
    assert registry.structures[first] != registry.structures[second]
    registry.place(first, range(4))
    registry.place(second, range(4))
    registry.place(front, range(3))

    data = registry.data()
    assert len(registry.windows) == 3 and len(data["windows"]) == 2
    assert len(data["detector_maps"]) == 2
    assert [placed["window"] for placed in data["placed"]] == [0, 0, 1]
    assert plain(data["windows"][1]["checks"]) == plain(
        registry.windows[front].checks)
    # Each placement keeps what it binds.
    for written, placed in zip(data["placed"], registry.placed):
        assert plain(written["faults"]) == plain(placed.faults)
        assert plain(written["observables"]) == plain(placed.observables)
        assert plain(written["detectors"]) == plain(placed.detectors)
        assert plain(written["measurements"]) == plain(placed.measurements)

    del registry.detector_maps[front]
    # Without detector maps, the windows alone are compared.
    data = registry.data()
    assert "detector_maps" not in data and len(data["windows"]) == 2


def test_a_window_may_be_made_without_gadget_edems(surface_program):
    """The whole program as one window, written down from the program's
    columns. It has no structure, so it is placed by naming its detectors,
    observables and faults."""
    plan = surface_program(4)[2]
    registry = cql.decoding.WindowRegistry(plan)
    composition = registry.composition
    columns = [
        column for occurrence in range(len(plan.occurrences))
        for column in composition.columns(occurrence) if column[1]
    ]
    checks = [[] for _ in range(composition.detector_count)]
    logical = [[] for _ in plan.observables]
    for index, (_, detectors, observables, _) in enumerate(columns):
        for detector in detectors:
            checks[detector].append(index)
        for observable in observables:
            logical[observable].append(index)
    registry.windows.append(
        cql.decoding.Window(checks=tuple(map(tuple, checks)),
                            priors=tuple(column[3] for column in columns),
                            logical=tuple(map(tuple, logical)),
                            committed=len(columns)))
    whole = cql.decoding.PlacedWindow(
        window=0,
        detectors=tuple(range(composition.detector_count)),
        observables=tuple((index,) for index in range(len(plan.observables))),
        faults=tuple((column[0],) for column in columns))
    registry.placed.append(whole)
    assert registry.check() == (frozenset(),)
    assert registry.unsettled() == ()
    replay(registry)
    with pytest.raises(ValueError, match="no parts to bind"):
        registry.place(0, range(4))

    def refused(match, **fields):
        registry.placed[0] = dataclasses.replace(whole, **fields)
        with pytest.raises(ValueError, match=match):
            registry.check()

    refused("does not name a detector per row", detectors=whole.detectors[1:])
    refused("not distinct detectors",
            detectors=(whole.detectors[1], *whole.detectors[1:]))
    refused("a fault the program lacks",
            faults=((composition.fault_count,), *whole.faults[1:]))
    refused("a window the registry lacks", window=1)


def test_sliding_windows_depend_on_the_window_before(surface_program):
    registry = sliding(surface_program(LAYERS)[2])
    assert len(registry.windows) == 4
    assert registry.check() == (frozenset(),
                                *(frozenset({index}) for index in range(5)))
    replay(registry)


def test_sliding_windows_under_the_by_source_rule(surface_program):
    plan = surface_program(LAYERS)[2]
    registry = sliding(plan, rule="by-source")
    assert len(registry.windows) == 4
    assert registry.check() == (frozenset(),
                                *(frozenset({index}) for index in range(5)))
    later = registry.placed[1].window
    assert [part.zone for part in registry.structures[later].parts
           ] == ["incoming-buffer"] + ["commit"] * 3 + ["buffer"] * 3
    # It commits the faults of its commit parts and nothing else; they flip
    # the rows of the commit parts and of the first buffer part.
    assert committed_reach(registry, later) == ({1, 2, 3, 4}, {1, 2, 3})
    replay(registry)
    # The by-detector windows commit some faults of the part in front: the
    # two rules split the same program differently.
    other = sliding(plan)
    assert committed_reach(other, other.placed[1].window) == ({1, 2, 3,
                                                               4}, {0, 1, 2, 3})


def test_a_commit_part_needs_buffer_toward_a_rough_port(surface_program):
    plan = surface_program(LAYERS)[2]
    extract = plan.occurrences[1].edem
    registry = cql.decoding.WindowRegistry(plan)
    for rule in cql.decoding.COMMIT_RULES:
        with pytest.raises(ValueError, match="more buffer"):
            registry.window([(extract, "buffer")] * 2 +
                            [(extract, "commit")] * 3,
                            rule=rule)
        with pytest.raises(ValueError, match="more buffer"):
            registry.window([(extract, "buffer")] + [(extract, "commit")] * 3,
                            rule=rule)
    with pytest.raises(ValueError, match="more buffer"):
        registry.window([(extract, "commit")] * 3 + [(extract, "buffer")])
    # Toward a smooth port the columns that cross are left to other windows.
    registry.window([(extract, "buffer")] + [(extract, "commit")] * 3,
                    past="smooth",
                    future="smooth")
    # The by-source rule has no window to leave them to.
    with pytest.raises(ValueError, match="declared smooth"):
        registry.window([(extract, "buffer"), (extract, "commit"),
                         (extract, "buffer")],
                        future="smooth",
                        rule="by-source")


def test_a_structure_must_be_well_formed(surface_program):
    plan = surface_program(LAYERS)[2]
    _, extract, _ = memory_edems(plan)
    gate = surface_program(8, gate=4)[2]
    registry = cql.decoding.WindowRegistry(plan)
    parts = [(extract, "buffer"), (extract, "commit"), (extract, "buffer")]
    with pytest.raises(ValueError, match="joins no bundles"):
        registry.structure(parts, wires=[(1, 0, 0, 0)])
    with pytest.raises(ValueError, match="joins no bundles"):
        registry.structure(parts, wires=[(0, 1, 1, 0)])
    with pytest.raises(ValueError, match="wired twice"):
        registry.structure(parts, wires=[(0, 0, 1, 0), (0, 0, 2, 0)])
    with pytest.raises(ValueError, match="1 past ports, not 2"):
        registry.structure(parts, past=["rough", "rough"])
    with pytest.raises(ValueError, match="unknown zone"):
        registry.structure([(extract, "maybe")])
    with pytest.raises(ValueError, match="unknown port kind"):
        registry.structure(parts, future="soft")
    with pytest.raises(ValueError, match="EDEM the program lacks"):
        registry.structure([(len(plan.edems), "commit")])
    with pytest.raises(ValueError, match="at least one part"):
        registry.structure([])
    with pytest.raises(ValueError,
                       match="'incoming-buffer' needs the by-source"):
        registry.structure([(extract, "incoming-buffer"), (extract, "commit")])
    with pytest.raises(ValueError, match="at least one commit part"):
        registry.structure([(extract, "buffer")] * 3, rule="by-source")
    # A part on two code bundles cannot be chained without wires.
    cx = gate.occurrences[8].edem
    with pytest.raises(ValueError, match="needs parts with one code bundle"):
        cql.decoding.WindowRegistry(gate).structure([(cx, "commit")])


def test_a_binding_must_fit_the_program(registry):
    middle = registry.placed[1].window
    with pytest.raises(ValueError, match="not a use of EDEM"):
        registry.place(middle, range(0, 10))
    with pytest.raises(ValueError, match="does not wire"):
        registry.place(middle, [2, 3, 4, 5, 6, 7, 8, 9, 11, 10])
    with pytest.raises(ValueError, match="one occurrence per part"):
        registry.place(middle, range(2, 11))
    with pytest.raises(ValueError, match="an occurrence the program lacks"):
        registry.place(middle, [LAYERS, *range(3, 12)])
    assert len(registry.placed) == 6
    # Two parts the window leaves apart may not be bound to occurrences that
    # the program wires to each other.
    extract = registry.plan.occurrences[1].edem
    fresh = cql.decoding.WindowRegistry(registry.plan)
    apart = fresh.window([(extract, "buffer"), (extract, "commit")], wires=[])
    assert [port.label for port in fresh.structures[apart].ports
           ] == ["past[0]", "past[1]", "future[0]", "future[1]"]
    with pytest.raises(ValueError, match="does not wire"):
        fresh.place(apart, [2, 3])
    fresh.place(apart, [2, 5])
    assert len(fresh.placed) == 1


def test_the_check_finds_windows_that_do_not_cover_the_program(surface_program):
    plan = surface_program(LAYERS)[2]
    twice, missing = two_layers(plan), two_layers(plan)
    twice.place(twice.placed[3].window, range(2, 6))
    with pytest.raises(ValueError, match="both commit a fault"):
        twice.check()
    del missing.placed[4]
    with pytest.raises(ValueError, match="committed by no window"):
        missing.check()


def test_the_check_finds_a_window_that_lies_about_its_columns(surface_program):
    plan = surface_program(LAYERS)[2]

    registry = two_layers(plan)
    window = registry.windows[registry.placed[1].window]
    tamper(registry, 1, checks=(window.checks[0][1:], *window.checks[1:]))
    with pytest.raises(ValueError, match="does not do on its rows"):
        registry.check()

    registry = two_layers(plan)
    tamper(registry, 5, logical=((),))
    with pytest.raises(ValueError, match="does more in the program"):
        registry.check()

    registry = two_layers(plan)
    window = registry.windows[registry.placed[1].window]
    tamper(registry, 1, priors=(2 * window.priors[0], *window.priors[1:]))
    with pytest.raises(ValueError, match="does not have the probability"):
        registry.check()


def test_windows_that_do_not_wait_leave_detectors_unsettled(surface_program):
    # Both windows see the whole memory and commit disjoint sets of faults.
    # Neither waits for the other. On a shared detector each can choose an
    # explanation of its own, so the committed flips need not add up to the
    # detector's value: a residual may be left.
    plan = surface_program(4)[2]
    registry = cql.decoding.WindowRegistry(plan)
    for start in (0, 2):
        parts = [(occurrence.edem,
                  "commit" if start <= i < start + 2 else "buffer")
                 for i, occurrence in enumerate(plan.occurrences)]
        registry.place(registry.window(parts, rule="by-source"), range(4))
    with pytest.raises(ValueError, match="no placed window settles detector"):
        registry.check()
    # Everything else holds: each fault is committed once, as the program
    # has it, and no window needs another.
    assert registry.check(zero_residual=False) == (frozenset(), frozenset())
    assert registry.unsettled()
    with pytest.raises(ValueError, match="no placed window settles detector"):
        cql.decoding.emit_windows(registry, "unused")


def test_the_standard_layouts_settle_every_detector(surface_program):
    plan = surface_program(LAYERS)[2]
    for registry in (two_layers(plan), two_layers(plan, "by-source"),
                     sliding(plan), sliding(plan, "by-source")):
        assert registry.unsettled() == ()


def test_windows_may_depend_on_each_other_in_a_cycle(surface_program):
    """Two by-source windows, each taking as an incoming buffer the part whose
    faults the other commits."""
    plan = surface_program(4)[2]
    prepare, extract, measure = (
        plan.occurrences[layer].edem for layer in (0, 1, 3))
    registry = cql.decoding.WindowRegistry(plan)
    registry.place(
        registry.window([(prepare, "commit"), (extract, "commit"),
                         (extract, "incoming-buffer")],
                        rule="by-source"), range(0, 3))
    registry.place(
        registry.window([(extract, "incoming-buffer"), (extract, "commit"),
                         (measure, "commit")],
                        past="smooth",
                        rule="by-source"), range(1, 4))
    with pytest.raises(ValueError, match="in a cycle"):
        registry.check()


def test_a_plan_has_measurement_maps_for_every_edem_or_none(surface_program):
    plan = surface_program(LAYERS)[2]
    with pytest.raises(ValueError, match="for every EDEM or for none"):
        dataclasses.replace(plan, maps=plan.maps[:1])


def test_a_committed_column_may_not_flip_a_logical_value_beyond_its_rows(
        surface_program):
    """A fault of a buffer part that is committed hands a logical flip on to
    the commit parts. Here it reaches a buffer part instead, and the window
    has no row for it."""
    plan = surface_program(8, gate=4)[2]
    extract, gate, measure = (
        plan.occurrences[node].edem for node in (2, 8, 13))
    registry = cql.decoding.WindowRegistry(plan)
    with pytest.raises(ValueError, match="not a logical row of the window"):
        registry.window([(extract, "buffer")] * 2 + [(gate, "buffer")] +
                        [(extract, "commit")] * 4 + [(measure, "commit")] * 2,
                        wires=AFTER_THE_GATE,
                        past="smooth")


# Two patches with a transversal CX in layer 4 of 8: occurrences 0 and 1
# prepare them, 2 to 7 are three rounds of extraction, 8 is the CX, 9 to 12
# two more rounds, and 13 and 14 read them out.
GATE = 4
BEFORE_THE_GATE = ((0, 0, 2, 0), (1, 0, 3, 0), (2, 0, 4, 0), (3, 0, 5, 0),
                   (4, 0, 6, 0), (5, 0, 7, 0), (6, 0, 8, 0), (7, 0, 8, 1),
                   (8, 0, 9, 0), (8, 1, 10, 0))
AFTER_THE_GATE = ((0, 0, 2, 0), (1, 0, 2, 1), (2, 0, 3, 0), (2, 1, 4, 0),
                  (3, 0, 5, 0), (4, 0, 6, 0), (5, 0, 7, 0), (6, 0, 8, 0))


def gate_edems(plan):
    return tuple(plan.occurrences[node].edem for node in (0, 2, 8, 13))


def test_the_whole_program_on_two_blocks_is_one_window(surface_program):
    plan = surface_program(8, gate=GATE)[2]
    registry = cql.decoding.WindowRegistry(plan)
    wires = [(node, output, target, bundle) for node, output, target, bundle in
             cql.decoding.program_diagram(plan).wires]
    registry.window(
        [(occurrence.edem, "commit") for occurrence in plan.occurrences],
        wires=wires)
    window, structure = registry.windows[0], registry.structures[0]
    registry.place(0, range(len(plan.occurrences)))
    assert registry.check() == (frozenset(),)
    # No port: every detector is a row, every column is committed, and the
    # logical rows are the two readouts' observables.
    assert structure.ports == ()
    assert len(structure.rows) == registry.composition.detector_count == 112
    assert window.columns == window.committed == 1411
    assert structure.logical_rows == (("observable", 13, 0), ("observable", 14,
                                                              0))
    assert registry.placed[0].observables == ((0,), (1,))
    replay(registry)


@pytest.mark.parametrize("rule", ["by-detector", "by-source"])
def test_windows_before_and_after_a_gate(surface_program, rule):
    plan = surface_program(8, gate=GATE)[2]
    prepare, extract, gate, measure = gate_edems(plan)
    front = "buffer" if rule == "by-detector" else "incoming-buffer"
    registry = cql.decoding.WindowRegistry(plan)
    registry.window([(prepare, "commit")] * 2 + [(extract, "commit")] * 6 +
                    [(gate, "buffer")] + [(extract, "buffer")] * 2,
                    wires=BEFORE_THE_GATE,
                    rule=rule)
    registry.window([(extract, front)] * 2 + [(gate, "commit")] +
                    [(extract, "commit")] * 4 + [(measure, "commit")] * 2,
                    wires=AFTER_THE_GATE,
                    past="smooth",
                    rule=rule)
    before, after = registry.structures[0], registry.structures[1]
    registry.place(0, range(0, 11))
    registry.place(1, range(6, 15))
    if rule == "by-source":
        # A fault of the last round before the gate and a fault of the
        # gate flip the same single row of the window before the gate. The
        # first is committed there. The second is not, and it also flips a
        # detector beyond the window, so the window cannot tell whether to
        # commit.
        with pytest.raises(ValueError,
                           match="flip the same rows .* also flips "
                           "detectors .* outside the window .* A decoder "
                           "cannot tell them apart"):
            registry.check()
        return
    assert registry.check() == (frozenset(), frozenset({0}))

    # Before the gate: the rows of the three rounds and of the round after
    # the gate, which the gate does not measure; one rough port per patch.
    assert [(port.label, port.part, port.kind) for port in before.ports
           ] == [("future[0]", 9, "rough"), ("future[1]", 10, "rough")]
    assert {part for part, _ in before.rows} == {0, 1, 2, 3, 4, 5, 6, 7, 9, 10}
    assert len(before.rows) == 72
    # The logical rows are on the two wires into the gate, which is buffer.
    assert before.logical_rows == (("wire", 6, 0, 0), ("wire", 6, 0, 1),
                                   ("wire", 7, 0, 0), ("wire", 7, 0, 1))
    assert all(registry.windows[0].logical)

    # After the gate: the rounds in front have no rows, and the gate has no
    # detectors; the window ends in the readouts and has their observables.
    assert [(port.label, port.part, port.kind) for port in after.ports
           ] == [("past[0]", 0, "smooth"), ("past[1]", 1, "smooth")]
    assert {part for part, _ in after.rows} == {3, 4, 5, 6, 7, 8}
    assert len(after.rows) == 56
    assert registry.windows[1].columns == registry.windows[1].committed
    assert after.logical_rows == (("observable", 7, 0), ("observable", 8, 0))
    assert registry.placed[1].observables == ((0,), (1,))
    replay(registry)


def test_a_window_may_start_with_the_gate(surface_program):
    """The gate measures nothing, so the round after it answers to the
    window's past ports and has no rows."""
    plan = surface_program(8, gate=GATE)[2]
    prepare, extract, gate, measure = gate_edems(plan)
    registry = cql.decoding.WindowRegistry(plan)
    upto = registry.window(
        [(prepare, "commit")] * 2 + [(extract, "commit")] * 6 +
        [(gate, "commit")] + [(extract, "commit")] * 2 +
        [(extract, "buffer")] * 2,
        wires=BEFORE_THE_GATE + ((9, 0, 11, 0), (10, 0, 12, 0)))
    first = registry.window([(gate, "buffer")] + [(extract, "buffer")] * 2 +
                            [(extract, "commit")] * 2 +
                            [(measure, "commit")] * 2,
                            wires=[(0, 0, 1, 0), (0, 1, 2, 0), (1, 0, 3, 0),
                                   (2, 0, 4, 0), (3, 0, 5, 0), (4, 0, 6, 0)],
                            past="smooth")
    registry.place(upto, range(0, 13))
    registry.place(first, range(8, 15))
    assert registry.check() == (frozenset(), frozenset({0}))
    window, structure = registry.windows[first], registry.structures[first]
    assert [(port.label, port.part, port.bundle) for port in structure.ports
           ] == [("past[0]", 0, 0), ("past[1]", 0, 1)]
    assert {part for part, _ in structure.rows} == {3, 4, 5, 6}
    assert len(structure.rows) == 40
    assert window.columns == window.committed
    # The window before commits every fault that flips a detector of the
    # round after the gate, the gate's own included.
    assert all(part >= 1
               for faults in registry.decompositions[first]
               for part, _ in faults)
    replay(registry)


def plain(value):
    """A value as it reads back from JSON."""
    return json.loads(json.dumps(value))


def test_the_registry_is_written_next_to_the_program(registry, tmp_path):
    path = cql.decoding.emit_windows(registry, tmp_path)
    assert path == tmp_path / "windows.json"
    data = json.loads(path.read_text())
    assert set(data) == {
        "schema", "windows", "detector_maps", "placed", "program"
    }
    assert data["schema"] == cql.decoding.WINDOWS_SCHEMA
    plan, composition = registry.plan, registry.composition

    # A window is its DEM and what it answers for; how it was built is not
    # written.
    assert data["windows"] == [{
        "checks": plain(window.checks),
        "priors": list(window.priors),
        "logical": plain(window.logical),
        "committed": window.committed,
    } for window in registry.windows]
    assert data["placed"] == [{
        "window": placed.window,
        "detectors": list(placed.detectors),
        "observables": plain(placed.observables),
        "faults": plain(placed.faults),
        "measurements": list(placed.measurements),
    } for placed in registry.placed]
    middle = data["windows"][data["placed"][1]["window"]]
    assert (middle["committed"], len(middle["priors"])) == (417, 939)

    program = data["program"]
    written = (tmp_path / "program.json").read_bytes()
    assert set(program) == {
        "measurement_count", "detector_count", "observable_count",
        "fault_count", "detectors", "observables", "digest"
    }
    assert program["detector_count"] == composition.detector_count
    assert program["observable_count"] == len(plan.observables)
    assert program["digest"] == "sha256:" + hashlib.sha256(written).hexdigest()
    assert program["measurement_count"] == 8 * (LAYERS - 1) + 17
    assert program["fault_count"] == sum(
        len(composition.columns(occurrence)) for occurrence in range(LAYERS))


@pytest.fixture
def split_column(surface_program):
    plan = surface_program(4)[2]
    composed = cql.decoding.Composition(plan)
    faults = [(ref, rows, outputs, prior)
              for node in range(len(plan.occurrences))
              for ref, (_, rows, outputs, prior) in zip(
                  plan.mechanisms(node), composed.columns(node), strict=True)
              if rows or outputs]
    # L0 occurs in both components and cancels in their joint effect.
    fault, rows, _, prior = next(
        col for col in faults if len(col[1]) >= 2 and not col[2])
    parts = (cql.decoding.FaultComponent(rows[:1], (0,)),
             cql.decoding.FaultComponent(rows[1:], (0,)))
    left = cql.decoding.ComponentWindow(tuple(range(composed.detector_count)),
                                        tuple((f, 0) for f, *_ in faults))
    right = cql.decoding.ComponentWindow(rows[1:], ((fault, 1),))
    return plan, (left, right), {fault: parts}, prior


def test_split_column_handoff(split_column, tmp_path):
    plan, windows, components, prior = split_column
    path = cql.decoding.emit_component_windows(plan,
                                               tmp_path,
                                               windows=windows,
                                               components=components,
                                               decomposition="test-split")
    data = json.loads(path.read_text())
    assert data["schema"] == "cudaq.logical.window-registry/v2"
    assert data["program"]["coordinate_space"] == "program_observables"
    fault = next(iter(components))
    node = fault.occurrence
    identity = [node, list(plan.mechanisms(node)).index(fault)]
    manifest = data["strategy"]["expected_components"]
    assert [c for c in manifest if c[:2] == identity
           ] == [identity + [0], identity + [1]]
    for index, placed in enumerate(data["placed"]):
        model = data["windows"][placed["window"]]["errors"]
        event = placed["event_ids"].index(identity)
        begin, end = model["offsets"][event:event + 2]
        targets = model["targets"][begin:end]
        assert model["probabilities"][event] == prior
        # A component ordinal and ownership bit for every visible component.
        first = event + model["targets"][:begin].count(0xffffffff)
        size = targets.count(0xffffffff) + 1
        assert placed["component_ordinals"][first:first +
                                            size] == ([0, 1]
                                                      if index == 0 else [1])
        assert data["strategy"]["owned_components"][index][first:first +
                                                           size] == ([1, 0] if
                                                                     index == 0
                                                                     else [1])
        logical = [
            placed["outputs"][t ^ 0x80000000]
            for t in targets
            if 0x80000000 <= t < 0xffffffff
        ]
        assert logical == [[0]]
        if index == 0:
            assert targets.index(0x80000000) < targets.index(0xffffffff)


@pytest.mark.parametrize("error", ["duplicate", "missing", "projection", "xor"])
def test_component_plan_checks_program_columns(split_column, error):
    plan, (left, right), components, _ = split_column
    fault, (a, b) = next(iter(components.items()))
    if error == "duplicate":
        right = dataclasses.replace(right, owns=(*right.owns, (fault, 0)))
        match = "duplicate component owner"
    elif error == "missing":
        right = dataclasses.replace(right, owns=())
        match = "missing owner"
    elif error == "projection":
        right = dataclasses.replace(right, detectors=())
        match = "owner does not see"
    else:
        components = {fault: (a, dataclasses.replace(b, observables=()))}
        match = "do not XOR"
    with pytest.raises(ValueError, match=match):
        cql.decoding.component_window_data(plan, (left, right),
                                           components=components,
                                           decomposition="test-split")


def test_check_preserves_a_rare_column_prior(surface_program, monkeypatch):
    registry = cql.decoding.WindowRegistry(surface_program(4)[2])
    composed = registry.composition
    fault, detectors, outputs, _ = next(
        col for col in composed.columns(0) if col[1])
    prior = 1e-20
    monkeypatch.setattr(
        composed, "columns", lambda node: [(fault, detectors, outputs, prior)]
        if node == 0 else [])
    registry.windows.append(
        cql.decoding.Window(checks=((0,),) * len(detectors),
                            priors=(prior,),
                            logical=((0,),) * len(outputs),
                            committed=1))
    registry.placed.append(
        cql.decoding.PlacedWindow(window=0,
                                  detectors=detectors,
                                  observables=tuple((o,) for o in outputs),
                                  faults=((fault,),)))
    registry.check(zero_residual=False)
    tamper(registry, 0, priors=(0.0,))
    with pytest.raises(ValueError, match="does not have the probability"):
        registry.check(zero_residual=False)


def test_identical_responses_keep_distinct_owners():
    import cudaq_edem as edem
    P = edem.PortKind
    matrix = edem.SparseMatrix(1, 2, [(0, 0), (0, 1)])
    model = edem.EDEM(faults=[edem.FaultDistribution.independent([.1, .2])],
                      detectors=[1],
                      observables=[1],
                      blocks=[
                          edem.MatrixBlock(edem.Endpoint(kind, 0),
                                           edem.Endpoint(P.FAULT, 0), matrix)
                          for kind in (P.DETECTOR, P.OBSERVABLE)
                      ])
    plan = cql.decoding.DecodingPlan(
        (model,), (cql.decoding.Occurrence("read", 0, 0, 1,
                                           ((0,),)),), ((0,),), 1, None, ())
    left, right = plan.mechanisms(0)
    windows = [
        cql.decoding.ComponentWindow((0,), ((ref, 0),)) for ref in (left, right)
    ]
    data = cql.decoding.component_window_data(plan,
                                              windows,
                                              components={},
                                              decomposition="singletons")
    assert data["strategy"]["owned_components"] == [[1, 0], [0, 1]]
    for placement in data["placed"]:
        assert placement["event_ids"] == [(0, 0), (0, 1)]
        errors = data["windows"][placement["window"]]["errors"]
        assert errors["probabilities"] == [.1, .2]
    with pytest.raises(ValueError, match="unknown mechanism or law group"):
        cql.decoding.component_window_data(
            plan,
            windows,
            components={dataclasses.replace(left, group=0): ()},
            decomposition="singletons")
