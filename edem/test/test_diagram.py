# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Diagrams of EDEM occurrences and the contraction of convex node sets."""

import collections
import gc
import itertools
import random
import unittest

import cudaq_edem as edem

P = edem.PortKind
CODE = (P.VIRTUAL, P.SYNDROME, P.LOGICAL)
FREE = (P.DETECTOR, P.OBSERVABLE, P.SUCCESS)


def ports(model):
    """(kind, index) -> width, for the inputs and for the outputs."""
    inputs, outputs = {}, {}
    for side, bundles in ((inputs, model.inputs), (outputs, model.outputs)):
        for index, code in enumerate(bundles):
            presentation = model.codes[code]
            side[P.VIRTUAL, index] = presentation.virtual_outcome_count
            side[P.SYNDROME, index] = presentation.syndrome_count
            side[P.LOGICAL, index] = 2 * presentation.logical_qubit_count
    for index, fault in enumerate(model.faults):
        inputs[P.FAULT, index] = fault.size
    for kind, sizes in zip(
            FREE, (model.detectors, model.observables, model.successes)):
        for index, size in enumerate(sizes):
            outputs[kind, index] = size
    return inputs, outputs


def blocks_of(model):
    """((output kind, index), (input kind, index)) -> set of (row, column)."""
    result = {}
    for block in model.blocks:
        entries = set(block.matrix.entries)
        if entries:
            result[(block.output.kind, block.output.index),
                   (block.input.kind, block.input.index)] = entries
    return result


def reference(models, wires, chosen):
    """The contraction of ``chosen``, by pushing columns through the nodes.

    Independent of the library: matrices are sets of rows per column. Returns
    the blocks as ``blocks_of`` gives them, and the fault distributions, the
    free port sizes and the exposed bundles of the result in its port order.
    """
    chosen = sorted(chosen)
    inside = set(chosen)
    driver = {(t, i): (s, o) for s, o, t, i in wires}
    consumer = {(s, o): (t, i) for s, o, t, i in wires}
    described = {node: ports(models[node]) for node in chosen}

    # The result's ports: faults, then exposed inputs; D, O and Success, then
    # exposed outputs. Each in node order, then local order.
    fault, exposed_in, free, exposed_out = {}, {}, {}, {}
    for node in chosen:
        for index in range(len(models[node].faults)):
            fault[node, index] = len(fault)
    for node in chosen:
        for bundle in range(len(models[node].inputs)):
            if driver.get((node, bundle), (None,))[0] not in inside:
                exposed_in[node, bundle] = len(exposed_in)
    for kind in FREE:
        count = 0
        for node in chosen:
            for (found, index) in sorted(described[node][1],
                                         key=lambda port: port[1]):
                if found == kind:
                    free[node, kind, index] = count
                    count += 1
    for node in chosen:
        for bundle in range(len(models[node].outputs)):
            if consumer.get((node, bundle), (None,))[0] not in inside:
                exposed_out[node, bundle] = len(exposed_out)

    values, result = {}, collections.defaultdict(set)
    for node in chosen:
        inputs, outputs = described[node]
        arriving = {}
        for (kind, index), width in inputs.items():
            if kind == P.FAULT:
                label = (P.FAULT, fault[node, index])
            elif (node, index) in exposed_in:
                label = (kind, exposed_in[node, index])
            else:
                source, bundle = driver[node, index]
                arriving[kind, index] = values[source, kind, bundle]
                continue
            arriving[kind, index] = {(label, column): {column}
                                     for column in range(width)}
        leaving = {port: collections.defaultdict(set) for port in outputs}
        for (out, into), entries in blocks_of(models[node]).items():
            columns = collections.defaultdict(set)
            for row, column in entries:
                columns[column].add(row)
            for name, rows in arriving[into].items():
                for row in rows:
                    leaving[out][name] ^= columns[row]
        for (kind, index), value in leaving.items():
            if kind in CODE:
                values[node, kind, index] = value
                if (node, index) not in exposed_out:
                    continue
                label = (kind, exposed_out[node, index])
            else:
                label = (kind, free[node, kind, index])
            for (source, column), rows in value.items():
                result[label, source] |= {(row, column) for row in rows}
    return ({key: entries for key, entries in result.items() if entries},
            [models[node].faults[index] for node, index in fault],
            {kind: [described[node][1][found, index]
                    for (node, found, index) in free if found == kind]
             for kind in FREE},
            list(exposed_in), list(exposed_out))


def laws(fault):
    return (fault.size, [(group.kind, list(group.fault_ids),
                          list(group.probabilities))
                         for group in fault.groups])


def reachable(wires, chosen):
    """Convexity by search: nothing outside lies on a path between members."""
    after = collections.defaultdict(set)
    for source, _, target, _ in wires:
        after[source].add(target)
    seen, todo = set(), [b for a in chosen for b in after[a]
                         if b not in chosen]
    while todo:
        node = todo.pop()
        if node in seen:
            continue
        seen.add(node)
        todo += after[node]
    return not seen & set(chosen)


CODE_A = edem.CodePresentation("a", 2, 1, 1)
CODE_B = edem.CodePresentation("b", 1, 1, 1)


def gadget(rng, inputs, outputs, code=CODE_A):
    """A random map with the given numbers of code bundles on each side."""
    faults = []
    for _ in range(rng.randint(0, 2)):
        if rng.random() < .5:
            faults.append(edem.FaultDistribution.independent(
                [rng.uniform(.01, .2) for _ in range(rng.randint(1, 3))]))
        else:
            faults.append(edem.FaultDistribution(3, [
                edem.FaultGroup(edem.GroupKind.EXCLUSIVE, [0, 2], [.1, .2]),
                edem.FaultGroup(edem.GroupKind.INDEPENDENT, [1], [.05])]))
    detectors = [rng.randint(1, 3) for _ in range(rng.randint(0, 2))]
    observables = [1] * rng.randint(0, 1)
    widths = {P.VIRTUAL: code.virtual_outcome_count,
              P.SYNDROME: code.syndrome_count,
              P.LOGICAL: 2 * code.logical_qubit_count}
    sources = [(P.FAULT, i, fault.size) for i, fault in enumerate(faults)]
    sources += [(kind, i, widths[kind]) for i in range(inputs)
                for kind in CODE]
    targets = [(P.DETECTOR, i, size) for i, size in enumerate(detectors)]
    targets += [(P.OBSERVABLE, i, 1) for i in range(len(observables))]
    targets += [(kind, i, widths[kind]) for i in range(outputs)
                for kind in CODE]
    blocks = []
    for out, o, rows in targets:
        for into, i, columns in sources:
            # The format lets an incoming virtual syndrome reach detectors,
            # observables and the outgoing virtual syndrome only.
            if into == P.VIRTUAL and out in (P.SYNDROME, P.LOGICAL):
                continue
            entries = [(row, column) for row in range(rows)
                       for column in range(columns) if rng.random() < .4]
            if entries and rng.random() < .7:
                blocks.append(edem.MatrixBlock(
                    edem.Endpoint(out, o), edem.Endpoint(into, i),
                    edem.SparseMatrix(rows, columns, entries)))
    return edem.EDEM(codes=[code], inputs=[0] * inputs, outputs=[0] * outputs,
                     faults=faults, detectors=detectors,
                     observables=observables, blocks=blocks)


def random_diagram(seed, size=7):
    rng = random.Random(seed)
    diagram, models, wires, open_outputs = edem.Diagram(), [], [], []
    for node in range(size):
        drivers = rng.sample(open_outputs,
                             min(len(open_outputs), rng.randint(0, 2)))
        outputs = rng.randint(0, 2) if node < size - 1 else 0
        models.append(gadget(rng, len(drivers), outputs))
        assert diagram.add(models[-1]) == node
        for bundle, (source, output) in enumerate(drivers):
            diagram.connect(source, output, node, bundle)
            wires.append((source, output, node, bundle))
            open_outputs.remove((source, output))
        open_outputs += [(node, bundle) for bundle in range(outputs)]
    return diagram, models, wires


class DiagramTest(unittest.TestCase):

    def assert_contracts(self, diagram, models, wires, chosen):
        result = (diagram.contract() if chosen is None else
                  diagram.contract_window(chosen))
        chosen = range(len(models)) if chosen is None else chosen
        blocks, faults, free, inputs, outputs = reference(
            models, wires, chosen)
        self.assertEqual(blocks_of(result), blocks)
        self.assertEqual([laws(fault) for fault in result.faults],
                         [laws(fault) for fault in faults])
        self.assertEqual(
            (result.detectors, result.observables, result.successes),
            (free[P.DETECTOR], free[P.OBSERVABLE], free[P.SUCCESS]))
        self.assertEqual(diagram.exposed_inputs(list(chosen)), inputs)
        self.assertEqual(diagram.exposed_outputs(list(chosen)), outputs)
        self.assertEqual((len(result.inputs), len(result.outputs)),
                         (len(inputs), len(outputs)))
        return result

    def test_every_convex_set_of_random_diagrams(self):
        contracted = 0
        for seed in range(6):
            diagram, models, wires = random_diagram(seed)
            self.assertEqual(diagram.node_count, len(models))
            self.assertEqual(diagram.wires, wires)
            self.assert_contracts(diagram, models, wires, None)
            nodes = range(len(models))
            for size in range(1, len(models) + 1):
                for chosen in itertools.combinations(nodes, size):
                    convex = reachable(wires, chosen)
                    self.assertEqual(diagram.is_convex(list(chosen)), convex)
                    if convex:
                        self.assert_contracts(diagram, models, wires, chosen)
                        contracted += 1
                    else:
                        with self.assertRaises(ValueError):
                            diagram.contract_window(list(chosen))
        self.assertGreater(contracted, 200)

    def test_a_chain_is_compose_chain(self):
        rng = random.Random(11)
        models = [gadget(rng, 0, 1)] + [gadget(rng, 1, 1) for _ in range(3)
                                        ] + [gadget(rng, 1, 0)]
        diagram = edem.Diagram()
        for model in models:
            diagram.add(model)
        for node in range(1, len(models)):
            diagram.connect(node - 1, 0, node, 0)
        self.assertEqual(diagram.contract().to_bytes(),
                         edem.compose_chain(models).to_bytes())
        self.assertTrue(diagram.contract().is_dem)
        self.assertEqual(diagram.contract_window([1, 2, 3]).to_bytes(),
                         edem.compose_chain(models[1:4]).to_bytes())
        # The order in which a node set is named does not matter.
        self.assertEqual(diagram.contract_window([3, 1, 2]).to_bytes(),
                         edem.compose_chain(models[1:4]).to_bytes())

    def test_contraction_is_associative(self):
        diagram, models, wires = random_diagram(3)
        whole = diagram.contract()
        for cut in range(1, len(models)):
            before, after = list(range(cut)), list(range(cut, len(models)))
            halves = edem.Diagram()
            halves.add(diagram.contract_window(before))
            halves.add(diagram.contract_window(after))
            # A wire that crosses the cut joins an exposed output of the first
            # half to an exposed input of the second.
            left = diagram.exposed_outputs(before)
            right = diagram.exposed_inputs(after)
            for source, output, target, bundle in wires:
                if source < cut <= target:
                    halves.connect(0, left.index((source, output)), 1,
                                   right.index((target, bundle)))
            self.assertEqual(halves.contract().to_bytes(), whole.to_bytes())

    def test_one_definition_occurs_many_times(self):
        rng = random.Random(5)
        step = gadget(rng, 1, 1)
        diagram = edem.Diagram()
        for node in range(4):
            diagram.add(step)
            if node:
                diagram.connect(node - 1, 0, node, 0)
        result = diagram.contract()
        self.assertEqual(len(result.faults), 4 * len(step.faults))
        self.assertEqual(result.to_bytes(),
                         edem.compose_chain([step] * 4).to_bytes())

    def test_a_diagram_keeps_its_values(self):
        rng = random.Random(7)
        diagram = edem.Diagram()
        diagram.add(gadget(rng, 0, 1))
        diagram.add(gadget(rng, 1, 0))
        diagram.connect(0, 0, 1, 0)
        gc.collect()
        self.assertTrue(diagram.contract().is_dem)

    def test_wires_that_are_refused(self):
        rng = random.Random(9)
        diagram = edem.Diagram()
        diagram.add(gadget(rng, 0, 1))
        diagram.add(gadget(rng, 1, 1))
        diagram.add(gadget(rng, 1, 0))
        diagram.add(gadget(rng, 1, 0, CODE_B))
        diagram.connect(0, 0, 1, 0)
        for wire in ((1, 0, 1, 0),  # not from an earlier node
                     (2, 0, 1, 0),  # backwards
                     (1, 0, 4, 0),  # no such node
                     (1, 1, 2, 0),  # no such output bundle
                     (1, 0, 2, 1),  # no such input bundle
                     (0, 0, 2, 0),  # an output with two consumers
                     (0, 0, 1, 0),  # an input with two drivers
                     (1, 0, 3, 0)):  # another code
            with self.subTest(wire=wire), self.assertRaises(ValueError):
                diagram.connect(*wire)
        self.assertEqual(diagram.wires, [(0, 0, 1, 0)])
        diagram.connect(1, 0, 2, 0)
        self.assertFalse(diagram.is_convex([0, 2]))
        with self.assertRaises(ValueError):
            diagram.contract_window([0, 2])
        with self.assertRaises(ValueError):
            diagram.contract_window([])
        with self.assertRaises(ValueError):
            diagram.contract_window([1, 1])
        with self.assertRaises(IndexError):
            diagram.contract_window([4])
        with self.assertRaises(TypeError):
            diagram.add(b"not a model")
        with self.assertRaises(ValueError):
            edem.Diagram().contract()
        self.assertEqual(diagram.exposed_inputs(), [(3, 0)])
        self.assertEqual(diagram.exposed_outputs(), [])
        self.assertEqual(diagram.exposed_inputs([1]), [(1, 0)])
        self.assertEqual(diagram.exposed_outputs([0, 1]), [(1, 0)])

    def test_a_registry_is_indexed_by_nodes(self):
        rng = random.Random(13)
        first, step, last = (gadget(rng, 0, 1), gadget(rng, 1, 1),
                             gadget(rng, 1, 0))
        diagram = edem.Diagram([first, step, last])
        self.assertEqual([diagram.add(0), diagram.add(1), diagram.add(1),
                          diagram.add(2)], [0, 1, 2, 3])
        for node in range(1, 4):
            diagram.connect(node - 1, 0, node, 0)
        self.assertEqual(diagram.nodes, [0, 1, 1, 2])
        self.assertEqual([value.to_bytes() for value in diagram.definitions],
                         [value.to_bytes() for value in (first, step, last)])
        self.assertEqual(
            diagram.contract().to_bytes(),
            edem.compose_chain([first, step, step, last]).to_bytes())
        # A value is registered once, however often it is added.
        named = edem.Diagram()
        for value in (first, step, step, last):
            named.add(value)
        self.assertEqual(named.nodes, [0, 1, 1, 2])
        self.assertEqual(len(named.definitions), 3)
        self.assertEqual(named.define(step), 3)
        self.assertEqual(named.add(3), 4)
        for bad in (4, -1):
            with self.assertRaises(IndexError):
                named.add(bad)
        with self.assertRaises(TypeError):
            edem.Diagram([b"not a model"])

    def test_a_boundary_chooses_and_orders_the_ports(self):
        rng = random.Random(17)
        checked = 0
        for seed in range(4):
            diagram, models, wires = random_diagram(seed)
            for chosen in ([0, 1, 2], [2, 3, 4, 5], list(range(len(models)))):
                if not diagram.is_convex(chosen):
                    continue
                whole = diagram.contract_window(chosen)
                inputs, outputs = diagram.boundary(chosen)
                self.assertEqual(
                    diagram.contract(chosen, inputs=inputs,
                                     outputs=outputs).to_bytes(),
                    whole.to_bytes())
                # A side that is not given keeps everything.
                self.assertEqual(
                    diagram.contract(chosen, inputs=inputs).to_bytes(),
                    whole.to_bytes())
                kept_in = rng.sample(inputs, rng.randint(0, len(inputs)))
                kept_out = rng.sample(outputs, rng.randint(0, len(outputs)))
                result = diagram.contract(chosen, inputs=kept_in,
                                          outputs=kept_out)

                # Name every port of both results by its endpoints.
                def endpoints(listed, side, direction):
                    names, counts = {}, collections.Counter()
                    for node, bundle in listed:
                        model = models[node]
                        free = len(model.faults) if side == "inputs" else len(
                            model.detectors) + len(model.observables) + len(
                                model.successes)
                        if bundle >= free:
                            kinds = CODE
                        elif side == "inputs":
                            kinds = (P.FAULT,)
                        elif bundle < len(model.detectors):
                            kinds = (P.DETECTOR,)
                        elif bundle < len(model.detectors) + len(
                                model.observables):
                            kinds = (P.OBSERVABLE,)
                        else:
                            kinds = (P.SUCCESS,)
                        names[node, bundle] = [
                            edem.Endpoint(kind, counts[kinds[0]])
                            for kind in kinds]
                        counts[kinds[0]] += 1
                        # The port is where the model says it is.
                        self.assertEqual(
                            model.bundle(edem.Endpoint(
                                kinds[0], self.local(model, bundle, side)),
                                direction=direction), bundle)
                    return names

                I, O = (edem.EndpointDirection.INPUT,
                        edem.EndpointDirection.OUTPUT)
                all_in, all_out = (endpoints(inputs, "inputs", I),
                                   endpoints(outputs, "outputs", O))
                # Kinds are grouped; within a kind the listed order stays.
                group = lambda port, names: names[port][0].kind.value
                new_in = endpoints(
                    sorted(kept_in, key=lambda p: group(p, all_in)),
                    "inputs", I)
                new_out = endpoints(
                    sorted(kept_out, key=lambda p: group(p, all_out)),
                    "outputs", O)
                for out_port in kept_out:
                    for in_port in kept_in:
                        for new_o, old_o in zip(new_out[out_port],
                                                all_out[out_port]):
                            for new_i, old_i in zip(new_in[in_port],
                                                    all_in[in_port]):
                                self.assertEqual(
                                    result.block(new_o, new_i).entries,
                                    whole.block(old_o, old_i).entries)
                kept_faults = [port for port in sorted(
                    kept_in, key=lambda p: group(p, all_in))
                    if all_in[port][0].kind == P.FAULT]
                self.assertEqual(
                    [laws(fault) for fault in result.faults],
                    [laws(whole.faults[all_in[port][0].index])
                     for port in kept_faults])
                self.assertEqual(
                    sum(len(block.matrix.entries) for block in result.blocks),
                    sum(len(result.block(o, i).entries)
                        for out_port in kept_out for in_port in kept_in
                        for o in new_out[out_port] for i in new_in[in_port]))
                checked += 1
        self.assertGreater(checked, 6)

    @staticmethod
    def local(model, bundle, side):
        """The ordinal of a bundle among the bundles of its kind."""
        if side == "inputs":
            free = len(model.faults)
            return bundle if bundle < free else bundle - free
        sizes = (len(model.detectors), len(model.observables),
                 len(model.successes))
        for size in sizes:
            if bundle < size:
                return bundle
            bundle -= size
        return bundle

    def test_boundaries_that_are_refused(self):
        rng = random.Random(19)
        diagram = edem.Diagram()
        diagram.add(gadget(rng, 0, 1))
        diagram.add(gadget(rng, 1, 1))
        diagram.add(gadget(rng, 1, 0))
        diagram.connect(0, 0, 1, 0)
        diagram.connect(1, 0, 2, 0)
        middle = diagram.definitions[1]
        code_in = middle.bundle(edem.Endpoint(P.VIRTUAL))
        code_out = middle.bundle(edem.Endpoint(P.VIRTUAL),
                                 direction=edem.EndpointDirection.OUTPUT)
        # The wire between two nodes of the set can be listed as an output,
        # but not as an input.
        both = diagram.contract([1, 2], inputs=[(1, code_in)],
                                outputs=[(1, code_out)])
        alone = diagram.contract([1], inputs=[(1, code_in)],
                                 outputs=[(1, code_out)])
        self.assertEqual(both.to_bytes(), alone.to_bytes())
        last_in = diagram.definitions[2].bundle(edem.Endpoint(P.VIRTUAL))
        for inputs in ([(2, last_in)], [(1, code_in), (1, code_in)],
                       [(0, 0)], [(1, 99)], [(9, 0)]):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                diagram.contract([1, 2], inputs=inputs)
        with self.assertRaises(ValueError):
            diagram.contract([1, 2], outputs=[(1, code_out), (1, code_out)])
        self.assertEqual(diagram.boundary([]), ([], []))
        # Nothing listed is a model with no port at all.
        nothing = diagram.contract(inputs=[], outputs=[])
        self.assertEqual((nothing.faults, nothing.blocks, nothing.is_dem),
                         ([], [], True))

    def test_blocks_and_their_index_buffers(self):
        rng = random.Random(23)
        model = gadget(rng, 2, 2)
        inputs, outputs = ports(model)
        stored = {((b.output.kind, b.output.index),
                   (b.input.kind, b.input.index)): b.matrix
                  for b in model.blocks}
        self.assertGreater(len(stored), 3)
        for out, rows in outputs.items():
            for into, columns in inputs.items():
                found = model.block(edem.Endpoint(*out), edem.Endpoint(*into))
                self.assertEqual(found.shape, (rows, columns))
                expected = stored.get((out, into))
                self.assertEqual(found.entries,
                                 expected.entries if expected else [])
                offsets, indices = found.column_offsets, found.row_indices
                self.assertEqual((offsets.format, offsets.itemsize,
                                  indices.format, indices.itemsize),
                                 ("Q", 8, "I", 4))
                self.assertTrue(offsets.readonly and indices.readonly)
                self.assertEqual(len(offsets), columns + 1)
                self.assertEqual(
                    [(row, column) for column in range(columns)
                     for row in indices[offsets[column]:offsets[column + 1]]],
                    found.entries)
        with self.assertRaises(ValueError):
            model.block(edem.Endpoint(P.DETECTOR, 9), edem.Endpoint(P.FAULT))
        # A view keeps its matrix alive.
        matrix = edem.SparseMatrix(3, 2, [(2, 0), (0, 1), (1, 1)])
        offsets, indices = matrix.column_offsets, matrix.row_indices
        del matrix
        gc.collect()
        self.assertEqual((list(offsets), list(indices)),
                         ([0, 1, 3], [2, 0, 1]))
        with self.assertRaises(TypeError):
            indices[0] = 1

    def test_opening_input_bundles(self):
        rng = random.Random(29)
        model = gadget(rng, 1, 1)
        opened = edem.open_inputs(model, [(0, .25)])
        self.assertEqual((len(opened.inputs), len(opened.outputs)), (0, 1))
        self.assertEqual([laws(fault) for fault in opened.faults[:-1]],
                         [laws(fault) for fault in model.faults])
        width = (CODE_A.virtual_outcome_count + CODE_A.syndrome_count +
                 2 * CODE_A.logical_qubit_count)
        self.assertEqual(laws(opened.faults[-1]),
                         (width, [(edem.GroupKind.INDEPENDENT,
                                   list(range(width)), [.25] * width)]))
        # With one input bundle the input vector keeps its layout.
        size = model.vector_sizes[0]
        self.assertEqual(opened.vector_sizes, model.vector_sizes)
        for bit in range(size):
            vector = [int(i == bit) for i in range(size)]
            self.assertEqual(opened.apply(vector), model.apply(vector))
        self.assertEqual(edem.open_inputs(model, []).to_bytes(),
                         model.to_bytes())
        for bad in ([(1, .5)], [(0, .5), (0, .5)], [(0, 1.5)],
                    [(0, float("nan"))]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                edem.open_inputs(model, bad)

        # A window becomes a decoder-facing model without leaving the library.
        diagram, models, wires = random_diagram(2)
        chosen = [node for node in range(len(models)) if node >= 3]
        self.assertTrue(diagram.is_convex(chosen))
        inputs, outputs = diagram.boundary(chosen)
        codes = {(node, models[node].bundle(
            edem.Endpoint(P.VIRTUAL, bundle),
            direction=edem.EndpointDirection.OUTPUT))
                 for node, bundle in diagram.exposed_outputs(chosen)}
        window = diagram.contract(
            chosen, outputs=[port for port in outputs if port not in codes])
        self.assertEqual(len(window.outputs), 0)
        closed = edem.open_inputs(
            window, [(bundle, .5) for bundle in range(len(window.inputs))])
        dem = edem.project_DEM(closed)
        self.assertEqual(len(dem.faults),
                         len(window.faults) + len(window.inputs))
        with self.assertRaises(ValueError):
            edem.project_DEM(window) if window.inputs else edem.open_inputs(
                window, [(0, .5)])

    def test_a_packed_diagram_names_its_registry(self):
        diagram, models, wires = random_diagram(4)
        data = diagram.to_bytes()
        read = edem.Diagram.from_bytes(data, diagram.definitions)
        self.assertEqual(read.nodes, diagram.nodes)
        self.assertEqual(sorted(read.wires), sorted(diagram.wires))
        self.assertEqual(read.to_bytes(), data)
        self.assertEqual(read.contract().to_bytes(),
                         diagram.contract().to_bytes())
        self.assertEqual(read.registry_fingerprint,
                         diagram.registry_fingerprint)
        # The same wires in another order pack to the same bytes.
        again = edem.Diagram(diagram.definitions)
        for definition in diagram.nodes:
            again.add(definition)
        for wire in reversed(wires):
            again.connect(*wire)
        self.assertEqual(again.to_bytes(), data)
        # Another registry is refused, and neither value reads as the other.
        others = list(diagram.definitions)
        others[0], others[1] = others[1], others[0]
        self.assertNotEqual(edem.Diagram(others).registry_fingerprint,
                            diagram.registry_fingerprint)
        for registry in (others, diagram.definitions[:-1], []):
            with self.subTest(size=len(registry)), self.assertRaises(
                    ValueError):
                edem.Diagram.from_bytes(data, registry)
        with self.assertRaises(ValueError):
            edem.EDEM.from_bytes(data)
        with self.assertRaises(ValueError):
            edem.Diagram.from_bytes(models[0].to_bytes(), diagram.definitions)
        with self.assertRaises(ValueError):
            edem.Diagram.from_bytes(data[:-8], diagram.definitions)
        empty = edem.Diagram()
        self.assertEqual(
            edem.Diagram.from_bytes(empty.to_bytes(), []).node_count, 0)


if __name__ == "__main__":
    unittest.main()
