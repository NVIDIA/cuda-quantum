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


if __name__ == "__main__":
    unittest.main()
