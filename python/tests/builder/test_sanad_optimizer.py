# ============================================================================ #
# Copyright (c) 2026-2027 SANAD Technologies.                                  #
# SPDX-License-Identifier: Apache-2.0                                          #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import math

import cudaq
import numpy as np
import pytest


@pytest.mark.parametrize("budget", [1, 2, 3, 4, 5, 10, 600])
def test_sanad_budget_and_measured_result(budget):
    solver = cudaq.optimizers.SANAD()
    assert isinstance(solver, cudaq.optimizers.optimizer)
    assert not solver.requires_gradients()
    solver.max_iterations = budget
    solver.initial_parameters = [0.3, -0.7]
    observations = []

    def objective(x):
        value = math.cos(x[0]) + 2.0 * math.sin(x[1])
        observations.append((value, list(x)))
        return value

    value, params = solver.optimize(dimensions=2, function=objective)
    assert 1 <= len(observations) <= budget
    assert (value, params) in observations
    assert value == min(v for v, _ in observations)
    if budget == 600:
        assert value == pytest.approx(-3.0, abs=1e-12)


def test_sanad_scalar_tuple_and_repeat():
    solver = cudaq.optimizers.SANAD()
    solver.initial_parameters = [0.3]
    calls = []

    def objective(x):
        calls.append(x)
        return math.cos(x[0]), [-math.sin(x[0])]

    first = solver.optimize(1, objective)
    second = solver.optimize(1, objective)
    assert first == second
    assert len(calls) == 8
    assert first[0] == pytest.approx(-1.0, abs=1e-12)


@pytest.mark.parametrize("name,value", [
    ("max_iterations", 0),
    ("max_iterations", -1),
    ("initial_parameters", []),
    ("initial_parameters", [0.0, 0.0]),
    ("initial_parameters", [float("nan")]),
    ("lower_bounds", [-1.0]),
    ("upper_bounds", [1.0]),
    ("f_tol", -1.0),
    ("f_tol", float("inf")),
])
def test_sanad_invalid_configuration(name, value):
    solver = cudaq.optimizers.SANAD()
    setattr(solver, name, value)

    def objective(x):
        pytest.fail("invalid configuration evaluated the objective")

    with pytest.raises(ValueError):
        solver.optimize(1, objective)


def test_sanad_invalid_objective():
    solver = cudaq.optimizers.SANAD()
    solver.initial_parameters = [0.3]
    with pytest.raises(ValueError):
        solver.optimize(0, lambda x: 0.0)
    with pytest.raises(ValueError, match="one-frequency"):
        solver.optimize(1, lambda x: math.cos(2.0 * x[0]))
    with pytest.raises(ValueError, match="finite"):
        solver.optimize(1, lambda x: float("nan"))

    def failing(x):
        raise RuntimeError("callback error")

    with pytest.raises(RuntimeError, match="callback error"):
        solver.optimize(1, failing)


@pytest.mark.parametrize("backend", ["qpp-cpu", "nvidia"])
def test_sanad_exact_observe(backend):
    if backend == "nvidia" and cudaq.num_available_gpus() == 0:
        pytest.skip("requires an NVIDIA GPU")
    try:
        if backend == "nvidia":
            cudaq.set_target("nvidia", option="fp64")
        else:
            cudaq.set_target("qpp-cpu")
        assert cudaq.get_target().name == backend

        @cudaq.kernel
        def ansatz(theta: list[float]):
            q = cudaq.qvector(2)
            ry(theta[0], q[0])
            ry(theta[1], q[1])
            x.ctrl(q[0], q[1])
            ry(theta[2], q[0])
            ry(theta[3], q[1])

        spin = cudaq.spin
        hamiltonian = (0.6 * spin.z(0) + 0.4 * spin.z(1) +
                       0.5 * spin.x(0) * spin.x(1) +
                       0.2 * spin.z(0) * spin.z(1) - 0.15 * spin.x(1))
        identity = np.eye(2)
        X = np.array([[0., 1.], [1., 0.]])
        Z = np.diag([1., -1.])
        matrix = (0.6 * np.kron(identity, Z) + 0.4 * np.kron(Z, identity) +
                  0.5 * np.kron(X, X) + 0.2 * np.kron(Z, Z) -
                  0.15 * np.kron(X, identity))
        reference = np.linalg.eigvalsh(matrix)[0]
        solver = cudaq.optimizers.SANAD()
        solver.initial_parameters = [0.1, -0.2, 0.3, -0.1]
        solver.max_iterations = 600
        observed = []

        def energy(theta):
            expectation = cudaq.observe(ansatz, hamiltonian,
                                        theta).expectation()
            observed.append((expectation, list(theta)))
            return expectation

        value, params = solver.optimize(4, energy)
        assert 1 <= len(observed) <= 600
        assert (value, params) in observed
        assert abs(value - reference) <= 1e-8
    finally:
        cudaq.reset_target()
