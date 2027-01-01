# Copyright (c) 2026-2027 SANAD Technologies.
# Licensed under the Apache License 2.0.
# SPDX-License-Identifier: Apache-2.0
"""`SANAD` Quantum V1.5: exact-statevector VQE via safeguarded fixed-point maps.

The objective is the only oracle. Every call, including shifted calls,
is counted. Each angle must occur once in a Pauli rotation, with exact
noiseless expectations. The example combines sinusoidal coordinate
minimization (`Rotosolve`), verified energy propagation and safeguarded
scalar secant extrapolation. The fixed-point perspective is inspired by
`Sami Atif Shukri`, `Fixed Point Theory of Nonexpansive Mappings in
Hyperbolic Spaces` (2016). No global convergence or finite-shot guarantee
is claimed.
"""
from dataclasses import dataclass
import numpy as np


class BudgetExhausted(Exception):
    pass


class Oracle:

    def __init__(self, fn, budget):
        if budget < 1:
            raise ValueError("budget must be positive")
        self.fn, self.budget = fn, budget
        self.calls = 0
        self.best = np.inf
        self.params = None
        self.history = []

    def __call__(self, x):
        if self.calls >= self.budget:
            raise BudgetExhausted()
        x = np.asarray(x, dtype=float)
        e = float(self.fn(x))
        self.calls += 1
        if not np.isfinite(e):
            raise ValueError("nonfinite energy")
        if e < self.best:
            self.best, self.params = e, x.copy()
        self.history.append(self.best)
        return e

    def grad(self, x):
        """Exact parameter shift for one RY/RX/RZ per independent angle."""
        g = np.empty(len(x))
        for i in range(len(x)):
            d = np.zeros(len(x))
            d[i] = np.pi / 2
            g[i] = (self(x + d) - self(x - d)) / 2
        return g


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def sweep(o, x, f):
    """One exact cyclic coordinate minimization, accepting measured decreases."""
    x = x.copy()
    for i in range(len(x)):
        d = np.zeros(len(x))
        d[i] = np.pi / 2
        plus, minus = o(x + d), o(x - d)
        a = (plus + minus) / 2
        b, c = f - a, (plus - minus) / 2
        amp = np.hypot(b, c)
        if amp <= 1e-13:
            continue
        candidate = x.copy()
        candidate[i] += wrap(np.arctan2(c, b) + np.pi)
        fc = o(candidate)
        if abs(fc - (a - amp)) > 1e-8 * (1 + abs(fc)):
            raise ValueError("one-frequency coordinate assumption violated")
        if fc < f:
            x, f = candidate, fc
    return x, f


def coordinate(o, x, accelerate):
    f = o(x)
    if len(x) == 1:
        sweep(o, x, f)
        return
    iteration = 0
    while o.calls < o.budget:
        tx, ft = sweep(o, x, f)
        delta = wrap(tx - x)
        best, fb = tx, ft
        if accelerate and np.linalg.norm(delta, np.inf) > 1e-8:
            # Guarded geodesic extrapolation: monotonicity is verified, not assumed.
            for a in (1.5, 2.0):
                z = x + a * delta
                if o.calls >= o.budget:
                    break
                fz = o(z)
                if fz < fb:
                    best, fb = z, fz
            # Periodic `Ishikawa` step with alpha=1, beta=1/2:
            # y=(x+Tx)/2, z=T(y). Compare against Tx before accepting.
            if (iteration +
                    1) % 4 == 0 and o.budget - o.calls >= 1 + 3 * len(x):
                y = x + 0.5 * delta
                fy = o(y)
                z, fz = sweep(o, y, fy)
                if fz < fb:
                    best, fb = z, fz
        if f - fb <= 1e-12 * (1 + abs(f)):
            return
        x, f = best, fb
        iteration += 1


def predictive_sweep(o, x, f):
    """Two shifted observations per coordinate, with a measured sweep endpoint.

    Exact under the documented single-frequency, noiseless expectation model.
    For p parameters, a complete sweep uses 2*p+1 observations.
    Only actual observations may update the best reported result.
    """
    x = x.copy()
    for i in range(len(x)):
        d = np.zeros(len(x))
        d[i] = np.pi / 2
        plus, minus = o(x + d), o(x - d)
        a = (plus + minus) / 2
        b, c = f - a, (plus - minus) / 2
        r = np.hypot(b, c)
        if r > 1e-13:
            x[i] += wrap(np.arctan2(c, b) + np.pi)
            f = a - r
    measured = o(x)
    if abs(measured - f) > 1e-8 * (1 + abs(measured)):
        raise ValueError(
            "one-frequency/noiseless coordinate assumption violated")
    return x, measured


def predictive_fixed_point(o, x, accelerate=True):
    """Model-propagated coordinate map with measured safeguards.

    A secant contraction estimate permits one extrapolated candidate only
    when successive sweep displacements are aligned and shrinking slowly.
    This is a guarded acceleration, not a proof of global contraction.
    """
    f = o(x)
    if len(x) == 1:
        sweep(o, x, f)
        return
    prev_delta = None
    prev_was_extrapolated = False
    while o.calls < o.budget:
        tx, ft = predictive_sweep(o, x, f)
        if ft > f + 1e-10 * (1 + abs(f)):
            raise ValueError("monotonicity check failed")
        delta = wrap(tx - x)
        if ft >= f or f - ft <= 1e-12 * (1 + abs(f)):
            return
        best, fb = tx, ft
        accelerated = False
        # `Aitken`/secant estimate of the fixed-point contraction in a local chart.
        if accelerate and prev_delta is not None and not prev_was_extrapolated:
            norm2 = float(prev_delta @ prev_delta)
            if norm2 > 1e-16:
                q = float(delta @ prev_delta / norm2)
                residual = np.linalg.norm(delta - q * prev_delta)
                if .10 <= q <= .85 and residual <= .75 * np.linalg.norm(delta):
                    if o.calls < o.budget:
                        z = tx + min(q / (1 - q), 2.0) * delta
                        fz = o(z)
                        if fz < fb:
                            best, fb = z, fz
                            accelerated = True
        prev_delta = delta
        prev_was_extrapolated = accelerated
        x, f = best, fb


@dataclass
class Result:
    energy: float
    params: np.ndarray
    calls: int
    history: list


def run(fn, x0, budget, method):
    from scipy.optimize import minimize
    x = np.array(x0, dtype=float, copy=True)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("expected nonempty finite parameter vector")
    o = Oracle(fn, budget)
    try:
        if method == "SANAD-V1.5":
            predictive_fixed_point(o, x)
        elif method == "Rotosolve-propagated":
            predictive_fixed_point(o, x, False)
        elif method == "SANAD-V1.4":
            coordinate(o, x, True)
        elif method == "Rotosolve":
            coordinate(o, x, False)
        elif method == "COBYLA":
            minimize(o,
                     x,
                     method="COBYLA",
                     options={
                         "maxiter": max(budget,
                                        len(x) + 2),
                         "tol": 1e-10
                     })
        elif method == "L-BFGS-B":
            minimize(o,
                     x,
                     method="L-BFGS-B",
                     jac=o.grad,
                     options={
                         "maxiter": budget,
                         "ftol": 1e-14,
                         "gtol": 1e-9
                     })
        else:
            raise ValueError(f"unknown method {method}")
    except BudgetExhausted:
        pass
    return Result(o.best, o.params, o.calls, o.history)


def main():
    """Small self-contained exact-statevector demonstration."""
    import argparse
    import cudaq
    from cudaq import spin

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend",
                        choices=["qpp-cpu", "nvidia"],
                        default="qpp-cpu")
    parser.add_argument("--budget", type=int, default=600)
    args = parser.parse_args()
    if args.backend == "nvidia":
        if cudaq.num_available_gpus() == 0:
            raise RuntimeError("No NVIDIA GPU is available; no CPU fallback")
        cudaq.set_target("nvidia", option="fp64")
    else:
        cudaq.set_target("qpp-cpu")

    target = cudaq.get_target()
    if target.name != args.backend:
        raise RuntimeError(f"Unexpected backend: {target.name}")
    print(f"Backend: {target.name}")

    @cudaq.kernel
    def ansatz(theta: list[float]):
        q = cudaq.qvector(2)
        ry(theta[0], q[0])
        ry(theta[1], q[1])
        x.ctrl(q[0], q[1])
        ry(theta[2], q[0])
        ry(theta[3], q[1])

    hamiltonian = (0.6 * spin.z(0) + 0.4 * spin.z(1) +
                   0.5 * spin.x(0) * spin.x(1) + 0.2 * spin.z(0) * spin.z(1) -
                   0.15 * spin.x(1))

    def energy(theta):
        return cudaq.observe(ansatz, hamiltonian, theta.tolist()).expectation()

    # Reference energy is used only to evaluate the result, never in an optimizer.
    eye = np.eye(2)
    X = np.array([[0., 1.], [1., 0.]])
    Z = np.diag([1., -1.])
    matrix = (0.6 * np.kron(eye, Z) + 0.4 * np.kron(Z, eye) +
              0.5 * np.kron(X, X) + 0.2 * np.kron(Z, Z) -
              0.15 * np.kron(X, eye))
    reference = np.linalg.eigvalsh(matrix)[0]
    start = np.array([0.1, -0.2, 0.3, -0.1])
    print("Exact reference:", reference)
    for method in ("SANAD-V1.5", "SANAD-V1.4", "Rotosolve-propagated",
                   "Rotosolve", "COBYLA", "L-BFGS-B"):
        result = run(energy, start, args.budget, method)
        print(f"{method:16s} gap={result.energy-reference:.6g} "
              f"observe calls={result.calls}")
        assert result.calls <= args.budget
        assert result.energy >= reference - 1e-8
        # Validate the numerical accuracy for the default or larger budget.
        # Smaller budgets intentionally allow incomplete optimization.
        if args.budget >= 600:
            assert abs(result.energy - reference) <= 1e-8


if __name__ == "__main__":
    main()
