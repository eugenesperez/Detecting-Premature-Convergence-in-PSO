"""Benchmark functions with known global minimum f* = 0.

All functions are vectorized: X has shape (N, D) and the result has shape (N,).
Shifted functions use a shift vector o drawn once per (function, D) from
U(-0.8*ub, 0.8*ub)^D with a fixed seed; the vectors are written to shifts.json.
"""
import json
import os
import numpy as np

SHIFT_SEED = 20240601
_SCHW_XSTAR = 420.9687462275036
_SCHW_C = 418.9828872724338

FUNCTIONS = ["schwefel", "rastrigin", "ackley", "griewank"]
BOUNDS = {
    "schwefel": (-500.0, 500.0),
    "rastrigin": (-5.12, 5.12),
    "ackley": (-32.768, 32.768),
    "griewank": (-600.0, 600.0),
}
SHIFTED = {"schwefel": False, "rastrigin": True, "ackley": True, "griewank": True}


def shift_vector(name, D):
    if not SHIFTED[name]:
        return np.zeros(D)
    ub = BOUNDS[name][1]
    idx = FUNCTIONS.index(name)
    rng = np.random.default_rng([SHIFT_SEED, idx, D])
    return rng.uniform(-0.8 * ub, 0.8 * ub, D)


def _schwefel_raw(X):
    return _SCHW_C * X.shape[-1] - np.sum(X * np.sin(np.sqrt(np.abs(X))), axis=-1)


class Problem:
    def __init__(self, name, D):
        self.name, self.D = name, D
        self.lb, self.ub = BOUNDS[name]
        self.o = shift_vector(name, D)
        if name == "schwefel":
            # numerical value at the optimum so that f* = 0 exactly
            self._off = float(_schwefel_raw(np.full((1, D), _SCHW_XSTAR))[0])
        else:
            self._off = 0.0
        self.xstar = np.full(D, _SCHW_XSTAR) if name == "schwefel" else self.o.copy()

    def __call__(self, X):
        X = np.atleast_2d(X)
        Z = X - self.o
        n = self.name
        if n == "schwefel":
            f = _schwefel_raw(X) - self._off
        elif n == "rastrigin":
            f = np.sum(Z * Z - 10.0 * np.cos(2 * np.pi * Z) + 10.0, axis=-1)
        elif n == "ackley":
            D = X.shape[-1]
            f = (-20.0 * np.exp(-0.2 * np.sqrt(np.sum(Z * Z, axis=-1) / D))
                 - np.exp(np.sum(np.cos(2 * np.pi * Z), axis=-1) / D) + 20.0 + np.e)
        elif n == "griewank":
            i = np.sqrt(np.arange(1, X.shape[-1] + 1))
            f = np.sum(Z * Z, axis=-1) / 4000.0 - np.prod(np.cos(Z / i), axis=-1) + 1.0
        return f

    def f1(self, x):
        return float(self(x[None, :])[0])


def make_problem(name, D):
    """Classic functions keep their own class; CEC 2022 and control functions come
    from functions_cec. ALL_FUNCTIONS fixes the index used to seed each function's
    initial swarm (the classic four keep indices 0-3)."""
    if name in FUNCTIONS:
        return Problem(name, D)
    from functions_cec import CECProblem
    return CECProblem(name, D)


def _all():
    from functions_cec import CEC, CONTROLS
    return FUNCTIONS + CEC + CONTROLS


ALL_FUNCTIONS = _all()


def write_shifts(path):
    out = {}
    for n in FUNCTIONS:
        for D in (10, 20):
            o = shift_vector(n, D)
            half_diag = (BOUNDS[n][1] - BOUNDS[n][0]) / 2 * np.sqrt(D)
            out[f"{n}_D{D}"] = {
                "o": o.tolist(),
                "distance_from_center": float(np.linalg.norm(o)),
                "fraction_of_half_diagonal": float(np.linalg.norm(o) / half_diag),
            }
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    return out


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    s = write_shifts(os.path.join(here, "shifts.json"))
    for k, v in s.items():
        print(k, round(v["distance_from_center"], 2), round(v["fraction_of_half_diagonal"], 3))
    for n in FUNCTIONS:
        for D in (10, 20):
            p = Problem(n, D)
            print(n, D, "f(x*) =", p.f1(p.xstar))
