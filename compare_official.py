"""Compare functions_cec.py with the official CEC 2022 C code (compiled to cec2022_official/cec22.dll).

CEC_IMPL=report python compare_official.py   # random, near-optimum and run-endpoint points, F1-F12, D = 10, 20
Errors are compared as F(x) - F(o_1) for both implementations, so the additive bias drops out.
"""
import ctypes
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DLL = os.path.join(HERE, "cec2022_official", "cec22.dll")
DATA = os.path.join(HERE, "cec2022_official")
BIAS = [300, 400, 600, 800, 900, 1800, 2000, 2200, 2300, 2400, 2600, 2700]

sys.path.insert(0, HERE)
from functions_cec import CECProblem  # noqa: E402

_lib = None


def official(X, k, D):
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(DLL)
        _lib.cec22.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                               ctypes.c_int, ctypes.c_int, ctypes.c_int]
    X = np.ascontiguousarray(np.atleast_2d(X), dtype=np.float64)
    f = np.zeros(len(X))
    cwd = os.getcwd()
    os.chdir(DATA)              # the C code opens input_data/... relative to the working directory
    try:
        _lib.cec22(X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                   f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), D, len(X), k)
    finally:
        os.chdir(cwd)
    return f


def endpoints(k, D):
    pts = []
    for p in glob.glob(os.path.join(HERE, "results", "runs", f"cec22_f{k}_D{D}_*.npz")):
        pts.append(np.load(p)["gT"])
    return np.array(pts)


def main():
    rng = np.random.default_rng(7)
    out = {}
    for k in range(1, 13):
        for D in (10, 20):
            p = CECProblem(f"cec22_f{k}", D)
            o1 = p.xstar
            f_o1 = official(o1, k, D)[0]
            sets = {
                "random": rng.uniform(-100, 100, (500, D)),
                "near": o1 + rng.normal(0, 1, (500, D)) * rng.choice([1e-3, 1e-1, 1, 10], (500, 1)),
                "endpoints": endpoints(k, D),
            }
            row = {"official_F(o1)_minus_bias": f_o1 - BIAS[k - 1]}
            for name, X in sets.items():
                X = np.clip(X, -100, 100)
                a = p(X)
                b = official(X, k, D) - f_o1
                rel = np.abs(a - b) / np.maximum(1.0, np.abs(b))
                row[name] = {"n": len(X), "max_rel_diff": float(rel.max()), "median_rel_diff": float(np.median(rel)),
                             "official_min_error": float(b.min())}
            out[f"F{k}_D{D}"] = row
            print(f"F{k:<2} D{D}: F(o1)-bias={row['official_F(o1)_minus_bias']:.3g}  "
                  + "  ".join(f"{n}: max {row[n]['max_rel_diff']:.2e} min_err {row[n]['official_min_error']:.3g}"
                              for n in sets), flush=True)
    json.dump(out, open(os.path.join(HERE, "results", "compare_official.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
