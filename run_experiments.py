"""Run the experiment grid and store per-run histories and protocol quantities.

Usage:  python run_experiments.py [--variants FPB LDIW ...] [--workers 7] [--seeds 42-71]

For each (function, D, seed) all variants start from the same initial swarm.
Each run: 50,000 evaluations (main run), then L-BFGS-B from g at T, then the same
swarm continues for 199,800 more evaluations (E6 extension), then L-BFGS-B again.
L-BFGS-B is run with the study's strict tolerances and with SciPy's defaults.
Results go to results/runs/<func>_D<D>_<variant>_s<seed>.npz
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize
import scipy

from functions import FUNCTIONS, ALL_FUNCTIONS, make_problem
from variants import VARIANTS, STREAM_INDEX, N_PARTICLES

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "runs")
BUDGET = 50_000
EXTENSION = 199_800
T_NOMINAL = 999          # iterations of FPB/LDIW: 50 + 999*50 = 50,000
DIMS = (10, 20)

STRICT = {"ftol": 1e-12, "gtol": 1e-10, "maxfun": 5000, "eps": 1e-8}


def init_swarm(fname, D, seed):
    p = make_problem(fname, D)
    lb, ub = p.lb, p.ub
    rng = np.random.default_rng([seed, ALL_FUNCTIONS.index(fname), D])
    return rng.uniform(lb, ub, (N_PARTICLES, D))


def lbfgs(prob, x0, options):
    best = [prob.f1(x0), x0.copy()]

    def f(x):
        v = prob.f1(x)
        if v < best[0]:
            best[0], best[1] = v, x.copy()
        return v

    res = minimize(f, x0, method="L-BFGS-B", bounds=[(prob.lb, prob.ub)] * prob.D,
                   options=options)
    abnormal = "ABNORMAL" in str(res.message).upper()
    return best[0], best[1], int(res.status), bool(abnormal), int(res.nfev)


def diversity(X, D, lb, ub):
    return float(np.mean(np.linalg.norm(X - X.mean(axis=0), axis=1)))


def one_run(task):
    fname, D, variant, seed = task
    path = os.path.join(OUT, f"{fname}_D{D}_{variant}_s{seed}.npz")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    prob = make_problem(fname, D)
    X0 = init_swarm(fname, D, seed)
    vidx = STREAM_INDEX[variant]
    rng = np.random.default_rng([seed, ALL_FUNCTIONS.index(fname), D, 1000 + vidx])
    opt = VARIANTS[variant](prob, X0, rng, T_NOMINAL)
    L = (prob.ub - prob.lb) * np.sqrt(D)
    vmax_common = (prob.ub - prob.lb) / D

    fg, phi, spd, ev = [], [], [], []

    def record(evals):
        fg.append(opt.gf)
        phi.append(diversity(opt.X, D, prob.lb, prob.ub))
        spd.append(float(np.mean(np.linalg.norm(opt.V, axis=1)) / (vmax_common * np.sqrt(D))))
        ev.append(evals)

    evals = N_PARTICLES
    record(evals)
    while BUDGET - evals >= opt.min_step_cost:
        evals += opt.step(BUDGET - evals)
        record(evals)
    T_run = opt.it
    gT, fT = opt.g.copy(), opt.gf
    events_main = list(opt.events)

    # local refinement at T
    rs = lbfgs(prob, gT, STRICT)
    rd = lbfgs(prob, gT, {})

    # E6 extension
    opt.extending = True
    ext_evals = 0
    while EXTENSION - ext_evals >= opt.min_step_cost:
        ext_evals += opt.step(EXTENSION - ext_evals)
    gE, fE = opt.g.copy(), opt.gf
    es = lbfgs(prob, gE, STRICT)
    ed = lbfgs(prob, gE, {})

    ev_it = np.array([e[0] for e in events_main], dtype=int)
    tmp = path[:-4] + ".part.npz"     # write, then rename: an interrupted run never leaves a half file
    with open(tmp, "wb") as fh:
        np.savez_compressed(
            fh,
            fg=np.array(fg), phi=np.array(phi), speed=np.array(spd), evals=np.array(ev),
            L=L, T_run=T_run, fT=fT, gT=gT,
            ref_T=rs[0], ref_T_status=rs[2], ref_T_abn=rs[3], ref_T_nfev=rs[4],
            refd_T=rd[0], refd_T_status=rd[2], refd_T_abn=rd[3], refd_T_nfev=rd[4],
            fE=fE, ext_evals=ext_evals, ext_iters=opt.it - T_run,
            ref_E=es[0], ref_E_status=es[2], ref_E_abn=es[3], ref_E_nfev=es[4],
            refd_E=ed[0], refd_E_status=ed[2], refd_E_abn=ed[3], refd_E_nfev=ed[4],
            event_iters=ev_it,
        )
    os.replace(tmp, path)
    return path, time.time() - t0


def parse_seeds(s):
    a, b = s.split("-")
    return list(range(int(a), int(b) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS)[:8])
    ap.add_argument("--functions", nargs="+", default=FUNCTIONS,
                    help="classic four by default; pass 'cec' for CEC 2022 + controls")
    ap.add_argument("--dims", nargs="+", type=int, default=list(DIMS))
    ap.add_argument("--seeds", default="42-71")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.functions == ["cec"]:
        a.functions = ALL_FUNCTIONS[len(FUNCTIONS):]
    tasks = [(f, D, v, s) for f in a.functions for D in a.dims for v in a.variants
             for s in parse_seeds(a.seeds)]
    n_all = len(tasks)
    tasks = [t for t in tasks if not os.path.exists(os.path.join(OUT, f"{t[0]}_D{t[1]}_{t[2]}_s{t[3]}.npz"))]
    print(f"{n_all} runs ({n_all - len(tasks)} already done, {len(tasks)} to run), {a.workers} workers, "
          f"numpy {np.__version__}, scipy {scipy.__version__}", flush=True)
    if not tasks:
        return
    t0 = time.time()
    done = 0
    with Pool(a.workers) as pool:
        for path, dt in pool.imap_unordered(one_run, tasks, chunksize=1):
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)}  elapsed {time.time() - t0:.0f}s  last {dt:.1f}s",
                      flush=True)


if __name__ == "__main__":
    main()
