"""Numbers for the supplementary material (alarm counts, alarm times in evaluations, bootstrap CIs).

python supp_analysis.py [--functions classic|cec]   -> results/supplement[_cec].json
Uses the same labels, alarm rules and bootstrap blocks as analyze.py.
"""
import argparse
import json
import os

import numpy as np

import analyze as A
from functions import FUNCTIONS, ALL_FUNCTIONS
from variants import VARIANT_ORDER

RULES = [("RPhi", "<", 0.1), ("RPhi", "<", 0.01), ("RPhi", "<", 1e-3), ("PhiL", "<", 0.01),
         ("PhiL", "<", 1e-3), ("S", "<", 0.1), ("S", "<", 0.01), ("s", ">=", 1.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--functions", default="classic", choices=["classic", "cec"])
    a = ap.parse_args()
    A.FUNCS = list(FUNCTIONS) if a.functions == "classic" else ALL_FUNCTIONS[len(FUNCTIONS):]
    sfx = "" if a.functions == "classic" else "_cec"
    runs = [A.prepare(r) for r in A.load(VARIANT_ORDER)]
    for r in runs:
        r["label"], _ = A.label(r, A.BASE_TH)
    prem = np.array([r["label"] == "premature" for r in runs])
    tst = np.array([r["tstall"] for r in runs], float)
    start = A.W + 1

    # alarm times for every rule
    times = {}
    for ind, op, th in RULES:
        t = []
        for r in runs:
            cond = (lambda z, th=th: z < th) if op == "<" else (lambda z, th=th: z >= th)
            t.append(A.first_cross(r[ind][:r["T"] + 1], cond, start))
        times[f"{ind} {op} {th:g}"] = t
    for kind, name in (("div", "Low diversity alone"), ("stag", "Sustained stagnation alone"),
                       ("and", "Low diversity AND sustained stagnation")):
        t = []
        for r in runs:
            T, fg = r["T"], r["fg"]
            low = r["RPhi"][:T + 1] < 0.01
            stag = np.zeros(T + 1, bool)
            for k in range(100, T + 1):
                stag[k] = A.rel_gain(fg[k - 100], fg[k]) < 1e-6
            low[:start] = False
            stag[:start] = False
            c = {"div": low, "stag": stag, "and": low & stag}[kind]
            w = np.where(c)[0]
            t.append(int(w[0]) if len(w) else None)
        times[name] = t

    # bootstrap blocks as in analyze.py
    key = lambda r: (r["func"], r["D"], r["seed"])
    blocks = sorted({key(r) for r in runs})
    bidx = {b: i for i, b in enumerate(blocks)}
    barr = np.array([bidx[key(r)] for r in runs])
    by_block = [np.where(barr == b)[0] for b in range(len(blocks))]
    rng = np.random.default_rng(1)
    boot = [np.concatenate([by_block[b] for b in rng.integers(0, len(blocks), len(blocks))]) for _ in range(2000)]

    out = {"n_runs": len(runs), "n_premature": int(prem.sum()), "rules": {}}
    for name, t in times.items():
        t = np.array([np.nan if x is None else x for x in t], float)
        fired = ~np.isnan(t)
        early = fired & (t < tst)

        def stats(ii):
            p = prem[ii]
            return (fired[ii][p].mean(), fired[ii][~p].mean(), early[ii][p].mean())
        point = stats(np.arange(len(runs)))
        bs = np.array([stats(ii) for ii in boot])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        ev = np.array([float(r["evals"][int(x)]) if x == x else np.nan for r, x in zip(runs, t)])
        out["rules"][name] = {
            "early": int((early & prem).sum()), "late": int((fired & ~early & prem).sum()),
            "missed": int((~fired & prem).sum()),
            "sensitivity": [point[0], lo[0], hi[0]], "false_alarm": [point[1], lo[1], hi[1]],
            "before_stall": [point[2], lo[2], hi[2]],
            "median_alarm_iter_prem": float(np.nanmedian(t[prem & fired])) if (prem & fired).any() else None,
            "median_alarm_evals_prem": float(np.nanmedian(ev[prem & fired])) if (prem & fired).any() else None,
            "median_alarm_evals_other": float(np.nanmedian(ev[~prem & fired])) if (~prem & fired).any() else None,
        }
    # run lengths and evaluation use per variant
    out["variants"] = {}
    for v in VARIANT_ORDER:
        rs = [r for r in runs if r["variant"] == v]
        out["variants"][v] = {
            "median_T": float(np.median([r["T"] for r in rs])), "min_T": int(min(r["T"] for r in rs)),
            "max_T": int(max(r["T"] for r in rs)),
            "median_evals_T": float(np.median([r["evals"][-1] for r in rs])),
            "median_ext_iters": float(np.median([r["ext_iters"] for r in rs])),
            "median_ext_evals": float(np.median([r["ext_evals"] for r in rs])),
            "median_lbfgs_evals": float(np.median([r["ref_T_nfev"] + r["ref_E_nfev"] for r in rs])),
            "median_events": float(np.median([len(r["event_iters"]) for r in rs])),
        }
    with open(os.path.join(A.RES, f"supplement{sfx}.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
