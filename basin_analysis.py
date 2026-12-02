"""Where do premature runs end? For every run labelled premature by analyze.py's E1-E6 rule (seeds 42-71),
describe the basin that holds the swarm's final best position gT.

python basin_analysis.py [--functions classic|cec]  -> results/basins[_cec].json and a printed report.

Basin descriptors
* refined error: f at the local minimum reached by L-BFGS-B from gT (analyze.py's refT); this is the height
  of the basin floor above the global minimum.
* distance: ||gT - x*|| as a fraction of the box diagonal.
* classic functions (separable lattices of local minima, so each coordinate can be placed in a well):
  Rastrigin / Ackley: well index k_i = round(z_i), z = x - o; Griewank: k_i = round(z_i / (pi sqrt(i))) (cos products of +-1);
  Schwefel: the 1-D well of g(x) = -x sin(sqrt|x|) nearest to x_i. "wrong" = coordinates outside the global well.
* CEC 2022 composition functions F9-F12: the component optimum o_j nearest to gT (only the 5, 3, 5, 6
  components the official code uses; component biases F9 0/200/300/100/400, F10 0/200/100,
  F11 0/200/300/400/200, F12 0/300/500/100/400/200).
Labels, thresholds and data are exactly those of analyze.py; nothing is re-run.
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

import analyze as A
from functions import FUNCTIONS, ALL_FUNCTIONS, make_problem
from variants import VARIANT_ORDER

VARS = list(VARIANT_ORDER)


def schwefel_wells():
    x = np.linspace(-500, 500, 2000001)
    g = -x * np.sin(np.sqrt(np.abs(x)))
    i = np.where((g[1:-1] < g[:-2]) & (g[1:-1] < g[2:]))[0] + 1
    xm = x[i]
    # include the boundary minimum at -500 if it is one
    if g[0] < g[1]:
        xm = np.r_[x[0], xm]
    return xm, (-xm * np.sin(np.sqrt(np.abs(xm))))


SW_X, SW_G = schwefel_wells()
SW_STAR = int(np.argmin(SW_G))          # x = 420.97


def wells(prob, x):
    n = prob.name
    if n == "schwefel":
        j = np.abs(x[:, None] - SW_X[None, :]).argmin(1)
        return [round(float(SW_X[k]), 1) for k in j], int(np.sum(j != SW_STAR))
    z = x - prob.o
    if n in ("rastrigin", "ackley"):
        k = np.round(z).astype(int)
    else:   # griewank
        k = np.round(z / (np.pi * np.sqrt(np.arange(1, len(z) + 1)))).astype(int)
    return k.tolist(), int(np.sum(k != 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--functions", default="classic", choices=["classic", "cec"])
    a = ap.parse_args()
    if a.functions == "classic":
        A.FUNCS, sfx = list(FUNCTIONS), ""
    else:
        A.FUNCS, sfx = ALL_FUNCTIONS[len(FUNCTIONS):], "_cec"
    probs = {}
    rows = []
    for r in A.load(VARS):
        r = A.prepare(r)
        lab, _ = A.label(r, A.BASE_TH)
        key = (r["func"], r["D"])
        if key not in probs:
            probs[key] = make_problem(*key)
        p = probs[key]
        x = np.asarray(r["gT"], float)
        diag = (p.ub - p.lb) * np.sqrt(r["D"])
        row = dict(func=r["func"], D=int(r["D"]), variant=r["variant"], seed=int(r["seed"]), label=lab,
                   final=float(r["fT"]), refined=float(r["refT"]), tstall=int(r["tstall"]),
                   dist=float(np.linalg.norm(x - p.xstar) / diag))
        if r["func"] in FUNCTIONS:
            row["wells"], row["wrong"] = wells(p, x)
        elif getattr(p, "k", None) in (9, 10, 11, 12):
            ncomp = {9: 5, 10: 3, 11: 5, 12: 6}[p.k]      # components used by the official code (cf_num)
            d = np.linalg.norm(p.O[:ncomp] - x[None, :], axis=1)
            row["component"] = int(d.argmin()) + 1
            row["comp_dist"] = float(d.min() / diag)
        rows.append(row)

    out = {"functions": A.FUNCS, "variants": VARS, "runs": len(rows)}
    lab_by = defaultdict(Counter)
    for r in rows:
        lab_by[r["variant"]][r["label"]] += 1
    out["outcomes"] = {v: dict(lab_by[v]) for v in VARS}
    prem = [r for r in rows if r["label"] == "premature"]
    out["premature_by_cell"] = {}
    for fn in A.FUNCS:
        for D in A.DIMS:
            cell = {}
            for v in VARS:
                rs = [r for r in prem if r["func"] == fn and r["D"] == D and r["variant"] == v]
                if not rs:
                    continue
                e = np.array([r["refined"] for r in rs])
                c = {"n": len(rs), "refined_median": float(np.median(e)), "refined_min": float(e.min()),
                     "refined_max": float(e.max()), "dist_median": float(np.median([r["dist"] for r in rs])),
                     "tstall_median": float(np.median([r["tstall"] for r in rs]))}
                if "wrong" in rs[0]:
                    c["wrong_median"] = float(np.median([r["wrong"] for r in rs]))
                    c["wrong_range"] = [int(min(r["wrong"] for r in rs)), int(max(r["wrong"] for r in rs))]
                    if fn == "schwefel":
                        cnt = Counter(w for r in rs for w in r["wells"] if abs(w - 421.0) > 1)
                        c["schwefel_wrong_wells"] = {str(k): n for k, n in cnt.most_common()}
                    else:
                        cnt = Counter(abs(k) for r in rs for k in r["wells"] if k != 0)
                        c["offset_sizes"] = {str(k): n for k, n in sorted(cnt.items())}
                if "component" in rs[0]:
                    c["component"] = {str(k): n for k, n in sorted(Counter(r["component"] for r in rs).items())}
                # how many distinct basin floors (refined errors equal to 3 significant digits)
                lv = Counter(float(f"{x:.3g}") for x in e)
                c["levels"] = {str(k): n for k, n in lv.most_common(5)}
                cell[v] = c
            if cell:
                out["premature_by_cell"][f"{fn}|{D}"] = cell
    # the same trap shared by several variants: same (func, D) basin floor reached by premature runs
    shared = {}
    for key, cell in out["premature_by_cell"].items():
        lv = defaultdict(set)
        for v, c in cell.items():
            for k in c["levels"]:
                lv[k].add(v)
        s = {k: sorted(vs) for k, vs in lv.items() if len(vs) > 1}
        if s:
            shared[key] = s
    out["shared_levels"] = shared
    # right-basin runs: same descriptors for comparison
    out["right_dist_median"] = {v: float(np.median([r["dist"] for r in rows if r["variant"] == v
                                                    and r["label"] == "right"] or [np.nan])) for v in VARS}
    path = os.path.join(A.RES, f"basins{sfx}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(A.RES, f"basin_runs{sfx}.json"), "w") as fh:
        json.dump(rows, fh)

    print("== premature runs per variant ==")
    for v in VARS:
        print(f"{v:12s} {lab_by[v]['premature']:4d}")
    for key, cell in out["premature_by_cell"].items():
        print(f"\n## {key}")
        for v, c in cell.items():
            extra = ""
            if "wrong_median" in c:
                extra = f" wrong coords med {c['wrong_median']:.0f} {c['wrong_range']}"
                extra += " " + str(c.get("schwefel_wrong_wells", c.get("offset_sizes")))
            if "component" in c:
                extra = f" component {c['component']}"
            print(f"  {v:12s} n {c['n']:3d} refined med {c['refined_median']:.4g} [{c['refined_min']:.3g}, "
                  f"{c['refined_max']:.3g}] dist {c['dist_median']:.3f} tstall {c['tstall_median']:.0f}{extra}")
    print("\nshared basin floors:", json.dumps(shared, indent=1)[:3000])


if __name__ == "__main__":
    main()
