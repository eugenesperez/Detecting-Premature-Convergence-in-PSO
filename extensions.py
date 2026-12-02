"""Three checks added after the first review of the paper (seeds 42-71, labels exactly as analyze.py):

1. D = 7 on the classic set (the dissertation proposal lists D = 7, 10, 20; CEC 2022 is defined
   only for D = 2, 10, 20, so D = 7 is classic only).
2. CEC 2022 premature counts with and without F9 and F12 (no algorithm gets below the floor there).
3. FPB vs LDIW confound: control LDIW-c1.49 (LDIW's inertia schedule, FPB's c1 = c2 = 1.49445).
   FPB vs LDIW-c1.49 isolates the inertia schedule; LDIW-c1.49 vs LDIW isolates c1, c2.

python extensions.py [--skip-control]  -> results/extensions.json and a printed report
"""
import argparse
import json
import os
from collections import Counter

import numpy as np

import analyze as A
from functions import FUNCTIONS, ALL_FUNCTIONS
from variants import VARIANT_ORDER

CEC = [f for f in ALL_FUNCTIONS[len(FUNCTIONS):] if f.startswith("cec22")]
CTL = "LDIW-c1.49"
LABS = ("premature", "right", "active", "other")


def labelled(funcs, dims, variants):
    A.FUNCS, A.DIMS = list(funcs), tuple(dims)
    out = {}
    for r in A.load(variants):
        r = A.prepare(r)
        lab, _ = A.label(r, A.BASE_TH)
        out[(r["func"], int(r["D"]), r["variant"], int(r["seed"]))] = dict(
            label=lab, fT=float(r["fT"]), refT=float(r["refT"]))
    return out


def counts(L, variants, funcs=None):
    c = {v: Counter() for v in variants}
    for (fn, D, v, s), x in L.items():
        if v in c and (funcs is None or fn in funcs):
            c[v][x["label"]] += 1
    return {v: {k: c[v][k] for k in LABS} for v in variants}


def paired(L, a, b, funcs, dims, lab="premature"):
    """McNemar on paired runs (same function, D, seed, initial swarm): runs labelled lab for a only / b only."""
    only_a = only_b = both = 0
    for fn in funcs:
        for D in dims:
            for s in A.SEEDS:
                x, y = L[(fn, D, a, s)]["label"] == lab, L[(fn, D, b, s)]["label"] == lab
                only_a += x and not y
                only_b += y and not x
                both += x and y
    return dict(only_a=only_a, only_b=only_b, both=both, p=A.mcnemar_exact(only_a, only_b))


def wins(L, a, b, funcs, dims):
    """paired comparison of final error after L-BFGS-B (refT): a better / b better / tie (rel. 1e-8)."""
    wa = wb = tie = 0
    for fn in funcs:
        for D in dims:
            for s in A.SEEDS:
                x, y = L[(fn, D, a, s)]["refT"], L[(fn, D, b, s)]["refT"]
                if abs(x - y) <= 1e-8 * max(abs(x), abs(y), 1e-12):
                    tie += 1
                elif x < y:
                    wa += 1
                else:
                    wb += 1
    from scipy import stats
    n = wa + wb
    p = float(stats.binomtest(min(wa, wb), n, 0.5).pvalue) if n else 1.0
    return dict(a_better=wa, b_better=wb, ties=tie, p_sign=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-control", action="store_true")
    a = ap.parse_args()
    out = {}
    V8 = list(VARIANT_ORDER)

    # 1. D = 7
    L7 = labelled(FUNCTIONS, (7,), V8 + ([] if a.skip_control else [CTL]))
    L1020 = labelled(FUNCTIONS, (10, 20), V8 + ([] if a.skip_control else [CTL]))
    out["d7"] = {"all": counts(L7, V8),
                 "by_function": {fn: counts(L7, V8, {fn}) for fn in FUNCTIONS},
                 "d10_20_all": counts(L1020, V8),
                 "d10": counts({k: x for k, x in L1020.items() if k[1] == 10}, V8),
                 "d20": counts({k: x for k, x in L1020.items() if k[1] == 20}, V8)}
    tot7 = sum(c["premature"] for c in out["d7"]["all"].values())
    out["d7"]["premature_total"] = tot7
    out["d7"]["premature_total_d10"] = sum(c["premature"] for c in out["d7"]["d10"].values())
    out["d7"]["premature_total_d20"] = sum(c["premature"] for c in out["d7"]["d20"].values())
    # rank agreement of premature counts across dimensions (Spearman)
    from scipy import stats
    p7 = [out["d7"]["all"][v]["premature"] for v in V8]
    p10 = [out["d7"]["d10"][v]["premature"] for v in V8]
    p20 = [out["d7"]["d20"][v]["premature"] for v in V8]
    out["d7"]["spearman_7_10"] = float(stats.spearmanr(p7, p10)[0])
    out["d7"]["spearman_7_20"] = float(stats.spearmanr(p7, p20)[0])
    # median refined error per variant and function at D = 7 (for the text)
    out["d7"]["median_refT"] = {fn: {v: float(np.median([L7[(fn, 7, v, s)]["refT"] for s in A.SEEDS]))
                                     for v in V8} for fn in FUNCTIONS}

    # 2. CEC with and without F9, F12
    LC = labelled(CEC, (10, 20), V8 + ([] if a.skip_control else [CTL]))
    core = [f for f in CEC if f not in ("cec22_f9", "cec22_f12")]
    out["cec"] = {"all": counts(LC, V8), "without_f9_f12": counts(LC, V8, set(core)),
                  "f9_f12": counts(LC, V8, {"cec22_f9", "cec22_f12"})}
    # best refined error any of the eight reached on F9, F12 (the shared floor)
    out["cec"]["floor"] = {f"{fn}|{D}": float(min(LC[(fn, D, v, s)]["refT"] for v in V8 for s in A.SEEDS))
                           for fn in ("cec22_f9", "cec22_f12") for D in (10, 20)}
    pa = [out["cec"]["all"][v]["premature"] for v in V8]
    pb = [out["cec"]["without_f9_f12"][v]["premature"] for v in V8]
    out["cec"]["rank_all"] = [V8[i] for i in np.argsort(-np.array(pa), kind="stable")]
    out["cec"]["rank_without"] = [V8[i] for i in np.argsort(-np.array(pb), kind="stable")]
    out["cec"]["spearman"] = float(stats.spearmanr(pa, pb)[0])
    M = np.array([[LC[(fn, D, v, s)]["label"] == "premature" for v in V8]
                  for fn in core for D in (10, 20) for s in A.SEEDS], int)
    q = A.cochran_q(M)
    out["cec"]["cochran_without"] = list(q) + [float(stats.chi2.logsf(q[0], q[1]) / np.log(10))]
    out["cec"]["fpb_ldiw_without"] = paired(LC, "FPB", "LDIW", core, (10, 20))
    out["cec"]["fpb_ldiw_all"] = paired(LC, "FPB", "LDIW", CEC, (10, 20))
    out["cec"]["runs_without"] = len(core) * 2 * 30 * len(V8)

    # 3. control
    if not a.skip_control:
        res = {}
        for name, LL, funcs, dims in (("classic", L1020, FUNCTIONS, (10, 20)), ("classic_d7", L7, FUNCTIONS, (7,)),
                                      ("cec", LC, CEC, (10, 20))):
            res[name] = {"counts": counts(LL, ["FPB", CTL, "LDIW"]),
                         "inertia_FPB_vs_ctl": paired(LL, "FPB", CTL, funcs, dims),
                         "accel_ctl_vs_LDIW": paired(LL, CTL, "LDIW", funcs, dims),
                         "inertia_right": paired(LL, "FPB", CTL, funcs, dims, "right"),
                         "accel_right": paired(LL, CTL, "LDIW", funcs, dims, "right"),
                         "err_FPB_vs_ctl": wins(LL, "FPB", CTL, funcs, dims),
                         "err_ctl_vs_LDIW": wins(LL, CTL, "LDIW", funcs, dims),
                         "by_function": {fn: counts({k: x for k, x in LL.items() if k[0] == fn},
                                                    ["FPB", CTL, "LDIW"]) for fn in funcs}}
        out["control"] = res
    with open(os.path.join(A.RES, "extensions.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    print("== D = 7, classic: outcomes per variant (premature/right/active/other) ==")
    for v in V8:
        c, c10, c20 = out["d7"]["all"][v], out["d7"]["d10"][v], out["d7"]["d20"][v]
        print(f"{v:12s} D7 {[c[k] for k in LABS]}  D10 {[c10[k] for k in LABS]}  D20 {[c20[k] for k in LABS]}")
    print("premature totals D7/D10/D20:", tot7, out["d7"]["premature_total_d10"], out["d7"]["premature_total_d20"],
          "spearman 7-10", round(out["d7"]["spearman_7_10"], 3), "7-20", round(out["d7"]["spearman_7_20"], 3))
    for fn in FUNCTIONS:
        print(" ", fn, {v: out["d7"]["by_function"][fn][v]["premature"] for v in V8})
    print("\n== CEC premature: all / without F9,F12 / on F9,F12 ==")
    for v in V8:
        print(f"{v:12s} {out['cec']['all'][v]['premature']:4d} {out['cec']['without_f9_f12'][v]['premature']:4d} "
              f"{out['cec']['f9_f12'][v]['premature']:4d}")
    print("floors", out["cec"]["floor"], "rank all", out["cec"]["rank_all"], "without", out["cec"]["rank_without"],
          "spearman", round(out["cec"]["spearman"], 3))
    print("without F9,F12: runs", out["cec"]["runs_without"], "Cochran (Q, df, p, log10 p)", out["cec"]["cochran_without"],
          "FPB vs LDIW", out["cec"]["fpb_ldiw_without"], "all", out["cec"]["fpb_ldiw_all"])
    if "control" in out:
        print("\n== control ==")
        print(json.dumps(out["control"], indent=1)[:6000])


if __name__ == "__main__":
    main()
