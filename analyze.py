"""Label every run with E1-E6 and compute all tables, tests and figures.

Usage: python analyze.py [--variants ...]
Writes results/summary.json, results/labels.csv, results/table7.csv,
results/fig1_auc.png, results/fig2_times.png
"""
import argparse
import csv
import json
import os
from itertools import combinations

import numpy as np
from scipy import stats

from functions import FUNCTIONS, ALL_FUNCTIONS

FUNCS = list(FUNCTIONS)   # function set being analyzed (set in main)
from variants import VARIANT_ORDER

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "results", "runs")
RES = os.path.join(HERE, "results")
SEEDS = list(range(42, 72))
DIMS = (10, 20)
T_NOM = 999
W = max(2, int(np.ceil(np.log2(T_NOM))))   # 10
EPS = 1e-12

BASE_TH = dict(e1=0.01, e2=0.01, e3=1e-6, e4=1e-6, e5=1e-4, e6=0.999)
STRICT_TH = dict(e1=0.001, e2=0.001, e3=1e-7, e4=1e-7, e5=1e-4, e6=0.9999)
LOOSE_TH = dict(e1=0.1, e2=0.1, e3=1e-5, e4=1e-5, e5=1e-4, e6=0.99)


def rel_gain(f_old, f_new):
    return (f_old - f_new) / max(abs(f_old), EPS)


def load(variants):
    runs = []
    for fn in FUNCS:
        for D in DIMS:
            for v in variants:
                for s in SEEDS:
                    p = os.path.join(RUNS, f"{fn}_D{D}_{v}_s{s}.npz")
                    if not os.path.exists(p):
                        raise FileNotFoundError(p)
                    d = dict(np.load(p))
                    d.update(func=fn, D=D, variant=v, seed=s)
                    runs.append(d)
    return runs


def stagnation_series(fg):
    s = np.zeros_like(fg)
    for t in range(W + 1, len(fg)):
        Pg = (fg[t - W] - fg[t]) / (fg[t - W] + EPS)
        s[t] = np.clip(1 - T_NOM * Pg, 0, 1)
    return s


def prepare(r):
    fg, phi, spd = r["fg"], r["phi"], r["speed"]
    T = len(fg) - 1
    r["T"] = T
    r["RPhi"] = phi / phi[0]
    r["PhiL"] = phi / float(r["L"])
    r["S"] = spd
    r["s"] = stagnation_series(fg)
    r["E1v"] = r["RPhi"][T]
    r["E2v"] = float(np.mean(spd[T - 9:T + 1]))
    r["E3v"] = rel_gain(fg[T - 100], fg[T])
    for tag in ("", "d"):
        refT = min(float(r[f"ref{tag}_T"]), float(r["fT"]))
        refE = min(float(r[f"ref{tag}_E"]), float(r["fE"]))
        r[f"refT{tag}"] = refT
        r[f"refE{tag}"] = refE
        r[f"E4v{tag}"] = rel_gain(float(r["fT"]), refT)
    # stall time: first t from which f(g) stays within 1% (+1e-8) of f(g)(T)
    band = fg[T] + 0.01 * abs(fg[T]) + 1e-8
    above = np.where(fg > band)[0]
    r["tstall"] = int(above[-1] + 1) if len(above) else 0
    return r


def label(r, th, tag=""):
    e1 = r["E1v"] < th["e1"]
    e2 = r["E2v"] < th["e2"]
    e3 = r["E3v"] < th["e3"]
    e4 = r[f"E4v{tag}"] < th["e4"]
    e5 = r[f"refT{tag}"] > th["e5"]
    e6 = r[f"refE{tag}"] >= th["e6"] * r[f"refT{tag}"]
    if not e5:
        return "right", (e1, e2, e3, e4, e5, e6)
    if e1 and e2 and e3 and e4 and e6:
        return "premature", (e1, e2, e3, e4, e5, e6)
    if e1 and e2 and e3:
        return "other", (e1, e2, e3, e4, e5, e6)
    return "active", (e1, e2, e3, e4, e5, e6)


def auc(scores_pos, scores_neg):
    """P(score_pos > score_neg) + 0.5 P(tie)."""
    if len(scores_pos) == 0 or len(scores_neg) == 0:
        return float("nan")
    allv = np.concatenate([scores_pos, scores_neg])
    ranks = stats.rankdata(allv)
    rp = ranks[:len(scores_pos)].sum()
    n1, n0 = len(scores_pos), len(scores_neg)
    return float((rp - n1 * (n1 + 1) / 2) / (n1 * n0))


def first_cross(x, cond, start):
    idx = np.where(cond(x[start:]))[0]
    return int(idx[0] + start) if len(idx) else None


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))


def cochran_q(M):
    """M: blocks x treatments binary."""
    k = M.shape[1]
    Cj = M.sum(axis=0)
    Ri = M.sum(axis=1)
    N = M.sum()
    num = (k - 1) * (k * np.sum(Cj ** 2) - N ** 2)
    den = k * N - np.sum(Ri ** 2)
    Q = num / den
    p = stats.chi2.sf(Q, k - 1)
    return float(Q), int(k - 1), float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=VARIANT_ORDER)
    ap.add_argument("--functions", default="classic", choices=["classic", "cec"])
    a = ap.parse_args()
    global FUNCS
    FUNCS = list(FUNCTIONS) if a.functions == "classic" else ALL_FUNCTIONS[len(FUNCTIONS):]
    sfx = "" if a.functions == "classic" else "_cec"
    variants = a.variants
    runs = [prepare(r) for r in load(variants)]
    n = len(runs)
    out = {"n_runs": n, "variants": variants}

    for r in runs:
        r["label"], r["checks"] = label(r, BASE_TH)
        r["prem"] = r["label"] == "premature"
    prem = np.array([r["prem"] for r in runs])

    # ---------------- RQ1 ----------------
    counts = {k: int(sum(r["label"] == k for r in runs)) for k in ("premature", "active", "right", "other")}
    out["outcomes"] = counts
    t7 = []
    for fn in FUNCS:
        for D in DIMS:
            for v in variants:
                rs = [r for r in runs if r["func"] == fn and r["D"] == D and r["variant"] == v]
                t7.append({
                    "function": fn, "D": D, "variant": v,
                    "premature": sum(r["label"] == "premature" for r in rs),
                    "active": sum(r["label"] == "active" for r in rs),
                    "right": sum(r["label"] == "right" for r in rs),
                    "other": sum(r["label"] == "other" for r in rs),
                    "median_final_error": float(np.median([r["fT"] for r in rs])),
                    "median_T": float(np.median([r["T"] for r in rs])),
                })
    out["table7"] = t7
    per_var = {}
    for v in variants:
        rs = [r for r in runs if r["variant"] == v]
        per_var[v] = {k: int(sum(r["label"] == k for r in rs)) for k in ("premature", "active", "right", "other")}
        per_var[v]["n"] = len(rs)
        per_var[v]["median_T"] = float(np.median([r["T"] for r in rs]))
        per_var[v]["min_T"] = int(min(r["T"] for r in rs))
        per_var[v]["right_by_func"] = {fn: int(sum(r["label"] == "right" for r in rs if r["func"] == fn)) for fn in FUNCS}
        per_var[v]["prem_by_func"] = {fn: int(sum(r["label"] == "premature" for r in rs if r["func"] == fn)) for fn in FUNCS}
    out["per_variant"] = per_var

    # paired tests: blocks = (func, D, seed)
    key = lambda r: (r["func"], r["D"], r["seed"])
    blocks = sorted({key(r) for r in runs})
    idx = {(key(r), r["variant"]): r for r in runs}
    M = np.array([[int(idx[(b, v)]["prem"]) for v in variants] for b in blocks])
    out["cochran"] = cochran_q(M) if M.sum(axis=0).std() > 0 else None
    pairs, praw, disc = [], [], []
    for i, j in combinations(range(len(variants)), 2):
        b_ = int(np.sum((M[:, i] == 1) & (M[:, j] == 0)))
        c_ = int(np.sum((M[:, i] == 0) & (M[:, j] == 1)))
        pairs.append((variants[i], variants[j]))
        disc.append((b_, c_))
        praw.append(mcnemar_exact(b_, c_))
    padj = holm(np.array(praw))
    out["mcnemar"] = [{"a": p[0], "b": p[1], "a_only": d[0], "b_only": d[1], "p": pr, "p_holm": float(pa)}
                      for p, d, pr, pa in zip(pairs, disc, praw, padj)]
    # FPB vs LDIW final errors at D = 20
    wil = {}
    for fn in (FUNCS if sfx == '' else []):
        a_ = [idx[((fn, 20, s), "FPB")]["fT"] for s in SEEDS]
        b_ = [idx[((fn, 20, s), "LDIW")]["fT"] for s in SEEDS]
        st = stats.wilcoxon(a_, b_)
        wil[fn] = {"p": float(st.pvalue), "median_FPB": float(np.median(a_)), "median_LDIW": float(np.median(b_))}
    out["wilcoxon_FPB_LDIW_D20"] = wil

    # how the extra checks change labels
    flat = [r for r in runs if r["checks"][0] and r["checks"][1] and r["checks"][2] and r["checks"][4]]
    f4 = sum(not r["checks"][3] for r in flat)
    f6 = sum(not r["checks"][5] for r in flat)
    f46 = sum((not r["checks"][3]) and (not r["checks"][5]) for r in flat)
    out["extra_checks"] = {"flat_curve_wrong_basin": len(flat), "fail_E4": f4, "fail_E6": f6,
                           "fail_both": f46, "changed": f4 + f6 - f46,
                           "fail_E4_by_variant": {v: sum(not r["checks"][3] for r in flat if r["variant"] == v) for v in variants},
                           "fail_E6_by_func": {fn: sum(not r["checks"][5] for r in flat if r["func"] == fn) for fn in FUNCS}}
    out["converged_to_global"] = int(sum(all(r["checks"][k] for k in (0, 1, 2, 3, 5)) and not r["checks"][4] for r in runs))

    # ---------------- validity checks ----------------
    def changes(th, tag=""):
        return int(sum(label(r, th, tag)[0] != r["label"] for r in runs))
    out["sensitivity"] = {"stricter": changes(STRICT_TH), "looser": changes(LOOSE_TH)}
    out["default_lbfgs_changes"] = changes(BASE_TH, "d")
    errs = np.array([r["refT"] for r in runs])
    lo = errs[errs <= 1e-4]
    hi = errs[errs > 1e-4]
    out["basin_gap"] = {"max_low": float(lo.max()) if len(lo) else None, "min_high": float(hi.min()) if len(hi) else None}
    errsd = np.array([r["refTd"] for r in runs])
    out["basin_gap_default"] = {"max_low": float(errsd[errsd <= 1e-4].max()) if np.any(errsd <= 1e-4) else None,
                                "min_high": float(errsd[errsd > 1e-4].min()) if np.any(errsd > 1e-4) else None}
    abn = [bool(r["ref_T_abn"]) or bool(r["ref_E_abn"]) for r in runs]
    abnd = [bool(r["refd_T_abn"]) or bool(r["refd_E_abn"]) for r in runs]
    out["lbfgs_abnormal"] = {
        "strict": int(sum(abn)),
        "strict_right": int(sum(a_ for a_, r in zip(abn, runs) if r["label"] == "right")),
        "strict_premature": int(sum(a_ for a_, r in zip(abn, runs) if r["label"] == "premature")),
        "default": int(sum(abnd)),
        "default_right": int(sum(a_ for a_, r in zip(abnd, runs) if r["label"] == "right")),
        "default_premature": int(sum(a_ for a_, r in zip(abnd, runs) if r["label"] == "premature")),
    }
    out["lbfgs_evals"] = {"strict_median": float(np.median([r["ref_T_nfev"] + r["ref_E_nfev"] for r in runs])),
                          "strict_total": int(sum(r["ref_T_nfev"] + r["ref_E_nfev"] for r in runs))}

    # ---------------- RQ2 ----------------
    start = W + 1
    def ever_scores(r):
        sl = slice(start, r["T"] + 1)
        return {"RPhi": -np.min(r["RPhi"][sl]), "PhiL": -np.min(r["PhiL"][sl]),
                "S": -np.min(r["S"][sl]), "s": np.max(r["s"][sl])}
    sc = [ever_scores(r) for r in runs]
    blocks_arr = np.array([blocks.index(key(r)) for r in runs])
    rng = np.random.default_rng(1)
    boot_idx = [rng.integers(0, len(blocks), len(blocks)) for _ in range(2000)]
    by_block = [np.where(blocks_arr == b)[0] for b in range(len(blocks))]
    aucs = {}
    for ind in ("RPhi", "PhiL", "S", "s"):
        x = np.array([d[ind] for d in sc])
        a0 = auc(x[prem], x[~prem])
        bs = []
        for bi in boot_idx:
            ii = np.concatenate([by_block[b] for b in bi])
            bs.append(auc(x[ii][prem[ii]], x[ii][~prem[ii]]))
        lo_, hi_ = np.nanpercentile(bs, [2.5, 97.5])
        pv = {}
        for v in variants:
            m = np.array([r["variant"] == v for r in runs])
            pv[v] = auc(x[m & prem], x[m & ~prem])
        aucs[ind] = {"pooled": a0, "ci": [float(lo_), float(hi_)], "per_variant": pv}
    out["auc"] = aucs

    def alarm_stats(times, mask_prem=prem):
        t = np.array([np.nan if x is None else x for x in times], dtype=float)
        fired = ~np.isnan(t)
        sens = fired[mask_prem].mean()
        fa = fired[~mask_prem].mean()
        tp = t[mask_prem & fired]
        tst = np.array([r["tstall"] for r in runs], dtype=float)
        before = np.mean((fired & (t < tst))[mask_prem])
        lead = (tst - t)[mask_prem & fired]
        right = np.array([r["label"] == "right" for r in runs])
        return {"sensitivity": float(sens), "false_alarm": float(fa),
                "false_alarm_right": float(fired[right].mean()) if right.any() else None,
                "median_alarm_iter": float(np.median(tp)) if len(tp) else None,
                "before_stall": float(before), "median_lead": float(np.median(lead)) if len(lead) else None,
                "n_detected": int(len(tp))}
    t8 = []
    for ind, op, th in [("RPhi", "<", 0.1), ("RPhi", "<", 0.01), ("RPhi", "<", 1e-3), ("PhiL", "<", 0.01),
                        ("PhiL", "<", 1e-3), ("S", "<", 0.1), ("S", "<", 0.01), ("s", ">=", 1.0)]:
        times = []
        for r in runs:
            x = r[ind]
            cond = (lambda z, th=th: z < th) if op == "<" else (lambda z, th=th: z >= th)
            times.append(first_cross(x[:r["T"] + 1], cond, start))
        row = alarm_stats(times)
        row.update(indicator=ind, op=op, threshold=th)
        t8.append(row)
    out["table8"] = t8

    # Figure 1: AUC at checkpoints
    cps = [50, 100, 200, 500, 999]
    fig1 = {ind: [] for ind in ("RPhi", "PhiL", "S", "s")}
    for t in cps:
        for ind in fig1:
            sign = 1 if ind == "s" else -1
            x = np.array([sign * r[ind][min(t, r["T"])] for r in runs])
            fig1[ind].append(auc(x[prem], x[~prem]))
    out["fig1"] = {"checkpoints": cps, **fig1}

    # ---------------- RQ3 ----------------
    tcross, tcol, tst = [], [], []
    for r in runs:
        th = 1 / np.sqrt(r["D"])
        tcross.append(first_cross(r["RPhi"][:r["T"] + 1], lambda z, th=th: z < th, 1))
        tcol.append(first_cross(r["RPhi"][:r["T"] + 1], lambda z: z < 0.01, 1))
        tst.append(r["tstall"])
    tc_ = np.array([np.nan if x is None else x for x in tcross], float)
    tl_ = np.array([np.nan if x is None else x for x in tcol], float)
    ts_ = np.array(tst, float)
    both = ~np.isnan(tc_) & ~np.isnan(tl_)
    rq3 = {"median_cross": float(np.nanmedian(tc_)), "cross_within10": float(np.mean(tc_ <= 10)),
           "cross_before_stall": float(np.mean(~np.isnan(tc_) & (tc_ < ts_))),
           "never_cross": int(np.isnan(tc_).sum()), "median_collapse": float(np.nanmedian(tl_)),
           "never_collapse": int(np.isnan(tl_).sum()), "median_stall": float(np.median(ts_)),
           "both": int(both.sum()), "median_gap": float(np.median((tl_ - tc_)[both])), "per_variant": {}}
    var_arr = np.array([r["variant"] for r in runs])
    for v in variants:
        m = var_arr == v
        mb = m & both
        rq3["per_variant"][v] = {"cross": float(np.nanmedian(tc_[m])) if np.any(~np.isnan(tc_[m])) else None,
                                 "collapse": float(np.nanmedian(tl_[m])) if np.any(~np.isnan(tl_[m])) else None,
                                 "stall": float(np.median(ts_[m])),
                                 "gap": float(np.median((tl_ - tc_)[mb])) if mb.any() else None}
    out["rq3"] = rq3
    fig2 = []
    for fn in FUNCS:
        for D in DIMS:
            for v in variants:
                m = np.array([r["func"] == fn and r["D"] == D and r["variant"] == v for r in runs])
                med = lambda a_: float(np.nanmedian(a_)) if np.sum(~np.isnan(a_)) > m.sum() / 2 else None
                fig2.append({"function": fn, "D": D, "variant": v, "cross": med(tc_[m]),
                             "collapse": med(tl_[m]), "stall": float(np.median(ts_[m]))})
    out["fig2"] = fig2

    # ---------------- RQ4 ----------------
    def rule_times(kind):
        times = []
        for r in runs:
            T = r["T"]
            fg = r["fg"]
            lowdiv = r["RPhi"][:T + 1] < 0.01
            stag = np.zeros(T + 1, bool)
            for t in range(100, T + 1):
                stag[t] = rel_gain(fg[t - 100], fg[t]) < 1e-6
            lowdiv[:start] = False
            stag[:start] = False
            c = {"div": lowdiv, "stag": stag, "and": lowdiv & stag}[kind]
            w_ = np.where(c)[0]
            times.append(int(w_[0]) if len(w_) else None)
        return times
    out["table9"] = {k: alarm_stats(rule_times(k)) for k in ("div", "stag", "and")}

    # ELPSO-C intervention times vs alarms
    if "ELPSO-C" in variants:
        er = [r for r in runs if r["variant"] == "ELPSO-C"]
        first_ev = [int(r["event_iters"][0]) if len(r["event_iters"]) else None for r in er]
        fe = np.array([np.nan if x is None else x for x in first_ev], float)
        out["elpsoc_first_intervention_median"] = float(np.nanmedian(fe)) if np.any(~np.isnan(fe)) else None

    # ---------------- save ----------------
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, f"summary{sfx}.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    with open(os.path.join(RES, f"labels{sfx}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["function", "D", "variant", "seed", "label", "E1", "E2", "E3", "E4", "E5", "E6",
                    "final_error", "refined_error_T", "refined_error_ext", "T", "tstall"])
        for r in runs:
            w.writerow([r["func"], r["D"], r["variant"], r["seed"], r["label"], *map(int, r["checks"]),
                        r["fT"], r["refT"], r["refE"], r["T"], r["tstall"]])
    with open(os.path.join(RES, f"table7{sfx}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(t7[0]))
        w.writeheader()
        w.writerows(t7)
    if sfx == "":
        make_figures(out, variants)
    print(json.dumps({k: out[k] for k in ("n_runs", "outcomes", "per_variant", "cochran", "extra_checks",
                                          "sensitivity", "default_lbfgs_changes", "basin_gap", "lbfgs_abnormal")},
                     indent=1, default=float))


BLUE, GREY, INK, MUTED, GRID = "#2A78D6", "#C4C4B8", "#111111", "#555555", "#E6E6E6"
VNAME = {"ForcedMoves": "Forced moves"}


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def make_figures(out, variants):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    f1 = out["fig1"]
    n, n_p = out["n_runs"], out["outcomes"]["premature"]
    xs = np.arange(len(f1["checkpoints"]))
    fig, ax = plt.subplots(figsize=(6.72, 3.87), dpi=200)
    _style(ax)
    series = [("RPhi", "R_Φ and Φ/L", GREY), ("S", "Mean speed", GREY), ("s", "Stagnation s", BLUE)]
    best = max(max(f1[k]) for k, _, _ in series)
    for k, lab, col in series:
        y = f1[k]
        ax.plot(xs, y, "-o", color=col, lw=2.2 if col == BLUE else 1.8, ms=5, zorder=3 if col == BLUE else 2)
    # direct end labels, nudged apart
    ends = sorted([(f1[k][-1], lab, col) for k, lab, col in series])
    placed = []
    for v, lab, col in ends:
        yv = v
        while any(abs(yv - p) < 0.035 for p in placed):
            yv += 0.035
        placed.append(yv)
        ax.text(xs[-1] + 0.1, yv, f"{lab} {v:.2f}", color=col if col == BLUE else MUTED, va="center", fontsize=9)
    ax.axhline(0.5, color="#888888", lw=0.9, ls=(0, (4, 3)))
    ax.text(xs[-1], 0.5 - 0.025, "0.5 = no better than chance", ha="right", va="top", color=MUTED, fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(c) for c in f1["checkpoints"]])
    ax.set_xlabel("Iteration t (not to scale)", color=MUTED, fontsize=9)
    lo = min(0.4, np.floor(min(min(f1[k]) for k, _, _ in series) * 10) / 10)
    hi = max(0.8, np.ceil((best + 0.03) * 10) / 10)
    ax.set_ylim(lo, hi)
    ax.set_xlim(-0.15, xs[-1] + 0.15)
    fig.text(0.03, 0.96, f"No indicator reaches an AUC above {best:.2f} at any checkpoint",
             fontsize=11.5, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.895, f"Area under the ROC curve of each indicator's value at iteration t "
             f"({n:,} runs, {n_p} premature)", fontsize=9, color=MUTED, va="top")
    fig.subplots_adjust(left=0.08, right=0.76, top=0.8, bottom=0.14)
    fig.savefig(os.path.join(RES, "fig1_auc.png"))
    plt.close(fig)

    f2 = out["fig2"]
    cases = [(fn, D) for fn in FUNCTIONS for D in DIMS]
    fig, axes = plt.subplots(4, 2, figsize=(6.72, 8.6), dpi=200, sharex=True)
    for ax, (fn, D) in zip(axes.flatten(), cases):
        rows = [r for r in f2 if r["function"] == fn and r["D"] == D]
        y = np.arange(len(rows))
        for yi, r in zip(y, rows):
            pts = [r[k] for k in ("cross", "collapse", "stall") if r[k] is not None]
            ax.plot([min(pts), max(pts)], [yi, yi], color=GRID, lw=2.5, zorder=1, solid_capstyle="round")
            if r["collapse"] is not None:
                ax.plot(r["collapse"], yi, "o", color=GREY, ms=5, zorder=2)
            ax.plot(r["stall"], yi, "o", mfc="white", mec="#444444", mew=1.3, ms=6, zorder=3)
            if r["cross"] is not None:
                ax.plot(r["cross"], yi, "o", color=BLUE, ms=5, zorder=4)
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([VNAME.get(r["variant"], r["variant"]) for r in rows], fontsize=7)
        ax.invert_yaxis()
        name = fn.capitalize() if fn == "schwefel" else f"Shifted {fn.capitalize()}"
        ax.set_title(f"{name} · D {D}", fontsize=8.5, color=INK, loc="left")
        ax.set_xlim(-20, 1020)
        ax.tick_params(axis="x", labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Iteration (T = 999)", fontsize=8, color=MUTED)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="none", color=BLUE, ms=6),
         Line2D([], [], marker="o", ls="none", color=GREY, ms=6),
         Line2D([], [], marker="o", ls="none", mfc="white", mec="#444444", mew=1.3, ms=6)]
    fig.legend(h, ["R_Φ first below 1/√D", "Swarm collapsed (R_Φ < 0.01)", "Global best stalled"],
               loc="upper left", bbox_to_anchor=(0.02, 0.945), ncol=3, frameon=False, fontsize=8, handletextpad=0.3)
    med = out["rq3"]["median_cross"]
    fig.text(0.02, 0.995, f"R_Φ < 1/√D fires around iteration {med:.0f}, long before the swarm collapses",
             fontsize=11, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.968, "Median iteration of each event over 30 runs per case", fontsize=8.5, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    fig.savefig(os.path.join(RES, "fig2_times.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
