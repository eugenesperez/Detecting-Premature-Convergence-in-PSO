"""Tables I-IX and Figures 1-4 of the paper, rebuilt from the result files.

    python paper_results.py                    # from results/ (published files, or your reproduced ones)
    python paper_results.py results_published  # from another folder with the same files

Writes results/paper_tables/*.csv, results/paper_tables/tables.md and results/paper_figures/fig1-fig4.png.
In a notebook: `import paper_results as PR; T = PR.tables(); PR.figures()`.

Input files: summary.json, summary_cec.json (analyze.py), extensions.json (extensions.py), stability.json
(stability.py), basins.json, basins_cec.json (basin_analysis.py), sensitivity_table.json (sensitivity_table.py).
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# Variants in chronological order of publication, as in the paper
ORDER = ["LDIW", "FPB", "CLPSO", "APSO", "ForcedMoves", "ELPSO-C", "FAIWPSO", "AMS-PSO"]
NAME = {"ForcedMoves": "Forced moves", "LDIW-c1.49": "LDIW-c"}
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _load(folder, name):
    p = os.path.join(folder, name)
    return json.load(open(p, encoding="utf8")) if os.path.exists(p) else None


def _p(p):
    """p-value as printed in the paper."""
    if p >= 0.01:
        return f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m} × 10{str(int(e)).translate(SUP)}"


def _pct(x):
    return f"{100 * x:.0f}%"


def _n(x):
    return f"{x:,}"


def _err(x):
    """Refined error as printed in the paper."""
    if x >= 100:
        return f"{x:,.0f}"
    if x < 0.01:
        return f"{x:.3f}"
    return f"{x:.3g}"


def _rng(a, b, f=str):
    return f(a) if f(a) == f(b) else f"{f(a)}–{f(b)}"


# ------------------------------------------------------------------ tables
def table1():
    return pd.DataFrame([
        ["E1 Collapsed", "R_Φ(T) < 0.01"],
        ["E2 Still", "Mean of S̄ over the last 10 iterations < 0.01"],
        ["E3 Not improving", "Relative gain of f(g) over the last 100 iterations < 10⁻⁶"],
        ["E4 Basin bottom", "Relative gain of a bounded L-BFGS-B search from g < 10⁻⁶"],
        ["E5 Wrong basin", "Locally refined error f − f* > 10⁻⁴"],
        ["E6 No practical gain", "Refined error after 199,800 more evaluations ≥ 0.999 × refined error at T"],
    ], columns=["Check", "Test"])


def table2():
    return pd.DataFrame([
        ["LDIW", "ω 0.9 → 0.4, c1 = c2 = 2.0", "Inertia schedule"],
        ["FPB", "ω = 0.729, c1 = c2 = 1.49445", "None"],
        ["CLPSO", "ω 0.9 → 0.4, c = 1.49445", "Per-dimension exemplars"],
        ["APSO", "Adaptive ω, c1, c2 ∈ [1.5, 2.5]", "State estimation, elitist learning"],
        ["Forced moves", "FPB coefficients, δ = 10⁻⁷", "Random velocities at low potential"],
        ["ELPSO-C", "ω = 0.7, c1 = c2 = 1.5", "Leader mutation, velocity re-draws"],
        ["FAIWPSO", "Per-particle ω, c1 2.5 → 0.5, c2 0.5 → 2.5", "Fitness-based inertia, mutation"],
        ["AMS-PSO", "ω ∈ {0.9, 0.7, 0.4}, c1 = c2 = 2.0", "Strategy by rank, re-initialization"],
        ["LDIW-c (control)", "ω 0.9 → 0.4, c1 = c2 = 1.49445", "Inertia schedule"],
    ], columns=["Variant", "Parameters", "Adaptation or intervention"])


def table3(A, C):
    rows = []
    for v in ORDER:
        rows.append([NAME.get(v, v), A["per_variant"][v]["premature"], A["per_variant"][v]["right"],
                     C["per_variant"][v]["premature"] if C else None])
    return pd.DataFrame(rows, columns=["Variant", "Premature (of 240)", "Optimum's basin (of 240)",
                                       "Premature, CEC 2022 (of 840)"])


def table4(B, BC):
    cells = B["premature_by_cell"]

    def deep(cell, variants):
        x = [cells[cell][v] for v in variants]
        D = int(cell.split("|")[1])
        w = [c["wrong_median"] for c in x]
        r = [c["refined_median"] for c in x]
        return f"{_rng(min(w), max(w), lambda t: f'{t:g}')} of {D}", _rng(min(r), max(r), _err)

    trio = ["LDIW", "FPB", "ForcedMoves"]
    s_w, s_r = deep("schwefel|10", trio)
    r_w, r_r = deep("rastrigin|10", trio)
    a_w, a_r = deep("schwefel|10", ["APSO"])
    near = [c for k, cell in cells.items() if k.split("|")[0] in ("griewank", "ackley") for c in cell.values()]
    nw = [c["wrong_median"] for c in near]
    nr_lo, nr_hi = min(c["refined_min"] for c in near), max(c["refined_max"] for c in near)
    comp = "–"
    if BC:
        tops = []
        for f in ("cec22_f9", "cec22_f10", "cec22_f11", "cec22_f12"):
            cnt = Counter()
            for k, cell in BC["premature_by_cell"].items():
                if k.split("|")[0] == f:
                    for c in cell.values():
                        cnt.update({int(a): b for a, b in c.get("component", {}).items()})
            tops.append(str(cnt.most_common(1)[0][0]) if cnt else "?")
        comp = ", ".join(tops)
    return pd.DataFrame([
        ["Deep wrong wells", "Schwefel, D = 10 (LDIW, FPB, forced moves)", s_w, s_r],
        ["Deep wrong wells", "Rastrigin, D = 10 (LDIW, FPB, forced moves)", r_w, r_r],
        ["Second-best well", "Schwefel, D = 10 (APSO)", a_w, a_r],
        ["Near miss", "Griewank, Ackley (all with premature runs)",
         f"{_rng(min(nw), max(nw), lambda t: f'{t:g}')}, mostly adjacent wells", f"{_err(nr_lo)}–{_err(nr_hi)}"],
        ["Wrong component", f"CEC 2022 F9–F12 (mostly components {comp})", "–", "–"],
    ], columns=["Kind of trap", "Where (variants)", "Wrong coordinates", "Refined error"])


def table5(X):
    rows = []
    for key, lab in (("classic", "Classic, D = 10, 20"), ("classic_d7", "Classic, D = 7"), ("cec", "CEC 2022")):
        c = X["control"][key]
        i, a = c["inertia_FPB_vs_ctl"], c["accel_ctl_vs_LDIW"]
        rows.append([lab, c["counts"]["FPB"]["premature"], c["counts"]["LDIW-c1.49"]["premature"],
                     c["counts"]["LDIW"]["premature"], f"{i['only_a']} / {i['only_b']}, p = {_p(i['p'])}",
                     f"{a['only_a']} / {a['only_b']}, p = {_p(a['p'])}"])
    return pd.DataFrame(rows, columns=["Functions", "FPB", "LDIW-c", "LDIW", "Inertia only", "Coefficients only"])


def table6(A):
    t8 = A["table8"]

    def pick(ind, th):
        return next(r for r in t8 if r["indicator"] == ind and abs(r["threshold"] - th) < 1e-12)
    rows = [("R_Φ < 0.1", pick("RPhi", 0.1)), ("R_Φ < 0.01", pick("RPhi", 0.01)),
            ("R_Φ < 10⁻³", pick("RPhi", 0.001)), ("Mean speed < 0.01", pick("S", 0.01)),
            ("Stagnation s = 1", pick("s", 1.0)), ("Joint rule", A["table9"]["and"])]
    n = A["outcomes"]["premature"]
    missed = [f"{lab} ({r.get('n_detected', round(r['sensitivity'] * n))} of {n})" for lab, r in rows
              if r["sensitivity"] < 1]
    NOTES["VI"] = ((f"Every rule except {', '.join(missed)} detected all premature runs by T. " if missed else
                    "All rules detected every premature run by T. ")
                   + f"False alarms: share of the {A['n_runs'] - n:,} non-premature runs.")
    return pd.DataFrame([[lab, _pct(r["false_alarm"]), f"{r['median_alarm_iter']:.0f}", _pct(r["before_stall"])]
                         for lab, r in rows],
                        columns=["Alarm", "False alarms", "Median alarm iteration", "Before the stall"])


def table7(A, C):
    rows = []
    for v in ORDER:
        pa, pc = A["per_variant"][v]["premature"], (C["per_variant"][v]["premature"] if C else 0)
        if pa == 0 and pc == 0:
            continue
        g = lambda S, k: S["auc"][k]["per_variant"].get(v)
        f = lambda x: "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"
        rows.append([NAME.get(v, v), f"{pa} / {pc}", f(g(A, "RPhi")), f(g(A, "S")), f(g(A, "s")),
                     f(g(C, "RPhi")) if C else "–", f(g(C, "s")) if C else "–"])
    rows.append(["Pooled", f"{A['outcomes']['premature']:,} / {C['outcomes']['premature']:,}" if C else "",
                 f"{A['auc']['RPhi']['pooled']:.2f}", f"{A['auc']['S']['pooled']:.2f}",
                 f"{A['auc']['s']['pooled']:.2f}", f"{C['auc']['RPhi']['pooled']:.2f}" if C else "–",
                 f"{C['auc']['s']['pooled']:.2f}" if C else "–"])
    return pd.DataFrame(rows, columns=["Variant", "Premature (classic / CEC)", "R_Φ", "S̄", "s", "R_Φ (CEC)",
                                       "s (CEC)"])


def _within(S):
    vals = [S["auc"][k]["per_variant"][v] for k in ("RPhi", "S") for v in ORDER
            if S["per_variant"][v]["premature"] > 0]
    vals = [x for x in vals if x is not None and not np.isnan(x)]
    return f"{min(vals):.2f}–{max(vals):.2f}"


def table8(A, C):
    def col(S):
        n = S["n_runs"]
        o = S["outcomes"]
        return [_n(n), f"{_n(o['premature'])} ({o['premature'] / n:.0%})", f"{_n(o['active'])} ({o['active'] / n:.0%})",
                f"{_n(o['right'])} ({o['right'] / n:.0%})",
                f"{S['auc']['RPhi']['pooled']:.2f} / {S['auc']['s']['pooled']:.2f}", _within(S),
                f"{S['rq3']['median_cross']:.0f}",
                f"{_pct(S['table9']['div']['false_alarm'])} / {_pct(S['table9']['div']['before_stall'])}",
                f"{_pct(S['table9']['and']['false_alarm'])} / {_pct(S['table9']['and']['before_stall'])}"]
    q = ["Runs", "Premature", "Wrong basin, still active", "Optimum's basin", "Pooled AUC of R_Φ / s",
         "Within-variant AUCs (diversity, speed)", "R_Φ < 1/√D: median crossing iteration",
         "Low diversity alone: false alarms / before stall", "Joint rule: false alarms / before stall"]
    d = {"Quantity": q, "Classic": col(A)}
    if C:
        d["CEC 2022 and controls"] = col(C)
    return pd.DataFrame(d)


def table9(SJ):
    def c(st, v):
        return f"{SJ['classic'][st]['per_variant'][v]:,}/{SJ['cec'][st]['per_variant'][v]:,}"
    rows = [[NAME.get(v, v)] + [c(st, v) for st in ("base", "stricter", "looser")] for v in ORDER]
    rows.append(["Total"] + [f"{SJ['classic'][st]['premature']:,}/{SJ['cec'][st]['premature']:,}"
                             for st in ("base", "stricter", "looser")])
    rows.append(["Labels changed", "–"] + [f"{SJ['classic'][st]['changed']:,}/{SJ['cec'][st]['changed']:,}"
                                          for st in ("stricter", "looser")])
    return pd.DataFrame(rows, columns=["Variant", "Table I", "Stricter", "Looser"])


NOTES = {
    "II": "V_max = (ub − lb)/D unless the source sets 0.2(ub − lb) (CLPSO in its authors' released code; APSO; "
          "AMS-PSO).",
    "IV": "Medians per variant (ranges across variants); for the near misses, the refined error ranges over runs. "
          "Refined error: error at the local minimum reached by L-BFGS-B from g.",
    "V": "Runs per setting: 240, 120 and 720. LDIW-c: ω from 0.9 to 0.4, c1 = c2 = 1.49445. Inertia only: FPB vs "
         "LDIW-c; coefficients only: LDIW-c vs LDIW; discordant paired runs (premature under the first only / the "
         "second only), exact McNemar test.",
    "VII": "AUC of the most extreme value each indicator reached by T; Φ/L equals R_Φ to two decimals. Variants "
           "with no premature runs are left out.",
    "VIII": "In the published runs, the CEC count of runs still active in a wrong basin includes 266 runs on the "
            "single-basin Ellipsoid whose local search did not reach the basin bottom.",
    "IX": "Classic/CEC 2022 runs. Thresholds of E1–E4, and 1 − 0.999 in E6, divided (stricter) or multiplied "
          "(looser) by ten; E5 unchanged.",
}

TITLES = {
    "I": "Confirmation checks (all must hold at t = T)",
    "II": "PSO variants and settings",
    "III": "Premature runs and runs in the optimum's basin by variant",
    "IV": "Where premature runs end",
    "V": "Premature runs under FPB, the control LDIW-c and LDIW",
    "VI": "Alarm performance on the 1,920 classic-function runs",
    "VII": "AUC within each variant that had premature runs",
    "VIII": "Main results on the two benchmark sets",
    "IX": "Premature runs under ten-fold threshold changes (classic/CEC 2022)",
}


def tables(folder=None, save=True):
    """Return {"I": DataFrame, ...}; tables whose input files are missing are left out."""
    folder = folder or os.path.join(HERE, "results")
    A, C = _load(folder, "summary.json"), _load(folder, "summary_cec.json")
    X, B, BC = _load(folder, "extensions.json"), _load(folder, "basins.json"), _load(folder, "basins_cec.json")
    SJ = _load(folder, "sensitivity_table.json")
    T = {"I": table1(), "II": table2()}
    if A:
        T["III"] = table3(A, C)
        T["VI"] = table6(A)
        T["VII"] = table7(A, C)
        T["VIII"] = table8(A, C)
    if B:
        T["IV"] = table4(B, BC)
    if X:
        T["V"] = table5(X)
    if SJ:
        T["IX"] = table9(SJ)
    T = {k: T[k] for k in TITLES if k in T}
    if save:
        out = os.path.join(folder, "paper_tables")
        os.makedirs(out, exist_ok=True)
        md = []
        for k, df in T.items():
            df.to_csv(os.path.join(out, f"table_{k}.csv"), index=False, encoding="utf-8-sig")
            try:
                body = df.to_markdown(index=False)
            except ImportError:            # tabulate not installed
                body = df.to_string(index=False)
            md.append(f"## Table {k}. {TITLES[k]}\n\n" + body + "\n"
                      + (f"\n{NOTES[k]}\n" if k in NOTES else ""))
        open(os.path.join(out, "tables.md"), "w", encoding="utf8").write("\n".join(md))
    return T


# ------------------------------------------------------------------ figures
def figures(folder=None, show=False):
    """Draw Figures 1-4 into <folder>/paper_figures; returns the file paths."""
    import matplotlib.pyplot as plt          # figures are saved and closed; the backend is left as it is
    sys.path.insert(0, HERE)
    from stability import poli
    folder = folder or os.path.join(HERE, "results")
    out = os.path.join(folder, "paper_figures")
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "font.size": 8, "mathtext.fontset": "stix"})
    RED, GREY, BLUE = "#b5452f", "#7a7a7a", "#1f5fa8"
    A, C, S = _load(folder, "summary.json"), _load(folder, "summary_cec.json"), _load(folder, "stability.json")
    paths = []

    def save(fig, name):
        p = os.path.join(out, name)
        fig.savefig(p, dpi=300)
        paths.append(p)
        if show:
            plt.show()
        plt.close(fig)

    if A:   # Fig. 1: outcomes per variant
        fig, ax = plt.subplots(figsize=(3.45, 2.0))
        cols = {"premature": RED, "active": "#9a9a9a", "other": "#d9d9d9", "right": BLUE}
        labs = {"premature": "Premature", "active": "Wrong basin, still active", "other": "Other (E4/E6)",
                "right": "Optimum's basin"}
        y = np.arange(len(ORDER))[::-1]
        left = np.zeros(len(ORDER))
        for k in ("premature", "active", "other", "right"):
            v = np.array([A["per_variant"][x][k] for x in ORDER])
            ax.barh(y, v, left=left, color=cols[k], height=0.7, label=labs[k], edgecolor="white", lw=0.3)
            left += v
        ax.set_yticks(y)
        ax.set_yticklabels([NAME.get(x, x) for x in ORDER])
        ax.set_xlim(0, 240)
        ax.set_xlabel("Runs (of 240)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.42, 1.27), ncol=2, frameon=False, fontsize=6.8,
                  handlelength=1, columnspacing=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout(pad=0.3)
        save(fig, "fig1_outcomes.png")

    if S:   # Fig. 2: stability regions and observed contraction
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.45, 4.1), gridspec_kw=dict(height_ratios=[1, 1]))
        w = np.linspace(-1, 1, 400)
        ax.fill_between(w, 0, 4 * (1 + w), color="#eef2f7", lw=0)
        ax.fill_between(w, 0, poli(w), color="#cddbeb", lw=0)
        ax.plot(w, poli(w), color=BLUE, lw=1.2)
        ax.text(-0.95, 6.3, "order-1 stable", fontsize=7, color=GREY)
        ax.text(-0.35, 1.1, "order-2 stable", fontsize=7, color=BLUE)
        st = S["settings"]
        for v, col, ls, lab, dy in (("LDIW", RED, "-", "LDIW", 0.15), ("LDIW-c1.49", GREY, "--", "LDIW-c", -0.55)):
            c = st[v]["c1"] + st[v]["c2"]
            ax.annotate("", xy=(0.4, c), xytext=(0.9, c), arrowprops=dict(arrowstyle="->", color=col, lw=1.2, ls=ls))
            ax.text(0.93, c + dy, lab, fontsize=7, color=col)
        ax.plot([0.729], [2.989], "o", color="black", ms=3.5, zorder=5)
        ax.text(0.62, 2.35, "FPB", fontsize=7)
        ax.set_xlim(-1, 1.22)
        ax.set_ylim(0, 8)
        ax.set_xlabel(r"Inertia weight $\omega$")
        ax.set_ylabel(r"$c_1 + c_2$")
        ax.set_title("(a) Stability regions", fontsize=8, loc="left")
        E, t = S["empirical"], np.arange(1000)
        for v, col, ls, lab in (("LDIW", RED, "-", "LDIW"), ("FPB", "black", "-", "FPB"),
                                ("LDIW-c1.49", GREY, "--", "LDIW-c")):
            bx.semilogy(t, np.maximum(E[v]["median_curve"], 1e-16), color=col, ls=ls, lw=1.3, label=lab)
            if st[v]["stable_from"]:
                bx.axvline(st[v]["stable_from"] * 999, color=col, lw=0.7, ls=":")
        bx.axhline(0.01, color="#dddddd", lw=0.8, zorder=0)
        bx.set_ylim(1e-12, 3)
        bx.set_xlabel("Iteration")
        bx.set_ylabel(r"Median $R_\Phi$")
        bx.legend(fontsize=7, frameon=False, loc="lower left")
        bx.set_title("(b) Observed contraction", fontsize=8, loc="left")
        for a in (ax, bx):
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
        fig.tight_layout(pad=0.3, h_pad=0.8)
        save(fig, "fig2_stability.png")

    if A:   # Fig. 3: AUC at fixed checkpoints
        fig, ax = plt.subplots(figsize=(3.45, 2.15))
        for S_, ls, tag in ((A, "-", "classic"), (C, "--", "CEC 2022")):
            if not S_:
                continue
            f1 = S_["fig1"]
            x = np.arange(len(f1["checkpoints"]))
            ax.plot(x, f1["RPhi"], ls, color="black", marker="o", ms=3, lw=1.1, label=rf"$R_\Phi$ ({tag})")
            ax.plot(x, f1["s"], ls, color=RED, marker="s", ms=3, lw=1.1, label=f"Stagnation $s$ ({tag})")
        ax.axhline(0.5, color="#cccccc", lw=0.8, zorder=0)
        f1 = A["fig1"]
        for i, v, dy in ((0, f1["RPhi"][0], 0.025), (4, f1["RPhi"][4], -0.055), (4, f1["s"][4], -0.05)):
            ax.text(i, v + dy, f"{v:.2f}", ha="center", fontsize=6.5)
        ax.set_xticks(np.arange(5))
        ax.set_xticklabels([str(c) for c in f1["checkpoints"]])
        ax.set_xlabel("Iteration (checkpoint)")
        ax.set_ylabel("AUC")
        ax.set_ylim(0.4, 0.95)
        ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  columnspacing=0.8, handlelength=1.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout(pad=0.3)
        save(fig, "fig3_auc.png")

        # Fig. 4: threshold crossing, collapse and stall per variant
        R3 = A["rq3"]["per_variant"]
        fig, ax = plt.subplots(figsize=(3.45, 2.05))
        for k, v in enumerate(ORDER):
            y = len(ORDER) - 1 - k
            x = [R3[v][q] for q in ("cross", "collapse", "stall") if R3[v][q] is not None]
            ax.plot([min(x), max(x)], [y, y], color="#bbbbbb", lw=1, zorder=1)
            ax.plot(R3[v]["cross"], y, "o", mfc="white", mec="black", ms=4, zorder=3)
            if R3[v]["collapse"] is not None:
                ax.plot(R3[v]["collapse"], y, "o", color="black", ms=4, zorder=3)
            ax.plot(R3[v]["stall"], y, "x", color=RED, ms=4.5, mew=1.2, zorder=3)
        ax.set_yticks(range(len(ORDER)))
        ax.set_yticklabels([NAME.get(v, v) for v in ORDER][::-1])
        ax.set_xlim(-20, 1020)
        ax.set_xlabel("Iteration (median over runs)")
        for k, v in enumerate(ORDER):
            g = R3[v]["gap"]
            ax.text(1.02, len(ORDER) - 1 - k, "–" if g is None else f"{g:.0f}", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=6.5)
        ax.text(1.02, len(ORDER) - 0.35, "Gap", transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=6.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=4, label=r"$R_\Phi < 1/\sqrt{D}$"),
             plt.Line2D([], [], marker="o", ls="", color="black", ms=4, label=r"Collapse ($R_\Phi < 0.01$)"),
             plt.Line2D([], [], marker="x", ls="", color=RED, ms=4.5, mew=1.2, label="Global best stalls")]
        ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, 1.2), ncol=3, frameon=False, fontsize=7,
                  handletextpad=0.2, columnspacing=0.8)
        fig.tight_layout(pad=0.3)
        save(fig, "fig4_timing.png")
    return paths


CAPTIONS = {
    "fig1_outcomes.png": "Fig. 1. Outcome of the 240 runs of each variant on the classic functions.",
    "fig2_stability.png": "Fig. 2. (a) Order-1 and order-2 stability regions for c1 = c2, with the settings of LDIW, "
                          "FPB and the control LDIW-c. (b) Median R_Φ over 960 runs per setting; dotted lines mark "
                          "where LDIW-c and LDIW enter the order-2 region.",
    "fig3_auc.png": "Fig. 3. AUC of the value of R_Φ and of stagnation s at fixed checkpoints (classic functions: "
                    "1,920 runs; CEC 2022 and controls: 6,720 runs).",
    "fig4_timing.png": "Fig. 4. Median iteration at which R_Φ first fell below 1/√D, at which the swarm collapsed and "
                       "at which the global best stalled, by variant (AMS-PSO never collapsed). Numbers: median gap "
                       "between crossing and collapse in each variant's runs that collapsed.",
}


def compare(new_folder=None, old_folder=None):
    """Cells that differ between two sets of tables (e.g. reproduced vs published)."""
    new = tables(new_folder, save=False)
    old = tables(old_folder or os.path.join(HERE, "results_published"), save=False)
    rows = []
    for k in new:
        if k not in old or new[k].shape != old[k].shape:
            continue
        a, b = new[k].astype(str).values, old[k].astype(str).values
        for i, j in zip(*np.where(a != b)):
            rows.append([f"Table {k}", new[k].iloc[i, 0], new[k].columns[j], a[i, j], b[i, j]])
    return pd.DataFrame(rows, columns=["Table", "Row", "Column", "Reproduced", "Published"])


if __name__ == "__main__":
    folder = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None
    T = tables(folder)
    for k, df in T.items():
        print(f"\nTABLE {k}. {TITLES[k]}\n{df.to_string(index=False)}")
        if k in NOTES:
            print(NOTES[k])
    for p in figures(folder):
        print("saved", p)
