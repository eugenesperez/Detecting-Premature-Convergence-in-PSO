"""Write the supplementary material (Word) from the results files.

python make_supplement.py <out.docx>
Reads results/summary.json, summary_cec.json, supplement.json, supplement_cec.json.
"""
import json
import os
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda f: json.load(open(os.path.join(HERE, "results", f)))
X, ST = R("extensions.json"), R("stability.json")
A, C = R("summary.json"), R("summary_cec.json")
SA, SC = R("supplement.json"), R("supplement_cec.json")
VORD = ["FPB", "LDIW", "CLPSO", "APSO", "ForcedMoves", "AMS-PSO", "FAIWPSO", "ELPSO-C"]
VN = {"ForcedMoves": "Forced moves"}

SETTINGS = [
    ("FPB", "ω = 0.729, c1 = c2 = 1.49445", "–"),
    ("LDIW", "ω 0.9 → 0.4, c1 = c2 = 2.0", "ω stays at 0.4 during the extension"),
    ("LDIW-c (control)", "ω 0.9 → 0.4, c1 = c2 = 1.49445 (LDIW's schedule with FPB's coefficients); compared "
                         "only with FPB and LDIW (main text Section 5.7)", "ω stays at 0.4 during the extension"),
    ("CLPSO", "ω 0.9 → 0.4, c = 1.49445, refreshing gap m = 7, learning probability Pc_i of the source, "
              "Vmax = 0.2 × range, random initial velocities, no position clipping (pbest updated only "
              "inside the box)", "ω frozen at 0.4 in the extension"),
    ("APSO", "evolutionary factor f, fuzzy states S1–S4 with the source's membership functions, "
             "ω = 1/(1 + 1.5 e^(−2.6 f)), c1, c2 in [1.5, 2.5] with c1 + c2 ≤ 4, δ ~ U(0.05, 0.1), elitist "
             "learning in S3 with σ 1.0 → 0.1 (one extra evaluation), Vmax = 0.2 × range",
     "when two states overlap, the current state is kept if possible, else the next state in "
     "S1 → S2 → S3 → S4; σ frozen at 0.1 in the extension"),
    ("Forced moves", "FPB plus: if the swarm potential Σ_i(|v_id| + |g_d − x_id|) < δ = 10⁻⁷ in dimension d, "
                     "all v_id ~ U(−δ, δ)", "potential measured per dimension over the swarm"),
    ("AMS-PSO", "thirds of the particles, ranked by improvement over τ = 5 iterations, use S1 (ω 0.9, social "
                "attractor = random pbest from the top 30%), S3 (ω 0.7) or S2 (ω 0.4); all use S1 when D(t) < "
                "Dmin; c1 = c2 = 2.0; |v| ≤ 0.2 × range; reflection at the bounds; elite learning after 10 "
                "stalled iterations (β ~ U(0.5, 1), elites = best ⌈0.2N⌉); worst 20% resampled when D(t) < 0.1 × "
                "box diagonal (no extra evaluations: resampled particles are evaluated in the normal step)",
     "Gaussian noise σ = 0.1 × range per dimension (ε = 1); ties broken at random; S3 uses a constant "
     "ω = 0.7; resampled particles restart their pbest"),
    ("FAIWPSO", "K = ⌈N(0.6 − 0.2 t/T)⌉ elites; elites use pbest and the best pbest of random subgroups of 3; "
                "ordinary particles use the fitness-weighted centre O and the best current position; ω_i from "
                "Eq. 17 of the source; c1 = 2.5 − 2t/T, c2 = 0.5 + 2t/T; non-uniform mutation pm = 0.1 − 0.08 t/T, "
                "b = 4; Gaussian mutation of GD = 10% → 20% of the dimensions of gbest after 5 stalled "
                "iterations (one evaluation per mutated dimension)",
     "Gaussian σ = 0.1 × range; Eq. 12 applied as x − N(x − LB); common Vmax; positions clipped; chaotic "
     "initialization replaced by the matched initial swarm"),
    ("ELPSO-C", "ω = 0.7, c1 = c2 = 1.5, nc = 4, h1 = 1, s1 = 2, F = 1.2 (source Table 3); leader mutation "
                "after 50 stalled iterations with stages Gaussian + Cauchy → dimension-wise and global "
                "opposition → DE; dimension clustering on (mean, variance) of |v|, standardized Euclidean "
                "distance, complete linkage; Conditions A (relative gbest change < 0.001) and B/C (variance of "
                "the per-dimension mean |v| above/below 10⁻⁴)",
     "σ0 = γ0 = 0.1 × range; ρ threshold 0.5; re-drawn velocities U(lb, ub) clipped to the common Vmax; "
     "initial velocities U(−Vmax, Vmax); dimension-wise opposition uses the dimensions of the last selected "
     "clusters; the source's swarm size and iteration settings are replaced by N = 50 and the common budget"),
]

RULE_NAMES = [("RPhi < 0.1", "RΦ < 0.1"), ("RPhi < 0.01", "RΦ < 0.01"), ("RPhi < 0.001", "RΦ < 10⁻³"),
              ("PhiL < 0.01", "Φ/L < 0.01"), ("PhiL < 0.001", "Φ/L < 10⁻³"), ("S < 0.1", "S̄ < 0.1"),
              ("S < 0.01", "S̄ < 0.01"), ("s >= 1", "s = 1"),
              ("Low diversity alone", "Low diversity alone (RQ4)"),
              ("Sustained stagnation alone", "Sustained stagnation alone (RQ4)"),
              ("Low diversity AND sustained stagnation", "Low diversity AND sustained stagnation (RQ4)")]


def pct(x):
    return f"{100 * x:.0f}%"


def ci(v):
    return f"{pct(v[0])} ({pct(v[1])}–{pct(v[2])})"


def num(x):
    return "–" if x is None else f"{x:,.0f}"


def shade(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), "D9D9D9")
    tcPr.append(sh)


def table(doc, header, rows, widths):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        c.paragraphs[0].add_run(h).bold = True
        shade(c)
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = str(v)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
            for p in row.cells[i].paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)
    # repeat header row on each page
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    return t


def para(doc, text, italic=False, size=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    return p


def main(out):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2)
    doc.add_heading("Supplementary Material", 0)
    para(doc, "Detecting Premature Convergence in Particle Swarm Optimization: Swarm-State Indicators", italic=True)
    para(doc, "All values below are computed from the same runs, labels and alarm rules as the main text. "
              "Tables S3 and S4 are produced by supp_analysis.py, the other tables by analyze.py.")

    # S1
    doc.add_heading("S1. Variant settings and implementation choices", 1)
    para(doc, "Every variant uses N = 50 particles, the matched initial swarm of its (function, D, seed) block, "
              "its own random stream and the budget of 50,000 evaluations. Unless stated below, velocities "
              "start at zero and are clipped to ±Vmax with the common Vmax = (ub − lb)/D, and positions are "
              "clipped to the box. Mean speed S̄ is always normalized by the common Vmax.")
    table(doc, ["Variant", "Settings", "Choices not fixed by the source"],
          [list(s) for s in SETTINGS], [2.4, 8.2, 6.0])
    para(doc, "The ELPSO-C source reports different settings in its text (ω 0.9 → 0.5, c = 2.0, n = 40, nc = 5) "
              "and in its Table 3 (ω 0.7, c = 1.5, n = 100, nc = 4); Table 3 was used. Interventions (APSO "
              "elitist learning, forced moves, AMS-PSO re-initialization, FAIWPSO Gaussian mutation, ELPSO-C "
              "leader mutations and velocity re-draws) are logged with their iteration in every run.", size=10)

    # S2
    doc.add_heading("S2. Run length, evaluation use and the E6 extension", 1)
    para(doc, "An iteration is run only while the remaining budget covers its minimum cost, so variants that "
              "spend extra evaluations stop before iteration 999. During the E6 extension (199,800 further "
              "evaluations of the same swarm) every schedule tied to the nominal run length keeps its final "
              "value: progress t/T is frozen at 1, so LDIW and CLPSO keep ω = 0.4, APSO keeps σ = 0.1, and "
              "FAIWPSO's elite count, coefficients and mutation rates and ELPSO-C's schedules stay at their "
              "end-of-run values. Each variant otherwise continues its own update rule. Table S2 gives the "
              "measured values over the 240 classic-function runs of each variant.")
    rows = []
    for v in VORD:
        x = SA["variants"][v]
        rng_ = f"{x['median_T']:.0f}" + ("" if x["min_T"] == x["max_T"] else f" ({x['min_T']}–{x['max_T']})")
        rows.append([VN.get(v, v), rng_, num(x["median_evals_T"]), num(x["median_ext_iters"]),
                     num(x["median_ext_evals"]), num(x["median_events"]), num(x["median_lbfgs_evals"])])
    table(doc, ["Variant", "Iterations T, median (range)", "Evaluations at T", "Extension iterations",
                "Extension evaluations", "Logged interventions per run (t ≤ T)", "L-BFGS-B evaluations per run (E4 + E6)"],
          rows, [2.4, 2.6, 2.0, 2.0, 2.2, 2.4, 2.8])
    para(doc, f"Medians over runs. L-BFGS-B evaluations are diagnostic and not counted in the budgets; over "
              f"the 1,920 classic runs they total {A['lbfgs_evals']['strict_total']:,} (median "
              f"{A['lbfgs_evals']['strict_median']:.0f} per run). For forced moves, an intervention is one "
              "iteration with at least one forced dimension.", size=10)

    # S3 / S4
    for tag, S, Sum, n_txt in (("S3", SA, A, "1,920 runs on the classic functions"),
                                ("S4", SC, C, "6,720 runs on the CEC 2022 and control functions")):
        doc.add_heading(f"{tag}. Alarm counts, alarm times in evaluations and confidence intervals "
                        f"({'classic functions' if tag == 'S3' else 'CEC 2022 and controls'})", 1)
        para(doc, f"Over the {n_txt} ({S['n_premature']:,} premature). Early: the alarm fired before tstall; "
                  "late: at or after tstall; missed: no alarm by t = T. Percentages are given with 95% bootstrap "
                  "confidence intervals (2,000 resamples of matched run blocks). Alarm times are medians over the "
                  "premature runs that raised the alarm; the evaluation count is the number of function "
                  "evaluations used when the alarm fired.")
        rows = []
        for key, lab in RULE_NAMES:
            x = S["rules"][key]
            rows.append([lab, f"{x['early']} / {x['late']} / {x['missed']}", ci(x["sensitivity"]),
                         ci(x["false_alarm"]), ci(x["before_stall"]),
                         f"{num(x['median_alarm_iter_prem'])} / {num(x['median_alarm_evals_prem'])}",
                         num(x["median_alarm_evals_other"])])
        table(doc, ["Alarm", "Early / late / missed", "Sensitivity", "False alarms", "Before the stall",
                    "Alarm time, premature runs (iterations / evaluations)", "Alarm time, other runs (evaluations)"],
              rows, [3.4, 2.2, 2.3, 2.3, 2.3, 2.6, 2.1])

    # S5
    doc.add_heading("S5. AUC by variant", 1)
    para(doc, "AUC of the most extreme value each indicator reached by t = T (iterations 11 to T), within each "
              "variant. Variants without premature runs have no AUC (–).")
    for name, S in (("Classic functions", A), ("CEC 2022 and controls", C)):
        rows = []
        for v in VORD:
            pv = [S["auc"][k]["per_variant"][v] for k in ("RPhi", "PhiL", "S", "s")]
            rows.append([VN.get(v, v), str(S["per_variant"][v]["premature"])] +
                        ["–" if a != a else f"{a:.2f}" for a in pv])
        rows.append(["Pooled (95% CI)", str(S["outcomes"]["premature"])] +
                    [f"{S['auc'][k]['pooled']:.2f} ({S['auc'][k]['ci'][0]:.2f}–{S['auc'][k]['ci'][1]:.2f})"
                     for k in ("RPhi", "PhiL", "S", "s")])
        para(doc, name, italic=True)
        table(doc, ["Variant", "Premature runs", "RΦ", "Φ/L", "S̄", "s"], rows, [3.2, 2.2, 2.8, 2.8, 2.8, 2.8])
    # S6
    FN = {"schwefel": "Schwefel", "rastrigin": "Rastrigin (shifted)", "ackley": "Ackley (shifted)",
          "griewank": "Griewank (shifted)"}
    doc.add_heading("S6. Results at D = 7 and of the control setting LDIW-c, by function", 1)
    para(doc, "Classic functions at D = 7: premature runs / runs that ended in the optimum's basin, out of 30 per "
              "cell (main text Section 5.8, Table 14).")
    bf = X["d7"]["by_function"]
    rows = [[FN[f]] + [f"{bf[f][v]['premature']} / {bf[f][v]['right']}" for v in VORD] for f in FN]
    table(doc, ["Function"] + [VN.get(v, v) for v in VORD], rows, [3.0] + [1.7] * 8)
    para(doc, "Premature runs of FPB, LDIW-c and LDIW by function (main text Section 5.7, Table 13). Classic: out "
              "of 60 runs per cell at D = 10 and 20 together and 30 at D = 7; CEC 2022: out of 60 runs per cell "
              "(D = 10 and 20).", size=None)
    CN = {f"cec22_f{k}": f"F{k}" for k in range(1, 13)}
    rows = []
    for blk, lab, names in (("classic", "D = 10, 20", FN), ("classic_d7", "D = 7", FN), ("cec", "D = 10, 20", CN)):
        b = X["control"][blk]["by_function"]
        for f, nm in names.items():
            rows.append([nm, lab] + [str(b[f][v]["premature"]) for v in ("FPB", "LDIW-c1.49", "LDIW")])
    table(doc, ["Function", "D", "FPB", "LDIW-c", "LDIW"], rows, [4.0, 2.4, 2.2, 2.2, 2.2])

    # S7
    doc.add_heading("S7. Stability of the parameter settings and observed contraction", 1)
    para(doc, "ρ2 is the spectral radius of the second-moment recurrence of one coordinate under the stagnation "
              "assumption (main text Section 2.1); the swarm's spread can shrink steadily only while ρ2 < 1, by a "
              "factor √ρ2 per iteration. Observed values are pooled over the classic and CEC 2022 functions at "
              "D = 10 and 20 (960 runs per setting); the iteration axis of variants that spend extra evaluations "
              "is mapped to the evaluation count of FPB. APSO and AMS-PSO adapt ω (APSO also c1, c2) to the "
              "search state or per particle and are not listed.")
    rows = []
    for v, lab in (("FPB", "FPB"), ("ForcedMoves", "Forced moves"), ("ELPSO-C", "ELPSO-C"), ("LDIW-c1.49", "LDIW-c"),
                   ("LDIW", "LDIW"), ("CLPSO", "CLPSO"), ("FAIWPSO", "FAIWPSO")):
        s_, e = ST["settings"][v], ST["empirical"][v]
        w = f"{s_['w'][0]}" if s_["w"][0] == s_["w"][1] else f"{s_['w'][0]} → {s_['w'][1]}"
        stab = "throughout" if s_["stable_from"] == 0 else (f"after {s_['stable_from']:.0%} of the run (ω = {s_['w_at_boundary']:.2f})"
                                                            if s_["stable_from"] else "never")
        fq = e["first_001_q"]
        rows.append([lab, w, f"{s_['c1'] + s_['c2']:.3f}", f"{s_['rho2_start']:.3f} → {s_['rho2_end']:.3f}", stab,
                     "–" if e["first_001_median"] is None else f"{e['first_001_median']:.0f} ({fq[0]:.0f}–{fq[1]:.0f})",
                     f"{e['reach_001']:.0%}",
                     "–" if e["contraction_median"] is None else f"{e['contraction_median']:.3f}"])
    table(doc, ["Setting", "ω", "c1 + c2", "ρ2 (start → end)", "Order-2 stable", "Iteration RΦ < 0.01, median (IQR)",
                "Runs reaching RΦ < 0.01", "Observed contraction per iteration"],
          rows, [2.2, 1.6, 1.5, 2.2, 3.0, 2.6, 1.8, 2.0])
    para(doc, "FAIWPSO: ω is per particle (0.18–0.82) and c1 + c2 = 3 with c1 ≠ c2; the row uses the range of ω as "
              "a schedule. CLPSO: one exemplar attractor with c = 1.49445 (c2 = 0 in the model). The observed "
              "contraction is the median per-iteration factor of RΦ while it fell from 10⁻² to 10⁻⁶ (runs with "
              "more than 20 such iterations).", size=10)
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
