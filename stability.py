"""Order-1 and order-2 stability of the PSO velocity update, and where the eight variants sit.

python stability.py   -> results/stability.json, results/fig3_stability.png, printed report

Model (one coordinate, stagnation: personal and global best fixed, p = g = 0 after a shift):
    x(t+1) = (1 + w - phi_t) x(t) - w x(t-1),   phi_t = c1 r1 + c2 r2,  r1, r2 ~ U(0, 1)
Order 1 (mean):   E x(t+1) = (1 + w - c/2) E x(t) - w E x(t-1),  c = c1 + c2.
                  Stable iff |w| < 1 and 0 < c < 4 (1 + w).
Order 2 (second moments m = (E x_t^2, E x_t x_{t-1}, E x_{t-1}^2)):
    E x_{t+1}^2      = E[a^2] E x_t^2 - 2 w E[a] E x_t x_{t-1} + w^2 E x_{t-1}^2
    E x_{t+1} x_t    = E[a] E x_t^2 - w E x_t x_{t-1}
  with a = 1 + w - phi, E[a] = 1 + w - c/2, Var(a) = (c1^2 + c2^2) / 12.
  rho2 = spectral radius of that 3x3 matrix; the swarm's spread shrinks by sqrt(rho2) per
  iteration when rho2 < 1. For c1 = c2 the boundary rho2 = 1 is Poli's c < 24 (1 - w^2) / (7 - 5 w).
Empirical side: the stored spread traces Phi(t) of the main runs (seeds 42-71, D = 10, 20,
classic + CEC 2022) give R_Phi = Phi(t)/Phi(0); nothing is re-run.
"""
import json
import os

import numpy as np

import analyze as A
from functions import FUNCTIONS, ALL_FUNCTIONS

CEC = [f for f in ALL_FUNCTIONS[len(FUNCTIONS):] if f.startswith("cec22")]
T = 999


def rho1(w, c1, c2):
    c = c1 + c2
    return float(max(abs(np.roots([1, -(1 + w - c / 2), w]))))


def rho2(w, c1, c2):
    Ea = 1 + w - (c1 + c2) / 2
    Ea2 = Ea ** 2 + (c1 ** 2 + c2 ** 2) / 12
    M = np.array([[Ea2, -2 * w * Ea, w * w], [Ea, -w, 0], [1, 0, 0]])
    return float(max(abs(np.linalg.eigvals(M))))


def poli(w):
    return 24 * (1 - w * w) / (7 - 5 * w)


def boundary_c(w, ratio=1.0):
    """largest c = c1 + c2 with rho2 < 1 at inertia w; c2 = ratio * c1."""
    lo, hi = 0.0, 12.0
    for _ in range(60):
        mid = (lo + hi) / 2
        c1 = mid / (1 + ratio)
        if rho2(w, c1, ratio * c1) < 1:
            lo = mid
        else:
            hi = mid
    return lo


# parameter settings of the eight variants (the velocity rule each one applies)
SETTINGS = {
    "FPB": dict(w=(0.729, 0.729), c1=1.49445, c2=1.49445, note="fixed"),
    "ForcedMoves": dict(w=(0.729, 0.729), c1=1.49445, c2=1.49445, note="as FPB"),
    "ELPSO-C": dict(w=(0.7, 0.7), c1=1.5, c2=1.5, note="fixed"),
    "LDIW": dict(w=(0.9, 0.4), c1=2.0, c2=2.0, note="w falls linearly"),
    "LDIW-c1.49": dict(w=(0.9, 0.4), c1=1.49445, c2=1.49445, note="control"),
    "CLPSO": dict(w=(0.9, 0.4), c1=1.49445, c2=0.0, note="one exemplar attractor"),
    "AMS-PSO": dict(w=(0.9, 0.4), c1=2.0, c2=2.0, note="w in {0.9, 0.7, 0.4} by rank"),
    "APSO": dict(w=(0.9, 0.4), c1=2.0, c2=2.0, note="adaptive; c1 + c2 in [3, 4]"),
    "FAIWPSO": dict(w=(0.82, 0.18), c1=1.5, c2=1.5, note="adaptive; c1 + c2 = 3"),
}


def schedule(s, n=T + 1):
    w = np.linspace(s["w"][0], s["w"][1], n)
    r = np.array([rho2(x, s["c1"], s["c2"]) for x in w])
    return w, r


def crossing(w, r):
    """fraction of the run after which rho2 < 1 for good (None if never; 0 if always)."""
    bad = np.where(r >= 1)[0]
    if len(bad) == 0:
        return 0.0
    if bad[-1] == len(r) - 1:
        return None
    return float((bad[-1] + 1) / (len(r) - 1))


def empirical(variants):
    out = {}
    for v in variants:
        rows = []
        for fn in list(FUNCTIONS) + CEC:
            for D in (10, 20):
                for s in A.SEEDS:
                    p = os.path.join(A.RUNS, f"{fn}_D{D}_{v}_s{s}.npz")
                    if not os.path.exists(p):
                        continue
                    z = np.load(p)
                    phi, ev = z["phi"], z["evals"]
                    # common axis: evaluations 50 + 50 t (iterations of FPB/LDIW); other variants interpolated
                    rows.append(np.interp(50 + 50 * np.arange(T + 1), ev, phi / phi[0]))
        if not rows:
            continue
        R = np.array(rows)
        first = []
        for r in R:
            i = np.where(r < 0.01)[0]
            first.append(i[0] if len(i) else np.nan)
        first = np.array(first, float)
        # contraction rate where the swarm is collapsing: log-slope of R between 1e-2 and 1e-6
        slopes = []
        for r in R:
            i = np.where((r < 1e-2) & (r > 1e-6))[0]
            if len(i) > 20:
                k = np.polyfit(i, np.log(r[i]), 1)[0]
                slopes.append(np.exp(k))
        cps = [0, 100, 200, 400, 600, 800, 999]
        out[v] = dict(n=len(R), median_R={str(t): float(np.median(R[:, t])) for t in cps},
                      reach_001=float(np.mean(~np.isnan(first))),
                      first_001_median=float(np.nanmedian(first)) if np.any(~np.isnan(first)) else None,
                      first_001_q=[float(np.nanpercentile(first, 25)), float(np.nanpercentile(first, 75))]
                      if np.any(~np.isnan(first)) else None,
                      contraction_median=float(np.median(slopes)) if slopes else None, n_slopes=len(slopes),
                      median_curve=np.median(R, axis=0).tolist())
    return out


def main():
    res = {"settings": {}, "checks": {}}
    # check: numeric boundary equals Poli's for c1 = c2
    ws = np.linspace(-0.9, 0.95, 38)
    res["checks"]["max_abs_diff_vs_poli"] = float(max(abs(boundary_c(w) - poli(w)) for w in ws))
    res["checks"]["poli_at"] = {str(w): poli(w) for w in (0.4, 0.5, 0.7, 0.729, 0.786, 0.9)}
    for v, s in SETTINGS.items():
        w, r = schedule(s)
        cr = crossing(w, r)
        rs = float(r[-1])
        d = dict(s, rho1_start=rho1(w[0], s["c1"], s["c2"]), rho1_end=rho1(w[-1], s["c1"], s["c2"]),
                 rho2_start=float(r[0]), rho2_end=rs, stable_from=cr,
                 shrink_per_iter_end=float(np.sqrt(rs)) if rs < 1 else None,
                 iters_to_100x_end=float(np.log(0.01) / np.log(np.sqrt(rs))) if rs < 1 else None)
        if cr is not None and 0 < cr:
            d["w_at_boundary"] = float(w[int(round(cr * T))])
        # theoretical R_Phi(t) of the schedule: product of sqrt(rho2) (capped at 1: clamping stops growth)
        d["theory_R"] = np.cumprod(np.r_[1.0, np.minimum(np.sqrt(r[1:]), 1.0)]).tolist()
        res["settings"][v] = d
    res["empirical"] = empirical(["FPB", "ELPSO-C", "LDIW", "LDIW-c1.49", "CLPSO", "ForcedMoves",
                                  "AMS-PSO", "APSO", "FAIWPSO"])
    with open(os.path.join(A.RES, "stability.json"), "w") as fh:
        json.dump(res, fh)
    print("max |numeric boundary - Poli|:", res["checks"]["max_abs_diff_vs_poli"])
    print("Poli bound at w:", {k: round(x, 3) for k, x in res["checks"]["poli_at"].items()})
    for v, d in res["settings"].items():
        print(f"{v:12s} c1+c2 {d['c1'] + d['c2']:.3f} rho1 {d['rho1_start']:.3f}->{d['rho1_end']:.3f} "
              f"rho2 {d['rho2_start']:.3f}->{d['rho2_end']:.3f} stable_from {d['stable_from']} "
              f"w* {d.get('w_at_boundary')} shrink {d['shrink_per_iter_end']} n100 {d['iters_to_100x_end']}")
    for v, e in res["empirical"].items():
        print(f"{v:12s} n {e['n']} reach0.01 {e['reach_001']:.2f} first {e['first_001_median']} "
              f"{e['first_001_q']} contraction {e['contraction_median']} ({e['n_slopes']}) "
              f"R@ {[round(x, 4) for x in e['median_R'].values()]}")
    figure(res)


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    BLUE, GREY, MUTED, GRID, RED = "#1f5fa8", "#8a8a8a", "#666666", "#e6e6e6", "#b5452f"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.72, 3.2), dpi=200, gridspec_kw=dict(width_ratios=[1.05, 1]))
    w = np.linspace(-1, 1, 400)
    ax.fill_between(w, 0, 4 * (1 + w), color="#eef2f7", lw=0)
    ax.fill_between(w, 0, poli(w), color="#cddbeb", lw=0)
    ax.plot(w, poli(w), color=BLUE, lw=1.4)
    one = np.array([boundary_c(x, ratio=0.0) for x in w])
    ax.plot(w, one, color=BLUE, lw=1.0, ls="--")
    ax.text(-0.95, 6.2, "order-1 stable", fontsize=7.5, color=MUTED)
    ax.text(-0.35, 1.0, "order-2 stable", fontsize=7.5, color=BLUE)
    S = res["settings"]

    def seg(v, col, dy=0.0, ls="-"):
        s = S[v]
        c = s["c1"] + s["c2"]
        ax.annotate("", xy=(s["w"][1], c + dy), xytext=(s["w"][0], c + dy),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.3, ls=ls))
    seg("LDIW", RED)
    seg("LDIW-c1.49", GREY, ls="--")
    seg("CLPSO", GREY)
    ax.plot([0.729], [2.989], "o", color="black", ms=4.5, zorder=5)
    ax.text(0.70, 2.45, "FPB", fontsize=7.5)
    ax.text(0.92, 4.05, "LDIW", fontsize=7.5, color=RED)
    ax.text(0.92, 2.9, "LDIW-c", fontsize=7, color=MUTED)
    ax.text(0.92, 1.42, "CLPSO", fontsize=7, color=MUTED)
    ax.text(-0.42, 2.05, "dashed: one attractor", fontsize=6.5, color=BLUE)
    ax.set_xlim(-1, 1.25)
    ax.set_ylim(0, 8)
    ax.set_xlabel("inertia w", fontsize=8.5, color=MUTED)
    ax.set_ylabel("c1 + c2", fontsize=8.5, color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7.5, colors=MUTED)
    ax.set_title("(a) stability regions", fontsize=8.5, loc="left")
    # (b) observed median R_Phi(t); vertical lines: iteration at which the setting enters the order-2 region
    E = res["empirical"]
    t = np.arange(T + 1)
    for v, col, ls in (("FPB", "black", "-"), ("LDIW-c1.49", GREY, "--"), ("LDIW", RED, "-")):
        bx.semilogy(t, np.maximum(E[v]["median_curve"], 1e-16), color=col, lw=1.6, ls=ls,
                    label="LDIW-c" if v == "LDIW-c1.49" else v)
        cr = S[v]["stable_from"]
        if cr:
            bx.axvline(cr * T, color=col, lw=0.8, ls=":")
    bx.axhline(0.01, color=GRID, lw=0.8, zorder=0)
    bx.set_ylim(1e-12, 3)
    bx.set_xlabel("iteration", fontsize=8.5, color=MUTED)
    bx.set_ylabel(r"median $R_\Phi$", fontsize=8.5, color=MUTED)
    bx.legend(fontsize=7, frameon=False, loc="lower left")
    bx.text(0.229 * T + 8, 1.2, "order-2 stable\nfrom here", fontsize=6.5, color=MUTED, va="top")
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.tick_params(labelsize=7.5, colors=MUTED)
    bx.set_title("(b) observed contraction", fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(A.RES, "fig3_stability.png"))


if __name__ == "__main__":
    main()
