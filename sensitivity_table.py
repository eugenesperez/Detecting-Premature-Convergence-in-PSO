"""Label counts under the base, ten-fold stricter and ten-fold looser thresholds of E1-E4 and E6
(E5 is fixed at 1e-4). Classic functions (1,920 runs) and CEC 2022 + controls (6,720 runs).
Writes results/sensitivity_table.json."""
import json
import os
from collections import Counter

import analyze as A
from functions import FUNCTIONS, ALL_FUNCTIONS

V8 = ["FPB", "LDIW", "CLPSO", "APSO", "ForcedMoves", "AMS-PSO", "FAIWPSO", "ELPSO-C"]
KEYS = ("premature", "active", "other", "right")
out = {}
for tag, funcs in (("classic", list(FUNCTIONS)),
                   ("cec", [f for f in ALL_FUNCTIONS[len(FUNCTIONS):] if not f.startswith("cec17")])):
    A.FUNCS = funcs
    runs = [A.prepare(r) for r in A.load(V8)]
    base = [A.label(r, A.BASE_TH)[0] for r in runs]
    res = {"n": len(runs)}
    for name, th in (("base", A.BASE_TH), ("stricter", A.STRICT_TH), ("looser", A.LOOSE_TH)):
        lab = [A.label(r, th)[0] for r in runs]
        c = Counter(lab)
        res[name] = {k: c[k] for k in KEYS}
        res[name]["changed"] = sum(a != b for a, b in zip(base, lab))
        res[name]["transitions"] = {f"{a}->{b}": n for (a, b), n in Counter(zip(base, lab)).items() if a != b}
    out[tag] = res
    print(tag, json.dumps(res, indent=1))
json.dump(out, open(os.path.join(A.RES, "sensitivity_table.json"), "w"), indent=1)

# premature runs per variant and the FPB-LDIW McNemar test under each setting (classic and CEC)
for tag, funcs in (("classic", list(FUNCTIONS)),
                   ("cec", [f for f in ALL_FUNCTIONS[len(FUNCTIONS):] if not f.startswith("cec17")])):
    A.FUNCS = funcs
    runs = [A.prepare(r) for r in A.load(V8)]
    for name, th in (("base", A.BASE_TH), ("stricter", A.STRICT_TH), ("looser", A.LOOSE_TH)):
        lab = {(r["func"], r["D"], r["seed"], r["variant"]): A.label(r, th)[0] == "premature" for r in runs}
        per = {v: sum(x for k, x in lab.items() if k[3] == v) for v in V8}
        blocks = {k[:3] for k in lab}
        b = sum(lab[k + ("FPB",)] and not lab[k + ("LDIW",)] for k in blocks)
        c = sum(lab[k + ("LDIW",)] and not lab[k + ("FPB",)] for k in blocks)
        out[tag][name]["per_variant"] = per
        out[tag][name]["FPB_vs_LDIW"] = {"FPB_only": b, "LDIW_only": c, "p": A.mcnemar_exact(b, c)}
        print(tag, name, per, b, c, A.mcnemar_exact(b, c))
json.dump(out, open(os.path.join(A.RES, "sensitivity_table.json"), "w"), indent=1)
