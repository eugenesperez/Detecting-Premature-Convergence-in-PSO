"""Run the whole experiment and all analyses, with checkpoints; safe to stop and restart at any time.

    python run_all.py                 # run or resume everything
    python run_all.py --status        # show the checkpoints and how many runs each stage has finished
    python run_all.py --workers 8     # number of parallel runs (default: number of CPU cores)

Checkpoints
  * every run is its own file in results/runs/ (written to a temporary file and renamed when complete);
    finished runs are skipped, so a stage resumes where it stopped;
  * results/checkpoints.json records each finished stage and analysis step with its time; finished steps are
    skipped when the script is started again (an analysis step is redone only if its stage gained new runs);
  * results/run_all.log keeps the full output, so progress can be read after a disconnect.
Before the first analysis the published result files are copied to results_published/ for the comparison.
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
RUNS = os.path.join(RES, "runs")
CKPT = os.path.join(RES, "checkpoints.json")
LOG = os.path.join(RES, "run_all.log")
SEEDS = range(42, 72)
V8 = ["FPB", "LDIW", "CLPSO", "APSO", "ForcedMoves", "AMS-PSO", "FAIWPSO", "ELPSO-C"]
CTL = "LDIW-c1.49"


def _funcs():
    sys.path.insert(0, HERE)
    from functions import FUNCTIONS, ALL_FUNCTIONS
    return list(FUNCTIONS), [f for f in ALL_FUNCTIONS[len(FUNCTIONS):] if not f.startswith("cec17")]


CLASSIC, CEC = _funcs()
# (name, run_experiments.py arguments, functions, dims, variants)
STAGES = [
    ("runs: classic D=10,20", ["--dims", "10", "20"], CLASSIC, (10, 20), V8),
    ("runs: classic D=7", ["--dims", "7"], CLASSIC, (7,), V8),
    ("runs: control LDIW-c, classic", ["--variants", CTL, "--dims", "7", "10", "20"], CLASSIC, (7, 10, 20), [CTL]),
    ("runs: CEC 2022 + controls", ["--functions", "cec", "--dims", "10", "20"], CEC, (10, 20), V8),
    ("runs: control LDIW-c, CEC", ["--variants", CTL, "--functions", "cec", "--dims", "10", "20"], CEC, (10, 20),
     [CTL]),
]
# (name, command, stages whose runs it needs)
ANALYSES = [
    ("analysis: classic labels and tables", [["analyze.py"], ["supp_analysis.py"], ["basin_analysis.py"]], [0]),
    ("analysis: CEC labels and tables", [["analyze.py", "--functions", "cec"], ["supp_analysis.py", "--functions", "cec"],
                                         ["basin_analysis.py", "--functions", "cec"]], [3]),
    ("analysis: stability, control, D=7, sensitivity", [["stability.py"], ["extensions.py"], ["sensitivity_table.py"]],
     [0, 1, 2, 3, 4]),
    ("analysis: supplement", [["make_supplement.py", "supplement.docx"]], [0, 1, 2, 3, 4]),
    ("analysis: paper tables and figures", [["paper_results.py"]], [0, 1, 2, 3, 4]),
]


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(line + "\n")


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf8") as f:
            return json.load(f)
    return {}


def save_ckpt(c):
    tmp = CKPT + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(c, f, indent=1)
    os.replace(tmp, CKPT)


def wanted(funcs, dims, variants):
    return [f"{f}_D{D}_{v}_s{s}.npz" for f in funcs for D in dims for v in variants for s in SEEDS]


def progress(stage):
    have = set(os.listdir(RUNS)) if os.path.isdir(RUNS) else set()
    w = wanted(*stage[2:])
    return sum(x in have for x in w), len(w)


def clean_partial():
    """Remove files left by a run that was interrupted while writing, and unreadable run files."""
    if not os.path.isdir(RUNS):
        return
    removed = 0
    for f in os.listdir(RUNS):
        p = os.path.join(RUNS, f)
        if f.endswith(".part.npz"):
            os.remove(p)
            removed += 1
    if removed:
        log(f"removed {removed} unfinished run file(s)")


def check_files(stage):
    """Open every run file of a finished stage once; delete unreadable ones so they are run again."""
    bad = []
    for f in wanted(*stage[2:]):
        try:
            with np.load(os.path.join(RUNS, f)) as d:
                d["fg"]
        except Exception:
            bad.append(f)
    for f in bad:
        os.remove(os.path.join(RUNS, f))
    return bad


def run(cmd):
    """Run a script, copying its output to the screen and to the log; returns the exit code."""
    log("$ python " + " ".join(cmd))
    with open(LOG, "a", encoding="utf8") as lf:
        env = dict(os.environ, PYTHONIOENCODING="utf-8")       # the scripts print Φ, ⁻ and similar characters
        p = subprocess.Popen([sys.executable, "-u"] + cmd, cwd=HERE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                             bufsize=1, env=env)
        for line in p.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            lf.flush()
        return p.wait()


def status():
    c = load_ckpt()
    print(f"{'Step':48s} {'Progress':>15s}  Finished")
    for st in STAGES:
        done, total = progress(st)
        print(f"{st[0]:48s} {done:>6,} / {total:<6,}  {c.get(st[0], {}).get('finished', '')}")
    for an in ANALYSES:
        print(f"{an[0]:48s} {'':15s}  {c.get(an[0], {}).get('finished', '')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")     # consoles that cannot show Φ get "?" instead of an error
    except AttributeError:
        pass
    os.makedirs(RUNS, exist_ok=True)
    if a.status:
        status()
        return
    c = load_ckpt()
    log(f"run_all started, {a.workers} workers, numpy {np.__version__}")
    clean_partial()

    for st in STAGES:
        name = st[0]
        done, total = progress(st)
        if done == total and name in c:
            log(f"skip  {name}: finished {c[name]['finished']}")
            continue
        log(f"start {name}: {done:,} of {total:,} runs already done")
        for attempt in range(2):
            code = run(["run_experiments.py"] + st[1] + ["--workers", str(a.workers)])
            bad = check_files(st) if progress(st)[0] == total else []
            if bad:
                log(f"{len(bad)} unreadable run file(s) removed; running them again")
                continue
            break
        done, total = progress(st)
        if code != 0 or done != total:
            log(f"STOPPED at {name}: {done:,} of {total:,} runs (exit code {code}); start run_all.py again to resume")
            sys.exit(1)
        c[name] = {"finished": now(), "runs": total}
        save_ckpt(c)
        log(f"done  {name}")

    pub = os.path.join(HERE, "results_published")
    if not os.path.exists(pub):
        shutil.copytree(RES, pub, ignore=shutil.ignore_patterns("runs", "checkpoints.json", "run_all.log"))
        log("published result files kept in results_published/")

    for name, cmds, needs in ANALYSES:
        stamp = max(c[STAGES[i][0]]["finished"] for i in needs)
        if name in c and c[name].get("after", "") >= stamp:
            log(f"skip  {name}: finished {c[name]['finished']}")
            continue
        log(f"start {name}")
        for cmd in cmds:
            code = run(cmd)
            if code != 0:
                log(f"STOPPED at {name} ({' '.join(cmd)} exit code {code}); start run_all.py again to resume")
                sys.exit(1)
        c[name] = {"finished": now(), "after": stamp}
        save_ckpt(c)
        log(f"done  {name}")
    log("ALL DONE: every stage and analysis finished")


if __name__ == "__main__":
    main()
