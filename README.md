# Detecting premature convergence in PSO: code and results

Code and per-run results for the paper "Detecting Premature Convergence in Particle Swarm Optimization Using
Swarm-State Indicators" and its supplementary material.

## Requirements

Python 3.12 or 3.13 with numpy (1.26.4 was used), scipy (1.14.1), matplotlib and python-docx (supplement only).
The CEC 2022 functions are evaluated with the organizers' C code (github.com/P-N-Suganthan/2022-SO-BO),
compiled unchanged into `cec2022_official/cec22.dll` (Windows, 64-bit). On other systems, rebuild it from
`cec2022_official/wrapper.cpp` and `cec22_test_func.cpp` as described in `functions_cec.py`.

## Running on Google Colab or Linux

[Open the notebook in Google Colab](https://colab.research.google.com/github/eugenesperez/Detecting-Premature-Convergence-in-PSO/blob/main/PSO_Premature_Convergence_Colab.ipynb).
`PSO_Premature_Convergence_Colab.ipynb` runs the whole experiment on Google Colab: it mounts Google Drive,
downloads this repository into it, installs NumPy 1.26.4 and SciPy 1.14.1, builds the CEC 2022 code for Linux, runs the grid (resumable; finished
runs are skipped) and recomputes and compares the results. On any Linux machine the CEC 2022 library is built with

```
cd cec2022_official
mkdir -p stub && touch stub/WINDOWS.H      # the official code includes this Windows header but uses nothing from it
g++ -shared -fPIC -O2 -fno-fast-math -Istub -o cec22.so wrapper.cpp cec22_test_func.cpp
```

`functions_cec.py` loads `cec22.dll` on Windows and `cec22.so` elsewhere; `reference_values.json` holds function
values from the Windows build for checking a new build.

The results in `results/` and in the paper come from a full run of `run_all.py` on Google Colab (Linux, Python 3.13,
NumPy 1.26.4, SciPy 1.14.1, 30 Nov 2026); its log is `results/colab_run_all.log`. An earlier run of the same code
on Windows is kept in `results_windows/`. The two platforms' math libraries round differently in the last digits,
and PSO amplifies such differences, so 11 of 1,920 classic runs and 66 of 6,720 CEC 2022 runs ended with a
different label (for example 444 vs 443 premature classic runs); no conclusion changed. Runs repeat bit for bit on
the same platform and library versions.

## Files

| File | Purpose |
|---|---|
| `functions.py` | Schwefel and shifted Rastrigin, Ackley, Griewank; function list (fixes each function's seed index) |
| `functions_cec.py`, `cec2022_official/`, `cec2022_data/` | CEC 2022 F1-F12 (official code) and the two control functions |
| `shifts.json` | shift vectors of the classic functions |
| `variants.py` | the eight PSO variants (Table II) and the control setting LDIW-c (`LDIW-c1.49`) |
| `run_all.py` | runs every stage and analysis in order, with checkpoints (see below) |
| `run_experiments.py` | runs the grid; one `.npz` per run in `results/runs/` |
| `analyze.py` | E1-E6 labels (Table I), run outcomes, Cochran and McNemar tests, AUCs, alarm performance and timing (Sections V-A, V-D to V-G; Tables III, VI-VIII) |
| `supp_analysis.py`, `make_supplement.py` | alarm rules at further thresholds and the supplementary tables |
| `basin_analysis.py` | where premature runs end (Section V-B, Table IV) |
| `stability.py` | order-1 / order-2 stability and observed contraction (Section V-C, Fig. 2) |
| `extensions.py` | D = 7 check, CEC 2022 counts with and without F9 and F12, LDIW-c control tests (Sections V-A, V-C, V-G, Table V) |
| `sensitivity_table.py` | labels under ten-fold stricter and looser thresholds (Discussion, Table IX) |
| `compare_official.py` | label differences between the official CEC 2022 code and a port of the definitions report |
| `paper_results.py` | rebuilds Tables I-IX and Figs. 1-4 of the paper from the result files and compares two result folders |
| `PSO_Premature_Convergence_Colab.ipynb` | Google Colab notebook: shows the paper's tables and figures, runs the experiment, recomputes and compares |
| `results/` | results of the Colab run reported in the paper: per-run labels (`labels*.csv`), all summary files, the paper's tables (`paper_tables/`) and figures (`paper_figures/`), and the run log |
| `results_windows/` | the same files from an earlier run on Windows (see above) |

## Reproducing the runs

`python run_all.py` runs every stage below and every analysis in order, with checkpoints: finished runs are skipped,
each run file is written to a temporary name and renamed when complete, finished steps are recorded in
`results/checkpoints.json` and the output in `results/run_all.log`. Stop it at any time and start it again to
resume; `python run_all.py --status` shows the progress.

Seeds 42-71. In each (function, D, seed) block every variant starts from the same initial swarm. Each
variant draws from its own random stream; `STREAM_INDEX` in `variants.py` fixes the stream indices used for
the published runs (the index of LDIW-c is 41 for that reason), so the runs repeat bit for bit on the same platform.

```
python run_experiments.py --dims 10 20                                   # classic functions, 1,920 runs
python run_experiments.py --functions cec --dims 10 20                   # CEC 2022 + controls, 6,720 runs
python run_experiments.py --dims 7                                       # classic functions at D = 7, 960 runs
python run_experiments.py --variants LDIW-c1.49 --dims 7 10 20           # control setting, classic
python run_experiments.py --variants LDIW-c1.49 --functions cec --dims 10 20
```

Seeds are given as a range (`--seeds 42-71`; a single seed as `42-42`). The raw run files are not included
because of their size; they take several hours on an 8-core laptop.

## Reproducing the analyses

```
python analyze.py                      # classic functions -> results/summary.json, labels.csv, table7.csv, figures
python analyze.py --functions cec      # CEC 2022 + controls -> results/summary_cec.json, labels_cec.csv
python supp_analysis.py; python supp_analysis.py --functions cec
python basin_analysis.py; python basin_analysis.py --functions cec
python stability.py
python extensions.py
python make_supplement.py supplement.docx
python sensitivity_table.py            # labels under ten-fold stricter/looser thresholds -> results/sensitivity_table.json
python paper_results.py                # Tables I-IX and Figures 1-4 of the paper -> results/paper_tables, results/paper_figures
```

## Labels

`labels.csv` and `labels_cec.csv` give, for every run, the outcome (premature, active = still active in a
wrong basin, right = optimum's basin, other = failed E4 or E6), the six checks, the final and refined errors,
the run length T and the stall time.

## License

The code is released under the MIT License (`LICENSE`). The CEC 2022 test suite in `cec2022_official/` and
`cec2022_data/` is the work of Kumar, Price, Mohamed, Hadi and Suganthan
(github.com/P-N-Suganthan/2022-SO-BO); it is included unchanged for reproducibility and is not covered by the
MIT License.
