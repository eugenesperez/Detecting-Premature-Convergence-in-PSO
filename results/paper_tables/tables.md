## Table I. Confirmation checks (all must hold at t = T)

| Check                | Test                                                                      |
|:---------------------|:--------------------------------------------------------------------------|
| E1 Collapsed         | R_Φ(T) < 0.01                                                             |
| E2 Still             | Mean of S̄ over the last 10 iterations < 0.01                              |
| E3 Not improving     | Relative gain of f(g) over the last 100 iterations < 10⁻⁶                 |
| E4 Basin bottom      | Relative gain of a bounded L-BFGS-B search from g < 10⁻⁶                  |
| E5 Wrong basin       | Locally refined error f − f* > 10⁻⁴                                       |
| E6 No practical gain | Refined error after 199,800 more evaluations ≥ 0.999 × refined error at T |

## Table II. PSO variants and settings

| Variant          | Parameters                                 | Adaptation or intervention          |
|:-----------------|:-------------------------------------------|:------------------------------------|
| LDIW             | ω 0.9 → 0.4, c1 = c2 = 2.0                 | Inertia schedule                    |
| FPB              | ω = 0.729, c1 = c2 = 1.49445               | None                                |
| CLPSO            | ω 0.9 → 0.4, c = 1.49445                   | Per-dimension exemplars             |
| APSO             | Adaptive ω, c1, c2 ∈ [1.5, 2.5]            | State estimation, elitist learning  |
| Forced moves     | FPB coefficients, δ = 10⁻⁷                 | Random velocities at low potential  |
| ELPSO-C          | ω = 0.7, c1 = c2 = 1.5                     | Leader mutation, velocity re-draws  |
| FAIWPSO          | Per-particle ω, c1 2.5 → 0.5, c2 0.5 → 2.5 | Fitness-based inertia, mutation     |
| AMS-PSO          | ω ∈ {0.9, 0.7, 0.4}, c1 = c2 = 2.0         | Strategy by rank, re-initialization |
| LDIW-c (control) | ω 0.9 → 0.4, c1 = c2 = 1.49445             | Inertia schedule                    |

V_max = (ub − lb)/D unless the source sets 0.2(ub − lb) (CLPSO in its authors' released code; APSO; AMS-PSO).

## Table III. Premature runs and runs in the optimum's basin by variant

| Variant      |   Premature (of 240) |   Optimum's basin (of 240) |   Premature, CEC 2022 (of 840) |
|:-------------|---------------------:|---------------------------:|-------------------------------:|
| LDIW         |                   87 |                         64 |                            116 |
| FPB          |                  138 |                         61 |                            254 |
| CLPSO        |                    0 |                        132 |                              0 |
| APSO         |                   65 |                         79 |                            199 |
| Forced moves |                  145 |                         58 |                            310 |
| ELPSO-C      |                    0 |                         64 |                              0 |
| FAIWPSO      |                    8 |                        136 |                            212 |
| AMS-PSO      |                    0 |                         31 |                              0 |

## Table IV. Where premature runs end

| Kind of trap     | Where (variants)                               | Wrong coordinates          | Refined error   |
|:-----------------|:-----------------------------------------------|:---------------------------|:----------------|
| Deep wrong wells | Schwefel, D = 10 (LDIW, FPB, forced moves)     | 7–8 of 10                  | 1,342–1,737     |
| Deep wrong wells | Rastrigin, D = 10 (LDIW, FPB, forced moves)    | 6–7 of 10                  | 7.96–19.9       |
| Second-best well | Schwefel, D = 10 (APSO)                        | 2.5 of 10                  | 296             |
| Near miss        | Griewank, Ackley (all with premature runs)     | 2–5, mostly adjacent wells | 0.007–6.94      |
| Wrong component  | CEC 2022 F9–F12 (mostly components 4, 2, 3, 4) | –                          | –               |

Medians per variant (ranges across variants); for the near misses, the refined error ranges over runs. Refined error: error at the local minimum reached by L-BFGS-B from g.

## Table V. Premature runs under FPB, the control LDIW-c and LDIW

| Functions           |   FPB |   LDIW-c |   LDIW | Inertia only        | Coefficients only         |
|:--------------------|------:|---------:|-------:|:--------------------|:--------------------------|
| Classic, D = 10, 20 |   138 |      136 |     87 | 20 / 18, p = 0.87   | 58 / 9, p = 6.8 × 10⁻¹⁰   |
| Classic, D = 7      |    67 |       64 |     34 | 18 / 15, p = 0.73   | 34 / 4, p = 6.0 × 10⁻⁷    |
| CEC 2022            |   254 |      295 |    116 | 90 / 131, p = 0.007 | 208 / 29, p = 1.5 × 10⁻³⁴ |

Runs per setting: 240, 120 and 720. LDIW-c: ω from 0.9 to 0.4, c1 = c2 = 1.49445. Inertia only: FPB vs LDIW-c; coefficients only: LDIW-c vs LDIW; discordant paired runs (premature under the first only / the second only), exact McNemar test.

## Table VI. Alarm performance on the 1,920 classic-function runs

| Alarm             | False alarms   |   Median alarm iteration | Before the stall   |
|:------------------|:---------------|-------------------------:|:-------------------|
| R_Φ < 0.1         | 77%            |                       28 | 91%                |
| R_Φ < 0.01        | 55%            |                      115 | 54%                |
| R_Φ < 10⁻³        | 44%            |                      237 | 22%                |
| Mean speed < 0.01 | 60%            |                      182 | 31%                |
| Stagnation s = 1  | 100%           |                      303 | 44%                |
| Joint rule        | 31%            |                      414 | 6%                 |

Every rule except R_Φ < 10⁻³ (440 of 443) detected all premature runs by T. False alarms: share of the 1,477 non-premature runs.

## Table VII. AUC within each variant that had premature runs

| Variant      | Premature (classic / CEC)   |   R_Φ |    S̄ |    s |   R_Φ (CEC) |   s (CEC) |
|:-------------|:----------------------------|------:|-----:|-----:|------------:|----------:|
| LDIW         | 87 / 116                    |  0.73 | 0.73 | 0.5  |        0.81 |      0.5  |
| FPB          | 138 / 254                   |  0.39 | 0.39 | 0.5  |        0.79 |      0.56 |
| APSO         | 65 / 199                    |  0.49 | 0.57 | 0.51 |        0.81 |      0.57 |
| Forced moves | 145 / 310                   |  0.53 | 0.53 | 0.5  |        0.82 |      0.59 |
| FAIWPSO      | 8 / 212                     |  0.76 | 0.76 | 0.5  |        0.8  |      0.5  |
| Pooled       | 443 / 1,091                 |  0.84 | 0.84 | 0.5  |        0.89 |      0.51 |

AUC of the most extreme value each indicator reached by T; Φ/L equals R_Φ to two decimals. Variants with no premature runs are left out.

## Table VIII. Main results on the two benchmark sets

| Quantity                                         | Classic     | CEC 2022 and controls   |
|:-------------------------------------------------|:------------|:------------------------|
| Runs                                             | 1,920       | 6,720                   |
| Premature                                        | 443 (23%)   | 1,091 (16%)             |
| Wrong basin, still active                        | 782 (41%)   | 3,622 (54%)             |
| Optimum's basin                                  | 625 (33%)   | 1,755 (26%)             |
| Pooled AUC of R_Φ / s                            | 0.84 / 0.50 | 0.89 / 0.51             |
| Within-variant AUCs (diversity, speed)           | 0.39–0.76   | 0.79–0.85               |
| R_Φ < 1/√D: median crossing iteration            | 11          | 10                      |
| Low diversity alone: false alarms / before stall | 55% / 54%   | 47% / 23%               |
| Joint rule: false alarms / before stall          | 31% / 6%    | 22% / 2%                |

In the published runs, the CEC count of runs still active in a wrong basin includes 266 runs on the single-basin Ellipsoid whose local search did not reach the basin bottom.

## Table IX. Premature runs under ten-fold threshold changes (classic/CEC 2022)

| Variant        | Table I   | Stricter   | Looser    |
|:---------------|:----------|:-----------|:----------|
| LDIW           | 87/116    | 83/99      | 128/198   |
| FPB            | 138/254   | 130/212    | 171/339   |
| CLPSO          | 0/0       | 0/0        | 0/0       |
| APSO           | 65/199    | 0/0        | 86/295    |
| Forced moves   | 145/310   | 138/258    | 172/405   |
| ELPSO-C        | 0/0       | 0/0        | 3/5       |
| FAIWPSO        | 8/212     | 7/191      | 10/237    |
| AMS-PSO        | 0/0       | 0/0        | 0/0       |
| Total          | 443/1,091 | 358/760    | 570/1,479 |
| Labels changed | –         | 123/396    | 170/496   |

Classic/CEC 2022 runs. Thresholds of E1–E4, and 1 − 0.999 in E6, divided (stricter) or multiplied (looser) by ten; E5 unchanged.
