# A1, chance count

Written by `python -m domainbed.scripts.a1_analysis` from the per-run tables `results/<exp>_runs*.csv` (re-analysis; no run was made). Registered in `findings.md`, section 0f, item A1.

A cell is one paired difference in final accuracy (paired by seed) that the analysis script of an experiment prints against the two-standard-error rule. "Real" = |mean| > 2 standard errors. Expected by chance = cells × P(|t| > 2) with n − 1 degrees of freedom: 7.7% at ten seeds, 11.6% at five (scipy). Tail probability = probability of at least the observed number of real cells if every cell crossed independently at that rate. **Cells that share a baseline (the same fine-tuning or PDCL runs), a stream or a seed set are not independent, so the tail probability is a rough guide, not a test.** Reading: tail below 0.001 = far above chance; 0.001 to 0.05 = above chance; otherwise at chance level.

Left out because they are not final-accuracy differences between two sets of runs: differences in forgetting, learned accuracy, per-task accuracy and losses; held-out test accuracy (E2 T13, T14); differences of differences (F1 shortfall at 200 − 1,000, F2 change with decay, F3 FT − joint); rows pooled over streams or cells (F1, H4, V2); H1's last − highest checkpoint; E1's "within 0.5 points" column (a fixed margin, not two standard errors).

Flags: `sel` = one side was picked on the same seeds (best weight, best candidate), so the nominal chance rate is too low for that family; `context` = the script re-prints cells whose runs belong to an earlier experiment (listed, not counted in the experiment's total).

## 1. Per experiment

Each distinct difference is counted once, also when a script prints it in two tables or under a `sel` family.

| Experiment | Family | Cells | Seeds | Expected by chance | Observed real | Positive | Negative | Tail probability | Reading |
|---|---|---|---|---|---|---|---|---|---|
| E1 | all tested cells, each counted once | 88 | 5/10 | 8.5 | 58 | 47 | 11 | 8e-38 | far above chance |
| E2 | all tested cells, each counted once | 190 | 10 | 14.5 | 88 | 47 | 41 | 1e-46 | far above chance |
| E3 | all tested cells, each counted once | 32 | 10 | 2.4 | 14 | 8 | 6 | 3e-08 | far above chance |
| F1 | all tested cells, each counted once | 185 | 10 | 14.2 | 104 | 70 | 34 | 1e-65 | far above chance |
| F2 | all tested cells, each counted once | 60 | 10 | 4.6 | 32 | 13 | 19 | 2e-20 | far above chance |
| F3 | all tested cells, each counted once | 18 | 10 | 1.4 | 12 | 9 | 3 | 5e-10 | far above chance |
| H1 | all tested cells, each counted once | 56 | 10 | 4.3 | 30 | 16 | 14 | 3e-19 | far above chance |
| H2 | all tested cells, each counted once | 40 | 10 | 3.1 | 30 | 27 | 3 | 1e-25 | far above chance |
| H3 | all tested cells, each counted once | 96 | 10 | 7.3 | 48 | 32 | 16 | 4e-28 | far above chance |
| H4 | all tested cells, each counted once | 48 | 10 | 3.7 | 41 | 13 | 28 | 7e-39 | far above chance |
| R1 | all tested cells, each counted once | 36 | 10 | 2.8 | 23 | 17 | 6 | 2e-17 | far above chance |
| V2 | all tested cells, each counted once | 88 | 10 | 6.7 | 38 | 24 | 14 | 9e-20 | far above chance |
| All | every cell of the twelve experiments, each counted once | 937 | 5/10 | 73.5 | 518 | 323 | 195 | 1e-310 | far above chance |

## 2. Per family

| Experiment | Family | Cells | Seeds | Expected by chance | Observed real | Positive | Negative | Tail probability | Reading |
|---|---|---|---|---|---|---|---|---|---|
| E1 | PDCL − FT, 1,000 steps/task | 11 | 10 | 0.8 | 5 | 4 | 1 | 8e-04 | far above chance |
| E1 | ER − FT, 1,000 steps/task | 11 | 10 | 0.8 | 7 | 3 | 4 | 4e-06 | far above chance |
| E1 | PDCL − ER, 1,000 steps/task | 11 | 10 | 0.8 | 7 | 4 | 3 | 4e-06 | far above chance |
| E1 | Joint − FT, 1,000 steps/task | 11 | 10 | 0.8 | 11 | 11 | 0 | 5e-13 | far above chance |
| E1 | PDCL − FT, 5,000 steps/task | 11 | 5 | 1.3 | 8 | 7 | 1 | 4e-06 | far above chance |
| E1 | ER − FT, 5,000 steps/task | 11 | 5 | 1.3 | 7 | 7 | 0 | 6e-05 | far above chance |
| E1 | PDCL − ER, 5,000 steps/task | 11 | 5 | 1.3 | 2 | 0 | 2 | 0.371 | at chance level |
| E1 | Joint − FT, 5,000 steps/task | 11 | 5 | 1.3 | 11 | 11 | 0 | 5e-11 | far above chance |
| E2 | ER(w) − PDCL, six weights (T4) | 30 | 10 | 2.3 | 16 | 7 | 9 | 7e-11 | far above chance |
| E2 | ER(w) − FT, six weights (T5) | 30 | 10 | 2.3 | 15 | 10 | 5 | 9e-10 | far above chance |
| E2 | PDCL − FT (T5) | 5 | 10 | 0.4 | 1 | 1 | 0 | 0.328 | at chance level |
| E2 | Joint − FT (T5) | 5 | 10 | 0.4 | 5 | 5 | 0 | 3e-06 | far above chance |
| E2 | PDCL variant − default PDCL: dual step, epsilon (T10) | 25 | 10 | 1.9 | 5 | 2 | 3 | 0.038 | above chance |
| E2 | PDCL variant − FT: dual step, epsilon (T10) | 25 | 10 | 1.9 | 5 | 5 | 0 | 0.038 | above chance |
| E2 | ER w=1 − FT, memory 50 and 1,000 (T11) | 10 | 10 | 0.8 | 6 | 4 | 2 | 3e-05 | far above chance |
| E2 | PDCL − FT, memory 50 and 1,000 (T11) | 10 | 10 | 0.8 | 4 | 4 | 0 | 0.005 | above chance |
| E2 | PDCL − ER w=1, memory 50, 200, 1,000 (T11; 200 repeats T4) | 15 | 10 | 1.1 | 9 | 4 | 5 | 3e-07 | far above chance |
| E2 | Same method, memory 50 or 1,000 − memory 200 (T11) | 20 | 10 | 1.5 | 11 | 6 | 5 | 5e-08 | far above chance |
| E2 | ER(best w) − PDCL and − FT (T8; repeats T4, T5) `sel` | 10 | 10 | 0.8 | 6 | 6 | 0 | 3e-05 | far above chance |
| E2 | Each of FT, six weights, PDCL − best of the eight (T16, exploratory) `sel` | 35 | 10 | 2.7 | 21 | 0 | 21 | 3e-15 | far above chance |
| E3 | Allocation: PDCL alpha 0.5 − alpha 0 (pre-registered) | 8 | 10 | 0.6 | 0 | 0 | 0 | 1 | at chance level |
| E3 | Allocation: PDCL alpha 1 − alpha 0 | 8 | 10 | 0.6 | 4 | 2 | 2 | 0.002 | above chance |
| E3 | PDCL alpha 0.5 − ER | 8 | 10 | 0.6 | 4 | 0 | 4 | 0.002 | above chance |
| E3 | PDCL alpha 0.5 − FT | 8 | 10 | 0.6 | 6 | 6 | 0 | 5e-06 | far above chance |
| F1 | PDCL − FT | 12 | 10 | 0.9 | 8 | 8 | 0 | 4e-07 | far above chance |
| F1 | Oracle − FT and split − FT | 24 | 10 | 1.8 | 13 | 12 | 1 | 3e-09 | far above chance |
| F1 | ER(w) − FT, four weights | 48 | 10 | 3.7 | 37 | 33 | 4 | 5e-32 | far above chance |
| F1 | Oracle − default PDCL | 12 | 10 | 0.9 | 3 | 3 | 0 | 0.059 | at chance level |
| F1 | Split − default PDCL | 12 | 10 | 0.9 | 5 | 1 | 4 | 0.001 | above chance |
| F1 | Oracle − split, skewed streams | 8 | 10 | 0.6 | 5 | 5 | 0 | 1e-04 | far above chance |
| F1 | PDCL, oracle, split − ER w=1 (exploratory) | 36 | 10 | 2.8 | 16 | 6 | 10 | 2e-09 | far above chance |
| F1 | PDCL − ER(best w) `sel` | 12 | 10 | 0.9 | 7 | 1 | 6 | 9e-06 | far above chance |
| F1 | PDCL oracle − ER(best w) `sel` | 12 | 10 | 0.9 | 2 | 2 | 0 | 0.233 | at chance level |
| F1 | PDCL split − ER(best w) `sel` | 12 | 10 | 0.9 | 11 | 0 | 11 | 6e-12 | far above chance |
| F1 | ER(best w) − FT (repeats ER(w) − FT) `sel` | 12 | 10 | 0.9 | 11 | 11 | 0 | 6e-12 | far above chance |
| F2 | ER − FT with the same weight decay, ten settings (T4) | 30 | 10 | 2.3 | 21 | 13 | 8 | 3e-17 | far above chance |
| F2 | ER replay batch 8 or 2 − replay batch 32 (T7) | 12 | 10 | 0.9 | 0 | 0 | 0 | 1 | at chance level |
| F2 | FT: weight decay − none (T8) | 6 | 10 | 0.5 | 5 | 0 | 5 | 1e-05 | far above chance |
| F2 | ER: weight decay − none (T8) | 12 | 10 | 0.9 | 6 | 0 | 6 | 1e-04 | far above chance |
| F3 | ER − FT, five new streams | 5 | 10 | 0.4 | 4 | 4 | 0 | 2e-04 | far above chance |
| F3 | ER − FT, seven streams of E1 (same runs as E1) `context` | 7 | 10 | 0.5 | 3 | 2 | 1 | 0.012 | above chance |
| F3 | PDCL − FT, five new streams | 5 | 10 | 0.4 | 5 | 5 | 0 | 3e-06 | far above chance |
| F3 | PDCL − FT, seven streams of E1 (same runs as E1) `context` | 7 | 10 | 0.5 | 3 | 2 | 1 | 0.012 | above chance |
| F3 | PDCL − ER, five new streams | 5 | 10 | 0.4 | 1 | 0 | 1 | 0.328 | at chance level |
| F3 | PDCL − ER, seven streams of E1 (same runs as E1) `context` | 7 | 10 | 0.5 | 3 | 1 | 2 | 0.012 | above chance |
| F3 | FT: gradual − alternating stream at equal swing | 3 | 10 | 0.2 | 2 | 0 | 2 | 0.017 | above chance |
| H1 | ER(w) − FT, three weights, 5,000 steps/task | 12 | 10 | 0.9 | 8 | 8 | 0 | 4e-07 | far above chance |
| H1 | PDCL − FT, 5,000 steps/task | 4 | 10 | 0.3 | 3 | 3 | 0 | 0.002 | above chance |
| H1 | Joint − FT, 5,000 steps/task | 4 | 10 | 0.3 | 4 | 4 | 0 | 3e-05 | far above chance |
| H1 | PDCL − ER(w), three weights, 5,000 steps/task | 12 | 10 | 0.9 | 2 | 0 | 2 | 0.233 | at chance level |
| H1 | PDCL − ER(best w) (repeats PDCL − ER(w)) `sel` | 4 | 10 | 0.3 | 2 | 0 | 2 | 0.032 | above chance |
| H1 | Same method, 5,000 − 1,000 steps/task | 20 | 10 | 1.5 | 11 | 0 | 11 | 5e-08 | far above chance |
| H1 | ER w=0.03, 0.3 (E2 runs) − FT (E1 runs), 1,000 steps/task | 4 | 10 | 0.3 | 2 | 1 | 1 | 0.032 | above chance |
| H1 | ER w=1 − FT and PDCL − FT at 1,000 steps/task (same runs as E1) `context` | 8 | 10 | 0.6 | 4 | 1 | 3 | 0.002 | above chance |
| H2 | Balanced FT − FT | 10 | 10 | 0.8 | 8 | 7 | 1 | 5e-08 | far above chance |
| H2 | ER − FT | 10 | 10 | 0.8 | 8 | 7 | 1 | 5e-08 | far above chance |
| H2 | PDCL − FT | 10 | 10 | 0.8 | 6 | 6 | 0 | 3e-05 | far above chance |
| H2 | Balanced FT − ER | 10 | 10 | 0.8 | 8 | 7 | 1 | 5e-08 | far above chance |
| H3 | Init 1 − default PDCL | 12 | 10 | 0.9 | 3 | 1 | 2 | 0.059 | at chance level |
| H3 | Init 1 − ER w=1 | 12 | 10 | 0.9 | 8 | 2 | 6 | 4e-07 | far above chance |
| H3 | Init 1 − FT | 12 | 10 | 0.9 | 8 | 7 | 1 | 4e-07 | far above chance |
| H3 | ER w=1 − PDCL | 12 | 10 | 0.9 | 8 | 6 | 2 | 4e-07 | far above chance |
| H3 | PDCL − FT | 12 | 10 | 0.9 | 7 | 7 | 0 | 9e-06 | far above chance |
| H3 | ER w=1 − FT | 12 | 10 | 0.9 | 10 | 8 | 2 | 4e-10 | far above chance |
| H3 | Rerun check: ER w=1 and PDCL in H3 − same configuration and seeds in F1 (T9) | 24 | 10 | 1.8 | 4 | 1 | 3 | 0.107 | at chance level |
| H3 | Context: F1's oracle − PDCL, ER w=1 − PDCL, oracle − FT (same runs as F1) `context` | 36 | 10 | 2.8 | 16 | 14 | 2 | 2e-09 | far above chance |
| H4 | Selection by duals (our variant) − random (pre-registered) | 16 | 10 | 1.2 | 16 | 0 | 16 | 1e-18 | far above chance |
| H4 | Random-selection arms − FT | 16 | 10 | 1.2 | 11 | 9 | 2 | 2e-09 | far above chance |
| H4 | Dual-selection arms − FT | 16 | 10 | 1.2 | 14 | 4 | 10 | 2e-14 | far above chance |
| R1 | ER − FT, four memory sizes | 12 | 10 | 0.9 | 8 | 6 | 2 | 4e-07 | far above chance |
| R1 | PDCL − FT, four memory sizes | 12 | 10 | 0.9 | 8 | 8 | 0 | 4e-07 | far above chance |
| R1 | PDCL − ER, four memory sizes | 12 | 10 | 0.9 | 7 | 3 | 4 | 9e-06 | far above chance |
| V2 | Selection only (paper's rule) − random (pre-registered) | 16 | 10 | 1.2 | 3 | 1 | 2 | 0.119 | at chance level |
| V2 | PDCL-S − random | 8 | 10 | 0.6 | 3 | 1 | 2 | 0.019 | above chance |
| V2 | PDCL-S − selection only | 8 | 10 | 0.6 | 2 | 2 | 0 | 0.120 | at chance level |
| V2 | Random-selection arms − FT | 16 | 10 | 1.2 | 10 | 8 | 2 | 4e-08 | far above chance |
| V2 | Selection-only arms − FT | 16 | 10 | 1.2 | 12 | 8 | 4 | 6e-11 | far above chance |
| V2 | PDCL-S − FT | 8 | 10 | 0.6 | 6 | 4 | 2 | 5e-06 | far above chance |
| V2 | Rerun check: random arm in V2 − random arm in H4, same seeds | 16 | 10 | 1.2 | 2 | 0 | 2 | 0.349 | at chance level |
| V2 | Context: H4's dual − random (same runs as H4) `context` | 16 | 10 | 1.2 | 16 | 0 | 16 | 1e-18 | far above chance |

## 3a. Default PDCL minus fine-tuning, every setting

PDCL with the published rule (dual variables read the loss of the replayed memory; stored examples chosen at random) against the fine-tuning runs of the same experiment, stream, length and seeds. Settings that only change memory size, allocation alpha, dual step or epsilon count; the oracle, split, init-1, dual-selection and PDCL-S variants do not. Same rule as `results/free_analyses.md`, section C, applied to the per-run tables. The last two columns treat "below fine-tuning" alone: expected = cells × P(t < −2), tail = probability of at least the observed number of negative cells.

| Scope | Cells | Seeds | Expected by chance | Observed real | Positive | Negative | Tail probability | Expected below by chance | Tail, below only |
|---|---|---|---|---|---|---|---|---|---|
| E1 to F3 (the scope of the claim in findings.md, section 3) | 103 | 5/10 | 8.3 | 55 | 53 | 2 | 7e-33 | 4.2 | 0.924 |
| Later: H1, H2, H3, R1, random-storage arms of H4 and V2 | 54 | 10 | 4.1 | 33 | 33 | 0 | 2e-23 | 2.1 | 1 |
| All experiments | 157 | 5/10 | 12.5 | 88 | 86 | 2 | 1e-54 | 6.2 | 0.987 |

By experiment:

| Experiment | Cells | Seeds | Expected by chance | Observed real | Positive | Negative | Tail probability |
|---|---|---|---|---|---|---|---|
| E1 | 11 | 10 | 0.8 | 5 | 4 | 1 | 8e-04 |
| E1 long | 11 | 5 | 1.3 | 8 | 7 | 1 | 4e-06 |
| E2 | 40 | 10 | 3.1 | 10 | 10 | 0 | 7e-04 |
| E3 | 24 | 10 | 1.8 | 19 | 19 | 0 | 2e-17 |
| F1 | 12 | 10 | 0.9 | 8 | 8 | 0 | 4e-07 |
| F3 | 5 | 10 | 0.4 | 5 | 5 | 0 | 3e-06 |
| H1 | 4 | 10 | 0.3 | 3 | 3 | 0 | 0.002 |
| H2 | 10 | 10 | 0.8 | 6 | 6 | 0 | 3e-05 |
| H3 | 12 | 10 | 0.9 | 7 | 7 | 0 | 9e-06 |
| R1 | 12 | 10 | 0.9 | 8 | 8 | 0 | 4e-07 |
| H4 | 8 | 10 | 0.6 | 5 | 5 | 0 | 1e-04 |
| V2 | 8 | 10 | 0.6 | 4 | 4 | 0 | 0.002 |

Cells below fine-tuning by more than two standard errors:

| Cell | Difference | Seeds | mean / SE |
|---|---|---|---|
| E1: skew0.5, PDCL_RS | **-0.17 ± 0.08** | 10 | -2.14 |
| E1 long: skew0.6, PDCL_RS | **-0.57 ± 0.28** | 5 | -2.05 |

All cells:

| Cell | Difference | Seeds | mean / SE |
|---|---|---|---|
| E1: aglen, PDCL_RS | +0.24 ± 0.15 | 10 | +1.53 |
| E1: agrate, PDCL_RS | **+5.65 ± 0.33** | 10 | +17.34 |
| E1: rounds, PDCL_RS | +0.08 ± 0.24 | 10 | +0.34 |
| E1: rounds3210, PDCL_RS | -0.01 ± 0.17 | 10 | -0.08 |
| E1: skew0.5, PDCL_RS | **-0.17 ± 0.08** | 10 | -2.14 |
| E1: skew0.6, PDCL_RS | -0.01 ± 0.15 | 10 | -0.06 |
| E1: skew0.7, PDCL_RS | +0.17 ± 0.17 | 10 | +1.03 |
| E1: skew0.8, PDCL_RS | +0.02 ± 0.45 | 10 | +0.05 |
| E1: skew0.9, PDCL_RS | **+4.07 ± 0.34** | 10 | +11.92 |
| E1: skew0.95, PDCL_RS | **+7.43 ± 0.43** | 10 | +17.19 |
| E1: target, PDCL_RS | **+0.84 ± 0.37** | 10 | +2.29 |
| E1 long: aglen, PDCL_RS | **+1.91 ± 0.75** | 5 | +2.56 |
| E1 long: agrate, PDCL_RS | **+4.56 ± 0.70** | 5 | +6.50 |
| E1 long: rounds, PDCL_RS | +0.76 ± 0.40 | 5 | +1.91 |
| E1 long: rounds3210, PDCL_RS | **+1.55 ± 0.29** | 5 | +5.40 |
| E1 long: skew0.5, PDCL_RS | +0.00 ± 0.26 | 5 | +0.00 |
| E1 long: skew0.6, PDCL_RS | **-0.57 ± 0.28** | 5 | -2.05 |
| E1 long: skew0.7, PDCL_RS | +0.36 ± 0.48 | 5 | +0.75 |
| E1 long: skew0.8, PDCL_RS | **+1.77 ± 0.81** | 5 | +2.19 |
| E1 long: skew0.9, PDCL_RS | **+1.25 ± 0.60** | 5 | +2.08 |
| E1 long: skew0.95, PDCL_RS | **+4.31 ± 0.98** | 5 | +4.41 |
| E1 long: target, PDCL_RS | **+1.74 ± 0.65** | 5 | +2.66 |
| E2: aglen, PDCL_RS | +0.30 ± 0.28 | 10 | +1.07 |
| E2: aglen, PDCL_RS__buf1000 | +0.06 ± 0.24 | 10 | +0.26 |
| E2: aglen, PDCL_RS__buf50 | -0.12 ± 0.23 | 10 | -0.52 |
| E2: aglen, PDCL_RS__dlr0.001 | +0.09 ± 0.18 | 10 | +0.53 |
| E2: aglen, PDCL_RS__dlr0.1 | +0.36 ± 0.27 | 10 | +1.33 |
| E2: aglen, PDCL_RS__es1.0 | +0.04 ± 0.31 | 10 | +0.14 |
| E2: aglen, PDCL_RS__es1.5 | -0.22 ± 0.21 | 10 | -1.07 |
| E2: aglen, PDCL_RS__es2.0 | -0.16 ± 0.17 | 10 | -0.96 |
| E2: rounds, PDCL_RS | +0.30 ± 0.24 | 10 | +1.26 |
| E2: rounds, PDCL_RS__buf1000 | **+1.01 ± 0.33** | 10 | +3.00 |
| E2: rounds, PDCL_RS__buf50 | +0.22 ± 0.21 | 10 | +1.04 |
| E2: rounds, PDCL_RS__dlr0.001 | +0.10 ± 0.22 | 10 | +0.45 |
| E2: rounds, PDCL_RS__dlr0.1 | +0.40 ± 0.28 | 10 | +1.41 |
| E2: rounds, PDCL_RS__es1.0 | +0.24 ± 0.29 | 10 | +0.82 |
| E2: rounds, PDCL_RS__es1.5 | -0.02 ± 0.16 | 10 | -0.10 |
| E2: rounds, PDCL_RS__es2.0 | +0.12 ± 0.18 | 10 | +0.65 |
| E2: skew0.6, PDCL_RS | -0.12 ± 0.13 | 10 | -0.94 |
| E2: skew0.6, PDCL_RS__buf1000 | -0.10 ± 0.20 | 10 | -0.53 |
| E2: skew0.6, PDCL_RS__buf50 | -0.05 ± 0.16 | 10 | -0.33 |
| E2: skew0.6, PDCL_RS__dlr0.001 | -0.08 ± 0.23 | 10 | -0.34 |
| E2: skew0.6, PDCL_RS__dlr0.1 | -0.08 ± 0.23 | 10 | -0.35 |
| E2: skew0.6, PDCL_RS__es1.0 | -0.07 ± 0.19 | 10 | -0.34 |
| E2: skew0.6, PDCL_RS__es1.5 | -0.17 ± 0.11 | 10 | -1.56 |
| E2: skew0.6, PDCL_RS__es2.0 | -0.15 ± 0.13 | 10 | -1.16 |
| E2: skew0.8, PDCL_RS | +0.18 ± 0.50 | 10 | +0.36 |
| E2: skew0.8, PDCL_RS__buf1000 | **+1.69 ± 0.44** | 10 | +3.88 |
| E2: skew0.8, PDCL_RS__buf50 | +0.10 ± 0.13 | 10 | +0.77 |
| E2: skew0.8, PDCL_RS__dlr0.001 | +0.16 ± 0.53 | 10 | +0.30 |
| E2: skew0.8, PDCL_RS__dlr0.1 | +0.29 ± 0.43 | 10 | +0.67 |
| E2: skew0.8, PDCL_RS__es1.0 | -0.08 ± 0.45 | 10 | -0.17 |
| E2: skew0.8, PDCL_RS__es1.5 | +0.38 ± 0.37 | 10 | +1.01 |
| E2: skew0.8, PDCL_RS__es2.0 | +0.18 ± 0.16 | 10 | +1.13 |
| E2: skew0.95, PDCL_RS | **+7.20 ± 0.47** | 10 | +15.29 |
| E2: skew0.95, PDCL_RS__buf1000 | **+14.30 ± 0.40** | 10 | +35.48 |
| E2: skew0.95, PDCL_RS__buf50 | **+3.40 ± 0.44** | 10 | +7.79 |
| E2: skew0.95, PDCL_RS__dlr0.001 | **+8.50 ± 0.56** | 10 | +15.28 |
| E2: skew0.95, PDCL_RS__dlr0.1 | **+7.17 ± 0.61** | 10 | +11.73 |
| E2: skew0.95, PDCL_RS__es1.0 | **+7.73 ± 0.41** | 10 | +18.68 |
| E2: skew0.95, PDCL_RS__es1.5 | **+6.70 ± 0.45** | 10 | +14.82 |
| E2: skew0.95, PDCL_RS__es2.0 | **+5.93 ± 0.59** | 10 | +10.04 |
| F3: drift0.4, PDCL_RS | **+0.64 ± 0.24** | 10 | +2.68 |
| F3: drift0.6, PDCL_RS | **+1.58 ± 0.27** | 10 | +5.86 |
| F3: drift0.8, PDCL_RS | **+2.98 ± 0.50** | 10 | +5.94 |
| F3: skew0.75, PDCL_RS | **+0.89 ± 0.33** | 10 | +2.69 |
| F3: skew0.85, PDCL_RS | **+2.48 ± 0.44** | 10 | +5.68 |
| H1: aglen, PDCL_RS | **+2.32 ± 0.34** | 10 | +6.74 |
| H1: rounds, PDCL_RS | **+0.93 ± 0.35** | 10 | +2.68 |
| H1: rounds3210, PDCL_RS | +0.21 ± 0.31 | 10 | +0.68 |
| H1: target, PDCL_RS | **+2.96 ± 0.47** | 10 | +6.25 |
| H2: aglen, PDCL_RS | +0.05 ± 0.18 | 10 | +0.30 |
| H2: agrate, PDCL_RS | **+5.72 ± 0.30** | 10 | +19.24 |
| H2: drift0.4, PDCL_RS | **+0.58 ± 0.27** | 10 | +2.16 |
| H2: drift0.6, PDCL_RS | **+1.51 ± 0.33** | 10 | +4.57 |
| H2: drift0.8, PDCL_RS | **+2.69 ± 0.57** | 10 | +4.75 |
| H2: rounds, PDCL_RS | +0.19 ± 0.22 | 10 | +0.88 |
| H2: skew0.7, PDCL_RS | +0.30 ± 0.19 | 10 | +1.58 |
| H2: skew0.8, PDCL_RS | +0.17 ± 0.42 | 10 | +0.40 |
| H2: skew0.9, PDCL_RS | **+4.19 ± 0.27** | 10 | +15.62 |
| H2: skew0.95, PDCL_RS | **+7.57 ± 0.41** | 10 | +18.61 |
| E3: agrate, PDCL_RS__a0, memory 40 | **+1.80 ± 0.17** | 10 | +10.31 |
| E3: agrate, PDCL_RS__a0, memory 200 | **+6.11 ± 0.29** | 10 | +21.29 |
| E3: agrate, PDCL_RS__a0.5, memory 40 | **+1.73 ± 0.12** | 10 | +14.38 |
| E3: agrate, PDCL_RS__a0.5, memory 200 | **+5.82 ± 0.42** | 10 | +13.88 |
| E3: agrate, PDCL_RS__a1, memory 40 | **+1.35 ± 0.18** | 10 | +7.71 |
| E3: agrate, PDCL_RS__a1, memory 200 | **+4.28 ± 0.31** | 10 | +13.87 |
| E3: hetero, PDCL_RS__a0, memory 40 | **+0.91 ± 0.23** | 10 | +3.89 |
| E3: hetero, PDCL_RS__a0, memory 200 | **+2.78 ± 0.33** | 10 | +8.41 |
| E3: hetero, PDCL_RS__a0.5, memory 40 | **+0.80 ± 0.21** | 10 | +3.74 |
| E3: hetero, PDCL_RS__a0.5, memory 200 | **+2.93 ± 0.32** | 10 | +9.29 |
| E3: hetero, PDCL_RS__a1, memory 40 | **+0.53 ± 0.26** | 10 | +2.03 |
| E3: hetero, PDCL_RS__a1, memory 200 | **+3.23 ± 0.54** | 10 | +5.99 |
| E3: rounds, PDCL_RS__a0, memory 40 | +0.36 ± 0.19 | 10 | +1.90 |
| E3: rounds, PDCL_RS__a0, memory 200 | **+0.43 ± 0.20** | 10 | +2.12 |
| E3: rounds, PDCL_RS__a0.5, memory 40 | +0.30 ± 0.17 | 10 | +1.74 |
| E3: rounds, PDCL_RS__a0.5, memory 200 | +0.42 ± 0.22 | 10 | +1.88 |
| E3: rounds, PDCL_RS__a1, memory 40 | +0.18 ± 0.19 | 10 | +0.96 |
| E3: rounds, PDCL_RS__a1, memory 200 | +0.31 ± 0.18 | 10 | +1.77 |
| E3: skew:0.9:8, PDCL_RS__a0, memory 40 | **+0.58 ± 0.17** | 10 | +3.40 |
| E3: skew:0.9:8, PDCL_RS__a0, memory 200 | **+2.75 ± 0.27** | 10 | +10.09 |
| E3: skew:0.9:8, PDCL_RS__a0.5, memory 40 | **+0.64 ± 0.28** | 10 | +2.28 |
| E3: skew:0.9:8, PDCL_RS__a0.5, memory 200 | **+3.40 ± 0.31** | 10 | +11.12 |
| E3: skew:0.9:8, PDCL_RS__a1, memory 40 | **+0.85 ± 0.12** | 10 | +7.31 |
| E3: skew:0.9:8, PDCL_RS__a1, memory 200 | **+3.99 ± 0.40** | 10 | +10.07 |
| F1: aglen, memory 200 | +0.13 ± 0.18 | 10 | +0.73 |
| F1: aglen, memory 1000 | **+0.37 ± 0.15** | 10 | +2.37 |
| F1: rounds, memory 200 | +0.33 ± 0.28 | 10 | +1.15 |
| F1: rounds, memory 1000 | **+0.96 ± 0.24** | 10 | +4.07 |
| F1: skew0.7, memory 200 | +0.28 ± 0.20 | 10 | +1.44 |
| F1: skew0.7, memory 1000 | **+1.16 ± 0.30** | 10 | +3.87 |
| F1: skew0.8, memory 200 | -0.01 ± 0.45 | 10 | -0.03 |
| F1: skew0.8, memory 1000 | **+1.57 ± 0.49** | 10 | +3.21 |
| F1: skew0.9, memory 200 | **+4.18 ± 0.31** | 10 | +13.35 |
| F1: skew0.9, memory 1000 | **+9.32 ± 0.58** | 10 | +16.04 |
| F1: skew0.95, memory 200 | **+7.37 ± 0.39** | 10 | +18.72 |
| F1: skew0.95, memory 1000 | **+14.12 ± 0.39** | 10 | +36.18 |
| H3: aglen, memory 200 | +0.22 ± 0.24 | 10 | +0.89 |
| H3: aglen, memory 1000 | +0.36 ± 0.23 | 10 | +1.53 |
| H3: rounds, memory 200 | +0.32 ± 0.21 | 10 | +1.50 |
| H3: rounds, memory 1000 | **+1.15 ± 0.21** | 10 | +5.42 |
| H3: skew0.7, memory 200 | -0.01 ± 0.17 | 10 | -0.06 |
| H3: skew0.7, memory 1000 | **+1.44 ± 0.25** | 10 | +5.72 |
| H3: skew0.8, memory 200 | +0.04 ± 0.49 | 10 | +0.09 |
| H3: skew0.8, memory 1000 | **+1.78 ± 0.43** | 10 | +4.19 |
| H3: skew0.9, memory 200 | **+4.23 ± 0.33** | 10 | +12.97 |
| H3: skew0.9, memory 1000 | **+8.77 ± 0.51** | 10 | +17.22 |
| H3: skew0.95, memory 200 | **+7.83 ± 0.42** | 10 | +18.46 |
| H3: skew0.95, memory 1000 | **+13.86 ± 0.35** | 10 | +39.68 |
| R1: aglen, memory 1000 | +0.12 ± 0.22 | 10 | +0.53 |
| R1: aglen, memory 200 | -0.16 ± 0.22 | 10 | -0.73 |
| R1: aglen, memory 3000 | +0.25 ± 0.18 | 10 | +1.37 |
| R1: aglen, memory full | **+0.49 ± 0.18** | 10 | +2.77 |
| R1: rounds, memory 1000 | **+1.07 ± 0.32** | 10 | +3.30 |
| R1: rounds, memory 200 | **+0.56 ± 0.26** | 10 | +2.12 |
| R1: rounds, memory 3000 | **+1.21 ± 0.37** | 10 | +3.30 |
| R1: rounds, memory full | **+1.98 ± 0.37** | 10 | +5.29 |
| R1: target, memory 1000 | **+1.05 ± 0.33** | 10 | +3.22 |
| R1: target, memory 200 | +0.58 ± 0.45 | 10 | +1.28 |
| R1: target, memory 3000 | **+1.22 ± 0.44** | 10 | +2.81 |
| R1: target, memory full | **+1.56 ± 0.39** | 10 | +3.96 |
| H4: aglen, PDCL_RS__m200_random | +0.23 ± 0.26 | 10 | +0.87 |
| H4: aglen, PDCL_RS__m50_random | -0.36 ± 0.21 | 10 | -1.67 |
| H4: agrate, PDCL_RS__m200_random | **+5.77 ± 0.30** | 10 | +19.29 |
| H4: agrate, PDCL_RS__m50_random | **+1.91 ± 0.19** | 10 | +9.82 |
| H4: rounds, PDCL_RS__m200_random | **+0.56 ± 0.15** | 10 | +3.80 |
| H4: rounds, PDCL_RS__m50_random | +0.29 ± 0.16 | 10 | +1.76 |
| H4: skew0.9, PDCL_RS__m200_random | **+4.28 ± 0.31** | 10 | +13.62 |
| H4: skew0.9, PDCL_RS__m50_random | **+2.50 ± 0.34** | 10 | +7.37 |
| V2: aglen, PDCL_RS__m200_random | +0.28 ± 0.17 | 10 | +1.60 |
| V2: aglen, PDCL_RS__m50_random | -0.30 ± 0.22 | 10 | -1.37 |
| V2: agrate, PDCL_RS__m200_random | **+5.37 ± 0.37** | 10 | +14.42 |
| V2: agrate, PDCL_RS__m50_random | **+1.86 ± 0.22** | 10 | +8.61 |
| V2: rounds, PDCL_RS__m200_random | +0.28 ± 0.21 | 10 | +1.33 |
| V2: rounds, PDCL_RS__m50_random | +0.12 ± 0.17 | 10 | +0.70 |
| V2: skew0.9, PDCL_RS__m200_random | **+4.00 ± 0.26** | 10 | +15.09 |
| V2: skew0.9, PDCL_RS__m50_random | **+2.26 ± 0.29** | 10 | +7.72 |

## 3b. E3, allocation

Allocation: PDCL alpha 0.5 − alpha 0 (pre-registered): 0 of 8 real (0 positive, 0 negative); expected by chance 0.6; tail 1.

| Cell | Difference | Seeds | mean / SE |
|---|---|---|---|
| hetero, memory 40 | -0.10 ± 0.14 | 10 | -0.73 |
| hetero, memory 200 | +0.15 ± 0.11 | 10 | +1.42 |
| skew:0.9:8, memory 40 | +0.06 ± 0.23 | 10 | +0.25 |
| skew:0.9:8, memory 200 | +0.64 ± 0.40 | 10 | +1.63 |
| agrate, memory 40 | -0.07 ± 0.15 | 10 | -0.46 |
| agrate, memory 200 | -0.28 ± 0.28 | 10 | -1.01 |
| rounds, memory 40 | -0.07 ± 0.23 | 10 | -0.29 |
| rounds, memory 200 | -0.01 ± 0.16 | 10 | -0.06 |

Allocation: PDCL alpha 1 − alpha 0: 4 of 8 real (2 positive, 2 negative); expected by chance 0.6; tail 0.002.

| Cell | Difference | Seeds | mean / SE |
|---|---|---|---|
| hetero, memory 40 | -0.37 ± 0.19 | 10 | -1.91 |
| hetero, memory 200 | +0.46 ± 0.28 | 10 | +1.66 |
| skew:0.9:8, memory 40 | **+0.27 ± 0.12** | 10 | +2.27 |
| skew:0.9:8, memory 200 | **+1.24 ± 0.52** | 10 | +2.36 |
| agrate, memory 40 | **-0.45 ± 0.21** | 10 | -2.11 |
| agrate, memory 200 | **-1.82 ± 0.32** | 10 | -5.60 |
| rounds, memory 40 | -0.19 ± 0.17 | 10 | -1.12 |
| rounds, memory 200 | -0.12 ± 0.13 | 10 | -0.88 |

Both allocation families together: 4 of 16 real, expected 1.2, tail 0.030.

## 3c. H4 and V2, selection minus random

H4, Selection by duals (our variant) − random (pre-registered): 16 of 16 real (0 positive, 16 negative); expected by chance 1.2; tail 1e-18.

| Cell | Difference | Seeds | mean / SE |
|---|---|---|---|
| skew0.9, memory 50, PDCL_RS | **-1.57 ± 0.27** | 10 | -5.91 |
| skew0.9, memory 50, ER | **-2.11 ± 0.35** | 10 | -6.10 |
| skew0.9, memory 200, PDCL_RS | **-2.03 ± 0.38** | 10 | -5.35 |
| skew0.9, memory 200, ER | **-2.86 ± 0.40** | 10 | -7.22 |
| agrate, memory 50, PDCL_RS | **-1.75 ± 0.29** | 10 | -6.01 |
| agrate, memory 50, ER | **-6.83 ± 0.59** | 10 | -11.58 |
| agrate, memory 200, PDCL_RS | **-6.19 ± 0.37** | 10 | -16.80 |
| agrate, memory 200, ER | **-12.21 ± 0.50** | 10 | -24.32 |
| aglen, memory 50, PDCL_RS | **-9.48 ± 0.50** | 10 | -18.86 |
| aglen, memory 50, ER | **-11.04 ± 0.62** | 10 | -17.73 |
| aglen, memory 200, PDCL_RS | **-12.82 ± 0.40** | 10 | -32.04 |
| aglen, memory 200, ER | **-15.71 ± 0.33** | 10 | -47.72 |
| rounds, memory 50, PDCL_RS | **-1.70 ± 0.19** | 10 | -8.80 |
| rounds, memory 50, ER | **-4.50 ± 0.38** | 10 | -11.73 |
| rounds, memory 200, PDCL_RS | **-3.58 ± 0.34** | 10 | -10.45 |
| rounds, memory 200, ER | **-6.19 ± 0.42** | 10 | -14.87 |

V2, Selection only (paper's rule) − random (pre-registered): 3 of 16 real (1 positive, 2 negative); expected by chance 1.2; tail 0.119.

| Cell | Difference | Seeds | mean / SE |
|---|---|---|---|
| skew0.9, memory 50, PDCL_RS | -0.24 ± 0.36 | 10 | -0.67 |
| skew0.9, memory 50, ER | -0.14 ± 0.16 | 10 | -0.86 |
| skew0.9, memory 200, PDCL_RS | +0.01 ± 0.33 | 10 | +0.04 |
| skew0.9, memory 200, ER | -0.27 ± 0.29 | 10 | -0.93 |
| agrate, memory 50, PDCL_RS | **+0.45 ± 0.19** | 10 | +2.33 |
| agrate, memory 50, ER | -0.10 ± 0.20 | 10 | -0.50 |
| agrate, memory 200, PDCL_RS | -0.95 ± 0.57 | 10 | -1.66 |
| agrate, memory 200, ER | -0.38 ± 0.41 | 10 | -0.93 |
| aglen, memory 50, PDCL_RS | **-0.68 ± 0.31** | 10 | -2.17 |
| aglen, memory 50, ER | -0.04 ± 0.17 | 10 | -0.26 |
| aglen, memory 200, PDCL_RS | **-2.17 ± 0.22** | 10 | -10.05 |
| aglen, memory 200, ER | -0.53 ± 0.34 | 10 | -1.56 |
| rounds, memory 50, PDCL_RS | -0.06 ± 0.24 | 10 | -0.24 |
| rounds, memory 50, ER | -0.20 ± 0.32 | 10 | -0.63 |
| rounds, memory 200, PDCL_RS | -0.50 ± 0.30 | 10 | -1.70 |
| rounds, memory 200, ER | -0.37 ± 0.24 | 10 | -1.50 |

V2, PDCL-S − random: 3 of 8 real (1 positive, 2 negative); expected by chance 0.6; tail 0.019.

| Cell | Difference | Seeds | mean / SE |
|---|---|---|---|
| skew0.9, memory 50 | +0.43 ± 0.32 | 10 | +1.35 |
| skew0.9, memory 200 | +0.50 ± 0.45 | 10 | +1.11 |
| agrate, memory 50 | **+0.83 ± 0.31** | 10 | +2.65 |
| agrate, memory 200 | +0.58 ± 0.44 | 10 | +1.31 |
| aglen, memory 50 | **-1.42 ± 0.53** | 10 | -2.66 |
| aglen, memory 200 | **-2.08 ± 0.31** | 10 | -6.78 |
| rounds, memory 50 | +0.12 ± 0.20 | 10 | +0.60 |
| rounds, memory 200 | -0.03 ± 0.31 | 10 | -0.11 |

## 4. Counts stated in the reports against the recount

| Count | Stated in | Stated | Recomputed from the CSVs |  |
|---|---|---|---|---|
| PDCL − FT: settings in E1 to F3 | findings.md §3 | 101 | 103 | **differs** |
| PDCL − FT: more than 2 SE below | findings.md §3 | 2 | 2 | agrees |
| PDCL − FT: more than 2 SE above | findings.md §3 | 51 | 53 | **differs** |
| PDCL below FT in H1, H3, R1 | findings.md §3 | 0 | 0 | agrees |
| E3 allocation 0.5 − 0: nulls of 8 | findings.md §3, findings_e3.md | 8 | 8 | agrees |
| H4 dual − random: worse of 16 | findings.md §3 | 16 | 16 | agrees |
| H4 dual − random: range of the loss | findings.md §3 | 1.6 to 15.7 | 1.6 to 15.7 | agrees |
| V2 selection − random: nulls of 16 | findings_v2.md | 13 | 13 | agrees |
| F1 split above default PDCL: cells of 12 | findings.md §4, findings_f1.md | 1 | 1 | agrees |
| F1 split below ER(best w): cells of 12 | findings_f1.md | 11 | 11 | agrees |
| H3 rerun − F1 (ER w=1, PDCL): real of 24 | findings_h3.md | 4 | 4 | agrees |

The two differences have one cause. `results/e1_long_runs.csv` holds 11 streams of long runs; `results/free_analyses.md`, section C (the source of the 101), read the raw run folders when 9 E1-long streams were finished and lists no long `skew:0.9` or `skew:0.95`. In the per-run table these two are skew0.9 **+1.25 ± 0.60** and skew0.95 **+4.31 ± 0.98**, both above fine-tuning. The count below fine-tuning is unchanged.

Scope of the E3 line: "allocation is a null in 8 of 8 cells" holds for the pre-registered alpha 0.5 − alpha 0. The same table of `e3_analysis.py` also tests alpha 1 − alpha 0, where 4 of 8 cells are real, in both directions (section 3b; `findings_e3.md` says so, the five-line summary of `findings.md` does not).

## 5. The registered expectation

"E1, F3, H2, H4 and R1 are far above chance; E3 and the count of 'PDCL below fine-tuning' are at chance."

| Experiment | Real of cells | Expected | Tail | Reading |
|---|---|---|---|---|
| E1 | 58 of 88 | 8.5 | 8e-38 | far above chance |
| E2 | 88 of 190 | 14.5 | 1e-46 | far above chance |
| E3 | 14 of 32 | 2.4 | 3e-08 | far above chance |
| F1 | 104 of 185 | 14.2 | 1e-65 | far above chance |
| F2 | 32 of 60 | 4.6 | 2e-20 | far above chance |
| F3 | 12 of 18 | 1.4 | 5e-10 | far above chance |
| H1 | 30 of 56 | 4.3 | 3e-19 | far above chance |
| H2 | 30 of 40 | 3.1 | 1e-25 | far above chance |
| H3 | 48 of 96 | 7.3 | 4e-28 | far above chance |
| H4 | 41 of 48 | 3.7 | 7e-39 | far above chance |
| R1 | 23 of 36 | 2.8 | 2e-17 | far above chance |
| V2 | 38 of 88 | 6.7 | 9e-20 | far above chance |

E3 allocation (0.5 − 0 and 1 − 0): 4 of 16 real, expected 1.2, tail 0.030. PDCL below fine-tuning, E1 to F3: 2 of 103, expected below by chance 4.2, tail 0.924; all experiments: 2 of 157, expected 6.2, tail 0.987.
