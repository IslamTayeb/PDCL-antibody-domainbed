# S2. Can memory repair the forgetting on the seed-antibody stream?

Design and predictions: `findings.md`, section 0g, item S2, followed without change, with
one exception of place: the registration names GPU 6, the runs were made on GPU 0 (one
process at a time), as instructed for this experiment. How each prediction is read
(point estimates, which arm "ER's loss on the newest task" refers to) was written into
`domainbed/scripts/s2_analysis.py` and committed (`4a9c834`, "prediction readings fixed
before any result is read") while the sweep was still running. Two tables were added to
the script after the results were seen (T9, PDCL against every fixed weight; T20 and T21,
the noise check of section 8); they change no verdict.

Every number is recomputed by `python -m domainbed.scripts.s2_analysis` from the raw runs
(`results/s2_tables.md`, tables T1 to T21; `results/s2_runs.csv`; spec
`results/s2_sweeps.json`; raw logs `results/runs_s2.tar.xz`). "a ± b" is mean ± standard
error over ten seeds; differences are paired by seed; **bold** = beyond two standard
errors ("real"). ER\* = ER at the split-seed best weight (V3's procedure: the weight with
the best mean final accuracy on seeds 0–4 is scored on seeds 5–9 and the reverse).

## 1. What was run

360 runs: stream `seed`, seeds 0 to 9, 1,000 steps per task (4,000 steps).

- Joint training (`ERM`) and fine-tuning (`Finetune`): no memory.
- Memory 200, 1,000 and 3,000: `ER` with replay weight 0.01, 0.03, 0.1, 0.3, 1, 3; default
  `PDCL_RS`; PDCL oracle (`dual_source: val`); PDCL split (`dual_source: split`).
- Full memory (`full_memory`: the memory of an earlier task is its whole training split,
  about 2,110 examples per task): `ER` with the six weights and default `PDCL_RS`.
- **Staging pool, as in R1 and P1:** 1,000 (the default) at memory 200 and 1,000; 3,000 at
  memory 3,000 (`pool_size: 3000`); none at full memory. A memory of 3,000 holds 1,000
  stored examples per earlier task at the end, about 800 of them distinct (T18).

After the sweep, 20 more runs (`results/s2_repeat_sweeps.json`: ER weight 1 and default
PDCL at memory 200, trained alone) were added as a check on run-to-run noise (section 8).
They enter no table other than T20 and T21.

## 2. Main table: final accuracy and forgetting of every arm

Joint training **69.62 ± 0.46**. Fine-tuning **64.90 ± 0.38**; it forgets 9.79 ± 0.53
points. The gap to close is joint − fine-tuning = **+4.72 ± 0.54**.

Final accuracy (%), T1:

| Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|
| ER w=0.01 | 66.19 ± 0.38 | 66.05 ± 0.46 | 65.98 ± 0.42 | 66.23 ± 0.42 |
| ER w=0.03 | 66.30 ± 0.48 | 66.53 ± 0.61 | 66.97 ± 0.47 | 67.11 ± 0.49 |
| ER w=0.1 | 65.73 ± 0.37 | 67.22 ± 0.45 | 67.57 ± 0.43 | 68.17 ± 0.47 |
| ER w=0.3 | 65.48 ± 0.32 | 67.61 ± 0.31 | 68.22 ± 0.27 | 69.35 ± 0.43 |
| ER w=1 | 65.90 ± 0.35 | 67.58 ± 0.35 | 68.17 ± 0.35 | 70.16 ± 0.33 |
| ER w=3 | 65.40 ± 0.41 | 66.72 ± 0.33 | 67.79 ± 0.44 | 69.40 ± 0.43 |
| ER\* | 66.30 ± 0.48 | 67.32 ± 0.38 | 67.86 ± 0.32 | 70.16 ± 0.33 |
| PDCL | 65.93 ± 0.39 | 66.89 ± 0.65 | 67.52 ± 0.50 | 68.91 ± 0.34 |
| PDCL split | 64.78 ± 0.46 | 66.99 ± 0.46 | 68.61 ± 0.40 | — |
| PDCL oracle | 65.38 ± 0.37 | 67.96 ± 0.38 | 68.28 ± 0.40 | — |
| ER\*: w picked on seeds 0–4 / 5–9 (on all ten) | 0.03 / 0.03 (0.03) | 0.3 / 1 (0.3) | 0.3 / 1 (0.3) | 1 / 1 (1) |

Forgetting (points; fine-tuning 9.79 ± 0.53, joint training 0.75 ± 0.33), T2:

| Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|
| ER w=0.01 | 7.98 ± 0.70 | 8.25 ± 0.67 | 8.26 ± 0.56 | 7.82 ± 0.65 |
| ER w=0.03 | 8.02 ± 0.68 | 7.60 ± 0.76 | 7.13 ± 0.60 | 6.63 ± 0.59 |
| ER w=0.1 | 8.14 ± 0.55 | 6.45 ± 0.54 | 5.85 ± 0.54 | 5.22 ± 0.54 |
| ER w=0.3 | 7.90 ± 0.54 | 5.13 ± 0.33 | 4.20 ± 0.36 | 3.25 ± 0.37 |
| ER w=1 | 6.73 ± 0.50 | 3.65 ± 0.22 | 2.78 ± 0.43 | 0.99 ± 0.34 |
| ER w=3 | 6.32 ± 0.44 | 3.10 ± 0.24 | 1.44 ± 0.47 | 0.01 ± 0.53 |
| ER\* | 8.02 ± 0.68 | 4.81 ± 0.38 | 3.84 ± 0.55 | 0.99 ± 0.34 |
| PDCL | 8.39 ± 0.60 | 7.11 ± 0.78 | 6.17 ± 0.61 | 4.28 ± 0.40 |
| PDCL split | 8.73 ± 0.70 | 5.55 ± 0.42 | 4.22 ± 0.35 | — |
| PDCL oracle | 8.09 ± 0.42 | 5.18 ± 0.42 | 4.95 ± 0.50 | — |

## 3. Each method minus fine-tuning

Final accuracy, points, paired (T6):

| Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|
| ER w=0.01 | **+1.29 ± 0.20** | **+1.16 ± 0.17** | **+1.08 ± 0.21** | **+1.33 ± 0.17** |
| ER w=0.03 | **+1.41 ± 0.17** | **+1.63 ± 0.31** | **+2.07 ± 0.29** | **+2.21 ± 0.22** |
| ER w=0.1 | **+0.83 ± 0.34** | **+2.33 ± 0.26** | **+2.67 ± 0.34** | **+3.28 ± 0.35** |
| ER w=0.3 | +0.59 ± 0.32 | **+2.71 ± 0.40** | **+3.32 ± 0.52** | **+4.45 ± 0.45** |
| ER w=1 | **+1.00 ± 0.48** | **+2.68 ± 0.41** | **+3.27 ± 0.58** | **+5.26 ± 0.47** |
| ER w=3 | +0.50 ± 0.51 | **+1.82 ± 0.37** | **+2.89 ± 0.72** | **+4.51 ± 0.55** |
| ER\* | **+1.41 ± 0.17** | **+2.43 ± 0.43** | **+2.96 ± 0.57** | **+5.26 ± 0.47** |
| PDCL | **+1.03 ± 0.10** | **+1.99 ± 0.35** | **+2.62 ± 0.34** | **+4.01 ± 0.25** |
| PDCL split | −0.12 ± 0.58 | **+2.09 ± 0.54** | **+3.71 ± 0.47** | — |
| PDCL oracle | +0.49 ± 0.53 | **+3.07 ± 0.34** | **+3.39 ± 0.39** | — |

- **Memory 200.** The best that replay does is at a *small* weight: 0.03 gives
  +1.41 ± 0.17, 0.01 gives +1.29 ± 0.20; weight 1 (A7's arm) +1.00 ± 0.48 and weight 3
  +0.50 ± 0.51. Both halves of the seeds pick 0.03. Default PDCL +1.03 ± 0.10. Split and
  oracle are nulls (−0.12 ± 0.58, +0.49 ± 0.53).
- **More memory helps every method**, and the best weight moves up with it: 0.03 at 200,
  0.3 or 1 at 1,000 and 3,000, 1 at full. From 200 to full ER\* gains +3.85 ± 0.59, ER
  w=1 +4.26 ± 0.51, PDCL +2.98 ± 0.23 (T10). The step from 3,000 to full is the largest
  (ER\* +2.30 ± 0.30, PDCL +1.39 ± 0.27).
- **A weight of 0.01 is a floor that memory does not move** (+1.1 to +1.3 at every size).
- **At full memory ER w=1 ends above joint training**: joint − ER\* = **−0.54 ± 0.23**
  (T8). Joint training is not an upper bound here; it is the registered reference.

## 4. Share of the joint − fine-tuning gap closed

(method − fine-tuning) / (joint − fine-tuning), ratio of the means, with the 2.5th to
97.5th percentile of 10,000 bootstrap resamples of the ten seeds (T7). 0 = fine-tuning,
1 = joint training.

| Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|
| ER w=0.01 | 0.27 [0.20, 0.39] | 0.24 [0.17, 0.36] | 0.23 [0.15, 0.31] | 0.28 [0.20, 0.40] |
| ER w=0.03 | 0.30 [0.20, 0.43] | 0.35 [0.21, 0.49] | 0.44 [0.33, 0.58] | 0.47 [0.37, 0.60] |
| ER w=0.1 | 0.18 [0.04, 0.32] | 0.49 [0.37, 0.62] | 0.57 [0.46, 0.68] | 0.69 [0.60, 0.82] |
| ER w=0.3 | 0.12 [−0.00, 0.24] | 0.57 [0.48, 0.68] | 0.70 [0.54, 0.86] | 0.94 [0.83, 1.08] |
| ER w=1 | 0.21 [0.01, 0.38] | 0.57 [0.46, 0.70] | 0.69 [0.54, 0.83] | 1.12 [1.03, 1.25] |
| ER w=3 | 0.11 [−0.11, 0.29] | 0.39 [0.29, 0.47] | 0.61 [0.40, 0.80] | 0.95 [0.83, 1.08] |
| **ER\*** | **0.30 [0.20, 0.43]** | **0.51 [0.41, 0.63]** | **0.63 [0.46, 0.78]** | **1.12 [1.03, 1.26]** |
| **PDCL** | **0.22 [0.17, 0.29]** | **0.42 [0.26, 0.60]** | **0.56 [0.44, 0.71]** | **0.85 [0.73, 1.02]** |
| PDCL split | −0.02 [−0.29, 0.18] | 0.44 [0.24, 0.65] | 0.79 [0.70, 0.87] | — |
| PDCL oracle | 0.10 [−0.13, 0.28] | 0.65 [0.53, 0.78] | 0.72 [0.57, 0.91] | — |

At memory 200 nothing closes a third of the gap. From 1,000 on about half is closed, at
3,000 between 56% and 79%, and with the whole of the earlier tasks in memory ER at
weight 1 closes all of it and default PDCL 85%.

## 5. PDCL against ER

Final accuracy, points, paired (T8, T9):

| Difference | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|
| PDCL − ER\* | **−0.37 ± 0.19** | −0.43 ± 0.59 | −0.34 ± 0.58 | **−1.25 ± 0.33** |
| PDCL − ER w=1 | +0.03 ± 0.46 | −0.69 ± 0.61 | −0.65 ± 0.58 | **−1.25 ± 0.33** |
| PDCL split − ER\* | **−1.52 ± 0.66** | −0.33 ± 0.41 | +0.75 ± 0.40 | — |
| PDCL oracle − ER\* | −0.92 ± 0.59 | +0.64 ± 0.36 | +0.42 ± 0.45 | — |
| PDCL oracle − PDCL | −0.55 ± 0.51 | +1.07 ± 0.57 | **+0.76 ± 0.31** | — |
| PDCL split − PDCL | −1.15 ± 0.62 | +0.10 ± 0.69 | **+1.09 ± 0.45** | — |
| Rank of default PDCL among the six ER weights and itself | 3 | 4 | 5 | 4 |

- **Default PDCL is never above ER\*.** The shortfall is real at memory 200 (0.37, small)
  and at full memory (1.25); at 1,000 and 3,000 it is a null of the same sign.
- **Against a fixed grid, untuned PDCL lands in the middle.** It is really above ER at
  weight 0.01 and 0.03 from memory 1,000 on (up to +2.68 ± 0.33 and +1.80 ± 0.27 at full)
  and above weight 0.1 at full (+0.73 ± 0.26); it is within two standard errors of
  weights 0.3 and 3 everywhere, and really below weight 1 at full memory only. At memory
  200 it is really below weight 0.03 (the −0.37 above).
- **Honest constraints help only at large memory, and hurt at 200.** At 3,000 split and
  oracle are really above default PDCL (+1.09 ± 0.45, +0.76 ± 0.31) and split is the best
  finite-memory arm of the experiment (+3.71 ± 0.47 over fine-tuning, 79% of the gap);
  its lead over ER\* (+0.75 ± 0.40) is not beyond two standard errors. At 200 split is
  1.52 ± 0.66 below ER\* (real) and no better than fine-tuning.

## 6. Does replay's lost learning persist at large memory?

Accuracy on the newest task (task 3) minus fine-tuning's (71.94 ± 0.49), T11:

| Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|
| ER w=0.01 | −0.04 ± 0.41 | −0.00 ± 0.33 | −0.00 ± 0.24 | −0.19 ± 0.39 |
| ER w=0.03 | +0.26 ± 0.34 | +0.02 ± 0.29 | +0.32 ± 0.27 | −0.17 ± 0.38 |
| ER w=0.1 | −0.45 ± 0.58 | −0.00 ± 0.40 | −0.26 ± 0.38 | +0.00 ± 0.33 |
| ER w=0.3 | **−0.92 ± 0.44** | **−2.49 ± 0.54** | **−1.94 ± 0.72** | −0.49 ± 0.69 |
| ER w=1 | −1.21 ± 0.68 | **−3.41 ± 0.74** | **−4.65 ± 0.50** | **−2.82 ± 0.62** |
| ER w=3 | **−2.15 ± 0.79** | **−4.95 ± 0.60** | **−6.78 ± 0.86** | **−6.42 ± 0.58** |
| ER\* | +0.26 ± 0.34 | **−3.09 ± 0.78** | **−3.60 ± 0.94** | **−2.82 ± 0.62** |
| PDCL | +0.24 ± 0.37 | −0.04 ± 0.39 | +0.13 ± 0.25 | −0.28 ± 0.32 |
| PDCL split | **−1.90 ± 0.86** | **−3.37 ± 0.83** | −1.51 ± 0.76 | — |
| PDCL oracle | **−2.28 ± 0.80** | **−1.36 ± 0.51** | −0.45 ± 0.40 | — |

Learned accuracy (each task at the end of its own phase) minus fine-tuning's
(72.24 ± 0.38), T12:

| Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|
| ER w=0.01 | −0.07 ± 0.14 | −0.04 ± 0.14 | −0.08 ± 0.11 | −0.16 ± 0.16 |
| ER w=0.03 | +0.04 ± 0.11 | −0.07 ± 0.11 | +0.03 ± 0.09 | −0.19 ± 0.11 |
| ER w=0.1 | **−0.44 ± 0.15** | **−0.28 ± 0.14** | **−0.36 ± 0.12** | **−0.24 ± 0.12** |
| ER w=0.3 | **−0.84 ± 0.19** | **−0.91 ± 0.16** | **−1.04 ± 0.24** | **−0.62 ± 0.19** |
| ER w=1 | **−1.38 ± 0.20** | **−2.20 ± 0.21** | **−2.32 ± 0.18** | **−1.87 ± 0.26** |
| ER w=3 | **−2.12 ± 0.31** | **−3.50 ± 0.25** | **−4.00 ± 0.26** | **−3.90 ± 0.26** |
| ER\* | +0.04 ± 0.11 | **−1.59 ± 0.27** | **−1.76 ± 0.36** | **−1.87 ± 0.26** |
| PDCL | −0.02 ± 0.12 | −0.06 ± 0.17 | −0.11 ± 0.09 | −0.18 ± 0.14 |
| PDCL split | **−0.96 ± 0.27** | **−1.11 ± 0.29** | **−0.61 ± 0.19** | — |
| PDCL oracle | **−0.83 ± 0.22** | **−0.44 ± 0.12** | **−0.26 ± 0.10** | — |

**Yes, it persists, and at weights of 0.3 and above it is larger at memory 1,000 and
3,000 than at 200.** ER at weight 1 loses 1.2 points on the newest task at memory 200
(a null here; −1.90 ± 0.71 in A7), 3.4 at 1,000, 4.7 at 3,000 and still 2.8 with the
whole of the earlier tasks in memory; its learned accuracy is 1.4 to 2.3 points below
fine-tuning at every size. The loss is set by the weight far more than by the memory:
weights up to 0.1 cost nothing measurable on the newest task at any size, weight 3
costs 5 to 7 points from 1,000 on. A large memory does not remove the cost; it raises
what the same weight buys on the earlier tasks (weight 1: +1.74 at 200, +4.71 at 1,000,
+7.96 at full on the mean accuracy of tasks 0 to 2, T14), so the trade turns
favourable. ER\* shows the same thing as a switch: at 200 the chosen weight is 0.03 and
there is no loss on the newest task; from 1,000 on the chosen weight is 0.3 or 1 and
ER\* pays about 3 points on the newest task for 4 to 8 on the earlier ones. From 1,000
to full the newest-task loss of ER w=1 shrinks by 0.58 ± 0.61 (not real, T15).

Default PDCL loses nothing on the newest task and nothing in learned accuracy at any
memory size (all eight entries nulls). Split and oracle do lose (their dual variables
are large, next section), most at memory 200.

## 7. PDCL's dual variables, losses and constraint levels

Means over the checkpoints after each earlier task's phase and over the three earlier
tasks (T16; by task T17). Fine-tuning's validation loss on the earlier tasks is
0.641 ± 0.006.

| Arm | Quantity | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|---|
| Default | dual, mean after the phase | 0.0080 ± 0.0008 | 0.0399 ± 0.0030 | 0.0748 ± 0.0041 | 0.1255 ± 0.0024 |
| | dual, last step | 0.0043 ± 0.0009 | 0.0290 ± 0.0032 | 0.0858 ± 0.0054 | 0.1871 ± 0.0050 |
| | dual, largest at any checkpoint | 0.044 | 0.105 | 0.165 | 0.292 |
| | constraint level ε | 0.512 ± 0.001 | 0.512 ± 0.001 | 0.512 ± 0.001 | 0.513 ± 0.001 |
| | stored-example loss | 0.487 ± 0.003 | 0.501 ± 0.003 | 0.508 ± 0.002 | 0.516 ± 0.002 |
| | validation loss | 0.626 ± 0.005 | 0.605 ± 0.005 | 0.594 ± 0.006 | 0.582 ± 0.004 |
| | stored loss − ε | **−0.019 ± 0.003** | −0.003 ± 0.002 | **+0.005 ± 0.002** | **+0.014 ± 0.001** |
| Oracle | dual, mean after the phase | 0.91 ± 0.09 | 0.180 ± 0.019 | 0.123 ± 0.009 | — |
| | dual, last step | 3.41 ± 0.31 | 0.455 ± 0.050 | 0.243 ± 0.016 | — |
| | constraint level ε (validation) | 0.586 ± 0.005 | 0.582 ± 0.004 | 0.582 ± 0.004 | — |
| | stored-example loss | 0.265 ± 0.006 | 0.448 ± 0.008 | 0.499 ± 0.004 | — |
| | validation loss | 0.761 ± 0.013 | 0.603 ± 0.005 | 0.589 ± 0.005 | — |
| | validation loss − ε | **+0.209 ± 0.015** | **+0.032 ± 0.004** | **+0.017 ± 0.003** | — |
| Split | dual, mean after the phase | 1.25 ± 0.18 | 0.561 ± 0.059 | 0.355 ± 0.023 | — |
| | dual, last step | 4.00 ± 0.42 | 1.72 ± 0.22 | 0.767 ± 0.073 | — |
| | constraint level ε (held-back half) | 0.476 ± 0.009 | 0.497 ± 0.004 | 0.495 ± 0.003 | — |
| | loss on the replayed half | 0.241 ± 0.024 | 0.341 ± 0.013 | 0.428 ± 0.006 | — |
| | loss on the held-back half | 0.681 ± 0.032 | 0.593 ± 0.016 | 0.532 ± 0.005 | — |
| | validation loss | 0.807 ± 0.023 | 0.664 ± 0.011 | 0.598 ± 0.006 | — |
| | held-back loss − ε | **+0.242 ± 0.034** | **+0.117 ± 0.014** | **+0.050 ± 0.005** | — |

- **Default PDCL.** At memory 200 the loss on the stored examples sits below the
  constraint level while the validation loss of the same tasks is 0.14 above the stored
  loss: the constraint is satisfied on the memory and not on the task, the dual
  variables stay at 0.008, and PDCL is replay at a weight of about 0.01 (PDCL +1.03, ER
  w=0.01 +1.29). This is the memorised-constraint pattern of every earlier experiment.
  **With more memory the pattern weakens of itself**: the stored loss rises to and past
  the constraint level (excess −0.019, −0.003, +0.005, +0.014), the dual variables grow
  16-fold (0.008 → 0.126; 0.19 at the last step at full, 0.26 to 0.28 for tasks 1 and
  2), and PDCL moves along the ER weight grid, from the level of weight 0.01 at 200 to
  between weights 0.1 and 0.3 at full (+4.01; ER 0.1: +3.28, ER 0.3: +4.45). But even at
  full memory, where nothing can be memorised away, its weights end 4 to 5 times below
  the best fixed weight of 1, and that is the 1.25 points to ER\*. The constraint level
  (1.1 × the training loss at the end of the phase, 0.51) is a loose target: at full
  memory PDCL's validation loss on the earlier tasks is 0.58, against fine-tuning's 0.64
  and ER w=1's 0.56.
- **Oracle and split at memory 200.** Measured honestly the constraints are badly violated
  (excess +0.21, +0.24), the dual variables climb to 3.4 and 4.0 at the last step (5 to 7
  at the peak), and with that weight on 67 (split: 33) stored examples per task the model
  memorises them (stored loss 0.27 and 0.24) while the validation loss of the earlier
  tasks *rises* to 0.76 and 0.81, above fine-tuning's 0.64. The honest signal is right
  that the task is being forgotten; a memory of 200 gives the model no means to act on
  it. Hence no gain over default PDCL and a loss on the newest task of about 2 points.
- **Oracle and split at 1,000 and 3,000.** The dual variables are smaller (oracle 0.18 and
  0.12 on average, split 0.56 and 0.36) and now pay: validation loss 0.60 to 0.66 at
  1,000 and 0.59 to 0.60 at 3,000. At 3,000 both are really above default PDCL.

## 8. A check on run-to-run noise at memory 200

Four arms were also run in A7 with the same seeds and settings (T20). Joint training and
fine-tuning reproduce exactly. The two memory arms do not, because the draws of replayed
examples depend on which runs share a training batch: ER w=1 65.90 here against 65.65 in
A7 (+0.25 ± 0.22), PDCL 65.93 against 65.49 (**+0.44 ± 0.19**, 2.3 standard errors). A
third run of the same 20 runs, trained alone, falls in between (ER 65.71, PDCL 65.75) and
differs from neither beyond two standard errors. Method minus fine-tuning in the three
replicates (T21): ER w=1 +1.00 ± 0.48, +0.75 ± 0.48, +0.81 ± 0.56; PDCL **+1.03 ± 0.10**,
**+0.59 ± 0.21**, **+0.86 ± 0.16**; mean of the three per seed: ER w=1 +0.86 ± 0.49,
PDCL **+0.83 ± 0.12**. So at memory 200 a single set of ten runs places a method within
a few tenths of a point, i.e. several hundredths of the gap, and the memory-200 numbers
of this file are the most favourable of the three for both methods. This matters for
prediction (a) below and for nothing else.

## 9. Registered predictions

| # | Prediction | Outcome | Numbers |
|---|---|---|---|
| (a) | At memory 200 no method closes more than a quarter of the gap | **failed** | ER at weight 0.03 (also the split-seed choice) closes 0.30 [0.20, 0.43]; ER w=0.01 0.27 [0.20, 0.39]. PDCL 0.22 [0.17, 0.29], oracle 0.10, split −0.02, ER w=1 0.21: below a quarter. |
| (b) | ER\*'s share grows with memory and exceeds one half at full memory | **held** | 0.30, 0.51, 0.63, 1.12 [1.03, 1.26] |
| (c) | Default PDCL is below ER\* from memory 1,000 on, beyond two standard errors at full memory | **held** | −0.43 ± 0.59, −0.34 ± 0.58, **−1.25 ± 0.33** (and **−0.37 ± 0.19** at 200) |
| (d) | At memory 200 the oracle is above default PDCL beyond two standard errors; split is not | **failed** | oracle − PDCL −0.55 ± 0.51: the oracle is not above, its mean is below. Split − PDCL −1.15 ± 0.62 (the second half held: split is not above). |
| (e) | ER's loss on the newest task against fine-tuning persists at memory 1,000 and is smaller at full memory | **held** | ER w=1: −1.21 ± 0.68 (200), **−3.41 ± 0.74** (1,000), **−4.65 ± 0.50** (3,000), **−2.82 ± 0.62** (full) |

Three held, two failed. Qualifications, as plain as the verdicts:

- (a) failed narrowly and only for replay at a small tuned weight: the share is 0.30
  against a bar of 0.25, the interval reaches down to 0.20, and section 8 shows
  run-to-run noise of several hundredths on top. What is solid is that nothing closes a
  third of the gap at memory 200 and that A7's weight of 1 was not the best weight there.
- (c) held as read (negative at all three sizes, real at full). At 1,000 and 3,000 the
  difference is a null.
- (d) failed outright. I expected the pattern of the `skew` streams, where an honest
  constraint lifts PDCL at a small memory. Here the honest constraint does raise the
  dual variables (0.008 → 0.9), and that makes things worse, because a weight of 1 to 5
  on 67 stored examples per task overfits them. The oracle gain appears only at larger
  memory (+1.07 ± 0.57 at 1,000, **+0.76 ± 0.31** at 3,000).
- (e) held as read, with two caveats. "Persists" understates it: the loss at 1,000 and
  3,000 is larger than at 200 (200 → 1,000: **−2.20 ± 0.78**). "Smaller at full" holds
  at the point estimate only (1,000 → full: +0.58 ± 0.61); against 3,000 it is smaller
  by 1.8 points.

## 10. What this says

**Is there a setting in which a memory method repairs most of the forgetting on this
natural stream, and does PDCL have any advantage there?** Yes to the first, and it is a
matter of memory size, not of method. At memory 200 nothing repairs more than about
30% of the gap to joint training, whatever the weight and however the constraints are
measured; a tuned small weight gets +1.4 points of 4.7. At 1,000 about half is repaired
(ER\* 51%, oracle 65%, PDCL 42%), at 3,000 more than half by every method (PDCL 56%,
ER\* 63%, oracle 72%, split 79%), and with the whole of the earlier tasks in memory
replay at weight 1 repairs all of it (112%, 0.5 points above joint training) and default
PDCL 85%. For PDCL the account is mixed and mostly a shortfall. Its default form is never
above replay at the split-seed best weight; the shortfall is small at 200 (0.37 ± 0.19),
a null at 1,000 and 3,000, and 1.25 ± 0.33 points at full memory, where its dual
variables, although they grow 16-fold with memory, stop at a fifth of the best fixed
weight. What it has in exchange is real but modest: it needs no weight (the best replay
weight moves from 0.03 to 1 across the memory sizes, a factor of 30, and PDCL's weights
move the same way of themselves), it is really above replay at the two smallest weights
from 1,000 on while really below a fixed weight only twice (0.03 at memory 200, 1 at
full memory), and it is the only arm that repairs forgetting (up to 4 points) at no
cost on the newest task, where replay at its best weight pays about 3 points from memory
1,000 on. That is safety, not accuracy: the replay arms that pay that cost still end
higher. Honest constraints are no general remedy: at 3,000 the split variant is the best
finite-memory arm (+1.09 ± 0.45 over default PDCL, +0.75 ± 0.40 over ER\*, the latter not
beyond two standard errors), but at 200 it and the oracle are no better than default
PDCL, and split is 1.5 points below replay.

## Five-line summary

1. On `seed`, memory size decides: the share of the 4.7-point gap to joint training closed by replay at the split-seed best weight is 30% at 200, 51% at 1,000, 63% at 3,000 and 112% at full memory; default PDCL 22%, 42%, 56%, 85%.
2. At memory 200 the best replay weight is 0.03 (+1.41 ± 0.17), not 1; nothing closes a third of the gap, and oracle and split constraints do not help (prediction (d) failed; (a) failed narrowly, 0.30 against a bar of 0.25).
3. Default PDCL is never above tuned replay: −0.37 ± 0.19 at 200, nulls at 1,000 and 3,000, −1.25 ± 0.33 at full; its dual variables grow from 0.008 to 0.13 with memory but stay well below the best weight of 1.
4. Replay's lost learning persists at every memory size for weights of 0.3 and above (weight 1: −3.4, −4.7, −2.8 points on the newest task at 1,000, 3,000, full); default PDCL loses nothing there, which is its one advantage besides needing no weight.
5. Honest constraints pay only with a large memory: at 3,000 split is +1.09 ± 0.45 above default PDCL and the best finite arm (79% of the gap), at 200 it is at fine-tuning and 1.5 points below replay.
