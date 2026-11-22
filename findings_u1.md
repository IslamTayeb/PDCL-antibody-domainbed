# U1. Memory methods scored on antibodies the model has never seen

Design and predictions: `findings.md`, section 0i, followed without change, with one
exception of place: the brief named GPU 6 only; while the sweep was being prepared the
coordinator allowed GPU 0 as well, so stream `seed` ran on GPU 6 and stream `seed:random`
on GPU 0, one process on each. How each prediction is read was written into
`domainbed/scripts/u1_analysis.py` and committed (`982f89b`, "prediction readings fixed
before any result is read") before the sweep was started. The script was not changed
after the results were seen.

Every number is recomputed by `python -m domainbed.scripts.u1_analysis` from the raw runs
(`results/u1_tables.md`, tables T1 to T35; `results/u1_runs.csv`; spec
`results/u1_sweeps.json`; raw logs `results/runs_u1.tar.xz`). "a ± b" is mean ± standard
error over ten seeds; differences are paired by seed; **bold** = beyond two standard
errors ("real").

## 1. What was run

360 runs: streams `seed` and `seed:random`, seeds 0 to 9, 1,000 steps per task, all with
M1's split (`unseen_split`): 20% of seed antibodies are held out of all training
(**validation-unseen**), and 20% of the remaining designs of each task are held out
(**validation-seen**).

- Joint training (`ERM`) and fine-tuning (`Finetune`): no memory.
- Memory 200, 1,000, 3,000 and full: `ER` with replay weight 0.03, 0.3 and 1, and default
  `PDCL_RS`. Staging pool as in S2: 1,000 at memory 200 and 1,000; 3,000 at memory 3,000;
  none at full memory (`full_memory`).
- **ER\*** is ER at the split-seed best weight (V3's procedure: the weight with the best
  mean final accuracy on seeds 0–4 is scored on seeds 5–9 and the reverse). The weight is
  chosen twice: on validation-seen, **ER\* (seen)**, which is what a practitioner could do
  and is the arm every verdict uses; and on validation-unseen, **ER\* (unseen)**.

Cross-check (T35): joint training and fine-tuning reproduce M1's runs exactly. The two
memory arms M1 also ran differ from M1 by run-to-run noise of the size S2 measured (up to
0.7 points in a ten-seed mean; they share seeds and settings, only the composition of the
training batch differs).

Weights chosen (seeds 0–4 / seeds 5–9, in brackets the choice on all ten):

| Stream | Chosen on | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|---|
| `seed` | validation-seen | 0.3 / 0.03 (0.03) | 0.3 / 0.3 (0.3) | 0.3 / 1 (0.3) | 0.3 / 0.3 (0.3) |
| `seed` | validation-unseen | 0.03 / 0.03 (0.03) | 0.3 / 0.03 (0.03) | 1 / 0.3 (1) | 1 / 1 (1) |
| `seed:random` | validation-seen | 0.3 / 0.3 (0.3) | 0.3 / 0.3 (0.3) | 1 / 1 (1) | 1 / 1 (1) |
| `seed:random` | validation-unseen | 0.3 / 0.3 (0.3) | 0.3 / 0.3 (0.3) | 1 / 1 (1) | 1 / 1 (1) |

On `seed:random` the two selections pick the same weights, so ER\* (seen) and ER\* (unseen)
are the same runs. On `seed` they differ, most at full memory (0.3 on seen, 1 on unseen).

## 2. The gap to close

| Stream | Scored on | Joint | Fine-tuning | Joint − fine-tuning | Fine-tuning forgets |
|---|---|---|---|---|---|
| `seed` | unseen | 62.52 ± 0.38 | 60.21 ± 0.78 | **+2.30 ± 0.64** | 5.70 ± 0.96 |
| `seed` | seen | 70.59 ± 0.29 | 66.90 ± 0.54 | **+3.70 ± 0.48** | 7.91 ± 0.64 |
| `seed:random` | unseen | 62.07 ± 0.44 | 58.18 ± 0.90 | **+3.88 ± 0.70** | 4.42 ± 0.98 |
| `seed:random` | seen | 70.44 ± 0.29 | 64.88 ± 0.48 | **+5.56 ± 0.50** | 15.56 ± 0.71 |

Every arm is about 8 points lower on unseen antibodies. The gap is real on both sets and
both streams, and smaller on unseen (by 1.39 ± 0.71 on `seed`, not real; by
**1.68 ± 0.62** on `seed:random`). Standard errors are about twice as large on unseen as
on seen, so the unseen comparisons have less power.

## 3. Validation-unseen: final accuracy and each method minus fine-tuning

Final accuracy (%), T3 and T20:

| Stream | Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|---|
| `seed` | ER w=0.03 | 60.56 ± 0.74 | 60.87 ± 0.67 | 60.78 ± 0.57 | 61.08 ± 0.46 |
| `seed` | ER w=0.3 | 60.18 ± 0.66 | 60.79 ± 0.57 | 61.44 ± 0.38 | 61.54 ± 0.43 |
| `seed` | ER w=1 | 60.17 ± 0.79 | 60.38 ± 0.60 | 61.47 ± 0.32 | 62.46 ± 0.28 |
| `seed` | ER\* (seen) | 60.21 ± 0.73 | 60.79 ± 0.57 | 61.49 ± 0.41 | 61.54 ± 0.43 |
| `seed` | ER\* (unseen) | 60.56 ± 0.74 | 60.77 ± 0.66 | 61.43 ± 0.28 | 62.46 ± 0.28 |
| `seed` | PDCL | 60.55 ± 0.79 | 61.18 ± 0.74 | 61.55 ± 0.55 | 61.61 ± 0.55 |
| `seed:random` | ER w=0.03 | 59.13 ± 0.85 | 58.79 ± 0.81 | 59.07 ± 0.85 | 58.79 ± 0.90 |
| `seed:random` | ER w=0.3 | 59.64 ± 0.71 | 60.25 ± 0.44 | 61.27 ± 0.42 | 60.88 ± 0.64 |
| `seed:random` | ER w=1 | 59.51 ± 0.68 | 60.04 ± 0.46 | 61.33 ± 0.48 | 62.09 ± 0.52 |
| `seed:random` | ER\* (seen) = ER\* (unseen) | 59.64 ± 0.71 | 60.25 ± 0.44 | 61.33 ± 0.48 | 62.09 ± 0.52 |
| `seed:random` | PDCL | 58.55 ± 0.93 | 59.14 ± 0.59 | 59.87 ± 0.60 | 61.01 ± 0.72 |

Minus fine-tuning (points, paired), T4 and T21:

| Stream | Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|---|
| `seed` | Joint | **+2.30 ± 0.64** | | | |
| `seed` | ER w=0.03 | +0.35 ± 0.31 | **+0.65 ± 0.29** | +0.57 ± 0.45 | +0.87 ± 0.52 |
| `seed` | ER w=0.3 | −0.03 ± 0.43 | +0.57 ± 0.71 | +1.23 ± 0.70 | +1.33 ± 0.68 |
| `seed` | ER w=1 | −0.05 ± 0.43 | +0.17 ± 0.65 | **+1.26 ± 0.61** | **+2.25 ± 0.65** |
| `seed` | ER\* (seen) | +0.00 ± 0.36 | +0.57 ± 0.71 | **+1.28 ± 0.57** | +1.33 ± 0.68 |
| `seed` | ER\* (unseen) | +0.35 ± 0.31 | +0.56 ± 0.53 | +1.21 ± 0.73 | **+2.25 ± 0.65** |
| `seed` | PDCL | +0.34 ± 0.35 | **+0.96 ± 0.39** | **+1.34 ± 0.34** | **+1.40 ± 0.43** |
| `seed:random` | Joint | **+3.88 ± 0.70** | | | |
| `seed:random` | ER w=0.03 | +0.94 ± 0.48 | +0.61 ± 0.51 | +0.89 ± 0.45 | +0.60 ± 0.44 |
| `seed:random` | ER w=0.3 | **+1.45 ± 0.54** | **+2.07 ± 0.84** | **+3.09 ± 0.65** | **+2.70 ± 0.62** |
| `seed:random` | ER w=1 | **+1.33 ± 0.55** | **+1.85 ± 0.92** | **+3.15 ± 0.76** | **+3.90 ± 0.81** |
| `seed:random` | ER\* (both) | **+1.45 ± 0.54** | **+2.07 ± 0.84** | **+3.15 ± 0.76** | **+3.90 ± 0.81** |
| `seed:random` | PDCL | +0.36 ± 0.53 | +0.96 ± 0.75 | **+1.68 ± 0.78** | **+2.83 ± 0.79** |

## 4. Validation-seen: final accuracy and each method minus fine-tuning

Final accuracy (%), T9 and T26:

| Stream | Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|---|
| `seed` | ER w=0.03 | 67.51 ± 0.45 | 68.14 ± 0.38 | 68.51 ± 0.39 | 68.83 ± 0.33 |
| `seed` | ER w=0.3 | 67.20 ± 0.39 | 69.08 ± 0.40 | 69.51 ± 0.25 | 70.89 ± 0.29 |
| `seed` | ER w=1 | 66.83 ± 0.39 | 68.59 ± 0.49 | 69.35 ± 0.28 | 70.55 ± 0.23 |
| `seed` | ER\* (seen) | 67.20 ± 0.54 | 69.08 ± 0.40 | 69.21 ± 0.19 | 70.89 ± 0.29 |
| `seed` | ER\* (unseen) | 67.51 ± 0.45 | 68.47 ± 0.44 | 69.64 ± 0.31 | 70.55 ± 0.23 |
| `seed` | PDCL | 67.18 ± 0.40 | 68.16 ± 0.44 | 69.45 ± 0.29 | 69.99 ± 0.24 |
| `seed:random` | ER w=0.03 | 66.19 ± 0.38 | 66.34 ± 0.37 | 66.65 ± 0.31 | 66.38 ± 0.34 |
| `seed:random` | ER w=0.3 | 66.37 ± 0.42 | 68.46 ± 0.33 | 69.27 ± 0.38 | 69.97 ± 0.30 |
| `seed:random` | ER w=1 | 66.14 ± 0.49 | 67.98 ± 0.35 | 69.75 ± 0.29 | 70.92 ± 0.31 |
| `seed:random` | ER\* (both) | 66.37 ± 0.42 | 68.46 ± 0.33 | 69.75 ± 0.29 | 70.92 ± 0.31 |
| `seed:random` | PDCL | 65.88 ± 0.49 | 67.19 ± 0.32 | 68.36 ± 0.35 | 70.24 ± 0.35 |

Minus fine-tuning (points, paired), T10 and T27:

| Stream | Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|---|
| `seed` | Joint | **+3.70 ± 0.48** | | | |
| `seed` | ER w=0.03 | +0.62 ± 0.34 | **+1.24 ± 0.34** | **+1.61 ± 0.34** | **+1.93 ± 0.47** |
| `seed` | ER w=0.3 | +0.30 ± 0.47 | **+2.19 ± 0.49** | **+2.61 ± 0.49** | **+3.99 ± 0.54** |
| `seed` | ER w=1 | −0.07 ± 0.57 | **+1.69 ± 0.52** | **+2.45 ± 0.63** | **+3.65 ± 0.50** |
| `seed` | ER\* (seen) | +0.30 ± 0.34 | **+2.19 ± 0.49** | **+2.31 ± 0.51** | **+3.99 ± 0.54** |
| `seed` | ER\* (unseen) | +0.62 ± 0.34 | **+1.57 ± 0.42** | **+2.74 ± 0.61** | **+3.65 ± 0.50** |
| `seed` | PDCL | +0.28 ± 0.31 | **+1.27 ± 0.34** | **+2.55 ± 0.38** | **+3.09 ± 0.48** |
| `seed:random` | Joint | **+5.56 ± 0.50** | | | |
| `seed:random` | ER w=0.03 | **+1.31 ± 0.46** | **+1.46 ± 0.32** | **+1.77 ± 0.31** | **+1.49 ± 0.30** |
| `seed:random` | ER w=0.3 | **+1.49 ± 0.51** | **+3.58 ± 0.45** | **+4.39 ± 0.46** | **+5.09 ± 0.56** |
| `seed:random` | ER w=1 | **+1.26 ± 0.52** | **+3.10 ± 0.45** | **+4.87 ± 0.63** | **+6.04 ± 0.51** |
| `seed:random` | ER\* (both) | **+1.49 ± 0.51** | **+3.58 ± 0.45** | **+4.87 ± 0.63** | **+6.04 ± 0.51** |
| `seed:random` | PDCL | **+1.00 ± 0.46** | **+2.31 ± 0.44** | **+3.48 ± 0.53** | **+5.36 ± 0.53** |

## 5. Share of the joint − fine-tuning gap closed

(method − fine-tuning) / (joint − fine-tuning), with a 95% bootstrap interval over seeds
(T5, T11, T22, T28). 1 = joint training, 0 = fine-tuning.

| Stream | Scored on | Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|---|---|
| `seed` | unseen | ER\* (seen) | +0.00 [−0.36, +0.30] | +0.25 [−0.51, +0.63] | +0.56 [+0.14, +0.80] | +0.58 [+0.03, +0.91] |
| `seed` | unseen | ER\* (unseen) | +0.15 [−0.11, +0.48] | +0.24 [−0.21, +0.52] | +0.53 [−0.11, +0.81] | +0.98 [+0.72, +1.25] |
| `seed` | unseen | PDCL | +0.15 [−0.14, +0.54] | +0.42 [+0.10, +0.90] | +0.58 [+0.41, +0.85] | +0.61 [+0.42, +0.82] |
| `seed` | seen | ER\* (seen) | +0.08 [−0.09, +0.24] | +0.59 [+0.43, +0.72] | +0.63 [+0.45, +0.75] | +1.08 [+0.91, +1.24] |
| `seed` | seen | ER\* (unseen) | +0.17 [+0.00, +0.31] | +0.42 [+0.26, +0.53] | +0.74 [+0.51, +0.95] | +0.99 [+0.84, +1.12] |
| `seed` | seen | PDCL | +0.08 [−0.08, +0.21] | +0.34 [+0.22, +0.47] | +0.69 [+0.55, +0.83] | +0.84 [+0.68, +0.98] |
| `seed:random` | unseen | ER\* (both) | +0.37 [+0.15, +0.56] | +0.53 [+0.15, +0.73] | +0.81 [+0.64, +0.91] | +1.00 [+0.88, +1.10] |
| `seed:random` | unseen | PDCL | +0.09 [−0.21, +0.32] | +0.25 [−0.17, +0.50] | +0.43 [+0.08, +0.66] | +0.73 [+0.45, +0.90] |
| `seed:random` | seen | ER\* (both) | +0.27 [+0.10, +0.41] | +0.64 [+0.52, +0.78] | +0.88 [+0.73, +1.02] | +1.09 [+0.97, +1.23] |
| `seed:random` | seen | PDCL | +0.18 [+0.03, +0.30] | +0.42 [+0.28, +0.53] | +0.63 [+0.48, +0.76] | +0.96 [+0.84, +1.13] |

The share closed on unseen antibodies is close to the share closed on seen ones. For
ER\* (seen), the difference unseen − seen has a bootstrap interval that excludes zero in
one cell of eight (`seed`, full memory: −0.50 [−1.12, −0.13], where the seen-chosen weight
0.3 is not the best weight on unseen; at weight 1 the difference there is
−0.01 [−0.32, +0.25]) (T15, T32). In points, ER\*'s gain is smaller on unseen than on seen
from memory 1,000 on (by 1.0 to 2.7 points, real in four of the six cells), because the gap
itself is smaller.

## 6. PDCL minus ER at the best weight

Final accuracy, points, paired (T6, T12, T23, T29):

| Stream | Scored on | Difference | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|---|---|
| `seed` | unseen | PDCL − ER\* (seen) | +0.33 ± 0.22 | +0.39 ± 0.64 | +0.06 ± 0.31 | +0.07 ± 0.44 |
| `seed` | unseen | PDCL − ER\* (unseen) | −0.01 ± 0.11 | +0.41 ± 0.45 | +0.13 ± 0.51 | **−0.86 ± 0.37** |
| `seed` | unseen | PDCL − ER w=1 | +0.38 ± 0.33 | +0.80 ± 0.54 | +0.08 ± 0.38 | **−0.86 ± 0.37** |
| `seed` | seen | PDCL − ER\* (seen) | −0.01 ± 0.27 | **−0.92 ± 0.32** | +0.23 ± 0.29 | **−0.90 ± 0.28** |
| `seed` | seen | PDCL − ER\* (unseen) | −0.33 ± 0.18 | −0.30 ± 0.30 | −0.20 ± 0.37 | **−0.56 ± 0.19** |
| `seed:random` | unseen | PDCL − ER\* (both) | **−1.09 ± 0.40** | **−1.11 ± 0.36** | **−1.47 ± 0.37** | **−1.08 ± 0.45** |
| `seed:random` | seen | PDCL − ER\* (both) | −0.49 ± 0.35 | **−1.27 ± 0.12** | **−1.39 ± 0.32** | **−0.68 ± 0.28** |

On `seed`, scored on unseen antibodies, PDCL ties ER at the weight a practitioner would
choose at every memory size; it is behind only weight 1 (the weight chosen on unseen
antibodies) at full memory. On `seed:random` PDCL is behind tuned replay by 1.1 to 1.5
points at every memory size on unseen antibodies, including memory 200. Against single
fixed weights on unseen antibodies (T6, T23): PDCL is ahead of weight 0.03 at some larger
memories (`seed` at 3,000, `seed:random` at full) and on `seed:random` is never ahead of
weight 0.3 or 1.

## 7. Accuracy on the newest task against fine-tuning

Task 3 at the last step, method − fine-tuning (points, paired; T7, T13, T24, T30):

| Stream | Scored on | Method | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|---|---|
| `seed` | unseen | PDCL | −0.05 ± 0.32 | +0.02 ± 0.48 | +0.29 ± 0.54 | −0.19 ± 0.63 |
| `seed` | unseen | ER w=1 | −0.48 ± 1.14 | −1.62 ± 0.96 | **−2.43 ± 0.75** | −1.55 ± 1.01 |
| `seed` | seen | PDCL | −0.40 ± 0.51 | −0.24 ± 0.58 | −0.40 ± 0.46 | −1.11 ± 0.73 |
| `seed` | seen | ER w=1 | **−2.95 ± 0.94** | **−3.03 ± 0.87** | **−4.11 ± 0.73** | **−3.76 ± 0.70** |
| `seed:random` | unseen | PDCL | **+1.60 ± 0.74** | +1.50 ± 1.09 | +1.56 ± 1.50 | +1.26 ± 1.91 |
| `seed:random` | unseen | ER w=1 | +0.67 ± 1.55 | +1.22 ± 1.79 | +1.74 ± 2.18 | +1.60 ± 2.18 |
| `seed:random` | seen | PDCL | **−0.67 ± 0.33** | −0.53 ± 0.33 | **−1.72 ± 0.36** | **−2.01 ± 0.45** |
| `seed:random` | seen | ER w=1 | **−3.71 ± 0.38** | **−5.43 ± 0.29** | **−5.44 ± 0.61** | **−5.63 ± 0.53** |

Replay's cost on the newest task is a cost on validation-seen: designs of antibodies the
newest task has just trained on. It is real there for ER at weight 1 at every memory size
on both streams (joint training shows the same: −3.22 ± 0.44 and −6.08 ± 0.66). On unseen
antibodies of the newest task it is real in one cell of eight (`seed`, memory 3,000) and
has the opposite sign, not real, on `seed:random`. PDCL's cost on validation-seen is well
under half of ER's, but it is real in three of four cells on `seed:random`.

## 8. PDCL's duals

Means over the checkpoints after each earlier task's phase and over the three earlier
tasks (T17, T34):

| Stream | Quantity | 200 | 1,000 | 3,000 | full |
|---|---|---|---|---|---|
| `seed` | dual, mean after the phase | 0.0131 ± 0.0014 | 0.0516 ± 0.0045 | 0.0923 ± 0.0057 | 0.1446 ± 0.0062 |
| `seed` | dual, last step | 0.0061 ± 0.0009 | 0.0278 ± 0.0016 | 0.0950 ± 0.0078 | 0.1926 ± 0.0079 |
| `seed` | dual, largest at any checkpoint | 0.0637 ± 0.0076 | 0.1316 ± 0.0112 | 0.1962 ± 0.0116 | 0.2983 ± 0.0097 |
| `seed` | constraint level ε | 0.479 ± 0.002 | 0.479 ± 0.002 | 0.480 ± 0.002 | 0.480 ± 0.002 |
| `seed` | stored loss − ε | **−0.015 ± 0.004** | **−0.005 ± 0.002** | +0.002 ± 0.002 | **+0.011 ± 0.001** |
| `seed` | validation-seen loss, earlier tasks | 0.639 ± 0.008 | 0.612 ± 0.006 | 0.595 ± 0.005 | 0.583 ± 0.004 |
| `seed` | validation-unseen loss, earlier tasks | 0.795 ± 0.012 | 0.778 ± 0.012 | 0.774 ± 0.012 | 0.762 ± 0.012 |
| `seed:random` | dual, mean after the phase | 0.0560 ± 0.0027 | 0.1587 ± 0.0077 | 0.2606 ± 0.0046 | 0.3848 ± 0.0074 |
| `seed:random` | dual, last step | 0.0189 ± 0.0023 | 0.0662 ± 0.0042 | 0.1754 ± 0.0067 | 0.3767 ± 0.0134 |
| `seed:random` | dual, largest at any checkpoint | 0.2069 ± 0.0228 | 0.3529 ± 0.0271 | 0.4496 ± 0.0203 | 0.5803 ± 0.0144 |
| `seed:random` | constraint level ε | 0.403 ± 0.004 | 0.413 ± 0.004 | 0.419 ± 0.004 | 0.428 ± 0.004 |
| `seed:random` | stored loss − ε | **−0.007 ± 0.002** | +0.000 ± 0.002 | **+0.008 ± 0.001** | **+0.020 ± 0.001** |
| `seed:random` | validation-seen loss, earlier tasks | 0.699 ± 0.009 | 0.639 ± 0.006 | 0.600 ± 0.005 | 0.572 ± 0.005 |
| `seed:random` | validation-unseen loss, earlier tasks | 0.825 ± 0.023 | 0.800 ± 0.017 | 0.758 ± 0.013 | 0.737 ± 0.014 |

The duals are nonzero at the last step in every run and grow with memory, but stay well
below ER's weight of 1: at full memory about 0.14 on `seed` and 0.38 on `seed:random`. The
constraint is met on the stored examples (stored loss within 0.02 of ε everywhere), while
the loss on unseen antibodies of the same tasks is 0.28 to 0.42 above ε. PDCL's weight is
set by a loss it can hold down on the memory; nothing in it sees how far the validation
loss, seen or unseen, sits above the constraint. This is a description of the logged
quantities; U1 has no arm that tests whether a larger dual would close PDCL's deficit on
`seed:random`, where weight 1 is the best fixed weight at large memory.

## 9. Registered predictions

| # | Prediction | Outcome | Numbers |
|---|---|---|---|
| (a) | On validation-unseen, ER at the best weight has no real gain over fine-tuning at memory 200 on either stream | **failed** | `seed`: +0.00 ± 0.36 (no gain, as predicted). `seed:random`: **+1.45 ± 0.54**, a real gain. |
| (b) | The gain on validation-unseen grows with memory and at full memory closes at least half of the gap on `seed:random` | **held** | `seed:random`: +1.45, +2.07, +3.15, +3.90; share at full +1.00 [+0.88, +1.10]; full − 200 **+2.45 ± 0.62**. `seed` (no prediction): +0.00, +0.57, +1.28, +1.33; share at full +0.58 [+0.03, +0.91] at the seen-chosen weight, +0.98 [+0.72, +1.25] at weight 1. |
| (c) | At every memory size the share of the gap closed is smaller on validation-unseen than on validation-seen | **failed** | Smaller in 7 of 8 cells at the point estimate; larger on `seed:random` at memory 200 (0.37 against 0.27). The difference is distinguishable from zero in one cell only (`seed`, full). The shares are about equal, not systematically smaller. |
| (d) | On validation-unseen, PDCL − ER at the best weight is within two standard errors of zero at memory 200 to 3,000 and negative beyond two standard errors at full memory on `seed:random` | **failed** (under either reading fixed in the script) | `seed:random`: **−1.09 ± 0.40**, **−1.11 ± 0.36**, **−1.47 ± 0.37**, **−1.08 ± 0.45**: real at full as predicted, but also real at 200 to 3,000. `seed`: +0.33 ± 0.22, +0.39 ± 0.64, +0.06 ± 0.31, +0.07 ± 0.44, all nulls. |
| (e) | PDCL does not lose accuracy on the newest task on either validation set at any memory size, and ER at weight 1 does from memory 1,000 on | **failed** (both parts) | PDCL: no real loss in 13 of 16 cells; real losses on `seed:random`, validation-seen, at 200 (**−0.67 ± 0.33**), 3,000 (**−1.72 ± 0.36**) and full (**−2.01 ± 0.45**). ER w=1: real loss in 7 of 12 cells: all 6 on validation-seen, 1 of 6 on validation-unseen. |

One prediction of five held. (a) and (d) fail because on `seed:random` replay does more,
and PDCL less, than predicted; (c) fails because the repair carries over to unseen
antibodies in about the same proportion; (e) fails because PDCL does lose on the newest
task on validation-seen on `seed:random`, and because replay's newest-task cost does not
appear on unseen antibodies.

Limits. Validation-unseen sets are small (about 500 designs per task) and the standard
errors on unseen are about twice those on seen; several nulls on `seed` have point
estimates near +0.6 with standard errors of 0.7. Three replay weights were run, not S2's
six. On `seed` at full memory the weight chosen on validation-seen (0.3) is not the best on
unseen (1), a difference of 0.9 points in the same runs. Run-to-run noise between identical
settings is up to 0.7 points in a ten-seed mean (T35). With 16 and 12 cells, prediction (e)
could fail in a cell by chance; here it fails in three and five.

## 10. Answer

Scored on antibodies the model has never seen, memory does repair the seed-antibody
streams, in about the same proportion as on seen antibodies, and fully only with a large
memory. With every earlier training example kept, ER at weight 1 reaches joint training on
both streams (62.46 against 62.52 on `seed`, 62.09 against 62.07 on `seed:random`; share
closed 0.98 and 1.00); at memory 200 no method has a real gain on `seed`, while on
`seed:random` tuned replay already closes about a third of the gap (**+1.45 ± 0.54**), which
I predicted it would not. PDCL also repairs: its gain over fine-tuning on unseen antibodies
is real from memory 1,000 on `seed` (up to **+1.40 ± 0.43**, 61% of the gap) and from memory
3,000 on `seed:random` (up to **+2.83 ± 0.79**, 73%). Against tuned replay its standing
depends on the stream. On `seed` it keeps it: PDCL ties ER at the weight chosen on
validation-seen at every memory size, with no weight to tune, and is behind only weight 1 at
full memory (**−0.86 ± 0.37**). On `seed:random` it loses it: PDCL is 1.1 to 1.5 points
behind tuned replay at every memory size, not only at full memory as predicted from S2,
while its duals average 0.06 to 0.38 where the best fixed weights are 0.3 and 1. The
advantage PDCL was credited with, sparing the newest task, is mostly a property of
validation-seen: on unseen antibodies of the newest task ER at weight 1 has a real cost in
one cell of eight, so there is little there for PDCL to spare.
