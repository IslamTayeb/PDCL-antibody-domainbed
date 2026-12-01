# T2. Constraints measured off the memory on a long stream

Branch `t2-heldout-long-stream`. Design: `findings.md`, section 0l, followed without
change. 180 runs under `outputs/t2` (specs `results/t2_sweeps.json` and the three
disjoint per-GPU files `results/t2_sweeps_gpu{0,5,6}.json`, raw logs in
`results/runs_t2.tar.xz`), all finished (180 `done` markers, 180 run directories, no
stale `claimed` markers). Trainer `domainbed/scripts/train_batched.py`, GPUs 0, 5 and
6, one process per GPU, disjoint seed groups (0-3, 4-6, 7-9). Every number below is
written by `python -m domainbed.scripts.t2_analysis outputs/t2 results/t2_runs.csv
results/t2_tables.md` from the raw runs; the full tables are `results/t2_tables.md`
and the per-run rows `results/t2_runs.csv`.

**Every `±` in this file is two standard errors**, of a mean or of a paired
difference, and `*` marks a difference beyond two standard errors ("real"). All
differences are paired by run seed; differences across T use the same seed on the two
streams.

## The design, as registered

Streams `seed:random:4` and `seed:random:16` (T1's streams: whole seed antibodies
dealt to T tasks at random, the order fixed by seed 0 and the same for every T;
`seed:random:4` is asserted identical to `seed:random`). 1,000 steps per task, so a
T-task stream trains for T x 1,000 steps. Memory 200 and 1,000. Seeds 0-9. `envs:
[-1]` (the whole stream, no held-out task). Default hyperparameters, as T1 used them
(including `pool_size` 1,000, so memory 1,000 is filled from a pool of 1,000, as in
F1 and P1 at that size). Arms:

* `Finetune` - the stream, no memory (one set of ten runs per T, shared by the two
  memory columns);
* `ER`, replay weight 1;
* `PDCL_RS` at the default, `dual_source: memory`: an earlier task's constraint is
  measured on the stored examples it replays;
* `PDCL_RS` with `dual_source: split`: two disjoint memories of half the size, one
  replayed and one only measured on; the task's constraint level is set on the half
  measured on. The honest variant of F1 and P1;
* `PDCL_RS` with `dual_source: val`: the constraints are measured on the task's
  validation examples. An oracle, not a method.

How each of predictions (a)-(e) is read was fixed in the docstring of
`domainbed/scripts/t2_analysis.py` and committed (50dd4d3) before any T2 run
finished. No prediction was added or changed after a number was seen.

## Answer

**(c) and (d) both fail.** Holding the measured examples out of the gradient does not
beat default PDCL at sixteen tasks (-0.09 ± 0.82 at memory 200, a null) and closes
none of PDCL's deficit against replay. By the registration's own clause, PDCL's
failure to beat replay on a long stream is therefore **not** caused by its
constraints being measured on memorised data, and this study has no account of it.

The reason the remedy fails is visible, and it is not that the mechanism stays
asleep. (b) held by three orders of magnitude: split's duals at T = 16 are 101
against the default's 0.009 at memory 200. (a) failed in the way that explains the
rest: split's constraint level is set on the half it holds back, and those examples
were trained on during the task's own phase, so at T = 16 they are as cheap as the
replayed ones - split's epsilon falls from T = 4 to T = 16 by 109% (memory 200) and
88% (memory 1,000) of the default's fall, where under 50% was predicted. Only the
oracle, measuring on data never trained on, has an epsilon that goes the other way
(0.58 to 1.03 at memory 200). And the oracle does gain at T = 16 (+1.26 ± 0.65 over
default PDCL at memory 200, real, growing from +0.00 ± 0.73 at T = 4), so honest
measurement is worth something on a long stream - but even the oracle does not beat
plain replay there (+0.62 ± 0.90 and +0.15 ± 0.98, both nulls), which is why no
amount of fixing the measurement closes the gap the prediction was about. (e) held:
the oracle is nowhere below split, and neither is below fine-tuning in any of the
four cells.

## Main tables

### Final accuracy, forgetting and learned accuracy of every arm (%)

| T | memory | arm | final accuracy | forgetting | learned accuracy |
|---|---|---|---|---|---|
| 4 | - | fine-tuning | 64.78 ± 0.86 | 14.44 ± 1.19 | 75.61 ± 0.63 |
| 4 | 200 | ER (weight 1) | 65.68 ± 0.70 | 10.65 ± 1.14 | 73.66 ± 0.52 |
| 4 | 200 | PDCL (default) | 65.47 ± 0.72 | 13.25 ± 0.97 | 75.41 ± 0.54 |
| 4 | 200 | PDCL split | 64.73 ± 0.52 | 11.68 ± 0.80 | 73.49 ± 0.51 |
| 4 | 200 | PDCL oracle | 65.47 ± 0.69 | 10.53 ± 1.13 | 73.37 ± 0.47 |
| 4 | 1000 | ER (weight 1) | 67.27 ± 0.65 | 6.59 ± 1.27 | 72.21 ± 0.92 |
| 4 | 1000 | PDCL (default) | 66.68 ± 0.68 | 10.95 ± 1.29 | 74.89 ± 0.59 |
| 4 | 1000 | PDCL split | 66.55 ± 0.66 | 7.87 ± 0.95 | 72.45 ± 0.59 |
| 4 | 1000 | PDCL oracle | 67.41 ± 0.56 | 7.15 ± 0.74 | 72.77 ± 0.80 |
| 16 | - | fine-tuning | 62.42 ± 0.36 | 18.16 ± 0.66 | 79.26 ± 0.51 |
| 16 | 200 | ER (weight 1) | 63.43 ± 0.79 | 14.17 ± 0.93 | 76.41 ± 0.54 |
| 16 | 200 | PDCL (default) | 62.78 ± 0.48 | 16.34 ± 0.84 | 77.88 ± 0.41 |
| 16 | 200 | PDCL split | 62.69 ± 0.55 | 15.22 ± 0.74 | 76.66 ± 0.56 |
| 16 | 200 | PDCL oracle | 64.04 ± 0.46 | 13.04 ± 0.46 | 75.89 ± 0.55 |
| 16 | 1000 | ER (weight 1) | 65.42 ± 0.83 | 9.56 ± 0.70 | 73.69 ± 0.50 |
| 16 | 1000 | PDCL (default) | 64.47 ± 0.66 | 13.18 ± 0.74 | 76.20 ± 0.47 |
| 16 | 1000 | PDCL split | 64.90 ± 0.45 | 9.95 ± 0.62 | 73.61 ± 0.60 |
| 16 | 1000 | PDCL oracle | 65.57 ± 0.66 | 8.20 ± 0.75 | 72.64 ± 0.53 |

T = 4 reproduces T1 as it must: fine-tuning 64.78 against T1's 64.67, ER at memory
200 65.68 against 65.71, default PDCL 65.47 against 65.31; at T = 16 fine-tuning
62.42 against 62.45. As P1 noted, runs are not reproducible to the digit across batch
compositions, so small shifts against T1 are expected and present.

### Paired differences in final accuracy

| memory | difference | T = 4 | T = 16 |
|---|---|---|---|
| 200 | PDCL default - fine-tuning | +0.69 ± 0.41 * | +0.36 ± 0.67 |
| 200 | split - fine-tuning | -0.05 ± 0.72 | +0.27 ± 0.40 |
| 200 | oracle - fine-tuning | +0.69 ± 0.99 | +1.62 ± 0.68 * |
| 200 | ER - fine-tuning | +0.89 ± 0.69 * | +1.01 ± 0.86 * |
| 200 | split - PDCL default | -0.74 ± 0.62 * | -0.09 ± 0.82 |
| 200 | oracle - PDCL default | +0.00 ± 0.73 | +1.26 ± 0.65 * |
| 200 | oracle - split | +0.74 ± 0.78 | +1.36 ± 0.69 * |
| 200 | PDCL default - ER | -0.21 ± 0.45 | -0.65 ± 0.64 * |
| 200 | split - ER | -0.95 ± 0.63 * | -0.74 ± 0.96 |
| 200 | oracle - ER | -0.21 ± 0.56 | +0.62 ± 0.90 |
| 1000 | PDCL default - fine-tuning | +1.89 ± 0.50 * | +2.05 ± 0.81 * |
| 1000 | split - fine-tuning | +1.76 ± 0.72 * | +2.48 ± 0.51 * |
| 1000 | oracle - fine-tuning | +2.62 ± 0.84 * | +3.15 ± 0.61 * |
| 1000 | ER - fine-tuning | +2.49 ± 1.06 * | +3.00 ± 0.86 * |
| 1000 | split - PDCL default | -0.13 ± 0.70 | +0.43 ± 0.67 |
| 1000 | oracle - PDCL default | +0.73 ± 0.89 | +1.10 ± 0.89 * |
| 1000 | oracle - split | +0.86 ± 0.55 * | +0.67 ± 0.64 * |
| 1000 | PDCL default - ER | -0.60 ± 0.99 | -0.95 ± 1.07 |
| 1000 | split - ER | -0.73 ± 0.66 * | -0.52 ± 0.84 |
| 1000 | oracle - ER | +0.14 ± 0.54 | +0.15 ± 0.98 |

The same differences in forgetting (negative = forgets less) are in
`results/t2_tables.md`. Their shape is the one this study keeps meeting: both honest
arms buy retention and pay for it on the current task. At T = 16, memory 1,000, split
forgets 3.23 ± 0.75 points less than default PDCL and the oracle 4.98 ± 0.93 less,
while their learned accuracy drops from 76.20 to 73.61 and 72.64. Split's retention
reaches plain replay's (split - ER in forgetting: +0.40 ± 0.92, a null, against
default PDCL's +3.62 ± 1.16), and still does not convert into final accuracy.

### Dual variables, constraint levels and the three losses

Last step, averaged over the earlier tasks. "measured" is the examples the
constraints are measured on: the replayed memory for the default, the held-back half
for split, the validation split for the oracle.

| T | memory | arm | dual | epsilon | loss on replayed | loss on measured | measured - epsilon | validation loss | largest dual's share (uniform) | replayed per task | measured per task |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 200 | ER | 0.000 | 0.444 | 0.018 | - | - | 0.943 | - | 66.7 | all |
| 4 | 200 | PDCL default | 0.020 | 0.444 | 0.437 | 0.437 | -0.006 | 0.778 | 0.573 (0.333) | 66.7 | 66.7 |
| 4 | 200 | PDCL split | 5.899 | 0.463 | 0.024 | 0.949 | +0.486 | 1.018 | 0.563 (0.333) | 33.3 | 33.3 |
| 4 | 200 | PDCL oracle | 4.194 | 0.583 | 0.014 | 1.019 | +0.436 | 1.019 | 0.502 (0.333) | 66.7 | all |
| 4 | 1000 | ER | 0.000 | 0.474 | 0.089 | - | - | 0.782 | - | 333.3 | all |
| 4 | 1000 | PDCL default | 0.076 | 0.450 | 0.434 | 0.434 | -0.017 | 0.694 | 0.428 (0.333) | 333.3 | 333.3 |
| 4 | 1000 | PDCL split | 3.354 | 0.468 | 0.036 | 0.830 | +0.362 | 0.913 | 0.538 (0.333) | 166.7 | 166.7 |
| 4 | 1000 | PDCL oracle | 1.624 | 0.562 | 0.130 | 0.758 | +0.196 | 0.758 | 0.466 (0.333) | 333.3 | all |
| 16 | 200 | ER | 0.000 | 0.062 | 0.000 | - | - | 1.995 | - | 13.3 | all |
| 16 | 200 | PDCL default | 0.009 | 0.072 | 0.048 | 0.048 | -0.023 | 1.755 | 0.606 (0.067) | 13.3 | 13.3 |
| 16 | 200 | PDCL split | 101.276 | 0.056 | 0.000 | 1.934 | +1.878 | 2.271 | 0.163 (0.067) | 6.7 | 6.7 |
| 16 | 200 | PDCL oracle | 74.067 | 1.026 | 0.002 | 2.253 | +1.227 | 2.253 | 0.166 (0.067) | 13.3 | all |
| 16 | 1000 | ER | 0.000 | 0.067 | 0.001 | - | - | 1.953 | - | 66.7 | all |
| 16 | 1000 | PDCL default | 0.066 | 0.070 | 0.062 | 0.062 | -0.008 | 1.635 | 0.285 (0.067) | 66.7 | 66.7 |
| 16 | 1000 | PDCL split | 80.162 | 0.133 | 0.000 | 1.460 | +1.327 | 2.138 | 0.155 (0.067) | 33.3 | 33.3 |
| 16 | 1000 | PDCL oracle | 53.213 | 1.263 | 0.035 | 2.033 | +0.770 | 2.033 | 0.187 (0.067) | 66.7 | all |

This is the mechanism in one table.

* **Default PDCL sees nothing.** Its measured loss is below its epsilon in all four
  cells (-0.006 to -0.023), so the constraints read as satisfied and the duals stay at
  0.009 to 0.076, while the validation loss of the same tasks is 0.69 to 1.76. At
  T = 16, memory 200, it measures 0.048 on thirteen memorised examples per task
  against a true 1.755. T1's picture, confirmed.
* **Split sees a violation, and an inflated one.** Its level is set on the held-back
  half at the task boundary, when those examples have just been trained on: epsilon is
  0.463 at T = 4 and only 0.056 at T = 16, *below* the default's 0.072, because at
  memory 200 and sixteen tasks the held-back half is 6.7 examples. Afterwards their
  loss rises to 1.934, so measured - epsilon is +1.878 and the duals run to 101. This
  is P1's reading ("it measures the change, not the level") at its extreme: with 6.7
  held-back examples per task the level is useless while the change is real.
* **The oracle sees the right thing.** Its epsilon rises with T (0.583 to 1.026 at
  memory 200; 0.562 to 1.263 at memory 1,000) because the validation loss at the
  boundary rises with T, and its violation is a third smaller than split's.
* **Allocation.** Both honest arms allocate much more evenly at T = 16 (largest dual's
  share 0.16 against the default's 0.61 at memory 200, uniform 0.067), so the
  lopsided allocation T1 saw was an artefact of near-zero duals, not a signal.

## The registered predictions

**(a) FAILED,** at both memory sizes, and not for want of a fall. The default's
epsilon falls from T = 4 to T = 16 by +0.372 ± 0.004 at memory 200 (0.444 to 0.072)
and +0.381 ± 0.004 at memory 1,000, and its loss on the stored examples by
+0.389 ± 0.008 and +0.372 ± 0.009, all real - T1's finding, reproduced. But the split
variant's epsilon falls just as far: +0.407 ± 0.036 at memory 200, **109%** of the
default's fall, and +0.335 ± 0.046 at memory 1,000, **88%**; under 50% was required.
The prediction had assumed that measuring on held-back examples would keep the
constraint level honest; it does not, because those examples are still trained on
during the task's own phase (and at memory 200 there are only 6.7 of them per task at
T = 16). The oracle's epsilon is the only one that behaves as the prediction
imagined, and it moves the other way: -0.443 ± 0.038 at memory 200 and
-0.702 ± 0.047 at memory 1,000, i.e. it *rises* with T.

**(b) HELD,** by a wide margin at both memory sizes. At T = 16 split's duals (last
step, mean over the earlier tasks) are 101.28 ± 11.62 against default PDCL's
0.009 ± 0.002 at memory 200 (ratio about 1.1 x 10^4; paired difference
+101.27 ± 11.62 *) and 80.16 ± 4.47 against 0.066 ± 0.006 at memory 1,000 (ratio
about 1.2 x 10^3; +80.10 ± 4.47 *). At least three times was required. The dual
machinery is wide awake on a long stream once the constraints are measured off the
replayed memory.

**(c) FAILED.** Split minus default PDCL at T = 16, memory 200 is **-0.09 ± 0.82**: a
null, with the point estimate on the wrong side. (At T = 4, memory 200 split is
0.74 ± 0.62 *below* default PDCL, real, matching P1's finding on the skew streams; at
memory 1,000 the two cells are -0.13 ± 0.70 and +0.43 ± 0.67, both nulls.) Nothing is
real in split's favour in any of the four cells.

**(d) FAILED,** at both memory sizes.

| memory | deficit ER - default PDCL at T = 16 | split - default | share closed | split - halfway | outcome |
|---|---|---|---|---|---|
| 200 | +0.65 ± 0.64 * | -0.09 ± 0.82 | -14% | -0.42 ± 0.83 | **failed** |
| 1000 | +0.95 ± 1.07 | +0.43 ± 0.67 | — | — | **no deficit to close** |

At memory 200 the deficit is real and split closes none of it, moving the wrong way.
At memory 1,000 the deficit is not beyond two standard errors, so, following P1, the
cell is reported as "no deficit to close" and does not count as a pass; split's
+0.43 ± 0.67 there is in any case a null and is 45% of the point estimate of the
deficit.

**(e) HELD,** in both parts. Part 1: oracle - split is +0.74 ± 0.78, +0.86 ± 0.55 *,
+1.36 ± 0.69 * and +0.67 ± 0.64 * over the four cells (T = 4, 16 x memory 200,
1,000) - positive everywhere, real in three of four, never below split. Part 2:
split - fine-tuning is -0.05 ± 0.72, +1.76 ± 0.72 *, +0.27 ± 0.40, +2.48 ± 0.51 *
and oracle - fine-tuning +0.69 ± 0.99, +2.62 ± 0.84 *, +1.62 ± 0.68 *,
+3.15 ± 0.61 *; no cell of either is below fine-tuning by two standard errors. The
restraint that PDCL has everywhere in this study survives both honest measurements.

## What this means for the memorised-constraints account

The registration said: if (c) and (d) both fail, then PDCL's failure to beat replay on
a long stream is not caused by its constraints being measured on memorised data, and
there is no account of it. **Both fail, so that is the reading, and it is stated
plainly: the memorised-constraints account does not explain PDCL's deficit against
replay on a long stream.** Two further facts from this experiment make it harder to
rescue rather than easier:

1. The deficit survives the oracle. At T = 16 the oracle, which reads validation data
   during training and is not a method, is only +0.62 ± 0.90 (memory 200) and
   +0.15 ± 0.98 (memory 1,000) above plain replay - nulls. So even perfect measurement
   of the constraints does not put PDCL above replay on this stream. What the oracle
   does buy is a real gain over *default PDCL* at T = 16 (+1.26 ± 0.65 at memory 200,
   +1.10 ± 0.89 at memory 1,000), and at memory 200 that gain grows with the stream
   (+1.26 ± 1.12 from T = 4 to T = 16, real), which is the one way T2 supports the
   account: honest measurement matters more on a longer stream. It just does not reach
   past replay.
2. The deployable version of the fix is still not deployable. Split's constraint level
   is set on examples that were trained on, so the level is wrong in the same direction
   as the default's while the measured rise is right; the result is duals of order 100
   and, at T = 16 with memory 200, a held-back half of 6.7 examples per task. P1 saw
   this at memory 1,000 and 3,000 on the skew streams; at sixteen tasks it is sharper
   and the arm is a null rather than a loss. A split that also keeps its held-back half
   out of the gradient during the task's own phase - which is what the level problem
   points to - is not in this design and was not run.

## Limits

* One model, one dataset, one stream family (`seed:random`), two stream lengths, two
  memory sizes, ten seeds, 1,000 steps per task, dual step 0.01, epsilon scale 1.1,
  replay weight fixed at 1 (no weight sweep, so no tuned-replay comparison as in P1;
  the registration did not ask for one).
* Default hyperparameters means `pool_size` 1,000 at both memory sizes. At memory
  1,000 the memory is filled from a pool of 1,000 that samples the minibatch stream,
  so stored examples contain duplicates (61 to 63 distinct of 66.7 per task at
  T = 16), and in the split arm the held-back half is filled from what the replayed
  half left. Same setting as F1 and P1 at memory 1,000.
* `dual_source: val` reads validation data during training. It is a bound, not a
  method, and the accuracies it is scored on are the same validation split, so its
  gains are an upper bound in the generous direction.
* All accuracies are validation accuracies on a split that shares seed antibodies with
  training, about 8 points above accuracy on unseen antibodies (M1).
* Runs are not reproducible to the digit across batch compositions (P1's limit); T2's
  batches differ from T1's, and the T = 4 and T = 16 cells agree with T1 to within
  0.4 points in the mean.
* Only (a)-(e) were registered. Everything in the dual/loss table and in the
  "what this means" section is descriptive.

## Five-line summary

1. Registered predictions: (b) and (e) held, (a), (c) and (d) failed. (c) and (d) both failed, so by the registration PDCL's failure to beat replay on a long stream is **not** caused by its constraints being measured on memorised data, and the study has no account of it.
2. Holding the measured examples out of the gradient wakes the mechanism up - split's duals at T = 16 are 101 against the default's 0.009 at memory 200, four orders of magnitude - and buys replay-level retention (split - ER in forgetting +0.40 ± 0.92 at memory 1,000, against default PDCL's +3.62 ± 1.16), but buys no accuracy: -0.09 ± 0.82 against default PDCL at T = 16, memory 200, and none of the +0.65 ± 0.64 deficit against ER closed.
3. The reason is the constraint *level*, not the measured rise: split sets epsilon on examples it trained on, so epsilon falls from T = 4 to T = 16 by 109% and 88% of the default's fall (under 50% predicted), reaching 0.056 on 6.7 held-back examples per task; only the oracle's epsilon rises with T (0.58 to 1.03).
4. The oracle does gain over default PDCL at T = 16 (+1.26 ± 0.65 at memory 200, +1.10 ± 0.89 at memory 1,000, and the gain grows with T at memory 200), so honest measurement matters more on a longer stream - but it is still only +0.62 ± 0.90 and +0.15 ± 0.98 above plain replay, nulls, so no fix to the measurement overturns replay here.
5. PDCL's restraint survives both honest variants: neither split nor the oracle is below fine-tuning in any of the four cells, and the oracle is nowhere below split.
