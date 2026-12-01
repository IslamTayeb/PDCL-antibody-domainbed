# T3. Is PDCL just weak replay on a long stream?

Branch `pdcl-t3-weak-replay`. Design: `findings.md`, section 0m, followed without
change. 300 runs under `outputs/t3` (specs `results/t3_sweeps.json` and the three
disjoint per-GPU files `results/t3_sweeps_gpu{0,5,6}.json`, written by
`domainbed/scripts/t3_specs.py`; raw logs in `results/runs_t3.tar.xz`).
Trainer `domainbed/scripts/train_batched.py`, GPUs 0, 5 and 6, one process per GPU,
disjoint seed groups (0-3, 4-6, 7-9). Every number below is written by
`python -m domainbed.scripts.t3_analysis outputs/t3 results/t3_runs.csv
results/t3_tables.md` from the raw runs; the full tables are `results/t3_tables.md`
and the per-run rows `results/t3_runs.csv`.

**Every `±` in this file is two standard errors**, of a mean or of a paired
difference, and `*` marks a difference beyond two standard errors ("real"). All
differences are paired by run seed; differences across T use the same seed on the
two streams. This is the convention T1 and T2 used.

## The design, as registered

T2 left PDCL's deficit against replay on a long stream with no account: the
constraints being measured on memorised data is not the binding limitation. The
simplest remaining account is arithmetic rather than conceptual. PDCL's replay term
is its dual variable, and on `seed:random:16` the duals end at 0.009 (memory 200)
and 0.066 (memory 1,000) while ER replays at weight 1. If PDCL is simply replay at
a weight two orders of magnitude too small, then an ER run at that same fixed
weight should behave like it, and nothing about the primal-dual machinery is needed
to explain the deficit. This is a test of an account, not a method: a pass gives the
deficit a cause, a failure says the duals' size is not what matters.

Streams `seed:random:16` and `seed:random:4` (the control) - T1's and T2's streams:
whole seed antibodies dealt to T tasks at random, the order fixed by seed 0 and the
same for every T. 1,000 steps per task, so a T-task stream trains for T x 1,000
steps. Memory 200 and 1,000. Seeds 0-9. `envs: [-1]` (the whole stream, no held-out
task). Default hyperparameters otherwise, as T1 and T2 used them (including
`pool_size` 1,000). Arms:

* `Finetune` - the stream, no memory (one set of ten runs per T, shared by the two
  memory columns);
* `ER` at the fixed replay weights 0.01, 0.03, 0.1, 0.3, 1 and 3;
* `PDCL_RS` at the default.

300 runs: 2 T x (10 fine-tuning + 2 memories x (6 ER weights + 1 PDCL) x 10 seeds).

The **matched weight** of a cell is the grid weight nearest default PDCL's own mean
final dual in that cell, nearest on the log scale the grid is laid out on. It is
read off the runs, not fixed by hand; the registration's parenthetical ("0.01 at
memory 200, 0.03 or 0.1 at 1,000") is its expectation of what that computation
gives. Prediction (e) uses V3's split-seed procedure unchanged: the weight with the
highest mean final accuracy on seeds 0-4 is scored on seeds 5-9 and the reverse, and
the ten paired differences give the mean.

How each of predictions (a)-(e) is read was fixed in the docstring of
`domainbed/scripts/t3_analysis.py` and committed (139768c) before any T3 run
finished. No prediction was added or changed after a number was seen.

## Answer

**All five predictions failed, and (b) and (c) among them: by the registration's own
clause, the duals' size is not the cause of PDCL's deficit against replay on a long
stream, and the cause remains unknown.**

The reason is one fact the registration did not anticipate and (a) measures: **on a
sixteen-task stream the ER replay weight barely moves final accuracy at all.** Over
a 300-fold range of weights, final accuracy spans 0.43 points at memory 200 (63.37
to 63.80) and 0.76 at memory 1,000 (65.01 to 65.77), with no monotone trend and the
best weight at the *bottom* of the grid (0.01 at memory 200, 0.1 at memory 1,000).
The weak-replay account needs the weight to be the variable that sets final
accuracy; at T = 16 it is not, so matching PDCL's effective weight cannot explain a
final-accuracy deficit in either direction. The weight is still a real dial on the
underlying trade-off - at T = 16, memory 1,000 it takes forgetting from 14.16 down
to 9.31 and learned accuracy from 78.23 down to 73.04, both monotone - but the two
cancel in the final number.

And where a real deficit does appear (memory 1,000), PDCL is not weak replay but
**worse than replay at every weight on the grid**, including the weakest: PDCL -
ER(0.01) is -0.46 ± 0.40 * at T = 16, memory 1,000, and PDCL - ER(0.1) (its matched
weight) is -1.02 ± 0.55 *. No point on the dial reproduces it.

## The ER weight dial

Final accuracy, forgetting and learned accuracy (%), ten seeds, two standard errors.
"matched" is the grid weight nearest default PDCL's own mean final dual on the log
scale, computed from the runs.

### T = 16 (the stream the account is about)

| memory | arm | final accuracy | forgetting | learned accuracy | loss on stored |
|---|---|---|---|---|---|
| - | fine-tuning | 62.42 ± 0.36 | 18.16 ± 0.66 | 79.26 ± 0.51 | - |
| 200 | ER w=0.01 (matched) | 63.80 ± 0.83 | 15.78 ± 1.10 | 78.39 ± 0.48 | 0.030 |
| 200 | ER w=0.03 | 63.37 ± 0.69 | 15.95 ± 0.78 | 78.06 ± 0.42 | 0.009 |
| 200 | ER w=0.1 | 63.55 ± 0.77 | 15.29 ± 0.86 | 77.66 ± 0.33 | 0.003 |
| 200 | ER w=0.3 | 63.42 ± 0.65 | 15.04 ± 0.90 | 77.12 ± 0.54 | 0.001 |
| 200 | ER w=1 | 63.69 ± 0.74 | 14.00 ± 0.96 | 76.36 ± 0.72 | 0.000 |
| 200 | ER w=3 | 63.61 ± 0.86 | 13.75 ± 0.90 | 76.06 ± 0.68 | 0.000 |
| 200 | **PDCL (default)** | 63.24 ± 0.51 | 16.12 ± 0.43 | 78.03 ± 0.41 | 0.050 |
| 1000 | ER w=0.01 | 65.21 ± 0.46 | 14.16 ± 0.39 | 78.23 ± 0.53 | 0.117 |
| 1000 | ER w=0.03 | 65.01 ± 0.66 | 12.90 ± 0.66 | 76.83 ± 0.60 | 0.031 |
| 1000 | ER w=0.1 (matched) | 65.77 ± 0.65 | 10.76 ± 0.59 | 75.46 ± 0.60 | 0.008 |
| 1000 | ER w=0.3 | 65.07 ± 0.68 | 10.74 ± 0.89 | 74.52 ± 0.70 | 0.003 |
| 1000 | ER w=1 | 65.48 ± 0.41 | 9.83 ± 0.34 | 73.83 ± 0.53 | 0.001 |
| 1000 | ER w=3 | 65.13 ± 0.49 | 9.31 ± 0.66 | 73.04 ± 0.46 | 0.001 |
| 1000 | **PDCL (default)** | 64.75 ± 0.54 | 12.78 ± 0.58 | 76.19 ± 0.61 | 0.061 |

PDCL's mean final dual is 0.0104 at memory 200 and 0.0645 at memory 1,000, so the
matched weights are 0.01 and 0.1.

### T = 4 (the control)

| memory | arm | final accuracy | forgetting | learned accuracy | loss on stored |
|---|---|---|---|---|---|
| - | fine-tuning | 64.78 ± 0.86 | 14.44 ± 1.19 | 75.61 ± 0.63 | - |
| 200 | ER w=0.01 | 64.98 ± 0.89 | 14.28 ± 1.18 | 75.69 ± 0.59 | 0.626 |
| 200 | ER w=0.03 (matched) | 65.64 ± 0.76 | 13.28 ± 1.04 | 75.60 ± 0.60 | 0.447 |
| 200 | ER w=0.1 | 65.67 ± 0.79 | 12.45 ± 1.41 | 75.00 ± 0.46 | 0.206 |
| 200 | ER w=0.3 | 65.54 ± 0.53 | 11.64 ± 1.24 | 74.27 ± 0.59 | 0.065 |
| 200 | ER w=1 | 65.72 ± 0.49 | 10.67 ± 1.07 | 73.72 ± 0.45 | 0.018 |
| 200 | ER w=3 | 65.78 ± 0.57 | 9.71 ± 1.01 | 73.07 ± 0.38 | 0.006 |
| 200 | **PDCL (default)** | 65.24 ± 0.83 | 13.66 ± 1.02 | 75.48 ± 0.55 | 0.438 |
| 1000 | ER w=0.01 | 65.01 ± 0.89 | 14.16 ± 1.03 | 75.62 ± 0.54 | 0.706 |
| 1000 | ER w=0.03 | 65.74 ± 0.86 | 13.19 ± 1.08 | 75.64 ± 0.55 | 0.610 |
| 1000 | ER w=0.1 (matched) | 66.77 ± 0.93 | 11.11 ± 1.19 | 75.10 ± 0.63 | 0.455 |
| 1000 | ER w=0.3 | 67.52 ± 0.73 | 8.75 ± 0.86 | 74.08 ± 0.57 | 0.249 |
| 1000 | ER w=1 | 67.17 ± 0.68 | 6.89 ± 1.26 | 72.33 ± 0.85 | 0.088 |
| 1000 | ER w=3 | 66.81 ± 0.75 | 5.04 ± 1.15 | 70.48 ± 1.10 | 0.041 |
| 1000 | **PDCL (default)** | 66.53 ± 0.69 | 10.95 ± 1.02 | 74.74 ± 0.57 | 0.438 |

PDCL's mean final dual is 0.0186 at memory 200 and 0.0704 at memory 1,000, so the
matched weights are 0.03 and 0.1.

**The dial flattens as the stream gets longer.** The spread of final accuracy across
the six weights is 0.80 points at T = 4, memory 200 and 2.51 at T = 4, memory 1,000;
it is 0.43 and 0.76 at T = 16. The mechanism is in the last column: at T = 4 the
loss on the stored examples is a live quantity that the weight moves across a wide
range (0.706 down to 0.041 at memory 1,000), whereas at T = 16 it is already
0.030 at weight 0.01 and 0.000 from weight 0.3 upwards. By sixteen tasks the memory
is memorised at essentially any weight, so raising the weight multiplies a gradient
that is already zero. This is T1's memorisation picture read through the weight
rather than through the duals, and it is why the weight stops buying final accuracy.
It is a descriptive finding; nothing about it was registered.

## The registered predictions

**(a) FAILED,** at both memory sizes, in both of its clauses.

| memory | dial at T = 16 (final accuracy) | steps 0.01 -> 1 | best weight | ER(1) - ER(0.01) | outcome |
|---|---|---|---|---|---|
| 200 | 63.80, 63.37, 63.55, 63.42, 63.69, 63.61 | -0.43, +0.18, -0.13, +0.26 | **0.01** | -0.12 ± 0.70 | **failed** |
| 1000 | 65.21, 65.01, 65.77, 65.07, 65.48, 65.13 | -0.20, +0.76, -0.70, +0.41 | **0.1** | +0.27 ± 0.60 | **failed** |

Final accuracy does not rise with the weight up to 1 at either memory size (two of
the four steps are negative at each), and the best weight is 0.01 and 0.1, not 1 or
3. ER at weight 1 is not above ER at weight 0.01 by anything real at either memory
size. The dial does behave as expected in forgetting (memory 1,000: 14.16,
12.90, 10.76, 10.74, 9.83, 9.31, monotone; memory 200: 15.78, 15.95, 15.29, 15.04,
14.00, 13.75, monotone after the first step) and in learned accuracy (falling
monotonically at both sizes); the registration's error was in assuming that the
retention gain would win the sum.

**(b) FAILED,** by one cell of four. Three cells hold and the fourth is real against
PDCL.

| T | memory | PDCL's mean final dual | matched weight | PDCL - ER(matched) | outcome |
|---|---|---|---|---|---|
| 4 | 200 | 0.0186 | 0.03 | -0.40 ± 0.42 | holds |
| 4 | 1000 | 0.0704 | 0.1 | -0.24 ± 0.33 | holds |
| 16 | 200 | 0.0104 | 0.01 | -0.57 ± 0.78 | holds |
| 16 | 1000 | 0.0645 | 0.1 | **-1.02 ± 0.55 \*** | **failed** |

Said plainly, since a real difference against the prediction is reported as plainly
as a pass: at sixteen tasks and memory 1,000 PDCL is a full point below the ER arm
matched to its own dual, beyond two standard errors. Two things about that cell
should be on the record and neither changes the verdict. First, the matched weight
there sits one grid step from a cell that would have held: the dual 0.0645 is above
the geometric midpoint 0.0548 of 0.03 and 0.1, so 0.1 is matched, and PDCL -
ER(0.03) is -0.26 ± 0.58, a null. The registration itself allowed "0.03 or 0.1 at
1,000"; the rule committed beforehand resolves it to 0.1 and the cell fails. Second,
at that cell PDCL is below *every* weight on the grid at the point estimate, so no
choice of matched weight would have made it a match in level.

**(c) FAILED,** at both memory sizes, and for a different reason in each.

| memory | deficit ER(1) - PDCL at T = 16 | matched arm's deficit ER(1) - ER(matched) | difference | outcome |
|---|---|---|---|---|
| 200 | +0.45 ± 0.75 | -0.12 ± 0.70 (w = 0.01) | — | **no deficit to reproduce** |
| 1000 | +0.73 ± 0.63 * | -0.29 ± 0.59 (w = 0.1) | -1.02 ± 0.55 * | **failed** |

At memory 200 there is no deficit beyond two standard errors in these runs, so,
following P1 and T2, the cell is reported as "no deficit to reproduce" and does not
count as a pass. (T2 found +0.65 ± 0.64 * in that cell; T3's +0.45 ± 0.75 is the
same quantity in new runs with a different batch composition, and it is a null. The
deficit at memory 200 is at the edge of what ten seeds resolve.) At memory 1,000 the
deficit is real and the matched arm does the opposite of reproducing it: ER at the
matched weight 0.1 is *above* ER at weight 1, by 0.29 points, where PDCL is 0.73
below it, and the two differ by -1.02 ± 0.55, real.

**(d) FAILED,** in its second half. PDCL - fine-tuning at T = 16, memory 200 is
**+0.82 ± 0.41 \***, positive and real exactly as predicted - PDCL's restraint,
which has held in every experiment of this study, holds here too. But ER at weight
0.01 is **not** a null there: ER(0.01) - fine-tuning is **+1.38 ± 0.82 \***, real,
and larger than PDCL's gain. So the premise of the prediction - that PDCL is safe
where very weak replay is not - is false on this stream. Weak replay is safe here,
and gains more than PDCL does. The whole ER dial is real above fine-tuning at
T = 16, memory 200 (+0.95 to +1.38, all six weights real); PDCL's +0.82 is the
smallest gain of the seven memory arms.

**(e) FAILED,** by one cell of two.

| memory | w on seeds 0-4 (scored on 5-9) | w on seeds 5-9 (scored on 0-4) | split-seed best - PDCL | same-seed number | outcome |
|---|---|---|---|---|---|
| 200 | 0.01 (+0.75) | 1 (+0.14) | +0.44 ± 0.77 | +0.57 ± 0.78 (w = 0.01) | **failed** (a null) |
| 1000 | 0.1 (+0.67) | 0.1 (+1.36) | +1.02 ± 0.55 * | +1.02 ± 0.55 * (w = 0.1) | holds |

At memory 1,000 the honestly selected best fixed weight does beat default PDCL by a
real margin, and both halves pick the same weight (0.1), so the split-seed number
equals the same-seed one - V3's correction costs nothing here. At memory 200 the
margin is +0.44 ± 0.77, a null, and the two halves disagree about the weight (0.01
and 1), which is what a flat dial looks like under selection. Since both cells were
required, (e) fails.

## What this means for the weak-replay account

The registration said: if (b) and (c) hold, the long-stream deficit is explained as
weak replay; if they fail, the duals' size is not the cause and the cause remains
unknown. **Both fail, so that is the reading, and it is stated plainly: PDCL's
deficit against replay on a long stream is not explained by its duals being two
orders of magnitude below replay's weight, and after T1, T2 and T3 this study has no
account of that deficit.**

Three facts from these runs make the account harder to rescue rather than easier.

1. **The dial the account rests on is flat.** At T = 16 no weight between 0.01 and 3
   is better than any other by two standard errors in final accuracy at either
   memory size. An account that explains a 0.5-to-1-point final-accuracy deficit by
   PDCL's effective replay weight needs the weight to move final accuracy by at
   least that much; at sixteen tasks it moves it by less than half a point across
   two and a half orders of magnitude. The account is not so much refuted as
   deprived of its mechanism.
2. **Where the deficit is real, PDCL is below the whole dial.** At T = 16, memory
   1,000 PDCL (64.75) is below all six ER arms at the point estimate and below the
   weakest of them, weight 0.01, by -0.46 ± 0.40 *. Being weak replay would put it
   level with the weak end; it is beneath it. Whatever costs PDCL that point is not
   the size of its replay term.
3. **PDCL does sit where its dual says on the trade-off, and that is not where the
   deficit comes from.** The one part of the account that survives is the mechanism,
   not the consequence. At T = 16, memory 200 PDCL's forgetting (16.12) and learned
   accuracy (78.03) match ER at weight 0.01 (15.78, 78.39) and 0.03 (15.95, 78.06)
   closely - PDCL - ER(0.01) in forgetting is +0.35 ± 0.96, a null - and its loss on
   the stored examples, 0.050, is the nearest of any arm to ER(0.01)'s 0.030. So
   PDCL really does behave like replay at a weight of about 0.01 to 0.03 in how it
   splits retention against plasticity. That position simply does not produce the
   final-accuracy deficit, because no position on the dial does, and at memory 1,000
   PDCL's final accuracy falls below the position its dual picks out.

A fourth observation, descriptive and unregistered, is the one worth following: the
replay weight stops mattering as the stream lengthens because the memory is
memorised at any weight (loss on the stored examples at T = 16: 0.030 at weight
0.01, 0.000 from weight 0.3 up, against 0.706 to 0.041 at T = 4). On a long stream
with a small memory the question "how hard should I replay?" has no answer, for PDCL
or for ER, and that is a fact about the memory, not about the method.

## Limits

* One model, one dataset, one stream family (`seed:random`), two stream lengths, two
  memory sizes, ten seeds, 1,000 steps per task, default dual step 0.01 and epsilon
  scale 1.1. No PDCL hyperparameter was swept; the registration asked for the ER
  weight dial only, so "PDCL at a larger dual step" is not in this design.
* Default hyperparameters means `pool_size` 1,000 at both memory sizes, so at memory
  1,000 the stored examples contain duplicates (61 to 63 distinct of 66.7 per task
  at T = 16). Same setting as F1, P1, T1 and T2 at that size.
* The ER grid is six weights, 0.01 to 3. "The best weight" and the matched weight
  are both confined to that grid; a weight between two grid points, or above 3, was
  not run. The one cell of (b) that failed turns on which of two adjacent grid points
  is matched.
* Runs are not reproducible to the digit across batch compositions (P1's limit).
  T3's T = 4 fine-tuning (64.78) and T = 16 fine-tuning (62.42) are identical to
  T2's, because the fine-tuning batches have the same composition; the replay
  batches do not (56 runs against T2's 32), and the shared arms move accordingly:
  ER weight 1 at memory 200 is 65.72 against T2's 65.68 at T = 4 and 63.69 against
  63.43 at T = 16, and default PDCL at memory 200 is 65.24 against 65.47 and 63.24
  against 62.78. The memory-200 ER(1) - PDCL deficit at T = 16 is +0.45 ± 0.75 here
  and was +0.65 ± 0.64 * in T2 - a shift of 0.2 points that moves the cell across
  the two-standard-error line. Any single-cell verdict at memory 200 should be read
  with that in mind.
* All accuracies are validation accuracies on a split that shares seed antibodies
  with training, about 8 points above accuracy on unseen antibodies (M1).
* Only (a)-(e) were registered. The flattening of the dial with stream length, the
  loss-on-stored column and everything in "what this means" is descriptive.

## Five-line summary

1. Registered predictions: **all five failed** - (a), (b), (c), (d) and (e). (b) and (c) both failed, so by the registration PDCL's deficit against replay on a long stream is **not** explained by its duals being two orders of magnitude below replay's weight, and after T1, T2 and T3 the cause remains unknown.
2. The account loses its mechanism: at T = 16 the ER replay weight barely moves final accuracy, 0.43 points across 0.01 to 3 at memory 200 and 0.76 at memory 1,000, with the best weight at 0.01 and 0.1 rather than 1 or 3 - the dial still takes forgetting from 14.16 to 9.31 and learned accuracy from 78.23 to 73.04 at memory 1,000, but the two cancel.
3. Where a real deficit exists (T = 16, memory 1,000, ER(1) - PDCL +0.73 ± 0.63 *), PDCL is below *every* weight on the grid, including the weakest: -0.46 ± 0.40 * against ER(0.01) and -1.02 ± 0.55 * against its matched weight 0.1. It is not weak replay; it is worse than weak replay. At memory 200 the deficit is +0.45 ± 0.75, a null, so there is nothing to reproduce there.
4. The mechanism half of the account does survive: PDCL's forgetting (16.12), learned accuracy (78.03) and loss on stored examples (0.050) at T = 16, memory 200 match ER at weight 0.01-0.03, so PDCL does split retention against plasticity like replay at about its own dual - that position just does not cost final accuracy, because no position does.
5. PDCL's restraint holds again (+0.82 ± 0.41 * above fine-tuning at T = 16, memory 200) but buys nothing distinctive: all six ER weights are also real above fine-tuning there (+0.95 to +1.38), ER at weight 0.01 by more than PDCL, so (d)'s premise that PDCL is safe where weak replay is not is false on this stream; and the weight stops mattering on a long stream because the memory is memorised at any weight (loss on stored 0.030 at weight 0.01, 0.000 from 0.3 up, against 0.706 to 0.041 at T = 4).
