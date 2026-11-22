# U2. The paper's metric on the natural streams: `seed`, `seed:random`, `family`, `active`

Design and predictions (a) to (e): `findings.md`, section 0j, followed without change.
Spec `results/u2_sweeps.json`; analysis `python -m domainbed.scripts.u2_analysis`, which
recomputes every number from the raw runs; per-run table `results/u2_runs.csv`; all
tables `results/u2_tables.md`; raw logs `results/runs_u2.tar.xz`.

**New** (held-out accuracy) = the metric of `paper/main.tex` and of A2: one task held out
(all four choices), the three others trained in stream order for 1,000 steps each, test
accuracy on the held-out task of the checkpoint with the lowest validation loss inside
the final phase, averaged over the four held-out tasks within a seed.
**Old** = whole-stream final accuracy (four tasks, 4,000 steps, validation accuracy at the
last step averaged over the tasks), from the existing run tables: `seed` and `family` from
A7 (`results/a7_runs.csv`) for joint, fine-tuning, ER and PDCL at memory 200 and from S2
(`results/s2_runs.csv`) for the other arms on `seed`; `seed:random` from S3
(`results/s3_runs.csv`); `active` from P2 (`results/p2_runs.csv`). The arms S2 ran only on
`seed`, so most "old" cells of the other three streams do not exist and are printed "—".

Ten seeds (0-9); every difference is paired by seed, the four held-out tasks averaged
within a seed first; "a ± b" is mean ± standard error (std/sqrt(10), ddof = 1);
**bold** = beyond two standard errors ("real"); everything else is a null. Comparisons
between different sets of runs (new against old, U2 against M1) are differences of means
with the standard errors added in quadrature.

## Runs and checks

- 1,600 new runs, all finished: four streams x ten arms x four held-out tasks x ten
  seeds. All carry 31 checkpoints, 3,000 steps, three training tasks, checkpoint
  frequency 100 and one code hash (`b66da661e42d`); the hyperparameters of every run
  match the spec (table "Runs" in `results/u2_tables.md`).
- A2's protocol copied exactly: 3,000 steps, checkpoint every 100, default
  hyperparameters, memory 200 unless varied, `buffer_size: 1000` at memory 1,000 (default
  `pool_size`, as in A2's `buf1000`) and `full_memory: true` for full memory.
- Started as two chains on GPUs 0 and 6. Partway through, GPU 5 was allowed as well; the
  GPU 6 chain's job list is fixed when it starts, so it was stopped and the remaining
  `active` runs were split by arm into three disjoint specs, one per GPU, so that no run
  could be trained twice. One batch of 96 runs that was in flight at that moment was
  trained again from the start; no run has two results.
- The batched trainer's random draws depend on which runs share a batch, so a rerun is
  statistically equivalent, not bit-identical (A2 measured held-out accuracy within 1.7
  points per run on reruns).
- About 180 paired differences are tested here; at ten seeds roughly 8% cross two
  standard errors by chance, so a single cell just past the line should not be read alone.

## 1. Main table: held-out accuracy, with the old whole-stream final accuracy next to it

| Stream | Arm | Held-out accuracy (new) | Whole-stream final accuracy (old) | Arm − fine-tuning, new | Arm − fine-tuning, old |
|---|---|---|---|---|---|
| seed | Joint | 52.37 ± 0.43 | 69.62 ± 0.46 | **+1.06 ± 0.42** | **+4.72 ± 0.54** |
| seed | Fine-tuning | 51.31 ± 0.45 | 64.90 ± 0.38 | | |
| seed | ER w=1, memory 200 | 50.97 ± 0.40 | 65.65 ± 0.36 | −0.34 ± 0.46 | +0.75 ± 0.48 |
| seed | ER w=0.03, memory 200 | 51.55 ± 0.34 | 66.30 ± 0.48 | +0.24 ± 0.24 | **+1.41 ± 0.17** |
| seed | ER w=0.3, memory 200 | 51.10 ± 0.43 | 65.48 ± 0.32 | −0.21 ± 0.37 | +0.59 ± 0.32 |
| seed | PDCL, memory 200 | 51.61 ± 0.36 | 65.49 ± 0.39 | +0.30 ± 0.27 | **+0.59 ± 0.21** |
| seed | ER w=1, memory 1,000 | 51.56 ± 0.37 | 67.58 ± 0.35 | +0.25 ± 0.37 | **+2.68 ± 0.41** |
| seed | PDCL, memory 1,000 | 51.64 ± 0.38 | 66.89 ± 0.65 | +0.33 ± 0.25 | **+1.99 ± 0.35** |
| seed | ER w=1, full memory | 51.66 ± 0.25 | 70.16 ± 0.33 | +0.35 ± 0.31 | **+5.26 ± 0.47** |
| seed | PDCL, full memory | 51.64 ± 0.34 | 68.91 ± 0.34 | +0.33 ± 0.21 | **+4.01 ± 0.25** |
| seed:random | Joint | 60.30 ± 0.11 | 69.54 ± 0.23 | **+1.25 ± 0.31** | **+4.88 ± 0.42** |
| seed:random | Fine-tuning | 59.04 ± 0.23 | 64.67 ± 0.40 | | |
| seed:random | ER w=1, memory 200 | 58.43 ± 0.21 | 65.72 ± 0.20 | **−0.61 ± 0.20** | **+1.05 ± 0.37** |
| seed:random | ER w=0.03, memory 200 | 59.49 ± 0.20 | — | **+0.45 ± 0.16** | — |
| seed:random | ER w=0.3, memory 200 | 58.94 ± 0.25 | — | −0.10 ± 0.21 | — |
| seed:random | PDCL, memory 200 | 59.34 ± 0.24 | 65.21 ± 0.45 | +0.30 ± 0.18 | **+0.54 ± 0.23** |
| seed:random | ER w=1, memory 1,000 | 59.97 ± 0.12 | — | **+0.92 ± 0.27** | — |
| seed:random | PDCL, memory 1,000 | 59.84 ± 0.11 | — | **+0.79 ± 0.18** | — |
| seed:random | ER w=1, full memory | 60.56 ± 0.10 | — | **+1.52 ± 0.21** | — |
| seed:random | PDCL, full memory | 60.45 ± 0.08 | — | **+1.41 ± 0.25** | — |
| family | Joint | 47.97 ± 0.35 | 69.79 ± 0.18 | −0.15 ± 0.29 | **+1.84 ± 0.41** |
| family | Fine-tuning | 48.11 ± 0.32 | 67.95 ± 0.30 | | |
| family | ER w=1, memory 200 | 49.85 ± 0.45 | 66.01 ± 0.32 | **+1.74 ± 0.32** | **−1.95 ± 0.45** |
| family | ER w=0.03, memory 200 | 48.11 ± 0.56 | — | −0.00 ± 0.41 | — |
| family | ER w=0.3, memory 200 | 49.96 ± 0.39 | — | **+1.85 ± 0.46** | — |
| family | PDCL, memory 200 | 48.29 ± 0.51 | 67.88 ± 0.35 | +0.17 ± 0.37 | −0.08 ± 0.16 |
| family | ER w=1, memory 1,000 | 49.39 ± 0.45 | — | **+1.27 ± 0.48** | — |
| family | PDCL, memory 1,000 | 48.09 ± 0.42 | — | −0.02 ± 0.31 | — |
| family | ER w=1, full memory | 48.93 ± 0.49 | — | +0.81 ± 0.48 | — |
| family | PDCL, full memory | 48.19 ± 0.42 | — | +0.08 ± 0.39 | — |
| active | Joint | 68.25 ± 0.08 | 70.21 ± 0.24 | **+3.44 ± 0.17** | **+2.80 ± 0.26** |
| active | Fine-tuning | 64.81 ± 0.15 | 67.41 ± 0.30 | | |
| active | ER w=1, memory 200 | 64.96 ± 0.30 | 67.33 ± 0.42 | +0.14 ± 0.34 | −0.08 ± 0.41 |
| active | ER w=0.03, memory 200 | 66.29 ± 0.14 | — | **+1.47 ± 0.17** | — |
| active | ER w=0.3, memory 200 | 65.69 ± 0.22 | — | **+0.88 ± 0.25** | — |
| active | PDCL, memory 200 | 66.09 ± 0.19 | 67.94 ± 0.28 | **+1.27 ± 0.19** | **+0.53 ± 0.16** |
| active | ER w=1, memory 1,000 | 66.62 ± 0.14 | — | **+1.80 ± 0.22** | — |
| active | PDCL, memory 1,000 | 66.51 ± 0.14 | — | **+1.70 ± 0.12** | — |
| active | ER w=1, full memory | 68.09 ± 0.13 | — | **+3.27 ± 0.20** | — |
| active | PDCL, full memory | 66.83 ± 0.09 | — | **+2.01 ± 0.13** | — |

Readings of the cells that exist for both metrics (table 2 of `results/u2_tables.md`):
joint − fine-tuning holds on `seed`, `seed:random` and `active` and weakens to a null on
`family`; ER (200) − fine-tuning **reverses** on `seed:random` (+1.05 → **−0.61**) and on
`family` (**−1.95** → **+1.74**) and is a null in both metrics on `seed` and `active`;
PDCL (200) − fine-tuning weakens to a null on `seed` and `seed:random`, is a null in both
on `family` and holds on `active` (+0.53 → **+1.27**).

Levels fall sharply from the old metric: by 13.6 to 18.7 points on `seed`, 5.6 to 10.2 on
`seed:random`, 18 to 22 on `family`, 1.3 to 3.4 on `active`. The held-out task is a
quarter of the seed antibodies (or of the antigen families) that was never trained on, so
this is the usual gap between the shared-antibody validation split and genuinely new
antibodies, plus the loss from training three tasks instead of four.

## 2. PDCL minus ER

| Stream | Difference | Old | New: held-out |
|---|---|---|---|
| seed | PDCL − ER w=1, memory 200 | −0.16 ± 0.55 | +0.64 ± 0.41 |
| seed | PDCL − ER w=1, memory 1,000 | −0.69 ± 0.61 | +0.09 ± 0.32 |
| seed | PDCL − ER w=1, full memory | **−1.25 ± 0.33** | −0.02 ± 0.32 |
| seed | PDCL − ER w=0.03, memory 200 | **−0.37 ± 0.19** | +0.06 ± 0.21 |
| seed | PDCL − ER w=0.3, memory 200 | +0.45 ± 0.30 | +0.51 ± 0.35 |
| seed:random | PDCL − ER w=1, memory 200 | −0.51 ± 0.34 | **+0.91 ± 0.27** |
| seed:random | PDCL − ER w=1, memory 1,000 | — | −0.13 ± 0.14 |
| seed:random | PDCL − ER w=1, full memory | — | −0.11 ± 0.10 |
| seed:random | PDCL − ER w=0.03, memory 200 | — | −0.15 ± 0.12 |
| seed:random | PDCL − ER w=0.3, memory 200 | — | **+0.40 ± 0.20** |
| family | PDCL − ER w=1, memory 200 | **+1.87 ± 0.44** | **−1.56 ± 0.38** |
| family | PDCL − ER w=1, memory 1,000 | — | **−1.29 ± 0.48** |
| family | PDCL − ER w=1, full memory | — | **−0.74 ± 0.35** |
| family | PDCL − ER w=0.03, memory 200 | — | +0.18 ± 0.30 |
| family | PDCL − ER w=0.3, memory 200 | — | **−1.68 ± 0.52** |
| active | PDCL − ER w=1, memory 200 | +0.61 ± 0.40 | **+1.13 ± 0.30** |
| active | PDCL − ER w=1, memory 1,000 | — | −0.10 ± 0.16 |
| active | PDCL − ER w=1, full memory | — | **−1.26 ± 0.15** |
| active | PDCL − ER w=0.03, memory 200 | — | −0.20 ± 0.11 |
| active | PDCL − ER w=0.3, memory 200 | — | +0.40 ± 0.23 |

`family` is the one stream where PDCL's restraint costs held-out accuracy: replay at
weight 1 or 0.3 with memory 200 is 1.6 to 1.7 points above it, and the old number had the
opposite sign (PDCL +1.87 over ER in final accuracy), so that cell reverses. Larger memory
minus memory 200 on the same method (table 4 of `results/u2_tables.md`): nulls on `seed`
for both methods; on `seed:random` ER **+1.54 / +2.13** and PDCL **+0.50 / +1.11** at
1,000 / full; on `family` nulls for PDCL and **−0.92** for ER at full memory; on `active`
ER **+1.66 / +3.13** and PDCL **+0.42 / +0.74**.

## 3. Binder rate of each held-out task

| Stream | Binder rate of tasks 0 / 1 / 2 / 3 | Pooled rate of the three training tasks when that task is held out | Swing |
|---|---|---|---|
| seed | 0.529 / 0.546 / 0.452 / 0.567 | 0.522 / 0.516 / 0.548 / 0.509 | 0.115 |
| seed:random | 0.537 / 0.507 / 0.528 / 0.523 | 0.520 / 0.529 / 0.522 / 0.524 | 0.030 |
| family | 0.584 / 0.499 / 0.484 / 0.529 | 0.504 / 0.532 / 0.537 / 0.522 | 0.099 |
| active | 0.536 / 0.754 / 0.515 / 0.290 | 0.520 / 0.447 / 0.527 / 0.602 | 0.464 |

The full table, with the rate of the last trained task and the sign the label-prior
account of A2 gives, is section 5 of `results/u2_tables.md`. On `seed`, `seed:random` and
`family` the four rates lie within 0.12 of each other, so there is almost no label prior
to exploit; on `active` they span 0.46.

## 4. `active` by held-out task

Held-out test accuracy (%); the last trained task is task 3 (rate 0.29) except when task 3
is held out, when it is task 2 (rate 0.52).

| Held-out task | Its rate | Last trained rate | Joint | FT | ER 200 | PDCL 200 | ER full | PDCL full |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.54 | 0.29 | 70.01 ± 0.15 | 60.18 ± 0.50 | 65.46 ± 0.23 | 65.11 ± 0.23 | 69.77 ± 0.23 | 68.06 ± 0.28 |
| 1 | 0.75 | 0.29 | 75.84 ± 0.12 | 75.66 ± 0.16 | 73.64 ± 0.70 | 75.66 ± 0.19 | 75.81 ± 0.19 | 75.65 ± 0.13 |
| 2 | 0.52 | 0.29 | 56.43 ± 0.21 | 54.61 ± 0.19 | 53.89 ± 0.43 | 54.69 ± 0.36 | 56.00 ± 0.27 | 54.66 ± 0.22 |
| 3 | 0.29 | 0.52 | 70.72 ± 0.16 | 68.81 ± 0.31 | 66.84 ± 0.61 | 68.90 ± 0.41 | 70.78 ± 0.13 | 68.94 ± 0.31 |

| Held-out task | Joint − FT | ER − FT | PDCL − FT | PDCL − ER | ER full − FT | PDCL full − FT |
|---|---|---|---|---|---|---|
| 0 | **+9.82 ± 0.45** | **+5.27 ± 0.52** | **+4.92 ± 0.53** | **−0.35 ± 0.17** | **+9.58 ± 0.59** | **+7.88 ± 0.58** |
| 1 | +0.18 ± 0.15 | **−2.01 ± 0.66** | +0.01 ± 0.12 | **+2.02 ± 0.59** | +0.15 ± 0.24 | −0.01 ± 0.15 |
| 2 | **+1.82 ± 0.26** | −0.72 ± 0.47 | +0.08 ± 0.18 | +0.79 ± 0.56 | **+1.39 ± 0.27** | +0.05 ± 0.11 |
| 3 | **+1.92 ± 0.34** | **−1.97 ± 0.50** | +0.09 ± 0.24 | **+2.06 ± 0.55** | **+1.97 ± 0.25** | +0.13 ± 0.24 |

The whole gain of every memory method on `active` sits on held-out task 0: +4.9 to +9.6
points there, and nulls or losses of up to 2 points on the three others. Task 0 is the one
case where fine-tuning ends on the lowest-rate task (0.29) while the held-out task has
rate 0.54 and the pooled training rate is 0.52; fine-tuning scores 60.2% there against
75.7% on task 1 (rate 0.75), which the same low-rate ending suits. This is A2's label
prior again, in the one stream of the four whose rates swing.

## 5. Comparison with M1's validation-unseen on `seed` and `seed:random`

M1 (`findings_m1.md`): four tasks, 4,000 steps, last step, 20% of the seed antibodies held
out of training in every task; validation-unseen is their designs. U2: a whole task (a
quarter of the seed antibodies) held out.

| Stream | Arm | M1 seen | M1 unseen | U2 held-out | U2 − M1 unseen |
|---|---|---|---|---|---|
| seed | Joint | 70.59 ± 0.29 | 62.52 ± 0.38 | 52.37 ± 0.43 | **−10.15 ± 0.57** |
| seed | Fine-tuning | 66.90 ± 0.54 | 60.21 ± 0.78 | 51.31 ± 0.45 | **−8.90 ± 0.90** |
| seed | ER w=1, full memory | 70.38 ± 0.28 | 61.75 ± 0.35 | 51.66 ± 0.25 | **−10.09 ± 0.43** |
| seed | PDCL, memory 200 | 67.59 ± 0.41 | 60.92 ± 0.67 | 51.61 ± 0.36 | **−9.30 ± 0.76** |
| seed:random | Joint | 70.44 ± 0.29 | 62.07 ± 0.44 | 60.30 ± 0.11 | **−1.77 ± 0.46** |
| seed:random | Fine-tuning | 64.88 ± 0.48 | 58.18 ± 0.90 | 59.04 ± 0.23 | +0.86 ± 0.92 |
| seed:random | ER w=1, full memory | 70.78 ± 0.22 | 62.55 ± 0.49 | 60.56 ± 0.10 | **−1.99 ± 0.50** |
| seed:random | PDCL, memory 200 | 66.05 ± 0.38 | 58.86 ± 0.91 | 59.34 ± 0.24 | +0.47 ± 0.94 |

On `seed:random` held-out accuracy is M1's validation-unseen accuracy, within a point for
every arm (the two real gaps, for joint and full-memory ER, are 1.8 and 2.0 points). On
`seed` it is 9 to 10 points lower than M1's unseen. The difference is the grouping: `seed`
orders the antibodies by the first design round they appear in, so a held-out task is a
systematically different set of antibodies, while `seed:random` deals them at random, and
M1's unseen antibodies are a random 20% on both streams. Gains over fine-tuning shrink the
same way: on `seed:random` full-memory ER gains +4.36 on M1's unseen and **+1.52** here;
PDCL gains nothing real in either.

## 6. Registered predictions

| | Prediction | Outcome |
|---|---|---|
| (a) | On `seed`, `seed:random` and `family` at memory 200, ER and PDCL are within two standard errors of fine-tuning, or ER is below it; no method gains a real point | **Failed.** Three of twelve cells are real gains: `family` ER w=1 **+1.74 ± 0.32** and ER w=0.3 **+1.85 ± 0.46**, `seed:random` ER w=0.03 **+0.45 ± 0.16**. PDCL is a null on all three streams (+0.30, +0.30, +0.17) and ER w=1 is below fine-tuning only on `seed:random` (**−0.61 ± 0.20**). |
| (b) | Held-out accuracy on `seed` and `seed:random` is at the level of M1's validation-unseen (58 to 63%), well below final accuracy on the usual split | **Failed**, on one stream of the two (4 of 8 cells meet both conditions). On `seed:random` all four arms are inside 58-63 (58.4 to 60.3) and 5.6 to 9.3 points below the old final accuracy, all real. On `seed` all four are at 51 to 52%, outside the band and 9 to 10 points below M1's unseen (section 5); there the "well below final accuracy" half holds (13.6 to 17.3 points) and the level half does not. |
| (c) | A larger memory brings no real gain over fine-tuning for PDCL on any of the four streams; for full-memory ER it brings a real gain on `seed:random` only | **Failed, both halves.** PDCL with a larger memory gains really on `seed:random` (**+0.79** at 1,000, **+1.41** at full) and on `active` (**+1.70**, **+2.01**); nulls on `seed` and `family`. Full-memory ER gains on `seed:random` (**+1.52 ± 0.21**) and on `active` (**+3.27 ± 0.20**); nulls on `seed` (+0.35) and `family` (+0.81). |
| (d) | PDCL is not below fine-tuning beyond two standard errors in any cell | **Held.** All twelve stream-average cells (three memory sizes x four streams) are at or above fine-tuning, from −0.02 ± 0.31 (`family`, memory 1,000) to **+2.01 ± 0.13** (`active`, full). The 48 cells by held-out task, not part of the registered reading, contain no real negative either. |
| (e) | On `active` the differences between methods are carried by held-out tasks whose binder rate differs from the last trained task's | **Failed**, read through the label-prior account fixed in the script before any result (every held-out task of `active` differs from the last trained task by at least 0.22, so the literal contrast cannot be drawn on this stream). 7 of 12 by-task differences are real, but two have the wrong sign (ER − FT on held-out 1 **−2.01 ± 0.66**, predicted a gain; joint − FT on held-out 3 **+1.92 ± 0.34**, predicted a loss) and all three comparisons are largest on held-out task 0, not on held-out task 1, whose rate is furthest from the last trained task's (0.46 against 0.25). The weaker statement is true: the differences are carried by one held-out task, and it is a label-prior case (section 4). |

Four of five failed. The common cause is A2's, in the other direction: I expected the
natural streams to show nothing on the held-out task, but `active` (swing 0.46) behaves
like A2's skew streams, and `family` gives replay a real gain that its final accuracy
denied.

## 7. Limits

- Four tasks, so four held-out choices per stream; three training tasks instead of four.
- Most "old" cells outside the four main arms exist only on `seed` (S2 ran the memory and
  weight grid there); the old column of `seed:random`, `family` and `active` is limited to
  joint, fine-tuning, ER (200) and PDCL (200).
- The old numbers come from other experiments' runs (A7, S2, S3, P2) under the whole-stream
  protocol, so new − old mixes the metric with the protocol; the "bridge" column of
  `results/u2_tables.md` (final accuracy of the three training tasks in the new runs)
  separates the two and has the sign of the old number in every cell where the old
  difference is real.
- The by-task reading of `active` rests on accuracies alone; predicted positive rates are
  not logged.

## 8. Is there a natural stream where memory beats fine-tuning, and where does PDCL stand?

Yes, on three of the four, but the gains are small and only one of them is about
retention. On `active` every memory arm beats fine-tuning (ER w=0.03 **+1.47**, PDCL
**+1.27**, ER at full memory **+3.27**), and section 4 shows the whole gain sits on the
single held-out task whose binder rate is far from the last trained task's — the
label-prior effect A2 found on the constructed skew streams, now in a model-chosen stream
that was built without labels. On `seed:random` replay and PDCL need a memory of 1,000 or
more to gain anything real (**+0.92** to **+1.52** for ER, **+0.79** to **+1.41** for
PDCL); at memory 200 they are at or below fine-tuning. On `family` replay with memory 200
gains **+1.74** while PDCL gains nothing. On `seed` — the stream with by far the most
forgetting in the old metric (9.8 points) — nothing works: every arm is within 0.4 of
fine-tuning at 51 to 52% accuracy, and joint training itself gains only +1.06. So the
stream whose forgetting a memory method could repair is the one where held-out accuracy is
flat, and the stream where memory helps most is the one whose label prior shifts. PDCL
stands where A2 left it: it is never below fine-tuning (prediction (d) held in all 12 cells
and all 48 by-task cells), it gains where there is a label prior to correct (`active`) and
where the memory is large (`seed:random`), and it is the better of the two methods exactly
where replay at weight 1 overshoots (`active` at memory 200, **+1.13** over ER;
`seed:random`, **+0.91**); but it does not reach replay where replay really gains — 1.6
points below it on `family` at memory 200 and 1.3 below full-memory ER on `active`.
Restraint, not retention, remains its merit.

## Five-line summary

1. Four of the five registered predictions failed: (a) replay gains a real point on `family`, (c) a larger memory gains for PDCL on `seed:random` and `active` and for full-memory ER on `active` as well, (e) the gains on `active` are not carried by the task I named, (b) holds on `seed:random` and fails on `seed`; only (d) held — PDCL is below fine-tuning in none of the 60 cells.
2. On the paper's metric a memory method does beat fine-tuning on a natural stream: `active` (+1.3 to +3.3 points, every arm), `family` (replay at memory 200, +1.7) and `seed:random` with memory 1,000 or more (+0.8 to +1.5).
3. The `active` gains are a label prior, not retention: all of them sit on the one held-out task (rate 0.54) that the last trained task (rate 0.29) mispredicts, where fine-tuning falls to 60.2% and joint training gains +9.8.
4. On `seed`, the stream that forgets most in whole-stream accuracy, held-out accuracy is flat at 51 to 52% for all ten arms, 9 to 10 points below M1's validation-unseen — grouping by first design round makes the held-out antibodies systematically unlike the trained ones; on `seed:random` held-out accuracy equals M1's unseen within a point.
5. PDCL never costs accuracy and is above replay where replay overshoots (`active` and `seed:random` at memory 200, +0.9 to +1.1), but it is 1.6 below replay on `family` and 1.3 below full-memory replay on `active`: its merit is still restraint, not retention.
