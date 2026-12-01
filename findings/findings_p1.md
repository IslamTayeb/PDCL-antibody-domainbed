# P1. Held-out constraints at larger memory

Branch `worktree-agent-a374c4a62ff9c6fcf`. Design: `findings.md`, section 0e, P1, followed
without change. 760 runs under `outputs/p1` (spec `results/p1_sweeps.json`, raw logs in
`results/runs_p1.tar.xz`), ten seeds per setting (0–9), 4,000 steps (1,000 per task),
GPU 5, one process, trainer `domainbed/scripts/train_batched.py`. Every number below is
written by `python -m domainbed.scripts.p1_analysis` from the raw runs into
`results/p1_tables.md` (21 tables) and `results/p1_runs.csv`. "a ± b" is mean ± standard
error over the ten seeds, differences are paired by seed, and a difference is called real
(bold) only beyond two standard errors.

Arms, as in F1: fine-tuning; ER with replay weight 0.01, 0.03, 0.1, 0.3, 1, 3; default
PDCL (`PDCL_RS`, constraints measured on the replayed stored examples); PDCL split
(`dual_source: "split"`: half of the memory is replayed, the other half is held back and
the constraints are measured on it); PDCL oracle (`dual_source: "val"`: measured on the
validation set, not deployable). Streams `skew:0.9`, `skew:0.95`, `agrate`, `aglen`;
memory 1,000 and 3,000. ER* is ER at the split-seed best weight (V3's procedure: the
weight picked on seeds 0–4 is scored on seeds 5–9 and the reverse).

**One setting the registration left open.** The memory is filled from a staging pool of
the current task (`pool_size`, default 1,000). With the default pool a memory of 3,000
cannot be filled, and in the split arm the replayed half would take the whole pool and
leave the held-back half of the first task empty. All memory-3,000 runs (every arm) use
`pool_size: 3000`, as R1 did for its memory-3,000 runs; memory-1,000 runs keep the
default, as in F1. A first launch with the default pool was stopped during its first
batch (fine-tuning only) and none of its runs is used.

## Answer

**The registered prediction fails as stated.** It asked for split to close at least half
of the oracle's gain over default PDCL on each of the three streams with forgetting. It
does so on `agrate` at both memory sizes, fails on `skew:0.9` at memory 1,000, and in the
other three skew cells there is no gain to close because the oracle is not above default
PDCL there. The safety clause holds: on `aglen` split is not more than two standard
errors below fine-tuning at either memory size.

**The split variant is worse than default PDCL in all four skew cells, by more than two
standard errors each (−0.69 to −1.92 points), and better only on `agrate` (+3.54, +2.30),
the one stream where the oracle also gains.** Larger halves did not make the held-out
variant work on the skewed streams. What changed against memory 200 is the oracle, not
split: at these sizes honest measurement itself no longer helps on the skewed streams
(oracle − default: +0.77, −1.24, −0.39, −0.58; two of the four are real losses), and
default PDCL is already level with tuned replay there (within two standard errors of ER*
in three of four skew cells).

## Main table

Paired differences in final accuracy, points (table T3).

| Stream | Memory | PDCL − FT | split − FT | oracle − FT | oracle − PDCL | split − PDCL | PDCL − ER* | split − ER* | oracle − ER* | w* (0–4 / 5–9) |
|---|---|---|---|---|---|---|---|---|---|---|
| skew:0.9 | 1000 | **+9.07 ± 0.51** | **+8.38 ± 0.40** | **+9.84 ± 0.53** | **+0.77 ± 0.35** | **-0.69 ± 0.28** | -0.40 ± 0.36 | **-1.10 ± 0.29** | +0.37 ± 0.33 | 0.3 / 3 |
| skew:0.9 | 3000 | **+11.28 ± 0.57** | **+10.08 ± 0.53** | **+10.05 ± 0.69** | **-1.24 ± 0.31** | **-1.21 ± 0.42** | +0.50 ± 0.38 | -0.71 ± 0.40 | **-0.74 ± 0.32** | 0.3 / 1 |
| skew:0.95 | 1000 | **+14.39 ± 0.45** | **+12.47 ± 0.36** | **+14.00 ± 0.46** | -0.39 ± 0.37 | **-1.92 ± 0.30** | +0.07 ± 0.34 | **-1.85 ± 0.32** | -0.31 ± 0.26 | 3 / 3 |
| skew:0.95 | 3000 | **+15.05 ± 0.46** | **+14.20 ± 0.52** | **+14.48 ± 0.41** | **-0.58 ± 0.16** | **-0.86 ± 0.38** | **-0.60 ± 0.27** | **-1.46 ± 0.35** | **-1.18 ± 0.25** | 1 / 1 |
| agrate | 1000 | **+9.39 ± 0.54** | **+12.93 ± 0.51** | **+12.94 ± 0.42** | **+3.55 ± 0.81** | **+3.54 ± 0.85** | **-3.84 ± 0.69** | -0.30 ± 0.38 | -0.29 ± 0.29 | 0.3 / 0.3 |
| agrate | 3000 | **+11.14 ± 0.34** | **+13.44 ± 0.57** | **+14.26 ± 0.40** | **+3.12 ± 0.65** | **+2.30 ± 0.82** | **-3.35 ± 0.62** | **-1.05 ± 0.34** | -0.23 ± 0.30 | 0.3 / 0.3 |
| aglen | 1000 | **+0.47 ± 0.10** | -0.10 ± 0.34 | +0.61 ± 0.31 | +0.14 ± 0.27 | -0.57 ± 0.32 | +0.26 ± 0.24 | -0.31 ± 0.18 | +0.40 ± 0.23 | 0.01 / 0.03 |
| aglen | 3000 | +0.11 ± 0.15 | +0.50 ± 0.42 | +0.09 ± 0.22 | -0.02 ± 0.11 | +0.40 ± 0.39 | -0.80 ± 0.41 | **-0.40 ± 0.19** | **-0.82 ± 0.35** | 0.3 / 0.3 |

Final accuracy of every arm, % (table T1; columns are "stream, memory"; fine-tuning has
no memory and is the same ten runs under both sizes).

| Method | skew:0.9, 1000 | skew:0.9, 3000 | skew:0.95, 1000 | skew:0.95, 3000 | agrate, 1000 | agrate, 3000 | aglen, 1000 | aglen, 3000 |
|---|---|---|---|---|---|---|---|---|
| Fine-tuning | 57.42 ± 0.51 | 57.42 ± 0.51 | 52.57 ± 0.32 | 52.57 ± 0.32 | 54.05 ± 0.23 | 54.05 ± 0.23 | 68.00 ± 0.44 | 68.00 ± 0.44 |
| ER w=0.01 | 59.03 ± 0.62 | 58.96 ± 0.62 | 53.95 ± 0.39 | 53.95 ± 0.38 | 57.65 ± 0.55 | 57.63 ± 0.48 | 68.46 ± 0.46 | 68.37 ± 0.44 |
| ER w=0.03 | 61.51 ± 0.61 | 61.42 ± 0.52 | 57.31 ± 0.55 | 56.80 ± 0.56 | 63.83 ± 0.56 | 64.13 ± 0.69 | 68.29 ± 0.41 | 68.55 ± 0.35 |
| ER w=0.1 | 65.66 ± 0.49 | 65.90 ± 0.41 | 63.47 ± 0.30 | 63.32 ± 0.33 | 66.74 ± 0.43 | 67.29 ± 0.23 | 67.91 ± 0.44 | 68.59 ± 0.41 |
| ER w=0.3 | 67.00 ± 0.44 | 68.37 ± 0.40 | 65.73 ± 0.33 | 67.77 ± 0.37 | 67.29 ± 0.36 | 68.54 ± 0.14 | 67.57 ± 0.39 | 68.91 ± 0.39 |
| ER w=1 | 66.78 ± 0.27 | 68.44 ± 0.25 | 66.13 ± 0.32 | 68.23 ± 0.20 | 66.84 ± 0.33 | 68.02 ± 0.27 | 67.12 ± 0.34 | 68.04 ± 0.44 |
| ER w=3 | 66.93 ± 0.32 | 67.92 ± 0.15 | 66.89 ± 0.33 | 67.41 ± 0.34 | 65.94 ± 0.27 | 67.10 ± 0.30 | 66.39 ± 0.31 | 67.93 ± 0.45 |
| PDCL | 66.49 ± 0.43 | 68.70 ± 0.32 | 66.96 ± 0.31 | 67.63 ± 0.32 | 63.44 ± 0.69 | 65.20 ± 0.53 | 68.47 ± 0.44 | 68.11 ± 0.46 |
| PDCL split | 65.80 ± 0.24 | 67.50 ± 0.38 | 65.04 ± 0.33 | 66.77 ± 0.46 | 66.98 ± 0.34 | 67.49 ± 0.36 | 67.90 ± 0.47 | 68.50 ± 0.44 |
| PDCL oracle | 67.26 ± 0.25 | 67.47 ± 0.29 | 66.58 ± 0.30 | 67.05 ± 0.32 | 66.99 ± 0.26 | 68.31 ± 0.28 | 68.61 ± 0.37 | 68.09 ± 0.46 |
| ER, split-seed best w | 66.89 ± 0.33 | 68.20 ± 0.21 | 66.89 ± 0.33 | 68.23 ± 0.20 | 67.29 ± 0.36 | 68.54 ± 0.14 | 68.21 ± 0.42 | 68.91 ± 0.39 |
| w picked on seeds 0–4 / 5–9 | 0.3 / 3 | 0.3 / 1 | 3 / 3 | 1 / 1 | 0.3 / 0.3 | 0.3 / 0.3 | 0.01 / 0.03 | 0.3 / 0.3 |

Same-seed and split-seed numbers against the best fixed weight are side by side in T4;
no comparison changes sign between them, and two change class (split on `skew:0.9`,
memory 3,000, and on `aglen`, memory 1,000, are real under same-seed selection and nulls
under split-seed selection).

## The registered prediction, cell by cell

Part 1 (T6): split closes at least half of the oracle's gain over default PDCL. Defined
only where oracle − PDCL is positive and beyond two standard errors. In two of the three
"no gain" cells the oracle is below default PDCL by more than two standard errors.

| Stream | Memory | oracle − PDCL | gain beyond 2 SE | split − PDCL | share closed | split − halfway point | Outcome |
|---|---|---|---|---|---|---|---|
| skew:0.9 | 1000 | **+0.77 ± 0.35** | yes | **-0.69 ± 0.28** | -90% | **-1.08 ± 0.21** | **failed** |
| skew:0.9 | 3000 | **-1.24 ± 0.31** | no | **-1.21 ± 0.42** | — | -0.59 ± 0.37 | **no gain to close** |
| skew:0.95 | 1000 | -0.39 ± 0.37 | no | **-1.92 ± 0.30** | — | **-1.73 ± 0.34** | **no gain to close** |
| skew:0.95 | 3000 | **-0.58 ± 0.16** | no | **-0.86 ± 0.38** | — | -0.57 ± 0.33 | **no gain to close** |
| agrate | 1000 | **+3.55 ± 0.81** | yes | **+3.54 ± 0.85** | 100% | **+1.76 ± 0.51** | **held** |
| agrate | 3000 | **+3.12 ± 0.65** | yes | **+2.30 ± 0.82** | 74% | +0.74 ± 0.55 | **held** |

"Split − halfway point" is split − (PDCL + oracle)/2 per seed. On `agrate` at memory
3,000 the criterion is met at the point estimate (74%) but split is not above the halfway
point by two standard errors.

Part 2 (T7): on `aglen` split is not more than two standard errors below fine-tuning.

| Stream | Memory | split − FT | in SE | Outcome | PDCL − FT | oracle − FT | ER w=1 − FT |
|---|---|---|---|---|---|---|---|
| aglen | 1000 | -0.10 ± 0.34 | -0.3 | **held** | **+0.47 ± 0.10** | +0.61 ± 0.31 | -0.88 ± 0.53 |
| aglen | 3000 | +0.50 ± 0.42 | +1.2 | **held** | +0.11 ± 0.15 | +0.09 ± 0.22 | +0.04 ± 0.45 |

Count: part 1 held in 2, failed in 1, no gain to close in 3 of 6 cells; part 2 held in 2
of 2. The caveat written at registration (F1 found no oracle gain at memory 1,000 on the
skew streams) applied to three of the four skew cells; in the fourth the oracle's gain is
small (+0.77 ± 0.35) and split moves the other way.

## Dual variables and the three losses

Dual variables, mean over the checkpoints after each task's phase and over earlier tasks
(T8; values at the last step and per task in T9, T10):

| Method | skew:0.9, 1000 | skew:0.9, 3000 | skew:0.95, 1000 | skew:0.95, 3000 | agrate, 1000 | agrate, 3000 | aglen, 1000 | aglen, 3000 |
|---|---|---|---|---|---|---|---|---|
| PDCL | 0.560 ± 0.008 | 0.758 ± 0.012 | 0.864 ± 0.018 | 1.092 ± 0.014 | 0.034 ± 0.001 | 0.053 ± 0.001 | 0.004 ± 0.001 | 0.006 ± 0.001 |
| PDCL split | 5.289 ± 0.192 | 2.507 ± 0.113 | 6.510 ± 0.149 | 2.760 ± 0.083 | 0.718 ± 0.099 | 0.322 ± 0.036 | 0.064 ± 0.013 | 0.032 ± 0.005 |
| PDCL oracle | 3.017 ± 0.128 | 1.828 ± 0.097 | 3.739 ± 0.185 | 2.053 ± 0.099 | 0.275 ± 0.028 | 0.139 ± 0.010 | 0.006 ± 0.002 | 0.004 ± 0.001 |

Split's duals are not too small. They are 1.3 to 2.6 times the oracle's in every cell
with forgetting and eight to ten times the oracle's on `aglen` (still small there: 0.03
to 0.06).

Split arm, loss of an earlier task at the checkpoint on its phase boundary (memory just
filled, constraint level just set) and its mean rise over the later checkpoints (T15):

| Quantity | skew:0.9, 1000 | skew:0.9, 3000 | skew:0.95, 1000 | skew:0.95, 3000 | agrate, 1000 | agrate, 3000 | aglen, 1000 | aglen, 3000 |
|---|---|---|---|---|---|---|---|---|
| replayed half, at the phase boundary | 0.422 ± 0.012 | 0.469 ± 0.011 | 0.372 ± 0.009 | 0.471 ± 0.010 | 0.513 ± 0.002 | 0.522 ± 0.003 | 0.477 ± 0.007 | 0.478 ± 0.004 |
| replayed half, rise afterwards | **-0.349 ± 0.011** | **-0.251 ± 0.009** | **-0.312 ± 0.009** | **-0.266 ± 0.007** | **-0.198 ± 0.020** | **-0.073 ± 0.008** | -0.002 ± 0.008 | **+0.028 ± 0.003** |
| held-back half, at the phase boundary | 0.423 ± 0.012 | 0.486 ± 0.009 | 0.359 ± 0.008 | 0.469 ± 0.008 | 0.522 ± 0.005 | 0.525 ± 0.004 | 0.463 ± 0.006 | 0.475 ± 0.003 |
| held-back half, rise afterwards | **+0.576 ± 0.021** | **+0.214 ± 0.014** | **+0.728 ± 0.025** | **+0.220 ± 0.012** | **+0.199 ± 0.019** | **+0.090 ± 0.005** | **+0.051 ± 0.005** | **+0.045 ± 0.002** |
| validation, at the phase boundary | 0.596 ± 0.011 | 0.598 ± 0.011 | 0.544 ± 0.016 | 0.585 ± 0.011 | 0.620 ± 0.005 | 0.616 ± 0.004 | 0.549 ± 0.004 | 0.549 ± 0.004 |
| validation, rise afterwards | **+0.518 ± 0.018** | **+0.175 ± 0.017** | **+0.720 ± 0.019** | **+0.216 ± 0.020** | **+0.201 ± 0.012** | **+0.086 ± 0.004** | **+0.036 ± 0.004** | **+0.027 ± 0.003** |
| held-back rise − validation rise | **+0.059 ± 0.013** | **+0.039 ± 0.013** | +0.008 ± 0.027 | +0.004 ± 0.014 | -0.002 ± 0.007 | +0.004 ± 0.002 | **+0.014 ± 0.005** | **+0.017 ± 0.003** |
| validation − held-back, at the boundary | **+0.173 ± 0.014** | **+0.111 ± 0.009** | **+0.185 ± 0.017** | **+0.115 ± 0.007** | **+0.098 ± 0.009** | **+0.090 ± 0.007** | **+0.085 ± 0.009** | **+0.073 ± 0.005** |

Does the held-back half still measure the task at these sizes? **It measures the change,
not the level.**

- *The change, yes.* After the boundary the loss on the held-back half rises with the
  validation loss: the two rises differ by 0.06 at most and by less than two standard
  errors in four of eight cells, while the loss on the replayed half falls (it is being
  memorised). Averaged over the later checkpoints the held-back loss is 0.08 to 0.18
  below validation on the three streams with forgetting, against 0.23 to 1.06 for the
  replayed half of the same runs (T14). The held-back half is not small: for the first
  task, about 350 distinct examples when first stored at memory 1,000 and about 540 at
  memory 3,000; at the last step 140 to 175 and 300 to 490 distinct examples per task
  (T20).
- *The level, no.* At the boundary the held-back half has the same loss as the replayed
  half (0.42 against 0.42 on `skew:0.9`, memory 1,000) and sits 0.07 to 0.19 below
  validation in every cell, all real: these examples were training data during the
  task's own phase. The constraint level is set on them (ε of task 0 on `skew:0.9`,
  memory 1,000: 0.257 for split, 0.317 for the oracle; T11), so the same rise in loss
  reads as a larger violation. Measured loss minus ε after the boundary (T12): split
  +0.598 against oracle +0.285 on `skew:0.9`, memory 1,000; +0.744 against +0.368 on
  `skew:0.95`. Hence duals above the oracle's. This is the reading F1 gave at memory 200
  (exploratory there); the gap at the boundary shrinks from memory 1,000 to 3,000 but
  does not go away.
- *Why larger duals do not pay on the skew streams (exploratory).* Both honest arms buy
  lower forgetting than default PDCL at memory 1,000 on `skew:0.9` (12.7 and 8.0 points
  against 16.1; T2), and pay for it on the current task: accuracy of each task at the
  end of its own phase, against fine-tuning, −11.8 for default, −15.2 for split, −18.2
  for the oracle (T17). At these memory sizes the two cancel or worse. Split also replays
  half the memory. On `agrate` learning the current task costs under a point for every
  arm, so the larger duals are nearly free, and both honest arms gain 2.3 to 3.6 points.
- Default PDCL still sees its constraints as met while they are not: its measured loss is
  below ε in every cell (T12) while validation loss minus stored loss is 0.25 to 0.54 on
  the skew streams (T14). The memorisation gap is still there at memory 3,000; closing
  it no longer raises accuracy on the skew streams.

## Is this a positive result for a deployable PDCL variant?

No. Holding back half of the memory for the dual update does not give a PDCL that is at
least as good as default PDCL across these streams. It is a real loss against default
PDCL in all four skew cells (−0.69 ± 0.28, −1.21 ± 0.42, −1.92 ± 0.30, −0.86 ± 0.38) and
a real loss against tuned replay in three of them (−1.10, −1.85, −1.46; the fourth is
−0.71 ± 0.40, a null). It is a real gain against default PDCL on `agrate` (+3.54 ± 0.85,
+2.30 ± 0.82), where it reaches tuned replay at memory 1,000 (−0.30 ± 0.38) and stays
1.05 ± 0.34 below it at memory 3,000. It is safe on `aglen` against fine-tuning (−0.10 ±
0.34, +0.50 ± 0.42), though at memory 3,000 it is 0.40 ± 0.19 below ER*. So the result is
mixed, with the sign depending on the stream, and the registered prediction, which
required all three streams with forgetting, fails. The account behind it is only half
supported: the held-back half does track forgetting at these sizes, but (i) its
constraint level is still set too low because the examples were trained on, so split
overshoots the oracle, and (ii) on the skew streams even the oracle is no longer better
than default PDCL, so there was nothing for a deployable variant to recover.

## Limits

- Runs are not reproducible to the digit across batch compositions. The memory-1,000
  cells that F1 also ran (same seeds and settings, different batches) differ from F1 by
  up to 1.9 points in a single run and by −0.46 to +0.55 in the mean; 4 of the 21 paired
  P1 − F1 differences of replay or PDCL arms are beyond two standard errors (split on
  `skew:0.9` +0.51 ± 0.20 and on `skew:0.95` +0.35 ± 0.16, ER w=3 on `skew:0.95`, ER
  w=0.03 on `aglen`; T21). Fine-tuning is identical. F1's finding for split at memory
  1,000 on the skew streams (−1.45, −2.01 against default) has the same sign and class
  here (−0.69, −1.92).
- The size of the held-back half is not in the sweep's logs. It comes from a rerun of the
  split arm (80 runs, `results/p1_heldn_sweeps.json`, `outputs/p1_heldn`, in the same
  archive) with two log fields added to the trainer (`held_n_k`, `held_unique_k`; logging
  only). For the reason above these reruns differ from the sweep's runs by up to 2.9
  points in a single run; they are used for the sizes in T20 only.
- `pool_size` is 3,000 at memory 3,000 and 1,000 at memory 1,000 (see top). The pool
  samples the minibatch stream, so stored examples contain duplicates (about 800 distinct
  in 1,000), and in the split arm the held-back half of a new task is filled from what
  the replayed half left: about 400 instead of 500 at memory 1,000 and about 750 instead
  of 1,500 at memory 3,000 when first stored (T20).
- Split differs from default PDCL in two ways (measurement and half the replayed memory).
  A split whose held-back half is also kept out of training during the task's own phase,
  which is what the level problem above points to, was not in the design and was not run.
- The oracle reads validation data during training. ER* is the best of six weights picked
  on the other half of the seeds; the two halves pick the same weight in five of eight
  cells (T4).
- One model, one dataset, four tasks, 1,000 steps per task, dual step 0.01, ε scale 1.1.
  The loss and dual tables are descriptive; only T6 and T7 were registered.

## Five-line summary

1. Registered prediction: fails as stated. Split closes at least half of the oracle's gain on `agrate` (100%, 74%), fails on `skew:0.9` at memory 1,000 (−90%), and three skew cells have no oracle gain to close; safety on `aglen` holds at both sizes.
2. Split is a real loss against default PDCL in all four skew cells (−0.69 to −1.92) and a real gain only on `agrate` (+3.54, +2.30).
3. At memory 1,000 and 3,000 the oracle itself no longer beats default PDCL on the skew streams (+0.77, −1.24, −0.39, −0.58); default PDCL is within two standard errors of tuned replay in three of four skew cells, but 3.4 to 3.8 points below it on `agrate`.
4. The held-back half tracks the rise of validation loss (difference at most 0.06) but starts 0.07 to 0.19 below it because it was trained on, so its ε is too low and split's duals are 1.3 to 2.6 times the oracle's.
5. Not a positive result for a deployable PDCL variant: negative on the skew streams, positive on `agrate`, safe on `aglen`.
