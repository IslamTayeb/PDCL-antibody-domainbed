# A2. The headline results under the paper's metric

Design and predictions: `findings.md`, section 0f, item A2, followed without change.
Spec `results/a2_sweeps.json`; analysis `python -m domainbed.scripts.a2_analysis`, which
recomputes every number from the raw runs; per-run table `results/a2_runs.csv`; all
tables `results/a2_tables.md`; raw logs `results/runs_a2.tar.xz`.

**Old** = whole-stream final accuracy (four tasks, 4,000 steps, validation accuracy at the
last step averaged over the tasks; from the existing run tables of E1, R1, F1, E2).
**New** = the metric of `paper/main.tex`: one task held out, the three others trained in
stream order for 1,000 steps each, test accuracy on the held-out task of the checkpoint
with the lowest validation loss inside the final phase, averaged over the four held-out
tasks within a seed. Ten seeds; every difference is paired by seed; mean ± standard
error; **bold** = beyond two standard errors ("real"); everything else is a null.

## Caveat, to be read before any number (registered in section 0f)

The held-out task of a skew stream shares its binder rate with one training task, so on
those streams the new metric mixes retention with label-shift transfer. The data show
that it is mostly the second: section 2 reports the skew streams, and `agrate`,
separately by the binder rate of the held-out task, and the gains and losses follow the
binder rate of the last trained task. On `aglen` and `target` the held-out task is a set
of antigens never trained on and every method is below 50%, so differences there are
among models that all fail.

## Runs and checks

- 3,320 new runs, all finished and verified (31 checkpoints each, arguments equal to the
  spec): E1 dial 1,120, R1 720, F1 480, E2 1,000. Reused, as registered: E2's 320
  leave-one-task-out runs (`results/e2_runs_loo.csv`: joint, fine-tuning, ER, PDCL on
  `aglen` and `skew:0.9`). Memory 200 of R1, default PDCL of F1 and weight 1 of E2 are
  the E1 runs (same configuration) and were not run twice.
- Protocol copied from E2's leave-one-task-out set: 3,000 steps, checkpoint every 100
  steps, default hyperparameters, memory 200 unless varied; `full_memory` and
  `pool_size: 3000` at memory 3,000 as in R1.
- The spec drafted by the stopped agent was compared with the registered design and the
  specs of E1, E2, R1, F1; it matches and was used unchanged. 40 runs (joint, `rounds`)
  come from that agent's worktree.
- The runs carry three code hashes (40 / 680 / 2,600 runs): `streams.py` gained new
  streams and `train_batched.py` gained the `replay_mask` option (off by default) while
  A2 was paused. Neither changes what these runs compute.
- The runs were made on GPUs 0, 5 and 6 as the user allowed, in up to four processes.
  The batched trainer's random draws depend on which runs share a batch, so reruns are
  statistically equivalent, not bit-identical (eight of E2's leave-one-out runs rerun:
  held-out accuracy within 1.7 points per run).
- **The oracle with a task held out.** `dual_source: "val"` reads the validation splits
  of the run's training tasks only (`job.train_envs` in `train_batched.py`); no example of
  the held-out task is used in training. The same validation splits choose the
  checkpoint, for every method, so the oracle measures its constraints on the data that
  selects its checkpoint.
- About 200 paired differences are tested here. At ten seeds about 8% cross two standard
  errors by chance, so single cells just past the line (for example `aglen`, memory
  3,000, PDCL − FT −0.24 ± 0.10) should not be read alone.

## 1. E1 dial

Levels, held-out test accuracy (%):

| Stream | Joint | Fine-tuning | ER | PDCL |
|---|---|---|---|---|
| rounds | 66.61 ± 0.18 | 65.87 ± 0.24 | 64.11 ± 0.39 | 65.82 ± 0.21 |
| aglen (E2's runs) | 47.39 ± 0.47 | 47.53 ± 0.33 | 48.19 ± 0.32 | 47.38 ± 0.35 |
| target | 48.16 ± 0.82 | 48.72 ± 0.49 | 48.74 ± 0.69 | 48.75 ± 0.59 |
| agrate | 39.19 ± 0.31 | 47.74 ± 0.60 | 42.41 ± 0.56 | 43.94 ± 0.39 |
| skew:0.6 | 68.31 ± 0.13 | 67.38 ± 0.13 | 66.40 ± 0.17 | 67.20 ± 0.19 |
| skew:0.7 | 64.84 ± 0.25 | 63.41 ± 0.27 | 63.72 ± 0.43 | 64.35 ± 0.20 |
| skew:0.8 | 60.41 ± 0.24 | 54.54 ± 0.41 | 59.42 ± 0.46 | 58.44 ± 0.33 |
| skew:0.9 (E2's runs) | 54.02 ± 0.28 | 39.66 ± 0.73 | 52.40 ± 0.43 | 51.18 ± 0.43 |
| skew:0.95 | 49.81 ± 0.29 | 29.44 ± 0.24 | 47.22 ± 0.68 | 47.29 ± 0.74 |

Paired differences, old next to new. "Bridge" is the old kind of metric on the new runs
(validation accuracy at the last step over the three training tasks); it shows whether a
change comes from the metric or from the shorter stream.

| Stream | Difference | Old: final accuracy | New: held-out | Bridge | Old → new |
|---|---|---|---|---|---|
| rounds | ER − FT | +0.30 ± 0.35 | **−1.76 ± 0.40** | −0.04 ± 0.44 | null before, real now |
| rounds | PDCL − FT | +0.08 ± 0.24 | −0.05 ± 0.13 | +0.21 ± 0.12 | null in both |
| rounds | PDCL − ER | −0.22 ± 0.24 | **+1.71 ± 0.37** | +0.25 ± 0.38 | null before, real now |
| aglen | ER − FT | **−2.48 ± 0.49** | **+0.66 ± 0.15** | **−1.83 ± 0.45** | reverses |
| aglen | PDCL − FT | +0.24 ± 0.15 | −0.15 ± 0.13 | **+0.23 ± 0.08** | null in both |
| aglen | PDCL − ER | **+2.72 ± 0.45** | **−0.81 ± 0.16** | **+2.06 ± 0.42** | reverses |
| target | ER − FT | **−1.62 ± 0.60** | +0.01 ± 0.58 | −0.52 ± 0.28 | weakens to a null |
| target | PDCL − FT | **+0.84 ± 0.37** | +0.03 ± 0.30 | **+0.68 ± 0.23** | weakens to a null |
| target | PDCL − ER | **+2.46 ± 0.36** | +0.02 ± 0.58 | **+1.20 ± 0.38** | weakens to a null |
| agrate | ER − FT | **+10.31 ± 0.50** | **−5.33 ± 0.86** | **+9.30 ± 0.46** | reverses |
| agrate | PDCL − FT | **+5.65 ± 0.33** | **−3.81 ± 0.58** | **+5.48 ± 0.18** | reverses |
| agrate | PDCL − ER | **−4.66 ± 0.48** | **+1.52 ± 0.70** | **−3.82 ± 0.39** | reverses |
| skew:0.6 (swing 0.20) | ER − FT | −0.79 ± 0.46 | **−0.98 ± 0.17** | **−0.76 ± 0.18** | null before, real now |
| skew:0.6 | PDCL − FT | −0.01 ± 0.15 | −0.18 ± 0.13 | +0.14 ± 0.09 | null in both |
| skew:0.6 | PDCL − ER | +0.78 ± 0.52 | **+0.80 ± 0.23** | **+0.90 ± 0.13** | null before, real now |
| skew:0.7 (0.40) | ER − FT | +0.06 ± 0.58 | +0.31 ± 0.51 | −0.14 ± 0.26 | null in both |
| skew:0.7 | PDCL − FT | +0.17 ± 0.17 | **+0.94 ± 0.21** | **+0.37 ± 0.08** | null before, real now |
| skew:0.7 | PDCL − ER | +0.11 ± 0.58 | +0.63 ± 0.56 | **+0.51 ± 0.22** | null in both |
| skew:0.8 (0.60) | ER − FT | +0.95 ± 0.55 | **+4.87 ± 0.60** | **+1.99 ± 0.26** | null before, real now |
| skew:0.8 | PDCL − FT | +0.02 ± 0.45 | **+3.90 ± 0.52** | **+1.40 ± 0.25** | null before, real now |
| skew:0.8 | PDCL − ER | −0.93 ± 0.47 | **−0.97 ± 0.42** | **−0.59 ± 0.28** | null before, real now |
| skew:0.9 (0.80) | ER − FT | **+5.44 ± 0.42** | **+12.74 ± 0.94** | **+4.59 ± 0.28** | holds, larger |
| skew:0.9 | PDCL − FT | **+4.07 ± 0.34** | **+11.52 ± 0.82** | **+3.64 ± 0.30** | holds, larger |
| skew:0.9 | PDCL − ER | **−1.37 ± 0.39** | **−1.22 ± 0.47** | **−0.95 ± 0.26** | holds |
| skew:0.95 (0.90) | ER − FT | **+8.89 ± 0.47** | **+17.78 ± 0.61** | **+6.82 ± 0.21** | holds, larger |
| skew:0.95 | PDCL − FT | **+7.43 ± 0.43** | **+17.85 ± 0.71** | **+6.76 ± 0.23** | holds, larger |
| skew:0.95 | PDCL − ER | **−1.46 ± 0.31** | +0.07 ± 0.41 | −0.07 ± 0.14 | weakens to a null |

Joint − FT (table E1-2): holds on `rounds` (+3.56 → **+0.74 ± 0.27**) and on every skew
stream; a null on `aglen` and `target`; reverses on `agrate` (**−8.55 ± 0.75**).

- The bridge column has the sign of the old number wherever the old difference was
  real (not always beyond two standard errors). So the changes come from the metric,
  not from the shorter stream.
- **`rounds`, the benchmark itself.** Replay with memory 200 is 1.8 points below
  fine-tuning on the held-out round and PDCL is at fine-tuning, 1.7 above replay. In
  final accuracy the three were equal. This is the paper's pattern, on the paper's
  metric. The same holds at the last step (ER − FT −1.37 ± 0.33).
- **`aglen`, `target`.** Old: replay hurts, PDCL avoids it. New: reversed on `aglen`
  by 0.7 to 0.8 points, a null on `target`, at 47 to 49% accuracy for every method.
- **`agrate`.** Every sign reverses, joint training included. Section 2 shows this is a
  label-prior effect.
- **Skew dial.** Gains of ER and PDCL over fine-tuning are larger than in final accuracy
  and start earlier (swing 0.60; PDCL 0.40). Section 2 shows what they consist of.

## 2. By binder rate of the held-out task (the registered caveat, checked)

Skew streams: tasks 0 and 2 have the high binder rate, 1 and 3 the low one (`skew:0.9`:
0.91 / 0.11 / 0.91 / 0.11). When task 1 is held out the last trained task (3) has its
binder rate; in the three other cases the last trained task has the opposite rate.

| Stream | Held-out tasks | Joint | FT | ER | PDCL | ER − FT | PDCL − FT | PDCL − ER |
|---|---|---|---|---|---|---|---|---|
| skew:0.6 | high (0, 2) | 67.76 | 66.71 | 66.40 | 66.55 | −0.31 ± 0.34 | −0.16 ± 0.20 | +0.16 ± 0.33 |
| skew:0.6 | low (1, 3) | 68.86 | 68.05 | 66.40 | 67.85 | **−1.66 ± 0.40** | −0.20 ± 0.24 | **+1.45 ± 0.35** |
| skew:0.7 | high | 64.88 | 60.59 | 63.12 | 62.45 | **+2.54 ± 0.75** | **+1.87 ± 0.35** | −0.67 ± 0.77 |
| skew:0.7 | low | 64.79 | 66.23 | 64.32 | 66.24 | **−1.91 ± 0.62** | +0.01 ± 0.28 | **+1.93 ± 0.74** |
| skew:0.8 | high | 60.56 | 48.15 | 57.49 | 54.31 | **+9.34 ± 1.05** | **+6.16 ± 0.58** | **−3.18 ± 0.86** |
| skew:0.8 | low | 60.26 | 60.93 | 61.34 | 62.57 | +0.41 ± 1.32 | **+1.64 ± 0.55** | +1.23 ± 1.10 |
| skew:0.9 | high | 53.87 | 25.18 | 47.24 | 45.46 | **+22.06 ± 1.41** | **+20.28 ± 1.48** | **−1.78 ± 0.29** |
| skew:0.9 | low | 54.17 | 54.14 | 57.57 | 56.90 | **+3.43 ± 1.05** | **+2.76 ± 0.47** | −0.67 ± 1.01 |
| skew:0.95 | high | 49.84 | 8.34 | 41.44 | 42.46 | **+33.10 ± 1.08** | **+34.12 ± 1.05** | +1.03 ± 0.54 |
| skew:0.95 | low | 49.78 | 50.54 | 53.00 | 52.12 | **+2.46 ± 1.12** | +1.58 ± 1.12 | −0.88 ± 0.54 |

By single held-out task (table S-1), `skew:0.95`: fine-tuning scores 5.9 / 94.6 / 10.8 /
6.5% on held-out tasks 0 / 1 / 2 / 3. It predicts the label prior of the task it trained
on last, which is right for task 1 only. ER and PDCL pull predictions towards the pooled
rate: +25 to +41 points on tasks 0, 2, 3 and −32 on task 1. Joint training sits at 50%.
The "low" row averages a task where memory loses 32 points with one where it gains 37.
The same pattern, smaller, at `skew:0.9`, `0.8`, `0.7`.

`agrate` (tasks are antigens grouped by binder rate), by held-out task:

| Held-out task | Its binder rate | Rates trained on, in order | Joint | FT | ER | PDCL | ER − FT | PDCL − FT | PDCL − ER |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.22 | 0.43 → 0.59 → 0.86 | 27.57 | 22.70 | 34.63 | 24.32 | **+11.93 ± 1.06** | **+1.62 ± 0.31** | **−10.31 ± 0.94** |
| 1 | 0.43 | 0.22 → 0.59 → 0.86 | 46.47 | 42.85 | 47.72 | 44.05 | **+4.87 ± 0.50** | **+1.19 ± 0.17** | **−3.68 ± 0.49** |
| 2 | 0.59 | 0.22 → 0.43 → 0.86 | 52.93 | 58.53 | 51.29 | 56.20 | **−7.25 ± 0.53** | **−2.33 ± 0.30** | **+4.91 ± 0.56** |
| 3 | 0.86 | 0.22 → 0.43 → 0.59 | 29.80 | 66.89 | 36.02 | 51.18 | **−30.88 ± 2.87** | **−15.72 ± 2.26** | **+15.16 ± 1.72** |

The label-prior reading holds. With tasks 0 to 2 held out, fine-tuning ends on the task
with rate 0.86 and scores the held-out binder rate almost exactly (22.7, 42.9, 58.5
against 22, 43, 59): it predicts "binder" for nearly everything. Replay is better when
the held-out rate is low and worse when it is high. With task 3 held out, fine-tuning
ends on rate 0.59 and scores 66.9, joint training 29.8 and replay 36.0: the methods that
retain the low-rate tasks predict "non-binder" on antigens that mostly bind. The average
reversal on `agrate` is carried by task 3 alone (ER − FT −30.9) and says nothing about
generalisation. Not measured here: the predicted positive rate itself (the run logs hold
accuracies only).

## 3. R1, memory size

Held-out test accuracy (%) and paired differences:

| Stream | Memory | FT | ER | PDCL | ER − FT: old | ER − FT: new | PDCL − ER: old | PDCL − ER: new |
|---|---|---|---|---|---|---|---|---|
| aglen | 200 | 47.53 | 48.19 | 47.38 | **−2.44 ± 0.45** | **+0.66 ± 0.15** | **+2.28 ± 0.28** | **−0.81 ± 0.16** |
| aglen | 1,000 | | 48.33 | 47.32 | −0.65 ± 0.52 | **+0.81 ± 0.23** | +0.76 ± 0.39 | **−1.01 ± 0.25** |
| aglen | 3,000 | | 47.84 | 47.29 | +0.05 ± 0.48 | **+0.31 ± 0.15** | +0.20 ± 0.41 | **−0.55 ± 0.17** |
| aglen | full | | 47.79 | 47.30 | **+1.56 ± 0.37** | +0.27 ± 0.20 | **−1.07 ± 0.33** | **−0.49 ± 0.22** |
| target | 200 | 48.72 | 48.74 | 48.75 | **−1.53 ± 0.55** | +0.01 ± 0.58 | **+2.11 ± 0.30** | +0.02 ± 0.58 |
| target | 1,000 | | 48.80 | 48.88 | +0.21 ± 0.44 | +0.08 ± 0.39 | **+0.84 ± 0.34** | +0.07 ± 0.50 |
| target | 3,000 | | 48.77 | 49.09 | **+1.17 ± 0.48** | +0.05 ± 0.47 | +0.05 ± 0.52 | +0.32 ± 0.42 |
| target | full | | 49.23 | 48.74 | **+1.80 ± 0.43** | +0.51 ± 0.47 | −0.24 ± 0.28 | −0.50 ± 0.48 |
| rounds | 200 | 65.87 | 64.11 | 65.82 | +0.15 ± 0.42 | **−1.76 ± 0.40** | +0.41 ± 0.28 | **+1.71 ± 0.37** |
| rounds | 1,000 | | 64.82 | 66.33 | **+2.02 ± 0.49** | **−1.05 ± 0.42** | **−0.96 ± 0.47** | **+1.51 ± 0.36** |
| rounds | 3,000 | | 65.21 | 65.90 | **+2.79 ± 0.48** | **−0.66 ± 0.26** | **−1.58 ± 0.37** | **+0.69 ± 0.21** |
| rounds | full | | 65.97 | 66.21 | **+3.90 ± 0.53** | +0.10 ± 0.28 | **−1.91 ± 0.41** | +0.24 ± 0.27 |

PDCL − FT, new: a null in 11 of 12 cells (`aglen`, memory 3,000: −0.24 ± 0.10); old: real
and positive in 8 of 12. Larger memory minus memory 200, same method, new (table R1-3):
ER on `rounds` +0.71 ± 0.41 / **+1.10 ± 0.41** / **+1.86 ± 0.37**; ER on `aglen` and
`target` nulls (−0.40 ± 0.27 and +0.49 ± 0.53 at full memory); old: +3.3 to +4.0 at full
memory on all three.

- `aglen`, `target`: memory size does nothing for held-out antigens. The old result
  (replay hurts at 200, the harm goes away with memory, replay gains with full memory)
  is a statement about the trained antigens only.
- `rounds`: the old gain of large memory (+2.0 to +3.9 over fine-tuning) is not there on
  the held-out round. Replay is below fine-tuning at 200, 1,000 and 3,000 and reaches
  it only with full memory. PDCL equals fine-tuning at every size, so it is above replay
  until memory is full. On the paper's metric nothing beats fine-tuning on the rounds,
  and joint training is 0.7 above it.

## 4. F1, oracle and split constraints, memory 200

| Stream | Oracle − PDCL: old | new | Split − PDCL: old | new | Oracle − ER (w=1): old | new |
|---|---|---|---|---|---|---|
| skew:0.7 | −0.26 ± 0.52 | +0.39 ± 0.38 | **−0.60 ± 0.23** | +0.02 ± 0.53 | +0.23 ± 0.16 | **+1.02 ± 0.35** |
| skew:0.8 | +1.04 ± 0.53 | **+2.81 ± 0.39** | +0.31 ± 0.53 | **+1.15 ± 0.32** | −0.17 ± 0.15 | **+1.84 ± 0.50** |
| skew:0.9 | **+1.27 ± 0.44** | **+1.92 ± 0.49** | **+1.30 ± 0.40** | **−0.94 ± 0.39** | +0.03 ± 0.23 | +0.70 ± 0.39 |
| skew:0.95 | **+2.35 ± 0.42** | **+2.74 ± 0.48** | +0.16 ± 0.33 | **−3.26 ± 0.54** | **+0.67 ± 0.32** | **+2.82 ± 0.60** |
| aglen | +0.24 ± 0.24 | +0.01 ± 0.17 | **−2.11 ± 0.46** | +0.24 ± 0.23 | **+2.84 ± 0.28** | **−0.80 ± 0.26** |
| rounds | −0.59 ± 0.55 | −0.17 ± 0.24 | −0.52 ± 0.35 | **−0.75 ± 0.35** | −0.33 ± 0.45 | **+1.53 ± 0.31** |

Levels (new, %; PDCL / oracle / split): `skew:0.7` 64.35 / 64.74 / 64.37; `skew:0.8`
58.44 / 61.25 / 59.59; `skew:0.9` 51.18 / 53.10 / 50.24; `skew:0.95` 47.29 / 50.04 /
44.03; `aglen` 47.38 / 47.39 / 47.62; `rounds` 65.82 / 65.64 / 65.07. Mean dual
variable, `skew:0.95`: 0.67 / 5.69 / 8.78, so the oracle and split variants do act.

Against ER at the split-seed best of four fixed weights (rule of `v3_analysis.py`;
streams where E2 ran the weights): oracle `skew:0.8` −0.02 ± 0.18 → **+1.42 ± 0.44**,
`skew:0.95` **+0.82 ± 0.33** → **+3.10 ± 0.77**, `aglen` **+1.15 ± 0.19** →
**−0.74 ± 0.22**, `rounds` −0.39 ± 0.56 → −0.19 ± 0.26; default PDCL `skew:0.8`
**−1.06 ± 0.45** → **−1.39 ± 0.43**, `skew:0.95` **−1.52 ± 0.34** → +0.36 ± 0.51, `aglen`
**+0.91 ± 0.28** → **−0.75 ± 0.14**, `rounds` null in both.

- The oracle's gain over default PDCL holds where it was real (`skew:0.9`, `0.95`), is
  not smaller, and is now also real at `skew:0.8`. It is a null on `skew:0.7`, `aglen`,
  `rounds`, as before. By held-out task it is all on high-rate held-out tasks (+3.9 to
  +4.4; low: nulls), so it too is a label-prior gain.
- The oracle is above replay (w=1) on four of six streams (`skew:0.7`, `skew:0.8`,
  `skew:0.95`, `rounds`; old: `skew:0.95` and `aglen`, and `aglen` reverses), and above
  the split-seed best weight on `skew:0.8` and `skew:0.95`.
- The split variant, the one usable without an oracle, reverses on `skew:0.9` and is 3.3
  below default PDCL on `skew:0.95`. Old: equal to the oracle on `skew:0.9`.

## 5. E2, fixed replay weights

ER(w) − PDCL, old → new:

| w | rounds | skew:0.6 | skew:0.8 | skew:0.95 | aglen |
|---|---|---|---|---|---|
| 0.01 | +0.10 → +0.13 ± 0.16 | +0.10 → +0.22 ± 0.13 | +0.10 → **−3.50 ± 0.48** | **−5.64** → **−16.84 ± 0.72** | +0.05 → +0.08 ± 0.16 |
| 0.03 | **+0.47** → +0.02 ± 0.15 | +0.10 → +0.25 ± 0.14 | +0.37 → **−2.74 ± 0.46** | **−2.70** → **−14.48 ± 0.77** | **−0.98** → +0.04 ± 0.18 |
| 0.1 | +0.28 → −0.26 ± 0.23 | −0.16 → +0.04 ± 0.15 | **+0.69** → **−1.36 ± 0.41** | **+0.80** → **−9.92 ± 0.62** | **−2.31** → **+0.38 ± 0.17** |
| 0.3 | +0.23 → −0.27 ± 0.27 | −0.46 → −0.38 ± 0.24 | +0.74 → +0.57 ± 0.39 | **+1.73** → **−2.68 ± 0.42** | **−2.59** → +0.39 ± 0.28 |
| 1 | −0.41 → **−1.71 ± 0.37** | −0.62 → **−0.80 ± 0.23** | **+1.13** → **+0.97 ± 0.42** | **+2.05** → −0.07 ± 0.41 | **−2.40** → **+0.81 ± 0.16** |
| 3 | **−0.84** → **−2.79 ± 0.39** | **−1.18** → **−1.58 ± 0.26** | +1.03 → **+1.39 ± 0.43** | **+2.23** → +0.21 ± 0.43 | **−3.01** → **+1.02 ± 0.22** |

(Old standard errors: table E2-2.) PDCL minus ER at the best of the six weights,
weight picked on one half of the seeds and scored on the other:

| Stream | Old | New | Old → new |
|---|---|---|---|
| rounds | +0.07 ± 0.32 | −0.13 ± 0.16 | null in both |
| skew:0.6 | −0.02 ± 0.15 | −0.18 ± 0.13 | null in both |
| skew:0.8 | −1.00 ± 0.53 | **−1.39 ± 0.43** | null before, real now |
| skew:0.95 | **−1.93 ± 0.42** | +0.36 ± 0.51 | weakens to a null |
| aglen | −0.05 ± 0.22 | **−0.75 ± 0.14** | null before, real now |

- No fixed weight stays within 0.5 of PDCL on every stream, in either metric. The reason
  has changed: old, weights from 0.1 lost on `aglen` and smaller ones on `skew:0.95`;
  new, weights from 1 lose on `rounds` and smaller ones on `skew:0.8` and `skew:0.95`.
- The best weight (all ten seeds) stays small on `rounds` and `skew:0.6` (0.01, 0.03)
  and large on `skew:0.8` and `skew:0.95` (3); on `aglen` it moves from 0.01 to 3. PDCL
  is never above the best fixed weight; it is equal to it on three streams and below it
  on `skew:0.8` and `aglen`.
- On `rounds` every weight from 0.01 to 0.3 equals fine-tuning (on `skew:0.6`: 0.01 to
  0.1) and weights 1 and 3 are below it: on the held-out round, less replay is better, and
  PDCL's small dual variables (0.02) put it at the good end.

## 6. Registered predictions

| | Prediction | Outcome |
|---|---|---|
| (a) | `aglen`, `target`: ER below fine-tuning and PDCL at memory 200, as in final accuracy, and the cost shrinks with memory size | **Failed.** `aglen`: ER − FT **+0.66 ± 0.15**, ER − PDCL **+0.81 ± 0.16** (ER above both). `target`: +0.01 ± 0.58 and −0.02 ± 0.58 (nulls). There is no cost to shrink; ER full − ER 200 is −0.40 ± 0.27 and +0.49 ± 0.53. (On `rounds`, not part of the prediction, there is a cost of 1.76 and it does shrink with memory.) |
| (b) | Skew dial: gains of ER and PDCL over fine-tuning are smaller than in final accuracy and real only from swing 0.80 | **Failed, both halves.** Where the old gain was real the new one is about twice as large (4 of 4 cells: +5.4 → +12.7, +4.1 → +11.5, +8.9 → +17.8, +7.4 → +17.9). Real gains start at swing 0.60 for ER (+4.87 ± 0.60) and 0.40 for PDCL (+0.94 ± 0.21). At swing 0.20 ER is below fine-tuning (−0.98 ± 0.17). |
| (c) | ER is above PDCL on held-out tasks where forgetting is real | **Failed** (1 of 3). Set fixed in the script before the new runs were read: streams where ER − FT is real and positive in E1's final accuracy (`agrate`, `skew:0.9`, `skew:0.95`). ER − PDCL: `skew:0.9` **+1.22 ± 0.47** (E2's own runs), `skew:0.95` −0.07 ± 0.41, `agrate` **−1.52 ± 0.70**. Also real and positive on `skew:0.8` (+0.97 ± 0.42) and `aglen` (+0.81 ± 0.16), outside the set. |
| (d) | The oracle's gain over default PDCL is smaller than in final accuracy and may be a null | **Failed.** Where the old gain was real it is not smaller and not a null: `skew:0.9` +1.27 → **+1.92 ± 0.49**, `skew:0.95` +2.35 → **+2.74 ± 0.48**; and it is newly real on `skew:0.8` (**+2.81 ± 0.39**). Nulls on `skew:0.7`, `aglen`, `rounds`, as before. |

All four failed. The common cause: I expected held-out accuracy to be a weaker copy of
final accuracy. On skew streams it is a stronger, label-prior-driven signal; on new
antigens it is no signal; on the rounds it has the opposite sign for replay.

## 7. Which conclusions hold, weaken, reverse

Counts over all tested cells (table "Old results by what happens to them"; ER w=1 and
PDCL at memory 200 appear in more than one experiment):

| Experiment | Cells | Holds | Weakens to a null | Reverses | Null in both | Null before, real now |
|---|---|---|---|---|---|---|
| E1 | 36 | 11 | 6 | 6 | 5 | 8 |
| R1 | 36 | 1 | 16 | 6 | 6 | 7 |
| F1 | 54 | 15 | 5 | 5 | 13 | 16 |
| E2 | 70 | 16 | 9 | 8 | 21 | 16 |

**Hold**
- On strongly alternating streams (`skew:0.9`, `skew:0.95`) ER and PDCL are far above
  fine-tuning, and joint training is above all. The size is a label-prior effect.
- PDCL is below ER (w=1) on `skew:0.9` by about 1 point (and on `skew:0.8`, where the
  old difference was real in F1's runs and just short of it in E1's).
- PDCL equals fine-tuning where the stream is easy (`rounds`, `skew:0.6`, `aglen`).
- The oracle is above default PDCL on `skew:0.9` and `skew:0.95`, and equal on `rounds`,
  `aglen`, `skew:0.7`.
- No single fixed replay weight is within 0.5 of PDCL on every stream.
- PDCL is not above replay at the split-seed best of E2's six weights on any stream.
- Joint training is above fine-tuning on the rounds (smaller: +0.7 instead of +3.6).

**Weaken to a null**
- `target`: replay hurts and PDCL avoids it (all three differences are nulls).
- Larger memory gains over fine-tuning: nulls on `aglen` and `target` at every size, on
  `rounds` for PDCL at every size and for replay with full memory (+3.9 → +0.1).
- "Full-memory replay reaches joint training on the rounds": on the held-out round it
  only reaches fine-tuning (65.97 against 65.87; joint 66.61).
- PDCL below ER on `skew:0.95` (w=1 and best weight).
- The split variant's cost on `aglen` and `skew:0.7`.

**Reverse**
- `aglen`: replay below fine-tuning and PDCL (old −2.5, +2.7) becomes replay above both
  (+0.7, −0.8), at every memory size up to 3,000 and for weights 1 and 3; PDCL and the
  oracle fall below the best fixed weight. All at 47 to 48% accuracy.
- `rounds`, memory 1,000 and 3,000: replay above fine-tuning and PDCL becomes replay
  below both.
- `agrate`: every sign, joint training included (label prior, section 2).
- Small replay weights (0.1, 0.3) on `skew:0.8` and `skew:0.95`: above PDCL in final
  accuracy, far below it on held-out tasks.
- Split − PDCL on `skew:0.9` (+1.30 → −0.94).

**New under the paper's metric (null before)**
- `rounds`: replay with memory 200 is below fine-tuning (−1.76 ± 0.40) and PDCL is above
  replay (+1.71 ± 0.37); likewise `skew:0.6` (−0.98, +0.80). This is the paper's claim,
  and final accuracy did not show it. The oracle is also above replay on the rounds.
- Gains of ER, PDCL and the oracle on `skew:0.8` (label prior).

## 8. Limits

- Four tasks, so four held-out choices per stream; three training tasks instead of four,
  and 100 stored examples per earlier task in the last phase instead of 66.
- The by-task tables explain the skew and `agrate` results by label prior from accuracies
  alone; predicted positive rates were not logged.
- Old numbers for the same comparison differ a little between E1, R1, F1 and E2 because
  each used its own runs (for example `rounds` PDCL − FT: +0.08 in E1, +0.56 in R1).
- The 320 reused runs were made with an earlier state of the code under the same
  protocol; they are not bit-identical to what the current trainer would produce.

## Five-line summary

1. All four registered predictions failed: held-out accuracy is not a weaker copy of final accuracy.
2. On the real rounds the paper's metric shows the paper's claim, which final accuracy hid: replay (memory 200) is 1.8 below fine-tuning on the held-out round, PDCL is at fine-tuning; larger memory only removes replay's cost and nothing beats fine-tuning.
3. On new antigens (`aglen`, `target`) every method is below 50% held-out; "replay hurts, PDCL avoids it" reverses by under a point on `aglen` and is a null on `target`, and memory size does nothing.
4. On skew streams and `agrate` the metric measures the label prior of the last trained task: gains of ER, PDCL and the oracle double on the skew dial and every sign flips on `agrate`, carried by single held-out tasks; these numbers are not evidence about generalisation.
5. Unchanged: PDCL is never above replay at the best fixed weight, no fixed weight fits every stream, and the oracle's advantage over default PDCL on strong skew holds; the split variant does not survive.
