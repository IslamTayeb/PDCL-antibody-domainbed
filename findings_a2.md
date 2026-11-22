# A2. The headline results under the paper's metric — PARTIAL, INTERIM

**Status (interim, after blocks 1 and 2): the E1 dial (1,120 runs) and R1 (720 runs) are
complete; F1 and E2 are running. Prediction (a) failed (tables R1-1 to R1-3 in
`results/a2_tables.md`). The text below was written when 720 runs were
finished and is not yet updated for `skew:0.7`, `skew:0.8`, `skew:0.95`; the current
numbers, the `agrate` breakdown by held-out task (table S-1b) and the outcomes of
predictions (b) and (c), both failed, are in `results/a2_tables.md`. Predictions (a) and
(d) cannot be judged yet.** Design and predictions:
`findings.md`, section 0f, item A2 (unchanged). Spec `results/a2_sweeps.json`, analysis
`python -m domainbed.scripts.a2_analysis`, per-run table `results/a2_runs.csv`, all tables
`results/a2_tables.md` (cells with unfinished runs show "—"). The raw logs are not archived
yet (`results/runs_a2.tar.xz` will be made when the runs are complete; the finished runs
are on disk under `outputs/a2` in the worktree and are skipped on restart).

## Finished runs

| Block | Planned new runs | Finished | What is finished |
|---|---|---|---|
| 1. E1 dial | 1,120 | 720 | `rounds`, `target`, `agrate`, `skew:0.6`: all four methods (160 runs each). `skew:0.7`: joint and fine-tuning only (80). `skew:0.8`, `skew:0.95`: none |
| 2. R1 memory size | 720 | 0 | — |
| 3. F1 oracle | 480 | 0 | — |
| 4. E2 weights | 1,000 | 0 | — |
| Total | 3,320 | 720 | |

Reused, as registered: E2's 320 leave-one-task-out runs (`results/e2_runs_loo.csv`: joint,
fine-tuning, ER, PDCL on `aglen` and `skew:0.9`), same protocol. Memory 200 of R1, default
PDCL of F1 and weight 1 of E2 are the E1 runs (same configuration), so they are not run twice.

## Protocol, and what was checked

- One task held out (all four choices), the three others trained in stream order, 1,000
  steps each, checkpoint every 100 steps, seeds 0–9, memory 200: copied from E2's
  leave-one-task-out set. New metric: test accuracy on the held-out task of the checkpoint
  with the lowest validation loss inside the final phase, averaged over the four held-out
  tasks within a seed; differences paired by seed, mean ± standard error over ten seeds,
  bold = beyond two standard errors.
- The spec drafted by the stopped agent was compared with the registered design and with
  the specs of E1, E2, R1 and F1 (streams, weights, `full_memory`, `pool_size: 3000` at
  memory 3,000, `dual_source`); it matches and is used unchanged.
- 40 runs (joint, `rounds`) come from the stopped agent's worktree. Their code hash
  (`01bfcd7fbc51`) differs from the current one (`1ae5ab8febc6`) only because
  `domainbed/streams.py` has since gained the `seed` and `family` streams;
  `train_batched.py` is identical.
- Rerunning eight of E2's leave-one-out runs with the current code gives close but not
  identical numbers (held-out accuracy within 1.7 points per run): the batched trainer's
  random draws depend on which runs share a batch. Same protocol, not bit-identical.
- **The oracle with a task held out.** `dual_source: "val"` reads the validation splits
  of the run's training tasks only (`job.train_envs` in `train_batched.py`); no example of
  the held-out task is used in training. The same validation splits choose the
  checkpoint, for every method. (No oracle run exists yet.)

## Caveat (registered in section 0f)

The held-out task of a skew stream shares its binder rate with one training task, so on
those streams the metric mixes retention with label-shift transfer. The same applies to
`agrate`, whose tasks differ in binder rate. Skew streams are therefore also reported by
the binder rate of the held-out task (tasks 0 and 2 high, 1 and 3 low).

## Comparisons that are already complete (E1 block, six of nine streams)

Old = whole-stream final accuracy (E1, four tasks, 4,000 steps). New = held-out test
accuracy. `aglen` and `skew:0.9` are E2's runs, already reported in `findings_e2.md`.

| Stream | Difference | Old | New | Old → new |
|---|---|---|---|---|
| rounds | ER − FT | +0.30 ± 0.35 | **−1.76 ± 0.40** | null before, real now |
| rounds | PDCL − FT | +0.08 ± 0.24 | −0.05 ± 0.13 | null in both |
| rounds | PDCL − ER | −0.22 ± 0.24 | **+1.71 ± 0.37** | null before, real now |
| rounds | Joint − FT | **+3.56 ± 0.50** | **+0.74 ± 0.27** | holds, smaller |
| aglen | ER − FT | **−2.48 ± 0.49** | **+0.66 ± 0.15** | reverses |
| aglen | PDCL − FT | +0.24 ± 0.15 | −0.15 ± 0.13 | null in both |
| aglen | PDCL − ER | **+2.72 ± 0.45** | **−0.81 ± 0.16** | reverses |
| aglen | Joint − FT | **+1.83 ± 0.49** | −0.13 ± 0.32 | weakens to a null |
| target | ER − FT | **−1.62 ± 0.60** | +0.01 ± 0.58 | weakens to a null |
| target | PDCL − FT | **+0.84 ± 0.37** | +0.03 ± 0.30 | weakens to a null |
| target | PDCL − ER | **+2.46 ± 0.36** | +0.02 ± 0.58 | weakens to a null |
| target | Joint − FT | **+2.03 ± 0.39** | −0.56 ± 0.64 | weakens to a null |
| agrate | ER − FT | **+10.31 ± 0.50** | **−5.33 ± 0.86** | reverses |
| agrate | PDCL − FT | **+5.65 ± 0.33** | **−3.81 ± 0.58** | reverses |
| agrate | PDCL − ER | **−4.66 ± 0.48** | **+1.52 ± 0.70** | reverses |
| agrate | Joint − FT | **+15.83 ± 0.42** | **−8.55 ± 0.75** | reverses |
| skew:0.6 | ER − FT | −0.79 ± 0.46 | **−0.98 ± 0.17** | null before, real now |
| skew:0.6 | PDCL − FT | −0.01 ± 0.15 | −0.18 ± 0.13 | null in both |
| skew:0.6 | PDCL − ER | +0.78 ± 0.52 | **+0.80 ± 0.23** | null before, real now |
| skew:0.6 | Joint − FT | **+1.73 ± 0.47** | **+0.93 ± 0.21** | holds |
| skew:0.9 | ER − FT | **+5.44 ± 0.42** | **+12.74 ± 0.94** | holds, larger |
| skew:0.9 | PDCL − FT | **+4.07 ± 0.34** | **+11.52 ± 0.82** | holds, larger |
| skew:0.9 | PDCL − ER | **−1.37 ± 0.39** | **−1.22 ± 0.47** | holds |
| skew:0.9 | Joint − FT | **+12.42 ± 0.44** | **+14.36 ± 0.73** | holds |

Levels (new, %; joint / FT / ER / PDCL): `rounds` 66.6 / 65.9 / 64.1 / 65.8; `aglen`
47.4 / 47.5 / 48.2 / 47.4; `target` 48.2 / 48.7 / 48.7 / 48.8; `agrate` 39.2 / 47.7 /
42.4 / 43.9; `skew:0.6` 68.3 / 67.4 / 66.4 / 67.2; `skew:0.9` 54.0 / 39.7 / 52.4 / 51.2.

What these complete cells say, with the limits stated:

- `rounds` (the benchmark itself): replay with memory 200 is 1.8 points below fine-tuning
  on the held-out round and PDCL is not (PDCL − ER +1.7). In final accuracy all three
  were equal. This is the paper's pattern (replay hurts held-out data, PDCL avoids it by
  staying at fine-tuning), on the paper's metric.
- `aglen`, `target`: every method is below 50% on held-out antigens; nothing transfers.
  The old result "replay hurts, PDCL avoids it" does not carry over: reversed by 0.7 to
  0.8 points on `aglen` (among models that all fail), a null on `target`.
- `agrate`: every sign reverses, joint training included (39.2 against 47.7 for
  fine-tuning). The methods that retain best score worst on the held-out task. Tasks of
  this stream differ in binder rate, so this is most likely the label-prior effect of
  the caveat, not evidence about generalisation; this has not been checked, and the
  by-task breakdown for `agrate` is not in the tables yet.
- `skew:0.6`: replay is 1.0 below fine-tuning, all of it on held-out tasks with a low
  binder rate (−1.66 ± 0.40; high: −0.31 ± 0.34); PDCL equals fine-tuning.
- `skew:0.9` (E2's runs): gains over fine-tuning are larger than in final accuracy, and
  they are a label-prior effect: +22.1 (ER) and +20.3 (PDCL) when the held-out task has a
  high binder rate, +3.4 and +2.8 when it is low; fine-tuning scores 89% on held-out
  task 1, whose rate matches the last trained task, and 19 to 27% on the others.

## Registered predictions: none can be judged yet

- (a) needs R1 (memory sizes). At memory 200 its first half already fails on both streams
  (`aglen`: ER above fine-tuning and PDCL; `target`: nulls).
- (b) needs `skew:0.7`, `skew:0.8`, `skew:0.95`. So far: no gain at swing 0.20 (as
  predicted); at swing 0.80 the gain is larger than in final accuracy, not smaller
  (against the prediction).
- (c) so far 1 of 2 streams: ER above PDCL on `skew:0.9` (+1.22 ± 0.47), below PDCL on
  `agrate` (−1.52 ± 0.70). The set of streams "where forgetting is real" is fixed in the
  analysis script as those where ER − FT is real and positive in E1's final accuracy.
- (d) needs F1 (no run yet).

## To resume

Run the four blocks in order (E1, R1, F1, E2), one process, on the GPU the user names:
split `results/a2_sweeps.json` by its `block` field and pass each part to
`python -m domainbed.scripts.train_batched --spec <part>`; finished runs are skipped.
2,600 runs remain (roughly 3 to 4 hours at the measured rate of 80 replay runs in 3
minutes; the full-memory runs of R1 will be slower).
