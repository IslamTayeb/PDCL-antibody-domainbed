# V4. Reference-trainer cross-check

Design and criteria: `findings.md`, section 0e, item V4, followed without change.
All numbers below are recomputed from raw runs by
`python -m domainbed.scripts.v4_analysis` (reads `results/runs_v4.tar.xz` and
`results/runs_scope.tar.xz`, writes `results/v4_tables.md`, `results/v4_runs.csv`,
`results/v4_followup_runs.csv`).

## Verdict

**The registered agreement criterion is met in part, not in full.**

- **Cells: agreement in all six.** In every cell the paired difference reference −
  batched in final accuracy is within two standard errors of zero.
- **Headline differences: three of four keep sign and class; one does not.**
  ER − fine-tuning on `aglen` is negative under both trainers. ER − fine-tuning and
  PDCL − fine-tuning on `skew:0.9` are positive under both, with ER above PDCL under
  both. **PDCL − fine-tuning on `aglen` is a null under the batched trainer
  (+0.22 ± 0.23) and positive under the reference trainer (+0.46 ± 0.20, 2.3 standard
  errors).** The prediction "agreement" therefore fails on this one item.
- **Neither trainer is shown to be wrong.** The two estimates of that difference do not
  differ from each other (reference − batched = +0.24 ± 0.41). The class changes
  because a difference of a few tenths of a point sits at the two-standard-error line.
  What does not survive is the wording "null" for PDCL − fine-tuning on `aglen`: the
  supported statement is "between 0 and about +0.5 points".

## What was run

`domainbed/scripts/train.py` had no way to regroup the data into tasks. I added a
`--stream` argument (12 lines; `domainbed/algorithms.py` untouched): it takes the task
of each example from `domainbed/streams.py` and rebuilds the four environments. Nothing
is imported from `train_batched.py`. Training on all four tasks is `--test_envs` with
no value.

30 runs, one process at a time on GPU 5: `Finetune`, `ER`, `PDCL_RS` on `aglen` and
`skew:0.9`, seeds 0–4, 4,000 steps (1,000 per task), memory 200, default
hyperparameters, checkpoints every 250 steps. Command for one run:

    python -m domainbed.scripts.train --algorithm PDCL_RS --stream aglen --test_envs \
        --seed 0 --steps 4000 --checkpoint_freq 250 --output_dir outputs/v4/aglen/PDCL_RS/env-1_seed0

Final accuracy is computed by `stream_analysis.run_row` (validation accuracy at the
last step, averaged over the four tasks), the same function for both trainers.

## Results (seeds 0–4, final accuracy in %, mean ± SE)

| stream | method | reference | batched | reference − batched (paired) | within 2 SE | below 0.5 | agrees |
|---|---|---|---|---|---|---|---|
| aglen | Finetune | 67.88 ± 0.21 | 68.21 ± 0.33 | −0.33 ± 0.25 | yes | yes | yes |
| aglen | ER | 66.06 ± 0.46 | 65.31 ± 0.27 | +0.75 ± 0.73 | yes | no | yes |
| aglen | PDCL_RS | 68.34 ± 0.35 | 68.43 ± 0.23 | −0.09 ± 0.38 | yes | yes | yes |
| skew:0.9 | Finetune | 57.22 ± 1.01 | 57.03 ± 0.94 | +0.20 ± 0.27 | yes | yes | yes |
| skew:0.9 | ER | 63.77 ± 0.50 | 62.74 ± 0.76 | +1.03 ± 0.58 | yes | no | yes |
| skew:0.9 | PDCL_RS | 61.81 ± 0.60 | 61.29 ± 1.03 | +0.52 ± 0.65 | yes | no | yes |

Headline differences, paired by seed (class = sign if beyond 2 SE, otherwise null):

| stream | difference | registered | reference | class | batched, same seeds | class | same class |
|---|---|---|---|---|---|---|---|
| aglen | ER − fine-tuning | negative | −1.82 ± 0.52 | negative | −2.90 ± 0.44 | negative | yes |
| aglen | PDCL − fine-tuning | null | +0.46 ± 0.20 | positive | +0.22 ± 0.23 | null | **no** |
| skew:0.9 | ER − fine-tuning | positive | +6.55 ± 0.52 | positive | +5.71 ± 0.78 | positive | yes |
| skew:0.9 | PDCL − fine-tuning | positive | +4.59 ± 0.60 | positive | +4.26 ± 0.32 | positive | yes |
| skew:0.9 | ER − PDCL | positive | +1.96 ± 0.31 | positive | +1.45 ± 0.66 | positive | yes |

## Why one item changed class

1. **The trainers do not measurably differ on it.** The difference of the two estimates
   is +0.24 ± 0.41. On none of the five headline differences is the trainer effect
   beyond two standard errors (largest: ER − fine-tuning on `aglen`, +1.08 ± 0.78).
2. **Follow-up, not registered:** fine-tuning and PDCL on `aglen` with the reference
   trainer on seeds 5–9 (10 more runs), against the batched runs of those seeds.

   | seeds | reference | class | batched | class | reference − batched |
   |---|---|---|---|---|---|
   | 0–4 | +0.46 ± 0.20 | positive | +0.22 ± 0.23 | null | +0.24 ± 0.41 |
   | 5–9 | +0.47 ± 0.25 | null | +0.25 ± 0.24 | null | +0.21 ± 0.37 |
   | 0–9 | +0.46 ± 0.15 | positive | +0.24 ± 0.15 | null | +0.23 ± 0.26 |

   With ten seeds the reference trainer gives a small positive difference (3 standard
   errors) and the batched trainer the same sign at half the size (1.6 standard
   errors). The trainers still agree with each other within one standard error. So this
   is a small effect near the threshold, not an error of one implementation.
3. **Mechanism is the same in both.** On `aglen` the dual variables of PDCL stay near
   zero in both trainers (mean after each task's phase: 0.002, 0.002, 0.003 reference;
   0.001, 0.001, 0.003 batched), so PDCL replays with almost no weight and behaves like
   fine-tuning. Constraint levels and memory shares also match (e.g. `skew:0.9` PDCL
   memory 33 / 100 / 67 examples in both).

## Do the two trainers run the same procedure?

Same per seed, verified: task membership and order of examples (my regrouping equals
`streams.task_order` exactly), train/validation split (same `seed_hash(seed, task)`
shuffle), initial weights, and the minibatches of the current task (same generator and
seed). Evidence: on `skew:0.9` the two trainers give identical accuracy on all eight
train/validation parts at steps 0, 250 and 500 for every seed, and validation loss
within 0.001. On `aglen` the loss agrees equally well over the first task (within
0.0008 at step 500); accuracy differs by up to 2 points there because many examples sit
near the decision boundary.

Different between the trainers:

- **Arithmetic.** The batched trainer uses its own network code (grouped convolutions,
  token input, one antigen pass per distinct antigen at evaluation) and its own Adam.
  Results are not bit-identical, and the gap grows with training: fine-tuning, which has
  no other source of difference, ends up to 4 points apart on a single task and seed.
  Averaged over tasks, one pair of runs differs with a standard deviation of 1.15 points.
- **Random draws of the replay methods.** Reservoir sampling into the pool, the choice
  of stored examples at the end of a task and the replay batch use different random
  streams (global NumPy/PyTorch state in `train.py`; per-run and per-batch generators in
  `train_batched.py`). The distributions are the same; the draws are not. So ER and PDCL
  runs of the same seed are not the same run after step 1,000 (gaps up to 13 points on a
  single task at step 2,000, on `skew:0.9`).
- **Logging only.** The batched trainer logs extra columns; `agg_test_acc` is NaN in
  both when no task is held out.

One thing to keep in view: the four replay cells are all slightly higher under the
reference trainer on average (+0.55 ± 0.29 over 20 pairs; fine-tuning −0.07 ± 0.20 over
10). This is below two standard errors, and I found no protocol difference that would
explain it, so I report it as a null.

## Limits

Five seeds per cell, as registered: a trainer effect below about one point per replay
cell could not be detected. The check covers `Finetune`, `ER`, `PDCL_RS` at default
settings on two streams; the options that exist only in the batched trainer
(`dual_source`, `replay_weight`, `full_memory`, `selection: dual`, `dual_init`) have no
reference implementation and are not covered.

## Summary

1. The reference trainer (`train.py`, with a new `--stream` argument) reproduces the batched trainer in all six cells: every paired difference in final accuracy is within two standard errors of zero.
2. Three of the four headline differences keep sign and class: ER below fine-tuning on `aglen` (−1.82 ± 0.52 reference, −2.90 ± 0.44 batched); ER and PDCL above fine-tuning on `skew:0.9`, ER above PDCL, under both.
3. One does not: PDCL − fine-tuning on `aglen` is +0.46 ± 0.20 (positive) under the reference trainer and +0.22 ± 0.23 (null) under the batched one, so the registered criterion is not met in full.
4. This is not an error of either trainer: the two estimates differ by +0.24 ± 0.41, and with ten seeds they are +0.46 ± 0.15 and +0.24 ± 0.15; the "null" on `aglen` should read "0 to +0.5 points".
5. Splits, initial weights and current-task batches are identical per seed (identical accuracy through step 500 on `skew:0.9`); the trainers differ only in floating-point arithmetic and in the random draws of replay.
