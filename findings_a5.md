# A5. Predicted crossover

Design: `findings.md` section 0f, item A5, followed without change. Stream `skew:0.9`, whole
stream, 1,000 steps per task; PDCL (`PDCL_RS` as published) and ER (replay weight 1) at
memory 200, 400, 600, 800, 1,200, 2,000; fine-tuning once; seeds 0–9. Differences are paired
by seed; real = beyond two standard errors.

Data: 130 new runs, all finished (spec `results/a5_sweeps.json`, per-run table
`results/a5_runs.csv`, last-phase checkpoints `results/a5_curves.csv`, raw logs
`results/runs_a5.tar.xz`). Everything below is recomputed by
`python -m domainbed.scripts.a5_analysis` (`results/a5_tables.md`). One process on GPU 6.
Settings not fixed by the registration: checkpoints every 100 steps (so the last phase has
ten: steps 3,100 to 3,900 and 3,999; this does not change training), and the staging pool
left at its default of 1,000 examples per phase, which fills every memory on the grid in the
last phase.

## Registered prediction

Crossover = the smallest memory at which the mean dual variable of the three earlier tasks
at the last step is at least 0.1 in a majority of seeds. Predicted at about 600; fails if
below 400, above 1,200, or if the final duals do not increase with memory.

| Item | Observed | Outcome |
|---|---|---|
| Crossover at about 600 (not below 400, not above 1,200) | **600.** Seeds at or above 0.1: 0 of 10 at 200, 2 of 10 at 400, 10 of 10 at 600, 800, 1,200 and 2,000 | **Held** |
| Final duals increase with memory | 0.028, 0.080, 0.125, 0.161, 0.215, 0.269; every step up is beyond two standard errors (paired); 2,000 − 200 = +0.242 ± 0.011 | **Held** |
| "Below it the final duals are zero" (part of the account, not a failure criterion) | Not zero: 0.028 ± 0.005 at 200 and 0.080 ± 0.006 at 400, positive in all ten seeds at every memory size | **Not as stated** |

The prediction held on both registered criteria. It was not blind: the registration already
said that the duals end at zero at 200 and slightly positive at 1,000. Two things qualify the
result.

- There is no sharp crossover. The final dual rises smoothly with memory, by 0.04 to 0.05
  per grid step, and 600 is where that smooth rise passes the registered line of 0.1. At 600
  the seeds lie between 0.108 and 0.142, just above the line, so the location depends on
  where the line is drawn.
- The definition uses the last step. Averaged over the last phase the duals are larger
  (0.116 at 200, 0.223 at 600, 0.345 at 2,000) and 8 of 10 seeds are already at 0.1 or more
  at memory 200. The duals are falling at the end of training at every memory size; a larger
  memory makes them fall more slowly.

## Main table

Mean ± standard error over ten seeds; bold: beyond two standard errors. Duals are PDCL's;
tasks 1 to 3 are the earlier tasks of the last phase. Fine-tuning: final accuracy
57.42 ± 0.51.

| Memory | Dual at last step, tasks 1 / 2 / 3 | Mean, last step | Mean, last phase | Seeds ≥ 0.1 (last step) | PDCL − fine-tuning | ER − fine-tuning | PDCL − ER |
|---|---|---|---|---|---|---|---|
| 200 | 0.018 / 0.000 / 0.064 | 0.028 ± 0.005 | 0.116 ± 0.006 | 0 of 10 | **+4.62 ± 0.42** | **+5.72 ± 0.51** | **−1.10 ± 0.52** |
| 400 | 0.035 / 0.000 / 0.204 | 0.080 ± 0.006 | 0.183 ± 0.006 | 2 of 10 | **+6.18 ± 0.24** | **+7.32 ± 0.39** | **−1.14 ± 0.44** |
| 600 | 0.045 / 0.000 / 0.331 | 0.125 ± 0.004 | 0.223 ± 0.004 | 10 of 10 | **+7.74 ± 0.56** | **+8.63 ± 0.68** | −0.89 ± 0.48 |
| 800 | 0.076 / 0.000 / 0.408 | 0.161 ± 0.009 | 0.253 ± 0.008 | 10 of 10 | **+8.36 ± 0.47** | **+8.76 ± 0.48** | −0.39 ± 0.37 |
| 1,200 | 0.137 / 0.000 / 0.507 | 0.215 ± 0.007 | 0.299 ± 0.007 | 10 of 10 | **+9.55 ± 0.46** | **+10.14 ± 0.37** | −0.60 ± 0.30 |
| 2,000 | 0.227 / 0.000 / 0.581 | 0.269 ± 0.008 | 0.345 ± 0.011 | 10 of 10 | **+10.70 ± 0.36** | **+10.42 ± 0.48** | +0.28 ± 0.29 |

Dual averaged over the last phase, tasks 1 / 2 / 3: 0.038 / 0.000 / 0.310 at 200,
0.069 / 0.000 / 0.479 at 400, 0.091 / 0.000 / 0.577 at 600, 0.144 / 0.000 / 0.614 at 800,
0.236 / 0.000 / 0.661 at 1,200, 0.392 / 0.000 / 0.643 at 2,000.

## Accuracy

- Both memory methods are far above fine-tuning at every memory size (+4.6 to +10.7 points),
  and the gain grows with memory.
- PDCL is below ER by about 1.1 points at 200 and 400, beyond two standard errors. From 600
  on the difference is a null (−0.89 ± 0.48, −0.39 ± 0.37, −0.60 ± 0.30, +0.28 ± 0.29). So
  the memory at which PDCL stops losing to replay coincides with the registered crossover of
  its duals, though the 600 cell is close to two standard errors and the sign stays negative
  up to 1,200.
- Forgetting tells the same story more strongly: PDCL forgets more than ER by 5.1, 4.8, 3.9
  and 2.0 points at 200 to 800 (all real), and the difference is a null at 1,200
  (+0.76 ± 0.60) and 2,000 (−0.83 ± 0.60). Fine-tuning forgets 44.0 points.

## Stored examples: loss, constraint level, validation loss

Last step, mean over the three earlier tasks. Fine-tuning's validation loss on the earlier
tasks is 1.328 ± 0.028.

| Method | Memory | Stored loss | Constraint level | Stored / level | Validation loss | Validation − stored |
|---|---|---|---|---|---|---|
| PDCL | 200 | 0.191 ± 0.014 | 0.272 ± 0.003 | 0.70 ± 0.05 | 1.334 ± 0.039 | 1.143 ± 0.029 |
| PDCL | 400 | 0.184 ± 0.011 | 0.315 ± 0.002 | 0.59 ± 0.04 | 1.195 ± 0.042 | 1.011 ± 0.033 |
| PDCL | 600 | 0.198 ± 0.015 | 0.347 ± 0.003 | 0.57 ± 0.04 | 1.083 ± 0.042 | 0.885 ± 0.029 |
| PDCL | 800 | 0.209 ± 0.011 | 0.367 ± 0.003 | 0.57 ± 0.03 | 1.020 ± 0.036 | 0.811 ± 0.027 |
| PDCL | 1,200 | 0.216 ± 0.007 | 0.385 ± 0.002 | 0.56 ± 0.01 | 0.861 ± 0.020 | 0.645 ± 0.016 |
| PDCL | 2,000 | 0.246 ± 0.005 | 0.396 ± 0.003 | 0.62 ± 0.01 | 0.743 ± 0.013 | 0.498 ± 0.012 |
| ER | 200 | 0.012 ± 0.001 | (0.283) | 0.04 | 1.421 ± 0.035 | 1.409 ± 0.034 |
| ER | 400 | 0.023 ± 0.001 | (0.318) | 0.07 | 1.290 ± 0.018 | 1.267 ± 0.018 |
| ER | 600 | 0.034 ± 0.002 | (0.342) | 0.10 | 1.138 ± 0.030 | 1.104 ± 0.029 |
| ER | 800 | 0.048 ± 0.001 | (0.357) | 0.13 | 1.071 ± 0.020 | 1.022 ± 0.019 |
| ER | 1,200 | 0.072 ± 0.003 | (0.368) | 0.20 | 0.908 ± 0.015 | 0.837 ± 0.015 |
| ER | 2,000 | 0.116 ± 0.003 | (0.377) | 0.31 | 0.792 ± 0.015 | 0.676 ± 0.014 |

ER does not use the constraint level; it is shown in brackets for scale.

- At the last step PDCL's stored loss is below the constraint level at every memory size
  (0.56 to 0.70 of it), and the ratio does not rise with memory. The constraints look
  satisfied on the stored examples everywhere on the grid, which is why the duals are
  falling at the end; they are positive at the last step because they have not finished
  falling, not because a constraint is still violated.
- The validation loss of the earlier tasks is 3 to 7 times the stored loss for PDCL and 7 to
  118 times for ER. The gap shrinks with memory (PDCL 1.14 → 0.50, ER 1.41 → 0.68) but is
  far from closed at 2,000: the stored examples still understate the true loss by 0.5 to 0.7.
- ER's stored loss rises tenfold with memory (0.012 → 0.116) as replays per example fall
  tenfold. That is the memorisation account at work, and it is clearest in ER, which replays
  at full weight throughout.
- Task by task (PDCL, tasks 1 / 2 / 3): the mean dual is carried by task 3, the most recent
  conflicting task (0.064 → 0.581); task 1 is small (0.018 → 0.227); task 2, whose binder
  rate equals the last task's, is zero in every seed at every memory size, its stored loss
  (0.17 to 0.31) being far below its level (0.36 to 0.64). The constraint level itself rises
  with memory for tasks 2 and 3, because training with more replay ends a phase at a higher
  current-task loss.

## Replays of a stored example in the last phase

1,000 steps, 32 stored examples per earlier task and step; a current-task example is seen
about 15 times per phase.

| Memory | Registered estimate (96,000 / M) | ER: stored per task | ER: replays per stored example | PDCL: stored, tasks 1 / 2 / 3 | PDCL: replays, tasks 1 / 2 / 3 | PDCL: mean over tasks |
|---|---|---|---|---|---|---|
| 200 | 480 | 66 / 66 / 68 | 480 | 33 / 100 / 67 | 967 / 320 / 478 | 588 |
| 400 | 240 | 133 / 133 / 134 | 240 | 66 / 200 / 134 | 485 / 160 / 239 | 295 |
| 600 | 160 | 200 / 200 / 200 | 160 | 100 / 300 / 200 | 320 / 107 / 160 | 196 |
| 800 | 120 | 266 / 266 / 268 | 120 | 172 / 361 / 267 | 205 / 92 / 120 | 139 |
| 1,200 | 80 | 400 / 400 / 400 | 80 | 356 / 443 / 401 | 102 / 77 / 80 | 87 |
| 2,000 | 48 | 666 / 666 / 668 | 48 | 712 / 621 / 668 | 46 / 52 / 48 | 49 |

- For ER the registered estimate is exact. For PDCL it is not at small memory: the memory is
  divided by the dual variables when a phase ends, and up to memory 600 task 1 holds half of
  an equal share and task 2 one and a half (33 / 100 / 67 at 200). Task 1's examples are
  then replayed twice as often as estimated (967 times at 200) and those of task 2, which
  needs no protection, the least often. From 1,200 on the division is close to equal.
- Some stored examples are duplicates (the pool samples minibatches): about 1% at 200, 4% at
  600, 14% at 2,000. Per distinct example the replay counts are 2% to 17% higher.
- At the registered crossover (600) a stored example of task 3 is replayed 160 times, as the
  registration computed; averaged over PDCL's three tasks it is 196.

## Five-line summary

1. The registered crossover held: the mean final dual of the earlier tasks reaches 0.1 in a majority of seeds first at memory 600 (0, 2, 10, 10, 10, 10 of 10 seeds at 200 to 2,000), inside the allowed 400 to 1,200, and the final duals rise with memory at every step (0.028 → 0.269).
2. It is a smooth rise crossing a chosen line, not a switch: the duals are small but positive at 200 and 400 in every seed (not zero, as the account said), and at 600 the seeds sit just above the line (0.108 to 0.142).
3. The duals are falling at the end of training at every memory size, since PDCL's stored loss is 0.56 to 0.70 of its constraint level everywhere; a larger memory slows the fall. Task 3 carries the mean and task 2's dual is zero throughout.
4. PDCL is 1.1 points below ER at memory 200 and 400 (real) and level with it from 600 on (nulls; +0.28 ± 0.29 at 2,000); it forgets 2 to 5 points more than ER up to 800 and the same from 1,200. Both are 4.6 to 10.7 points above fine-tuning.
5. Stored examples are replayed 480 times (memory 200) to 48 times (2,000) in the last phase against 15 views of a current example; ER's stored loss rises tenfold over that range, yet validation loss still exceeds stored loss by 0.5 to 0.7 at 2,000, so memorisation is reduced, not removed.
