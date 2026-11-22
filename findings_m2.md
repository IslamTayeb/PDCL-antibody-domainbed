# M2. Rehearsal dose-response (`rehearse:R`)

Design, prediction and criteria: `findings.md`, section 0h, item M2, followed without
change. Sections 1 and 2 of this file were written and committed **after the five streams
were built and measured and before any method was run on them**. Results follow from
section 3 on.

Every number is recomputed by `python -m domainbed.scripts.m2_analysis`
(`results/m2_stream.md`, `results/m2_tables.md`, `results/m2_runs.csv`). "a ± b" is mean ±
standard error over ten seeds; differences are paired by seed; real = beyond two standard
errors.

## 1. The five streams, measured before any run

`rehearse:R` is in `domainbed/streams.py` and uses no labels.

- Start: the assignment of `seed:random` (943 whole seed antibodies dealt to four tasks at
  random, assignment seed 0; S3).
- Move: every seed antibody has a fixed random order of its designs and a fixed uniform
  number u (random generator with seed 0, continued after the draws `seed:random` made).
  With n designs, the first floor(R n + u) designs in that order are moved; this is R n
  rounded up or down at random, with the right probabilities. A moved design goes to a
  task drawn uniformly from all four, its own included, and that task is fixed per design.
- Consequences. `rehearse:0` equals `seed:random` example for example (asserted in the
  analysis script). At R = 1 every design sits in a uniformly random task: a random split
  by example. **The streams are nested**: the designs moved at a smaller R are a subset of
  those moved at a larger R and go to the same tasks (asserted). Because one move in four
  lands on the design's own task, the share of designs whose task differs from
  `seed:random` is about 0.75 R.

`python -m domainbed.scripts.m2_analysis --stream` (also in `results/m2_stream.md`):

| R | Examples per task | Binder rate of tasks 0 to 3 | Swing | Seed antibody occurs in a later task (share of the examples of tasks 0, 1, 2) | Mean of the three | Mean number of tasks a seed antibody appears in |
|---|---|---|---|---|---|---|
| 0 | 2634, 2678, 2639, 2655 | 0.537, 0.507, 0.528, 0.523 | 0.029 | 0.000, 0.000, 0.000 | 0.000 | 1.00 |
| 0.25 | 2648, 2674, 2649, 2635 | 0.529, 0.516, 0.528, 0.523 | 0.013 | 0.940, 0.897, 0.662 | 0.833 | 2.42 |
| 0.5 | 2656, 2694, 2661, 2595 | 0.522, 0.515, 0.534, 0.524 | 0.019 | 0.975, 0.963, 0.832 | 0.923 | 2.99 |
| 0.75 | 2676, 2709, 2586, 2635 | 0.520, 0.520, 0.531, 0.525 | 0.011 | 0.985, 0.976, 0.913 | 0.958 | 3.25 |
| 1 | 2693, 2705, 2599, 2609 | 0.518, 0.526, 0.519, 0.532 | 0.014 | 0.989, 0.976, 0.923 | 0.963 | 3.31 |

| R | Designs whose task differs from `seed:random` (share) | Seed antibodies per task | Seed antibodies that stay in one task (share) | Seed antibody occurs in an earlier task (share of the examples of tasks 1, 2, 3) | Antigen occurs in a later task (share of the examples of tasks 0, 1, 2) |
|---|---|---|---|---|---|
| 0 | 0.000 | 237, 235, 232, 239 | 1.000 | 0.000, 0.000, 0.000 | 0.963, 0.908, 0.769 |
| 0.25 | 0.189 | 571, 574, 558, 578 | 0.179 | 0.633, 0.895, 0.950 | 1.000, 1.000, 0.980 |
| 0.5 | 0.377 | 712, 711, 699, 702 | 0.084 | 0.843, 0.958, 0.994 | 1.000, 1.000, 0.995 |
| 0.75 | 0.562 | 777, 765, 752, 770 | 0.069 | 0.920, 0.976, 0.994 | 1.000, 1.000, 1.000 |
| 1 | 0.753 | 797, 774, 773, 775 | 0.071 | 0.937, 0.979, 0.990 | 1.000, 1.000, 1.000 |

What the measurement shows, before any run:

- Task sizes (2,586 to 2,709), binder rates and swing (0.011 to 0.029) barely change with
  R; the five streams differ in where the designs of a seed antibody sit and in little
  else that the metadata holds.
- **The dose is not linear in R.** With about nine designs per seed antibody (median 9,
  mean 11.2), moving a quarter of them already puts 83% of the examples of tasks 0 to 2
  on a seed antibody that comes back in a later task (92% at R = 0.5, 96% at R = 1), and
  a seed antibody appears in 2.4 tasks on average (3.0 at R = 0.5, 3.3 at R = 1). The
  ceiling is below 4 because 67 of the 943 seed antibodies (7%) sit in a single task even
  at R = 1; they have one to five designs, 42 of them a single one. What keeps growing
  linearly with R is the *number* of an antibody's designs that sit in other tasks.

## 2. The registered prediction (section 0h, unchanged) and how it is scored

*Prediction (the user's): fine-tuning's forgetting falls monotonically with R.*
*Criteria: held if each step up in R lowers forgetting or leaves it within two standard
errors, R = 0.5 is below R = 0 beyond two standard errors, and R = 1 forgets less than 2
points. Refuted if forgetting at R = 0.5 is not below R = 0 beyond two standard errors,
or if any step up in R raises forgetting beyond two standard errors.*

Scoring, fixed now. Forgetting is that of `stream_analysis.py` (for each task but the
last, its best validation accuracy at the end of a phase minus its final one, averaged).
A "step" is the paired difference by seed between neighbouring values of R (0 → 0.25,
0.25 → 0.5, 0.5 → 0.75, 0.75 → 1), mean ± standard error over ten seeds; "R = 0.5 below
R = 0" is the paired difference between those two. If neither the "held" nor the
"refuted" condition is met (possible only when every step passes, R = 0.5 is below R = 0,
and R = 1 still forgets 2 points or more), the outcome is written as "neither held nor
refuted".

Runs: `ERM`, `Finetune`, `ER` (weight 1), `PDCL_RS`, memory 200 (default pool 1,000),
seeds 0 to 9, 4,000 steps (1,000 per task), standard 80/20 split inside each task, GPU 5,
one process; spec `results/m2_sweeps.json` (same layout as S3's, so the R = 0 cell repeats
S3's `seed:random` runs and is compared with them seed by seed).

The prediction was registered before the table of section 1 existed. Having seen the
table I note, without changing anything: since 83% of the early examples already have
their seed antibody coming back at R = 0.25, the memorised-antibody hypothesis would most
naturally show as a large drop at the first step and smaller ones after; the registered
criteria do not require that shape, only no real rise, a real drop by R = 0.5 and less
than 2 points at R = 1.

## 3. Results

(to follow)
