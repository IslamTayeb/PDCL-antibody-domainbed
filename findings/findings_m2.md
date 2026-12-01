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

200 runs (four methods, five streams, ten seeds), all finished; raw logs in
`results/runs_m2.tar.xz`, per-run metrics in `results/m2_runs.csv`, all tables in
`results/m2_tables.md`, figure `findings/figures/fig_m2_rehearse.pdf` (and `.png`).

### 3.1 Main table

Accuracies in %, forgetting and differences in points; differences are paired by seed;
bold = beyond two standard errors.

| | R = 0 | R = 0.25 | R = 0.5 | R = 0.75 | R = 1 |
|---|---|---|---|---|---|
| Fine-tuning forgets | 14.73 ± 0.50 | 8.58 ± 0.36 | 3.60 ± 0.40 | 1.10 ± 0.31 | 0.47 ± 0.32 |
| Fine-tuning, learned accuracy | 75.72 ± 0.32 | 72.94 ± 0.24 | 69.85 ± 0.36 | 67.67 ± 0.28 | 67.88 ± 0.27 |
| Fine-tuning, final accuracy | 64.67 ± 0.40 | 66.53 ± 0.27 | 67.40 ± 0.37 | 67.55 ± 0.37 | 68.29 ± 0.26 |
| Joint, final accuracy | 69.54 ± 0.23 | 69.60 ± 0.21 | 69.51 ± 0.31 | 69.62 ± 0.30 | 70.17 ± 0.36 |
| Joint − fine-tuning | **+4.88 ± 0.42** | **+3.07 ± 0.25** | **+2.11 ± 0.29** | **+2.07 ± 0.29** | **+1.89 ± 0.31** |
| ER − fine-tuning | **+0.93 ± 0.39** | -0.18 ± 0.31 | -0.42 ± 0.28 | **-1.14 ± 0.33** | **-1.84 ± 0.34** |
| PDCL − fine-tuning | **+0.52 ± 0.16** | +0.23 ± 0.18 | +0.02 ± 0.10 | +0.08 ± 0.14 | +0.10 ± 0.12 |
| Fine-tuning learned − joint final | **+6.17 ± 0.32** | **+3.34 ± 0.29** | +0.33 ± 0.31 | **-1.96 ± 0.34** | **-2.29 ± 0.44** |
| ER forgets | 10.56 ± 0.45 | 6.38 ± 0.60 | 2.55 ± 0.40 | 0.33 ± 0.27 | 1.53 ± 0.34 |
| PDCL forgets | 13.47 ± 0.49 | 8.07 ± 0.36 | 3.48 ± 0.40 | 0.84 ± 0.26 | 0.50 ± 0.33 |
| Joint, the forgetting formula applied to it | 0.44 ± 0.31 | 0.81 ± 0.21 | 0.46 ± 0.37 | 0.22 ± 0.25 | -0.12 ± 0.34 |

Paired differences between values of R (the larger R minus the smaller, by seed):

| | 0 → 0.25 | 0.25 → 0.5 | 0.5 → 0.75 | 0.75 → 1 | 0 → 0.5 | 0 → 1 |
|---|---|---|---|---|---|---|
| Fine-tuning, forgetting | **-6.15 ± 0.51** | **-4.98 ± 0.38** | **-2.50 ± 0.51** | -0.63 ± 0.45 | **-11.13 ± 0.67** | **-14.27 ± 0.75** |
| Fine-tuning, learned accuracy | **-2.78 ± 0.39** | **-3.09 ± 0.47** | **-2.18 ± 0.42** | +0.22 ± 0.34 | **-5.87 ± 0.50** | **-7.84 ± 0.48** |
| Fine-tuning, final accuracy | **+1.86 ± 0.44** | **+0.87 ± 0.41** | +0.15 ± 0.57 | +0.73 ± 0.43 | **+2.73 ± 0.49** | **+3.62 ± 0.60** |
| Joint, final accuracy | +0.05 ± 0.35 | -0.09 ± 0.42 | +0.11 ± 0.52 | +0.55 ± 0.43 | -0.03 ± 0.39 | +0.63 ± 0.42 |
| Joint − fine-tuning | **-1.81 ± 0.50** | **-0.96 ± 0.31** | -0.05 ± 0.35 | -0.18 ± 0.42 | **-2.76 ± 0.59** | **-2.99 ± 0.48** |
| ER, forgetting | **-4.18 ± 0.62** | **-3.82 ± 0.77** | **-2.23 ± 0.53** | **+1.20 ± 0.50** | **-8.01 ± 0.44** | **-9.03 ± 0.48** |
| PDCL, forgetting | **-5.40 ± 0.62** | **-4.59 ± 0.40** | **-2.63 ± 0.49** | -0.34 ± 0.49 | **-9.99 ± 0.73** | **-12.96 ± 0.72** |

### 3.2 Verdict against the registered criteria: **held**

| Criterion | Observed | Met |
|---|---|---|
| step 0 → 0.25 lowers forgetting or leaves it within two standard errors | **-6.15 ± 0.51** | yes |
| step 0.25 → 0.5, the same | **-4.98 ± 0.38** | yes |
| step 0.5 → 0.75, the same | **-2.50 ± 0.51** | yes |
| step 0.75 → 1, the same | -0.63 ± 0.45 | yes (a null: within two standard errors) |
| R = 0.5 is below R = 0 beyond two standard errors | **-11.13 ± 0.67** | yes |
| R = 1 forgets less than 2 points | 0.47 ± 0.32 | yes |

Fine-tuning's forgetting falls at every step, 14.7 → 8.6 → 3.6 → 1.1 → 0.5 points; the
first three steps are real, the last is not. Neither refutation condition is met. At
R = 1 fine-tuning's 0.47 ± 0.32 is not distinguishable from what the forgetting formula
gives for joint training (−0.12 ± 0.34 at R = 1, 0.2 to 0.8 elsewhere; the formula takes
a maximum over checkpoints).

### 3.3 Does R = 0 reproduce S3's `seed:random`?

Yes. Joint training and fine-tuning are identical to S3 seed by seed (largest difference
0.000 points): forgetting 14.73 ± 0.50, final 64.67 ± 0.40, joint 69.54 ± 0.23, joint −
fine-tuning +4.88 ± 0.42. ER and PDCL differ from S3 run by run (up to 1.8 points for a
seed; the runs with a memory are evidently not bit-reproducible between two launches of
the same spec, cause not investigated), but not on average: ER final 65.60 ± 0.26 against 65.72 ±
0.20 (paired −0.12 ± 0.23), PDCL final 65.19 ± 0.41 against 65.21 ± 0.45 (−0.01 ± 0.16);
no paired difference is real. ER − fine-tuning is +0.93 ± 0.39 here and +1.05 ± 0.37 in
S3; PDCL − fine-tuning +0.52 ± 0.16 and +0.54 ± 0.23.

### 3.4 What else the runs show

- **Learned accuracy falls with R as forgetting does.** At the end of a task's own
  phase fine-tuning scores 75.7% at R = 0, 6.2 points *above* joint training's final
  accuracy, and 67.9% at R = 1, 2.3 points *below* it. Of the 14.3 points of forgetting
  that disappear between R = 0 and R = 1, 7.8 are accuracy that is no longer reached in
  the first place and 3.6 are accuracy kept at the end (final accuracy rises from 64.7
  to 68.3). So about half of the forgetting at R = 0 is the loss of an own-phase
  accuracy that joint training never has; this is what the memorised-antibody
  hypothesis says. Joint training's accuracy does not depend on R (69.5 to 70.2, no
  step real), so the streams are equally hard for a model that sees everything.
- **The shape is not the one I noted in section 2.** At R = 0.25, 83% of the early
  examples already have their seed antibody coming back later, yet forgetting drops by
  only 42% (6.2 of 14.7 points); the drops (6.2, 5.0, 2.5, 0.6) follow the share of an
  antibody's designs that sit elsewhere more than whether the antibody comes back at
  all. An antibody coming back with a quarter of its designs does not protect the rest.
- **A gap to joint training remains at R = 1.** Joint − fine-tuning is +1.89 ± 0.31 on
  a random split by example, where nothing can be forgotten in the usual sense; it stops
  shrinking after R = 0.5 (+2.11, +2.07, +1.89). So of the 4.9 points at R = 0, about 3
  go away with rehearsal and about 2 do not; the hypothesis does not cover those 2 (they
  are a cost of training on a quarter of the data at a time, whatever its cause).
- **Fine-tuning per task at R = 0**: final accuracy 59.5, 59.7, 65.0, 74.4% for tasks 0
  to 3, the newest task far above joint; at R = 1 all four are 67.9 to 68.4%.
- **ER turns from a small help into a real harm.** ER − fine-tuning: +0.93 ± 0.39 at
  R = 0, null at 0.25 and 0.5, −1.14 ± 0.33 at 0.75 and −1.84 ± 0.34 at R = 1. ER's
  forgetting also *rises* from R = 0.75 to R = 1 (+1.20 ± 0.50, real); this is not the
  registered quantity (that is fine-tuning's) and I have no tested explanation for it.
- **PDCL** gains +0.52 ± 0.16 over fine-tuning at R = 0 and nothing from R = 0.25 on
  (all nulls); its dual variables shrink with R (task 0: 0.060 at R = 0, 0.004 at R = 1),
  so it turns itself off and, unlike ER, does no harm (PDCL − ER +1.95 ± 0.33 at R = 1).

### 3.5 Limits

- One assignment (seed 0) per R; the ten seeds vary the split, the initialisation and
  the batches, not the stream. The streams are nested, so differences between values of
  R are not confounded by fresh random assignments, but they are one draw.
- The test supports the hypothesis without excluding every alternative: at R = 1 the
  tasks are identically distributed in *every* respect, so any explanation in which
  forgetting comes from keeping a seed antibody's designs together predicts the same
  end point. What is specific here is the own-phase accuracy above joint at R = 0 and
  its fall with R. Whether the forgotten accuracy sits on seen antibodies only is M1's
  question, not this experiment's.
- Validation uses the standard 80/20 split inside each task, so it shares seed
  antibodies with training at every R.

## 4. Five-line summary

1. Registered prediction **held**: fine-tuning's forgetting falls at every step of R,
   14.7 → 8.6 → 3.6 → 1.1 → 0.5 points (first three steps real, the last a null), R = 0.5
   is 11.1 ± 0.7 below R = 0, and R = 1 forgets 0.47 ± 0.32 (< 2).
2. R = 0 reproduces S3's `seed:random`: joint and fine-tuning exactly, ER and PDCL
   within noise.
3. Learned accuracy falls with R too (75.7 → 67.9%), from 6.2 above joint to 2.3 below:
   about half of the forgetting at R = 0 is own-phase accuracy that joint never reaches.
4. Joint − fine-tuning shrinks from 4.9 to about 2 by R = 0.5 and stays there (+1.89 ±
   0.31 at R = 1): rehearsal removes about 3 of the 4.9 points, not all.
5. ER goes from +0.9 (R = 0) to −1.8 (R = 1) against fine-tuning; PDCL from +0.5 to a
   null. The drop in forgetting follows the share of designs moved, not whether the
   antibody recurs at all (83% recur at R = 0.25, forgetting falls 42%).
