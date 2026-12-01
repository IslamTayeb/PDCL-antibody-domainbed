# M4: seen and unseen seed antibodies over the paper's long joint run

Registered in `findings.md`, section 0h, before any run. All numbers are recomputed from
the raw runs by `python -m domainbed.scripts.m4_analysis` (40 runs, archived as
`results/runs_m4.tar.xz`; spec `results/m4_sweeps.json`; tables `results/m4_tables.md`;
per-run curves `results/m4_runs.csv`; mean curves `results/m4_curves.csv`; figure
`findings/figures/fig_m4_seen_unseen.pdf` and `.png`).

**Short answer.** The prediction is **refuted**. From the step of best test accuracy
(1,501) to step 15,000 the held-out round loses **2.95 ± 0.20** points, validation-unseen
does not fall at all (+0.60 ± 0.51), and validation-seen falls by **1.15 ± 0.43**. The
predicted pattern (seen flat, unseen falling with the test accuracy) is the reverse of
what happened.

## What was run

Stream `rounds` with M1's split (hparam `unseen_split`: per run seed 20% of all seed
antibodies held out of training, then 20% of each round's other designs), each of the four
rounds left out once, joint ERM, 15,000 steps, checkpoints every 500 steps and at the last
step (the dataset defaults, as in the paper's 15,000-step runs under `outputs/b1`), seeds
0-9. Per training round on average: 1,703 training examples, 425 validation-seen, 523
validation-unseen.

Curves: training accuracy (training splits of the three training rounds), validation-seen
and validation-unseen (each averaged over the three training rounds), and the held-out
round (all its examples). For each seed a curve is averaged over the four held-out rounds,
as in the paper's trajectory figure; "a ± b" is mean ± standard error over the ten seeds;
changes are paired by seed; bold = beyond two standard errors.

The step of best test accuracy is the checkpoint where the mean test curve is highest
(step 1,501): one step for all runs, fixed in the analysis script before the numbers were
read, so that the change is not inflated by picking each run's own maximum.

## Numbers

| Curve | At step 1,501 | At step 15,000 | Change (paired) |
|---|---|---|---|
| Training | 77.11 ± 0.12 | 99.73 ± 0.03 | **+22.62 ± 0.12** |
| Validation-seen | 70.74 ± 0.23 | 69.59 ± 0.41 | **-1.15 ± 0.43** |
| Validation-unseen | 61.81 ± 0.52 | 62.41 ± 0.28 | +0.60 ± 0.51 |
| Held-out round | 66.16 ± 0.19 | 63.21 ± 0.22 | **-2.95 ± 0.20** |
| Seen − unseen | **+8.93 ± 0.67** | **+7.18 ± 0.57** | **-1.75 ± 0.66** |
| Unseen − held-out round | **-4.35 ± 0.61** | -0.80 ± 0.42 | **+3.55 ± 0.54** |

Selected checkpoints (the full table is in `results/m4_tables.md`):

| Step | Training | Validation-seen | Validation-unseen | Held-out round | Loss, seen | Loss, unseen |
|---|---|---|---|---|---|---|
| 501 | 72.65 ± 0.16 | 69.42 ± 0.38 | 60.26 ± 0.43 | 64.77 ± 0.22 | 0.568 ± 0.003 | 0.660 ± 0.006 |
| 1,501 | 77.11 ± 0.12 | 70.74 ± 0.23 | 61.81 ± 0.52 | 66.16 ± 0.19 | 0.553 ± 0.004 | 0.710 ± 0.009 |
| 3,001 | 85.36 ± 0.28 | 70.87 ± 0.31 | 62.53 ± 0.34 | 65.57 ± 0.17 | 0.581 ± 0.005 | 0.794 ± 0.011 |
| 5,001 | 94.05 ± 0.16 | 70.60 ± 0.42 | 62.65 ± 0.26 | 64.56 ± 0.22 | 0.695 ± 0.009 | 1.003 ± 0.019 |
| 10,001 | 99.22 ± 0.09 | 69.99 ± 0.42 | 62.21 ± 0.29 | 63.79 ± 0.18 | 1.174 ± 0.014 | 1.749 ± 0.035 |
| 15,000 | 99.73 ± 0.03 | 69.59 ± 0.41 | 62.41 ± 0.28 | 63.21 ± 0.22 | 1.624 ± 0.021 | 2.390 ± 0.053 |

## Verdict against the registered criteria

| Criterion | Observed | Outcome |
|---|---|---|
| validation-seen changes by at least −0.5 points | **-1.15 ± 0.43** | **not met** |
| validation-unseen falls by at least 1 point | +0.60 ± 0.51 (it rises, not beyond two standard errors) | **not met** |
| validation-unseen falls by at least half of the fall in test accuracy | fall of −0.60 against 1.47 (half of 2.95) | **not met** |
| refutation: validation-unseen falls by less than a third of the fall in test accuracy | fall of −0.60 against 0.98 (a third of 2.95) | **applies** |
| refutation: validation-seen falls as much as validation-unseen (within two standard errors) | seen − unseen change **-1.75 ± 0.66** | does not apply |

**Refuted.** None of the three parts of the prediction is met and the first refutation
criterion applies. Validation-unseen does not track the held-out round: it reaches its
level by about step 2,500 and stays there (62.2 to 62.7) while the test accuracy drops by
3 points and training accuracy goes to 99.7%. It is validation-seen that declines, slowly
(peak 70.95 at step 3,501, **−1.36 ± 0.22** from there to the end).

Checks, none of which changes the verdict:

- Other reference steps (501, 1,001, 2,001, 3,001, 5,001) and each run's own best test
  step (mean step 2,188; change in seen **−0.86 ± 0.35**, unseen +0.46 ± 0.34, test
  **−3.69 ± 0.19**) all give "refuted".
- Per held-out round, validation-unseen falls beyond two standard errors in none of the
  four (round 0: −1.07 ± 0.70; round 1: +0.45 ± 0.44; round 2: **+2.20 ± 0.70**; round 3:
  +0.83 ± 0.79), while the held-out round falls in all four (**−3.23**, **−1.73**,
  **−5.53**, **−1.32**).

## What this says about the link to the paper's first finding

- The paper's observation stands with this split: over long joint training the held-out
  round loses about 3 points while validation accuracy on trained antibodies moves by
  about 1.
- The proposed reason does not: the loss on the held-out round is not shared by held-out
  seed antibodies from the training rounds. Whatever degrades on a new round with long
  training, it is not what separates a seen seed antibody from an unseen one within the
  training rounds. A new round differs in more than its antibodies (antigens, design
  campaign); which of these carries the decline was not tested here.
- Unseen antibodies of the training rounds are harder than the held-out round at the
  best test step (61.8 against 66.2, **−4.35 ± 0.61**) and about as hard at the end
  (−0.80 ± 0.42). The level, about 8 to 9 points below validation-seen throughout, is the
  memorisation gap of M1; it is present from step 501 and does not grow with training
  (it shrinks by **1.75 ± 0.66**).
- Validation loss rises steeply on both sets (seen 0.553 to 1.624, unseen 0.710 to 2.390)
  while both accuracies are nearly flat.

## Limits

- One stream, one learning rate (the paper's default), joint ERM only.
- Validation-unseen has about 523 examples per round and seed; its curve is noisier than
  the others (standard errors of 0.3 to 0.5 points).
- "Unseen" is by seed antibody; the antigens of unseen antibodies are trained on.

## Five-line summary

1. Prediction **refuted**: from the best test step (1,501) to step 15,000 the held-out round falls **2.95 ± 0.20** points, validation-unseen changes by +0.60 ± 0.51, validation-seen by **−1.15 ± 0.43**.
2. Validation-unseen is flat at 62.2 to 62.7% from step 2,500 on while training accuracy reaches 99.7%; it falls in none of the four held-out-round settings.
3. The seen − unseen gap (8.9 points at the best test step) does not grow with training; it shrinks by **1.75 ± 0.66**.
4. The verdict is the same from every other reference step tried and from each run's own best test step.
5. So the decline on a new round under long training is not explained by seed antibodies being unseen; the paper's observation itself (test falls, validation barely moves) is reproduced with this split.
