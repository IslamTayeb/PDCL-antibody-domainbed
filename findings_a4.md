# A4: continuous labels (regression on ddG)

Registered in `findings.md`, section 0f, item A4. This file is written in two steps:
section 1 (the label, the standardisation and the conflict of each stream) was committed
before any method run existed; the sections after it were added when the runs had finished.
All numbers come from `python -m domainbed.scripts.a4_analysis` (tables in
`results/a4_tables.md`).

## 1. Measured before any run

### The column

`ddG` exists, has 10,606 values, none missing, 9,801 distinct. The binary label is exactly
its sign: `is_binder` equals `ddG < 0` on every example (52.4% binders).

| quantile | 0 | 0.001 | 0.01 | 0.05 | 0.25 | 0.5 | 0.75 | 0.95 | 0.99 | 0.999 | 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ddG | -11572.8 | -7161.0 | -3945.3 | -2297.6 | -248.3 | -0.3 | 46.5 | 1372.5 | 2668.7 | 5012.7 | 6972.6 |

- Mean -168.0, standard deviation 1106.6, median -0.32, interquartile range -248.3 to 46.5.
  The distribution has a narrow peak at zero and long tails on both sides (excess
  kurtosis 8.3): 10.4% of the values are within 1 of zero, 28.7% within 10, 46.9% within
  100, and 21.8% are beyond 1,000.
- No exact zeros; the smallest |ddG| is 0.100, so the sign is defined everywhere.
- Outliers: 216 examples (2.0%) lie beyond 3 standard deviations, 31 beyond 5; the extremes
  are 10.3 standard deviations below and 6.5 above the mean. By the box-plot rule (1.5
  interquartile ranges beyond the quartiles) 30.7% of the data are outliers, which says
  that the bulk is far narrower than the standard deviation suggests.
- By label: binders have median -221.6 and mean -726.0, non-binders median 63.3 and mean
  445.8. The negative side is the heavier one.
- 12.0% of the examples share their ddG with another example.

Consequence for the comparison with classification: half of the examples sit within about
0.1 standard deviations of the class boundary. Mean squared error is decided by the tails,
the sign accuracy by this dense middle, so a model can lower its MSE a lot without moving
its sign accuracy, and the reverse.

### Standardisation (fixed here, before any run)

ddG is clipped at its 1% and 99% quantiles over the whole dataset (-3945.3 and 2668.7),
then centred and scaled by the mean (-165.0) and standard deviation (1012.6) of the clipped
values. The target ranges from -3.73 to 2.80 (excess kurtosis 3.3). ddG = 0 maps to 0.1629;
a prediction below that value counts as "binder" for the sign accuracy. A constant
prediction at the mean has MSE 1.000 on the whole dataset.

Why clip: without it, 14 examples beyond 6 standard deviations would each weigh more than
36 times an average example in the squared error. Why only at 1% and 99%: the registration
says "standardised over the whole dataset", and this is the smallest change that removes
the extreme tail; the shape of the bulk is left as it is. This is a departure from the
letter of the registration (which did not mention clipping) and is the only one.

### Conflict, as registered

For each pair of tasks k < l: the absolute difference of the two tasks' mean ddG, in units
of the overall standard deviation (1106.6, raw ddG, as registered), within each group of
similar inputs (same antigen and same seed antibody) that both tasks contain, averaged over
those groups; over the whole tasks when the pair shares no group. A stream's conflict is
the mean over its six pairs. Two details the registration left open, fixed here: groups are
weighted by the smaller of their two example counts (the unweighted mean is given beside
it); and the same measure is also given on the training target (clipped and standardised).

| stream | conflict (registered) | expected with no shift | excess | on the training target | pairs sharing groups | unweighted | same measure on the binary label |
|---|---|---|---|---|---|---|---|
| `rounds` | 0.528 | 0.351 | 0.177 | 0.551 | 6 of 6 (2,354 group pairs) | 0.574 | 0.168 |
| `aglen` | 0.061 | 0.022 | 0.039 | 0.055 | 0 | 0.061 | 0.042 |
| `target` | 0.083 | 0.022 | 0.061 | 0.070 | 0 | 0.083 | 0.068 |
| `agrate` | 0.387 | 0.022 | 0.366 | 0.413 | 0 | 0.387 | 0.343 |
| `seed` (added after A7) | 0.116 | 0.022 | 0.094 | 0.116 | 0 | 0.116 | 0.060 |

"Expected with no shift" is the same measure after shuffling which of the two tasks each
example belongs to (within each shared group for `rounds`, over the two tasks otherwise;
200 shuffles). "Excess" is the measured value minus that.

| stream | task means of ddG / SD | binder rates |
|---|---|---|
| `rounds` | -0.09 -0.25 0.05 -0.17 | 0.49 0.59 0.39 0.53 |
| `aglen` | -0.24 -0.13 -0.12 -0.12 | 0.52 0.51 0.58 0.50 |
| `target` | -0.06 -0.22 -0.14 -0.15 | 0.62 0.50 0.52 0.49 |
| `agrate` | 0.19 -0.04 -0.24 -0.52 | 0.22 0.43 0.59 0.86 |
| `seed` | -0.24 -0.07 -0.06 -0.23 | 0.53 0.55 0.45 0.57 |

**What this already says about the registered prediction.** The prediction had two parts.

1. "`agrate` has by far the largest conflict." This is false for the measure as registered:
   `rounds` has the largest conflict (0.528), `agrate` is second (0.387). The reason is in
   the definition. `rounds` is the only stream whose tasks share groups, so only there is
   the difference taken within groups, and a group holds 11 examples on average: the
   absolute difference of two means of a handful of heavy-tailed values is large even when
   nothing shifts (0.351 expected with no shift). I did not foresee this when I wrote the
   definition. Beyond that floor, `rounds` still has a real within-group shift (excess
   0.177), larger than that of `aglen`, `target` and `seed` and about half that of `agrate`.
2. "The rank order of the four streams by forgetting equals that by conflict." With the
   measured values the registered order is `rounds` > `agrate` > `target` > `aglen`. That
   is the order the runs are tested against; it is not changed after the fact.

Declared now, as a second reading and not a replacement: the order by excess over the
no-shift floor is `agrate` > `rounds` > `target` > `aglen` (it differs from the registered
order only in the top two). Both orders will be reported against the forgetting. Four
points, so either agreement would be a weak result (a random order matches a given one
with probability 1/24).

`seed` (not part of the registered test): conflict 0.116, between `target` and `agrate`
and close to the three small ones. If forgetting follows conflict, `seed` should forget
little in regression; with the binary label it forgot 9.8 points, the most of any stream
that does not use the labels.

### Runs to be made

`ERM`, `Finetune`, `ER`, `PDCL_RS` on `rounds`, `aglen`, `target`, `agrate` and `seed`;
seeds 0 to 9; 4,000 steps (1,000 per task); memory 200; one output, MSE on the target
above; ε = 1.1 × training loss; everything else as in the classification runs.
Forgetting: for each task but the last, its validation MSE at the end of training minus
its lowest validation MSE at the end of a phase (its own or a later one), averaged over
those tasks (positive = forgot). The same on sign accuracy, with the sign turned round,
for comparison with the classification runs.

## 2. Results (added after the runs)

200 runs: joint training (ERM), fine-tuning, ER and PDCL_RS on five streams, seeds 0 to 9,
4,000 steps, memory 200, one output, MSE on the target of section 1. Spec
`results/a4_sweeps.json`, raw logs `results/runs_a4.tar.xz`, per-run table
`results/a4_runs.csv`, all tables `results/a4_tables.md`. Mean ± standard error over
seeds; differences are paired by seed; **bold** = beyond two standard errors. The
regression option of `train_batched.py` is the hparam `regression` (off by default); a
default classification run was compared before and after the change on a short run (ERM,
fine-tuning, ER, PDCL_RS on `aglen`, 400 steps, two seeds: 1,710 logged values, none
differs).

### 2.1 How well the model regresses at all

Poorly. Joint training ends at a validation MSE of 0.77 to 0.81, against about 1.0 for a
constant prediction, so it explains about a fifth of the variance while its training MSE
is 0.39 to 0.43. The sign of its prediction is right on 58.6 to 60.1% of the validation
examples; the classifier trained on the sign reaches 69.5 to 70.1% on the same streams.
This is the consequence foreseen in section 1: the squared error is decided by the tails
and the sign by the dense middle near zero. Everything below is about a model that has
learned little of the continuous label, and the sign accuracies of the regression runs
are ten points below the classification runs before any forgetting.

### 2.2 Main table

| Stream | Method | Final validation MSE | Final sign accuracy (%) | Forgetting (MSE) | Forgetting (sign accuracy, points) |
|---|---|---|---|---|---|
| `rounds` | Joint | 0.770 ± 0.016 | 60.10 ± 0.39 | n/a | n/a |
| `rounds` | Fine-tuning | 0.861 ± 0.012 | 58.77 ± 0.56 | 0.134 ± 0.014 | 4.21 ± 0.53 |
| `rounds` | ER | 0.859 ± 0.018 | 59.36 ± 0.50 | 0.102 ± 0.006 | 3.30 ± 0.46 |
| `rounds` | PDCL | 0.834 ± 0.014 | 58.13 ± 0.64 | 0.098 ± 0.013 | 4.53 ± 0.67 |
| `aglen` | Joint | 0.808 ± 0.015 | 59.85 ± 0.41 | n/a | n/a |
| `aglen` | Fine-tuning | 0.922 ± 0.019 | 58.69 ± 0.34 | 0.194 ± 0.020 | 4.02 ± 0.56 |
| `aglen` | ER | 0.957 ± 0.013 | 58.87 ± 0.41 | 0.219 ± 0.008 | 3.24 ± 0.56 |
| `aglen` | PDCL | 0.902 ± 0.018 | 58.92 ± 0.37 | 0.167 ± 0.016 | 3.37 ± 0.47 |
| `target` | Joint | 0.783 ± 0.018 | 58.61 ± 0.24 | n/a | n/a |
| `target` | Fine-tuning | 0.952 ± 0.026 | 56.17 ± 0.51 | 0.282 ± 0.023 | 5.11 ± 0.41 |
| `target` | ER | 0.897 ± 0.015 | 57.23 ± 0.70 | 0.187 ± 0.015 | 3.91 ± 0.74 |
| `target` | PDCL | 0.879 ± 0.019 | 57.53 ± 0.56 | 0.184 ± 0.018 | 4.08 ± 0.46 |
| `agrate` | Joint | 0.782 ± 0.017 | 59.42 ± 0.21 | n/a | n/a |
| `agrate` | Fine-tuning | 1.312 ± 0.038 | 52.14 ± 0.46 | 0.790 ± 0.044 | 13.89 ± 0.98 |
| `agrate` | ER | 1.008 ± 0.028 | 57.53 ± 0.28 | 0.350 ± 0.024 | 5.88 ± 0.91 |
| `agrate` | PDCL | 1.061 ± 0.033 | 55.88 ± 0.54 | 0.453 ± 0.034 | 9.08 ± 1.06 |
| `seed` (added) | Joint | 0.802 ± 0.011 | 59.90 ± 0.54 | n/a | n/a |
| `seed` (added) | Fine-tuning | 0.902 ± 0.012 | 59.00 ± 0.50 | 0.218 ± 0.017 | 5.86 ± 0.47 |
| `seed` (added) | ER | 0.952 ± 0.013 | 58.56 ± 0.55 | 0.228 ± 0.011 | 5.14 ± 0.52 |
| `seed` (added) | PDCL | 0.889 ± 0.014 | 58.97 ± 0.50 | 0.199 ± 0.016 | 6.05 ± 0.27 |

Paired differences (FT = fine-tuning):

| Stream | Final MSE: joint − FT | ER − FT | PDCL − FT | PDCL − ER | Forgetting (MSE): ER − FT | PDCL − FT | PDCL − ER |
|---|---|---|---|---|---|---|---|
| `rounds` | **-0.091 ± 0.013** | -0.002 ± 0.013 | **-0.027 ± 0.006** | **-0.025 ± 0.012** | **-0.031 ± 0.014** | **-0.035 ± 0.008** | -0.004 ± 0.011 |
| `aglen` | **-0.114 ± 0.015** | **+0.035 ± 0.015** | **-0.020 ± 0.008** | **-0.055 ± 0.015** | +0.025 ± 0.017 | **-0.027 ± 0.010** | **-0.052 ± 0.015** |
| `target` | **-0.169 ± 0.014** | **-0.055 ± 0.021** | **-0.073 ± 0.018** | **-0.019 ± 0.008** | **-0.095 ± 0.028** | **-0.098 ± 0.025** | -0.003 ± 0.012 |
| `agrate` | **-0.530 ± 0.033** | **-0.303 ± 0.040** | **-0.250 ± 0.020** | +0.053 ± 0.027 | **-0.440 ± 0.050** | **-0.337 ± 0.026** | **+0.103 ± 0.033** |
| `seed` | **-0.100 ± 0.011** | **+0.050 ± 0.011** | **-0.013 ± 0.005** | **-0.063 ± 0.010** | +0.010 ± 0.015 | **-0.019 ± 0.007** | **-0.029 ± 0.012** |

| Stream | Sign accuracy (points): joint − FT | ER − FT | PDCL − FT | PDCL − ER |
|---|---|---|---|---|
| `rounds` | **+1.33 ± 0.54** | +0.59 ± 0.38 | **-0.64 ± 0.23** | **-1.23 ± 0.57** |
| `aglen` | **+1.16 ± 0.31** | +0.18 ± 0.52 | +0.23 ± 0.29 | +0.05 ± 0.54 |
| `target` | **+2.44 ± 0.53** | +1.05 ± 0.77 | **+1.35 ± 0.45** | +0.30 ± 0.56 |
| `agrate` | **+7.28 ± 0.38** | **+5.40 ± 0.51** | **+3.74 ± 0.32** | **-1.65 ± 0.57** |
| `seed` | **+0.90 ± 0.44** | -0.45 ± 0.49 | -0.04 ± 0.30 | +0.41 ± 0.37 |

In words:

- Fine-tuning forgets on every stream in MSE: between 0.13 and 0.28 on the four streams
  that do not use the labels, 0.79 on `agrate`, where its final MSE (1.31) is worse than
  a constant prediction.
- PDCL is better than fine-tuning in final MSE on all five streams and forgets less on
  all five, each beyond two standard errors. Outside `agrate` the gains are small: 0.013
  to 0.073 in final MSE, against a gap of 0.09 to 0.17 between fine-tuning and joint
  training. PDCL learns the current task as well as fine-tuning does (difference at the
  end of each task's own phase: 0.000 to 0.002).
- ER is mixed: better than fine-tuning on `target` and `agrate`, a null on `rounds`,
  worse on `aglen` (+0.035) and `seed` (+0.050). It learns the current task worse than
  fine-tuning on every stream (+0.015 to +0.040, all real).
- PDCL is better than ER in final MSE on `rounds`, `aglen`, `target` and `seed`; on
  `agrate` ER is ahead (0.053 ± 0.027 in final MSE, just inside two standard errors;
  0.103 ± 0.033 in forgetting, real).
- In sign accuracy almost all of this disappears. Outside `agrate` the only real
  differences among the three sequential methods are PDCL above fine-tuning on `target`
  (+1.35) and PDCL below fine-tuning (-0.64) and below ER (-1.23) on `rounds`. The gains
  in MSE are not gains at the class boundary.
- Chance count: 70 paired differences are tested in `results/a4_tables.md`, section 2.3
  (final and forgetting, MSE and sign accuracy); 43 are beyond two standard errors, about
  5 expected by chance. The cells are not independent.

### 2.3 PDCL's dual variables and the stored examples

| Stream | Dual, mean after the phase (mean of three tasks) | largest per-task value at any checkpoint | PDCL: stored-example MSE / ε, task 0 | ER: stored-example MSE, task 0 | Constraints met on the memory at the end (PDCL) |
|---|---|---|---|---|---|
| `rounds` | 0.034 | 0.189 (task 0) | 0.163 / 0.180 | 0.004 | 83% |
| `aglen` | 0.010 | 0.050 | 0.602 / 0.636 | 0.007 | 83% |
| `target` | 0.010 | 0.054 | 0.476 / 0.494 | 0.006 | 47% |
| `agrate` | 0.012 | 0.080 | 0.482 / 0.483 | 0.007 | 57% |
| `seed` | 0.008 | 0.039 | 1.022 / 1.126 | 0.005 | 93% |

(All tasks in `results/a4_tables.md`, section 2.4.)

- ER fits its 200 stored examples completely (stored-example MSE 0.004 to 0.011, while
  the validation MSE of the same tasks is 0.4 to 1.4). This is the memorisation already
  known from the binary label, and it goes with ER's cost on the current task.
- PDCL does not memorise them. Its mean stored-example MSE ends close to ε on every task
  of every stream, between 0.11 below and level with it (for example 0.482 against
  ε = 0.483 on task 0 of `agrate`); in 47 to 93% of the seed-and-task pairs it ends
  below ε, in the rest slightly above. Its duals stay small (per-task means 0.005 to
  0.079, largest checkpoint value 0.19) and end near zero. The dual update applies just
  enough pressure to hold the loss on the memory at about the level reached when the
  task was learned, and no more.
- The validation MSE of those tasks is still 0.2 to 0.7 above the stored-example MSE, so
  the constraint holds on the memory and not on the task. That is the same limit as with
  the binary label (the constraint is measured on the examples that are replayed).

Average duals are larger than with the binary label on `rounds` (0.034 against 0.015),
`aglen` (0.010 against 0.002) and `target` (0.010 against 0.003) and about equal on
`agrate` (0.012 against 0.013) and `seed` (0.008 against 0.008); small in every case.

### 2.4 Forgetting against conflict: the registered prediction

| Stream | Conflict (registered) | Excess over no shift | Fine-tuning forgets (MSE) | as a share of the MSE it had reached | Fine-tuning forgets (sign accuracy) | Binary label: fine-tuning forgets |
|---|---|---|---|---|---|---|
| `rounds` | 0.528 | 0.177 | 0.134 ± 0.014 | 17.7 ± 2.0% | 4.21 ± 0.53 | 3.80 ± 0.67 |
| `aglen` | 0.061 | 0.039 | 0.194 ± 0.020 | 25.0 ± 2.6% | 4.02 ± 0.56 | 3.18 ± 0.55 |
| `target` | 0.083 | 0.061 | 0.282 ± 0.023 | 38.3 ± 3.1% | 5.11 ± 0.41 | 3.44 ± 0.60 |
| `agrate` | 0.387 | 0.366 | 0.790 ± 0.044 | 109.9 ± 6.0% | 13.89 ± 0.98 | 22.15 ± 0.62 |
| `seed` (added) | 0.116 | 0.094 | 0.218 ± 0.017 | 29.6 ± 2.5% | 5.86 ± 0.47 | 9.79 ± 0.53 |

The registered prediction, part by part:

| Part | Outcome |
|---|---|
| `agrate` has by far the largest conflict | **failed** at measurement, before any run: `rounds` 0.528, `agrate` 0.387 (section 1) |
| `agrate` has the largest forgetting | held: 0.790, the next is 0.282; every paired difference to another stream is beyond two standard errors |
| the other three are small and close | held in part: all three are far below `agrate`, but they are not equal; `target` > `aglen` > `rounds`, each step beyond two standard errors (+0.088 ± 0.012, +0.060 ± 0.024) |
| the rank order by forgetting equals the rank order by conflict | **failed**. Forgetting: `agrate` > `target` > `aglen` > `rounds`. Registered conflict: `rounds` > `agrate` > `target` > `aglen`. Rank correlation -0.20 |
| second reading declared in section 1 (excess conflict: `agrate` > `rounds` > `target` > `aglen`) | **failed** as well; rank correlation +0.40 |

What breaks both orders is `rounds`: it has the largest registered conflict and the
second largest excess, and it forgets least. Without `rounds` the three antigen-disjoint
streams are in the predicted order (`agrate` > `target` > `aglen`) under either reading,
but that is three points chosen after the fact and carries no weight. Four points were a
weak test to begin with; the test was failed, and the one clear thing the data say is
that the stream built by sorting antigens on the label forgets most. The conflict measure
as I defined it does not order the natural streams. Two possible reasons, neither tested
here: the within-group form of the measure, which only `rounds` uses, is mostly the noise
of small groups (0.351 of 0.528); and `rounds` is the only stream whose later tasks
contain the antigens and seed antibodies of the earlier ones, which a measure of label
shift alone does not credit.

Where `seed` falls: conflict 0.116 (third of five), forgetting 0.218 ± 0.017 (third of
five), between `aglen` (difference +0.024 ± 0.025, a null) and `target` (-0.064 ± 0.031).
With the binary label `seed` stood out, 9.8 points against 3 to 4 on the other streams
that do not use the labels. With the continuous label it does not: in MSE it is in the
middle of them, and in sign accuracy it forgets 5.9 points against 4.0 to 5.1. With
`seed` included, the rank correlation of forgetting over five streams is -0.10 with the
registered conflict and +0.30 with the excess.

### 2.5 Against the binary-label results

(Table in `results/a4_tables.md`, section 2.6; binary numbers from
`results/e1_runs_main.csv` and `results/a7_runs.csv`.)

What stays the same:

- The size of forgetting on `rounds`, `aglen` and `target`: in sign accuracy fine-tuning
  forgets 4.0 to 5.1 points, with the binary label 3.2 to 3.8.
- `agrate` is the only stream where memory methods give a large gain, and there ER is
  ahead of PDCL under both labels (accuracy: ER − fine-tuning +10.3 binary, +5.4
  regression; PDCL − fine-tuning +5.7 and +3.7).
- ER memorises its stored examples and learns the current task worse.
- PDCL's duals are small, and its constraint is met on the memory while the task's
  validation loss is not held.

What changes with the continuous label:

- PDCL is measurably better than fine-tuning on every stream in the metric it is trained
  on (final MSE and forgetting, 10 of 10 cells real), where with the binary label it was
  within two standard errors of fine-tuning in accuracy on `rounds` and `aglen`. The
  gains outside `agrate` are small and do not carry over to sign accuracy (one real gain,
  `target`; one real loss, `rounds`).
- PDCL is better than ER in MSE on four of five streams. With the binary label it was
  ahead in accuracy on `aglen` and `target` only, where ER fell below fine-tuning.
- ER's harm on `aglen` shows in MSE (+0.035) but not in sign accuracy (+0.18 ± 0.52;
  binary -2.48 ± 0.49); on `target` ER goes from a real loss (binary -1.62 ± 0.60) to a
  real gain in MSE and a null in sign accuracy.
- `seed` no longer forgets more than the other natural streams.
- `agrate` forgets less in sign accuracy (13.9 against 22.2 points).

Caveat on all comparisons with the binary label: the regression model's sign accuracy is
ten points lower throughout, so the same forgetting in points is not the same share of
what was learned above chance.

### 2.6 Limits

- One standardisation (clipping at 1% and 99%), one learning rate, one length; none was
  tuned for regression, and the model explains only about a fifth of the variance.
- Forgetting is read from the checkpoint nearest to each phase end (one step into the
  next phase), as in the classification runs.
- The dual step size (0.01) is the classification default; it was left unchanged, as
  registered.
- Weighting the groups or not (0.528 against 0.574 on `rounds`) and raw or clipped ddG
  change no order of the streams by conflict.

## Summary

1. `ddG` exists; the binary label is exactly its sign; it is heavy-tailed with half of
   the data near zero. Target: clipped at the 1% and 99% quantiles, then standardised.
2. The registered conflict measure puts `rounds` first (0.528), not `agrate` (0.387),
   because its within-group form is mostly small-group noise; found before any run.
3. The registered prediction failed: `agrate` forgets most (0.79 MSE), but the order of
   the four streams by forgetting matches neither the registered conflict order nor the
   noise-corrected one; `rounds` forgets least. Four points, a weak test either way.
4. `seed` falls in the middle of the natural streams in both conflict and forgetting; it
   no longer stands out as it did with the binary label.
5. With the continuous label PDCL beats fine-tuning in MSE on all five streams and ER on
   four, holding its stored-example loss near ε instead of memorising; the gains are
   small outside `agrate` and mostly vanish in sign accuracy, and the model regresses
   poorly (joint MSE about 0.8).
