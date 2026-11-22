# A7 tables

Written by `python -m domainbed.scripts.a7_analysis` from the raw runs under `outputs/a7` (100 runs: five methods, seeds 0-9, 4,000 steps, memory 200, streams `seed` and `family`). Mean ± standard error over seeds; differences are paired by seed; bold = beyond two standard errors.

## A7.7. Does a natural grouping produce forgetting that a memory method repairs?

Registered: no. "Yes" would need fine-tuning to forget at least 6 points and ER or PDCL to gain at least 1 point over fine-tuning beyond two standard errors.

| Stream | Fine-tuning forgets | Joint − fine-tuning | ER − fine-tuning | PDCL − fine-tuning | Forgetting repaired by a memory method |
|---|---|---|---|---|---|
| `seed` | 9.79 ± 0.53 | **+4.72 ± 0.54** | +0.75 ± 0.48 | **+0.59 ± 0.21** | no |
| `family` | 2.98 ± 0.42 | **+1.84 ± 0.41** | **-1.95 ± 0.45** | -0.08 ± 0.16 | no |

# Stream `seed`

## Predictions

"0f": the rule registered in findings.md before the streams existed. "A7.x": registered in findings_a7.md after the streams were measured and before any method was run.

| Registered | Prediction | Observed | Outcome |
|---|---|---|---|
| 0f | Swing 0.115 is below 0.40, so like `aglen`: ER below fine-tuning | +0.75 ± 0.48 | **failed** (null) |
| 0f | and PDCL at fine-tuning (within two standard errors) | +0.59 ± 0.21 | **failed** (positive and real) |
| A7.1 | Fine-tuning forgets 2 to 5 points | 9.79 ± 0.53 | **failed** |
| A7.2 | ER − fine-tuning: negative and real, -2.5 to -0.5 | +0.75 ± 0.48 | **failed** (null, outside the range) |
| A7.3 | PDCL − fine-tuning: a null, mean within ±0.5 | +0.59 ± 0.21 | **failed** (positive and real) |
| A7.4 | Balanced − fine-tuning: not a real gain, mean -1.5 to +0.3 | +0.22 ± 0.34 | held (null) |
| A7.5 | Joint − fine-tuning: real, +1.5 to +3.5 | +4.72 ± 0.54 | **failed** (positive and real) |
| A7.6 | PDCL's dual variables stay below 0.1 (mean after the phase, every task) | largest task mean 0.0105 | held |

## T1. Final accuracy, forgetting and learned accuracy

| Method | Final accuracy (%) | Forgetting (points) | Learned accuracy (%) | Task 0 final (%) | Task 1 final (%) | Task 2 final (%) | Task 3 final (%) |
|---|---|---|---|---|---|---|---|
| Joint (ERM) | 69.62 ± 0.46 | n/a | n/a | 67.92 ± 0.77 | 72.27 ± 0.66 | 68.90 ± 0.72 | 69.38 ± 0.36 |
| Fine-tuning | 64.90 ± 0.38 | 9.79 ± 0.53 | 72.24 ± 0.38 | 62.23 ± 0.50 | 62.77 ± 0.78 | 62.64 ± 0.61 | 71.94 ± 0.49 |
| Fine-tuning, balanced loss | 65.12 ± 0.44 | 9.65 ± 0.72 | 72.36 ± 0.45 | 62.65 ± 0.52 | 62.06 ± 0.85 | 63.74 ± 0.88 | 72.03 ± 0.65 |
| ER | 65.65 ± 0.36 | 7.04 ± 0.48 | 70.86 ± 0.44 | 63.50 ± 0.51 | 65.56 ± 0.81 | 63.49 ± 0.65 | 70.04 ± 0.70 |
| PDCL | 65.49 ± 0.39 | 8.92 ± 0.60 | 72.16 ± 0.42 | 62.90 ± 0.48 | 64.01 ± 0.80 | 63.11 ± 0.47 | 71.94 ± 0.48 |

Forgetting and learned accuracy are not defined for joint training. Majority-class accuracy of the tasks: 52.9, 54.6, 54.8, 56.7.

## T2. Paired differences (points)

| Difference | Final accuracy | Forgetting | Learned accuracy | Task 0 final | Task 1 final | Task 2 final | Task 3 final |
|---|---|---|---|---|---|---|---|
| ER − Fine-tuning | +0.75 ± 0.48 | **-2.75 ± 0.64** | **-1.37 ± 0.18** | +1.27 ± 0.69 | **+2.79 ± 0.89** | +0.85 ± 0.95 | **-1.90 ± 0.71** |
| PDCL − Fine-tuning | **+0.59 ± 0.21** | **-0.87 ± 0.32** | -0.08 ± 0.10 | +0.66 ± 0.53 | **+1.24 ± 0.33** | +0.47 ± 0.38 | +0.00 ± 0.24 |
| Fine-tuning, balanced loss − Fine-tuning | +0.22 ± 0.34 | -0.13 ± 0.48 | +0.13 ± 0.15 | +0.42 ± 0.39 | -0.71 ± 0.64 | +1.10 ± 0.86 | +0.09 ± 0.68 |
| Joint (ERM) − Fine-tuning | **+4.72 ± 0.54** | n/a | n/a | **+5.68 ± 0.71** | **+9.49 ± 0.74** | **+6.26 ± 1.18** | **-2.56 ± 0.60** |
| PDCL − ER | -0.16 ± 0.55 | **+1.88 ± 0.68** | **+1.30 ± 0.21** | -0.61 ± 0.62 | -1.55 ± 0.99 | -0.38 ± 0.92 | **+1.90 ± 0.70** |
| Fine-tuning, balanced loss − ER | -0.53 ± 0.56 | **+2.62 ± 0.70** | **+1.50 ± 0.11** | -0.85 ± 0.67 | **-3.50 ± 1.00** | +0.25 ± 1.00 | **+2.00 ± 0.70** |

## T3. Forgetting per task (best accuracy at the end of a phase minus final accuracy, points)

| Method | Task 0 | Task 1 | Task 2 |
|---|---|---|---|
| Fine-tuning | 6.33 ± 0.76 | 11.63 ± 0.78 | 11.40 ± 1.23 |
| Fine-tuning, balanced loss | 6.70 ± 0.78 | 12.96 ± 0.89 | 9.30 ± 1.26 |
| ER | 5.30 ± 0.96 | 8.22 ± 0.63 | 7.59 ± 0.77 |
| PDCL | 5.74 ± 0.95 | 10.28 ± 0.87 | 10.74 ± 1.09 |

## T4. PDCL's dual variables and memory

| Task k | Dual at the last step | Dual, mean over checkpoints after its phase | Largest over seeds (last step) | Constraint level ε | Replay loss, last 250 steps | Stored examples (PDCL) | Stored examples (ER) |
|---|---|---|---|---|---|---|---|
| 0 | 0.0013 ± 0.0006 | 0.0037 ± 0.0010 | 0.0048 | 0.5800 ± 0.0028 | 0.5484 ± 0.0057 | 71.0 | 66.0 |
| 1 | 0.0046 ± 0.0018 | 0.0105 ± 0.0012 | 0.0182 | 0.4788 ± 0.0016 | 0.4702 ± 0.0023 | 61.4 | 66.0 |
| 2 | 0.0048 ± 0.0021 | 0.0095 ± 0.0022 | 0.0206 | 0.4766 ± 0.0021 | 0.4644 ± 0.0058 | 67.6 | 68.0 |

# Stream `family`

## Predictions

"0f": the rule registered in findings.md before the streams existed. "A7.x": registered in findings_a7.md after the streams were measured and before any method was run.

| Registered | Prediction | Observed | Outcome |
|---|---|---|---|
| 0f | Swing 0.099 is below 0.40, so like `aglen`: ER below fine-tuning | -1.95 ± 0.45 | held (negative and real) |
| 0f | and PDCL at fine-tuning (within two standard errors) | -0.08 ± 0.16 | held (null) |
| A7.1 | Fine-tuning forgets 2.5 to 6 points | 2.98 ± 0.42 | held |
| A7.2 | ER − fine-tuning: negative and real, -3 to -1 | -1.95 ± 0.45 | held (negative and real, inside the range) |
| A7.3 | PDCL − fine-tuning: a null, mean within ±0.5 | -0.08 ± 0.16 | held (null) |
| A7.4 | Balanced − fine-tuning: not a real gain, mean -1.5 to +0.3 | -0.83 ± 0.35 | held (negative and real) |
| A7.5 | Joint − fine-tuning: real, +1.5 to +3.5 | +1.84 ± 0.41 | held (positive and real) |
| A7.6 | PDCL's dual variables stay below 0.1 (mean after the phase, every task) | largest task mean 0.0034 | held |

## T1. Final accuracy, forgetting and learned accuracy

| Method | Final accuracy (%) | Forgetting (points) | Learned accuracy (%) | Task 0 final (%) | Task 1 final (%) | Task 2 final (%) | Task 3 final (%) |
|---|---|---|---|---|---|---|---|
| Joint (ERM) | 69.79 ± 0.18 | n/a | n/a | 67.86 ± 0.50 | 71.42 ± 0.63 | 71.08 ± 0.57 | 68.81 ± 0.62 |
| Fine-tuning | 67.95 ± 0.30 | 2.98 ± 0.42 | 70.01 ± 0.15 | 63.94 ± 0.47 | 68.93 ± 0.73 | 70.02 ± 0.75 | 68.92 ± 0.65 |
| Fine-tuning, balanced loss | 67.12 ± 0.36 | 4.37 ± 0.48 | 70.38 ± 0.09 | 61.99 ± 0.53 | 68.86 ± 0.81 | 68.81 ± 0.73 | 68.83 ± 0.37 |
| ER | 66.01 ± 0.32 | 4.18 ± 0.27 | 69.11 ± 0.26 | 63.54 ± 0.83 | 67.23 ± 0.63 | 67.29 ± 0.72 | 65.95 ± 0.69 |
| PDCL | 67.88 ± 0.35 | 3.01 ± 0.39 | 69.96 ± 0.17 | 64.45 ± 0.56 | 69.03 ± 0.52 | 69.28 ± 0.65 | 68.75 ± 0.72 |

Forgetting and learned accuracy are not defined for joint training. Majority-class accuracy of the tasks: 58.4, 50.1, 51.6, 52.9.

## T2. Paired differences (points)

| Difference | Final accuracy | Forgetting | Learned accuracy | Task 0 final | Task 1 final | Task 2 final | Task 3 final |
|---|---|---|---|---|---|---|---|
| ER − Fine-tuning | **-1.95 ± 0.45** | +1.20 ± 0.62 | **-0.90 ± 0.27** | -0.40 ± 0.77 | -1.70 ± 1.10 | **-2.73 ± 1.03** | **-2.97 ± 0.48** |
| PDCL − Fine-tuning | -0.08 ± 0.16 | +0.03 ± 0.22 | -0.06 ± 0.11 | +0.51 ± 0.48 | +0.09 ± 0.49 | -0.74 ± 0.42 | -0.17 ± 0.24 |
| Fine-tuning, balanced loss − Fine-tuning | **-0.83 ± 0.35** | **+1.39 ± 0.52** | **+0.37 ± 0.18** | **-1.95 ± 0.41** | -0.07 ± 0.53 | -1.21 ± 0.94 | -0.09 ± 0.44 |
| Joint (ERM) − Fine-tuning | **+1.84 ± 0.41** | n/a | n/a | **+3.92 ± 0.63** | **+2.49 ± 0.65** | +1.06 ± 0.95 | -0.11 ± 0.51 |
| PDCL − ER | **+1.87 ± 0.44** | **-1.18 ± 0.53** | **+0.84 ± 0.30** | +0.91 ± 1.03 | +1.79 ± 0.96 | **+1.99 ± 0.90** | **+2.80 ± 0.62** |
| Fine-tuning, balanced loss − ER | **+1.12 ± 0.38** | +0.19 ± 0.56 | **+1.27 ± 0.30** | -1.55 ± 0.79 | +1.63 ± 1.15 | +1.52 ± 0.86 | **+2.87 ± 0.55** |

## T3. Forgetting per task (best accuracy at the end of a phase minus final accuracy, points)

| Method | Task 0 | Task 1 | Task 2 |
|---|---|---|---|
| Fine-tuning | 4.47 ± 0.44 | 3.08 ± 0.52 | 1.38 ± 0.87 |
| Fine-tuning, balanced loss | 7.03 ± 0.61 | 3.25 ± 0.66 | 2.84 ± 0.60 |
| ER | 4.56 ± 0.74 | 4.71 ± 0.93 | 3.28 ± 0.82 |
| PDCL | 4.09 ± 0.68 | 2.77 ± 0.46 | 2.16 ± 0.91 |

## T4. PDCL's dual variables and memory

| Task k | Dual at the last step | Dual, mean over checkpoints after its phase | Largest over seeds (last step) | Constraint level ε | Replay loss, last 250 steps | Stored examples (PDCL) | Stored examples (ER) |
|---|---|---|---|---|---|---|---|
| 0 | 0.0010 ± 0.0006 | 0.0030 ± 0.0009 | 0.0045 | 0.5994 ± 0.0021 | 0.5663 ± 0.0079 | 63.5 | 66.0 |
| 1 | 0.0013 ± 0.0006 | 0.0034 ± 0.0011 | 0.0052 | 0.5013 ± 0.0024 | 0.4735 ± 0.0059 | 68.9 | 66.0 |
| 2 | 0.0020 ± 0.0011 | 0.0031 ± 0.0010 | 0.0114 | 0.4961 ± 0.0024 | 0.4771 ± 0.0059 | 67.6 | 68.0 |

# Not registered: why `seed` forgets

## X1. How much of the label each grouping carries (dataset only)

| Grouping | Groups | Share of the label variance between groups | Accuracy of "the majority label of the example's group, the example left out" (%) |
|---|---|---|---|
| design round | 4 | 0.019 | 56.3 |
| target label | 2 | 0.007 | 52.4 |
| antigen family | 122 | 0.179 | 66.7 |
| antigen | 172 | 0.237 | 68.9 |
| seed antibody | 943 | 0.596 | 83.2 |

## X2. Inputs that come back with other labels

For each task k but the last: the share of its examples whose antigen (or family) occurs again in a later task, and, over those examples, the mean absolute difference between that antigen's (family's) binder rate in task k and in the later tasks. Averaged over k = 0, 1, 2.

| Stream | Antigen occurs later (share) | Binder-rate gap on those antigens | Family occurs later (share) | Binder-rate gap on those families | Fine-tuning forgets |
|---|---|---|---|---|---|
| `seed` | 0.36 | 0.354 | 0.59 | 0.278 | 9.79 ± 0.53 |
| `family` | 0.00 | n/a | 0.00 | n/a | 2.98 ± 0.42 |
| `aglen` | 0.00 | n/a | 0.23 | 0.284 | 3.18 (E1) |
| `rounds` | 1.00 | 0.157 | 1.00 | 0.154 | 3.80 (E1) |

## X3. Validation accuracy of every task at the end of every phase (%, mean over seeds)

| Stream | Method | When | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|---|---|
| `seed` | Fine-tuning | end of phase 0 | 68.6 | 45.6 | 50.4 | 49.6 |
| `seed` | Fine-tuning | end of phase 1 | 66.0 | 74.4 | 49.6 | 54.4 |
| `seed` | Fine-tuning | end of phase 2 | 63.1 | 69.6 | 74.0 | 49.5 |
| `seed` | Fine-tuning | end of phase 3 | 62.2 | 62.8 | 62.6 | 71.9 |
| `seed` | ER | end of phase 0 | 68.5 | 45.4 | 50.5 | 49.6 |
| `seed` | ER | end of phase 1 | 66.4 | 73.8 | 48.5 | 52.0 |
| `seed` | ER | end of phase 2 | 63.7 | 70.0 | 71.1 | 50.7 |
| `seed` | ER | end of phase 3 | 63.5 | 65.6 | 63.5 | 70.0 |
| `seed` | PDCL | end of phase 0 | 68.6 | 45.6 | 50.4 | 49.6 |
| `seed` | PDCL | end of phase 1 | 66.2 | 74.3 | 49.7 | 54.2 |
| `seed` | PDCL | end of phase 2 | 62.9 | 70.5 | 73.9 | 50.6 |
| `seed` | PDCL | end of phase 3 | 62.9 | 64.0 | 63.1 | 71.9 |
| `family` | Fine-tuning | end of phase 0 | 67.9 | 48.1 | 47.2 | 52.9 |
| `family` | Fine-tuning | end of phase 1 | 65.9 | 71.9 | 47.8 | 54.0 |
| `family` | Fine-tuning | end of phase 2 | 66.1 | 69.5 | 71.4 | 53.7 |
| `family` | Fine-tuning | end of phase 3 | 63.9 | 68.9 | 70.0 | 68.9 |
| `family` | ER | end of phase 0 | 68.0 | 48.2 | 47.1 | 53.1 |
| `family` | ER | end of phase 1 | 64.9 | 71.9 | 48.4 | 52.2 |
| `family` | ER | end of phase 2 | 64.8 | 68.1 | 70.6 | 52.7 |
| `family` | ER | end of phase 3 | 63.5 | 67.2 | 67.3 | 66.0 |
| `family` | PDCL | end of phase 0 | 67.9 | 48.1 | 47.2 | 52.9 |
| `family` | PDCL | end of phase 1 | 66.7 | 71.8 | 47.8 | 54.1 |
| `family` | PDCL | end of phase 2 | 67.3 | 69.9 | 71.4 | 53.4 |
| `family` | PDCL | end of phase 3 | 64.5 | 69.0 | 69.3 | 68.8 |
