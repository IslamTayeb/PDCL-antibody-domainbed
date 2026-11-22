# M1 and M3 tables

Written by `python -m domainbed.scripts.m1_analysis` from the raw runs under `outputs/m1` (240 runs: six streams, four methods, seeds 0-9, 4,000 steps, split `unseen_split`). Mean ± standard error over seeds; differences are paired by seed; bold = beyond two standard errors. Ratios are ratios of means with a 95% bootstrap interval over seeds.

## The split, measured

| Stream | Seed antibodies in more than one task | Share of a task's examples whose seed antibody occurs in a later task (tasks 0, 1, 2) | Train, per task | Validation-seen, per task | Validation-unseen, per task | Smallest validation-unseen set of a task (any seed) |
|---|---|---|---|---|---|---|
| `seed` | 0 of 943 | 0.00, 0.00, 0.00 | 1703 | 425 | 523 | 314 |
| `seed:random` | 0 of 943 | 0.00, 0.00, 0.00 | 1703 | 425 | 523 | 345 |
| `rounds` | 814 of 943 | 0.94, 0.96, 0.96 | 1703 | 425 | 523 | 212 |
| `aglen` | 0 of 943 | 0.00, 0.00, 0.00 | 1703 | 425 | 523 | 419 |
| `family` | 0 of 943 | 0.00, 0.00, 0.00 | 1703 | 425 | 523 | 391 |
| `target` | 0 of 943 | 0.00, 0.00, 0.00 | 1703 | 425 | 523 | 255 |

## M1: the registered bar

Holds: fine-tuning's forgetting on validation-unseen at most 0.40 of that on validation-seen and joint − fine-tuning on validation-unseen at most 0.50 of that on validation-seen. Refuted: forgetting ratio at least 0.70. Undecided: the interval of the forgetting ratio spans both bars.

| Stream | Fine-tuning forgets, seen | Fine-tuning forgets, unseen | Seen − unseen (paired) | Ratio unseen / seen [95%] | Joint − fine-tuning, seen | Joint − fine-tuning, unseen | Ratio unseen / seen [95%] | Registered bar |
|---|---|---|---|---|---|---|---|---|
| `seed` | 7.91 ± 0.64 | 5.70 ± 0.96 | +2.21 ± 1.26 | 0.72 [0.49, 1.05] | **+3.70 ± 0.48** | **+2.30 ± 0.64** | 0.62 [0.32, 1.00] | **refuted** (estimate at or above 0.70; the interval reaches below 0.70) |
| `seed:random` | 15.56 ± 0.71 | 4.42 ± 0.98 | **+11.14 ± 1.32** | 0.28 [0.15, 0.40] | **+5.56 ± 0.50** | **+3.88 ± 0.70** | 0.70 [0.49, 0.90] | **does not hold, not refuted** (forgetting ratio at or below 0.40, but joint − fine-tuning on validation-unseen is more than half of that on validation-seen) |
| `rounds` | 2.13 ± 0.66 | 3.87 ± 0.93 | -1.74 ± 1.25 | 1.82 [0.86, 4.99] | **+2.49 ± 0.32** | **+3.34 ± 0.71** | 1.34 [0.68, 2.29] | (refuted; not part of the registered verdict) |
| `aglen` | 3.74 ± 0.49 | 2.55 ± 0.61 | +1.19 ± 0.89 | 0.68 [0.34, 1.12] | **+1.75 ± 0.58** | +0.56 ± 0.38 | 0.32 [-0.06, 1.11] | (undecided; not part of the registered verdict) |
| `family` | 3.09 ± 0.41 | 3.40 ± 0.38 | -0.31 ± 0.39 | 1.10 [0.90, 1.43] | **+1.79 ± 0.50** | **+2.16 ± 0.23** | 1.21 [0.79, 2.35] | (refuted; not part of the registered verdict) |
| `target` | 4.84 ± 0.82 | 3.60 ± 0.63 | +1.24 ± 1.04 | 0.74 [0.47, 1.18] | **+2.94 ± 0.70** | **+2.47 ± 0.60** | 0.84 [0.40, 1.68] | (refuted; not part of the registered verdict) |

Verdict: `seed` **refuted**, `seed:random` **does not hold, not refuted**; the hypothesis is **not supported (it must hold on both `seed` and `seed:random`)**.

## M1: replay's gain over fine-tuning on each validation set (final accuracy, points)

| Stream | Method | Gain over fine-tuning, seen | Gain, unseen | Seen − unseen (paired) | Ratio unseen / seen [95%] | Forgetting vs fine-tuning, seen | Forgetting vs fine-tuning, unseen | Gain in final accuracy |
|---|---|---|---|---|---|---|---|---|
| `seed` | ER, full memory | **+3.49 ± 0.66** | +1.53 ± 0.83 | +1.95 ± 1.19 | 0.44 [-0.00, 1.15] | **-7.03 ± 0.75** | **-3.11 ± 1.08** | real on seen only |
| `seed` | PDCL, memory 200 | **+0.69 ± 0.30** | +0.71 ± 0.39 | -0.01 ± 0.48 | 1.02 [-0.16, 4.56] | -0.92 ± 0.49 | **-1.12 ± 0.36** | real on seen only |
| `seed:random` | ER, full memory | **+5.90 ± 0.54** | **+4.36 ± 0.74** | **+1.54 ± 0.70** | 0.74 [0.53, 0.97] | **-12.17 ± 0.78** | **-3.17 ± 0.78** | survives on unseen |
| `seed:random` | PDCL, memory 200 | **+1.17 ± 0.47** | +0.68 ± 0.42 | +0.49 ± 0.36 | 0.58 [-0.04, 1.18] | **-1.82 ± 0.58** | +0.41 ± 0.45 | real on seen only |
| `rounds` | ER, full memory | **+2.45 ± 0.22** | **+3.68 ± 0.62** | -1.23 ± 0.74 | 1.50 [0.89, 2.13] | **-1.76 ± 0.57** | **-3.26 ± 1.16** | survives on unseen |
| `rounds` | PDCL, memory 200 | +0.06 ± 0.25 | +0.25 ± 0.30 | -0.19 ± 0.32 | n/a (no real gain on seen) | +0.08 ± 0.35 | -0.19 ± 0.43 | no real gain on either |
| `aglen` | ER, full memory | **+1.66 ± 0.59** | +0.65 ± 0.62 | +1.00 ± 0.80 | 0.39 [-0.39, 1.52] | **-3.08 ± 0.57** | **-1.65 ± 0.69** | real on seen only |
| `aglen` | PDCL, memory 200 | +0.14 ± 0.19 | -0.16 ± 0.33 | +0.30 ± 0.26 | n/a (no real gain on seen) | -0.12 ± 0.24 | +0.18 ± 0.34 | no real gain on either |
| `family` | ER, full memory | **+1.13 ± 0.43** | **+1.75 ± 0.22** | -0.62 ± 0.46 | 1.54 [0.87, 4.87] | **-1.72 ± 0.47** | **-1.86 ± 0.41** | survives on unseen |
| `family` | PDCL, memory 200 | -0.28 ± 0.21 | +0.37 ± 0.37 | -0.65 ± 0.43 | n/a (no real gain on seen) | **+0.52 ± 0.25** | -0.42 ± 0.42 | no real gain on either |
| `target` | ER, full memory | **+2.94 ± 0.58** | **+2.73 ± 0.61** | +0.21 ± 0.83 | 0.93 [0.52, 1.58] | **-4.22 ± 0.79** | **-3.12 ± 0.64** | survives on unseen |
| `target` | PDCL, memory 200 | **+1.33 ± 0.56** | +0.54 ± 0.39 | +0.79 ± 0.48 | 0.40 [-0.30, 1.15] | **-1.78 ± 0.83** | -0.71 ± 0.59 | real on seen only |

## M1: stream `seed`

|  | Validation-seen | Validation-unseen | Seen − unseen (paired) |
|---|---|---|---|
| Final accuracy, Joint (ERM) (%) | 70.59 ± 0.29 | 62.52 ± 0.38 | **+8.08 ± 0.54** |
| Final accuracy, Fine-tuning (%) | 66.90 ± 0.54 | 60.21 ± 0.78 | **+6.69 ± 1.04** |
| Final accuracy, ER, full memory (%) | 70.38 ± 0.28 | 61.75 ± 0.35 | **+8.64 ± 0.54** |
| Final accuracy, PDCL, memory 200 (%) | 67.59 ± 0.41 | 60.92 ± 0.67 | **+6.67 ± 0.79** |
| Forgetting, Joint (ERM) (points) | 0.51 ± 0.40 | 0.23 ± 0.20 |  |
| Forgetting, Fine-tuning (points) | 7.91 ± 0.64 | 5.70 ± 0.96 |  |
| Forgetting, ER, full memory (points) | 0.87 ± 0.40 | 2.59 ± 0.67 |  |
| Forgetting, PDCL, memory 200 (points) | 6.99 ± 0.56 | 4.57 ± 1.00 |  |
| Joint − fine-tuning | **+3.70 ± 0.48** | **+2.30 ± 0.64** |  |
| ER − fine-tuning | **+3.49 ± 0.66** | +1.53 ± 0.83 |  |
| PDCL − fine-tuning | **+0.69 ± 0.30** | +0.71 ± 0.39 |  |
| ER − fine-tuning, forgetting | **-7.03 ± 0.75** | **-3.11 ± 1.08** |  |
| PDCL − fine-tuning, forgetting | -0.92 ± 0.49 | **-1.12 ± 0.36** |  |
| Accuracy at the end of the own phase, fine-tuning (%) | 72.83 ± 0.24 | 63.75 ± 0.56 |  |
| Accuracy at the end of the own phase, ER (%) | 70.68 ± 0.21 | 62.73 ± 0.61 |  |

## M1: stream `seed:random`

|  | Validation-seen | Validation-unseen | Seen − unseen (paired) |
|---|---|---|---|
| Final accuracy, Joint (ERM) (%) | 70.44 ± 0.29 | 62.07 ± 0.44 | **+8.37 ± 0.62** |
| Final accuracy, Fine-tuning (%) | 64.88 ± 0.48 | 58.18 ± 0.90 | **+6.70 ± 0.99** |
| Final accuracy, ER, full memory (%) | 70.78 ± 0.22 | 62.55 ± 0.49 | **+8.23 ± 0.55** |
| Final accuracy, PDCL, memory 200 (%) | 66.05 ± 0.38 | 58.86 ± 0.91 | **+7.19 ± 1.13** |
| Forgetting, Joint (ERM) (points) | 1.32 ± 0.46 | 0.48 ± 0.41 |  |
| Forgetting, Fine-tuning (points) | 15.56 ± 0.71 | 4.42 ± 0.98 |  |
| Forgetting, ER, full memory (points) | 3.39 ± 0.47 | 1.26 ± 0.60 |  |
| Forgetting, PDCL, memory 200 (points) | 13.75 ± 0.51 | 4.84 ± 0.99 |  |
| Joint − fine-tuning | **+5.56 ± 0.50** | **+3.88 ± 0.70** |  |
| ER − fine-tuning | **+5.90 ± 0.54** | **+4.36 ± 0.74** |  |
| PDCL − fine-tuning | **+1.17 ± 0.47** | +0.68 ± 0.42 |  |
| ER − fine-tuning, forgetting | **-12.17 ± 0.78** | **-3.17 ± 0.78** |  |
| PDCL − fine-tuning, forgetting | **-1.82 ± 0.58** | +0.41 ± 0.45 |  |
| Accuracy at the end of the own phase, fine-tuning (%) | 76.55 ± 0.37 | 60.13 ± 0.65 |  |
| Accuracy at the end of the own phase, ER (%) | 73.32 ± 0.48 | 61.56 ± 0.58 |  |

## M1: stream `rounds`

|  | Validation-seen | Validation-unseen | Seen − unseen (paired) |
|---|---|---|---|
| Final accuracy, Joint (ERM) (%) | 71.02 ± 0.36 | 62.37 ± 0.39 | **+8.64 ± 0.60** |
| Final accuracy, Fine-tuning (%) | 68.52 ± 0.43 | 59.03 ± 0.67 | **+9.49 ± 0.81** |
| Final accuracy, ER, full memory (%) | 70.97 ± 0.46 | 62.71 ± 0.39 | **+8.26 ± 0.59** |
| Final accuracy, PDCL, memory 200 (%) | 68.58 ± 0.43 | 59.29 ± 0.58 | **+9.30 ± 0.62** |
| Forgetting, Joint (ERM) (points) | 0.55 ± 0.44 | 0.34 ± 0.34 |  |
| Forgetting, Fine-tuning (points) | 2.13 ± 0.66 | 3.87 ± 0.93 |  |
| Forgetting, ER, full memory (points) | 0.37 ± 0.36 | 0.61 ± 0.57 |  |
| Forgetting, PDCL, memory 200 (points) | 2.20 ± 0.62 | 3.68 ± 0.84 |  |
| Joint − fine-tuning | **+2.49 ± 0.32** | **+3.34 ± 0.71** |  |
| ER − fine-tuning | **+2.45 ± 0.22** | **+3.68 ± 0.62** |  |
| PDCL − fine-tuning | +0.06 ± 0.25 | +0.25 ± 0.30 |  |
| ER − fine-tuning, forgetting | **-1.76 ± 0.57** | **-3.26 ± 1.16** |  |
| PDCL − fine-tuning, forgetting | +0.08 ± 0.35 | -0.19 ± 0.43 |  |
| Accuracy at the end of the own phase, fine-tuning (%) | 70.01 ± 0.34 | 61.89 ± 0.48 |  |
| Accuracy at the end of the own phase, ER (%) | 69.75 ± 0.37 | 62.07 ± 0.61 |  |

## M1: stream `aglen`

|  | Validation-seen | Validation-unseen | Seen − unseen (paired) |
|---|---|---|---|
| Final accuracy, Joint (ERM) (%) | 70.35 ± 0.21 | 62.34 ± 0.63 | **+8.01 ± 0.73** |
| Final accuracy, Fine-tuning (%) | 68.60 ± 0.61 | 61.78 ± 0.81 | **+6.82 ± 1.27** |
| Final accuracy, ER, full memory (%) | 70.26 ± 0.31 | 62.44 ± 0.60 | **+7.82 ± 0.65** |
| Final accuracy, PDCL, memory 200 (%) | 68.74 ± 0.51 | 61.62 ± 0.67 | **+7.12 ± 1.12** |
| Forgetting, Joint (ERM) (points) | 0.86 ± 0.20 | 1.92 ± 0.27 |  |
| Forgetting, Fine-tuning (points) | 3.74 ± 0.49 | 2.55 ± 0.61 |  |
| Forgetting, ER, full memory (points) | 0.66 ± 0.31 | 0.89 ± 0.29 |  |
| Forgetting, PDCL, memory 200 (points) | 3.61 ± 0.47 | 2.72 ± 0.37 |  |
| Joint − fine-tuning | **+1.75 ± 0.58** | +0.56 ± 0.38 |  |
| ER − fine-tuning | **+1.66 ± 0.59** | +0.65 ± 0.62 |  |
| PDCL − fine-tuning | +0.14 ± 0.19 | -0.16 ± 0.33 |  |
| ER − fine-tuning, forgetting | **-3.08 ± 0.57** | **-1.65 ± 0.69** |  |
| PDCL − fine-tuning, forgetting | -0.12 ± 0.24 | +0.18 ± 0.34 |  |
| Accuracy at the end of the own phase, fine-tuning (%) | 71.27 ± 0.35 | 63.13 ± 0.60 |  |
| Accuracy at the end of the own phase, ER (%) | 70.15 ± 0.31 | 62.61 ± 0.56 |  |

## M1: stream `family`

|  | Validation-seen | Validation-unseen | Seen − unseen (paired) |
|---|---|---|---|
| Final accuracy, Joint (ERM) (%) | 70.39 ± 0.46 | 62.01 ± 0.62 | **+8.38 ± 0.65** |
| Final accuracy, Fine-tuning (%) | 68.60 ± 0.50 | 59.84 ± 0.56 | **+8.76 ± 0.83** |
| Final accuracy, ER, full memory (%) | 69.73 ± 0.36 | 61.59 ± 0.50 | **+8.14 ± 0.63** |
| Final accuracy, PDCL, memory 200 (%) | 68.32 ± 0.55 | 60.22 ± 0.56 | **+8.11 ± 0.78** |
| Forgetting, Joint (ERM) (points) | 0.75 ± 0.42 | 0.70 ± 0.30 |  |
| Forgetting, Fine-tuning (points) | 3.09 ± 0.41 | 3.40 ± 0.38 |  |
| Forgetting, ER, full memory (points) | 1.37 ± 0.19 | 1.53 ± 0.44 |  |
| Forgetting, PDCL, memory 200 (points) | 3.62 ± 0.48 | 2.98 ± 0.54 |  |
| Joint − fine-tuning | **+1.79 ± 0.50** | **+2.16 ± 0.23** |  |
| ER − fine-tuning | **+1.13 ± 0.43** | **+1.75 ± 0.22** |  |
| PDCL − fine-tuning | -0.28 ± 0.21 | +0.37 ± 0.37 |  |
| ER − fine-tuning, forgetting | **-1.72 ± 0.47** | **-1.86 ± 0.41** |  |
| PDCL − fine-tuning, forgetting | **+0.52 ± 0.25** | -0.42 ± 0.42 |  |
| Accuracy at the end of the own phase, fine-tuning (%) | 70.76 ± 0.32 | 62.01 ± 0.65 |  |
| Accuracy at the end of the own phase, ER (%) | 70.27 ± 0.32 | 61.82 ± 0.67 |  |

## M1: stream `target`

|  | Validation-seen | Validation-unseen | Seen − unseen (paired) |
|---|---|---|---|
| Final accuracy, Joint (ERM) (%) | 70.88 ± 0.44 | 63.23 ± 0.48 | **+7.65 ± 0.71** |
| Final accuracy, Fine-tuning (%) | 67.95 ± 0.50 | 60.76 ± 0.74 | **+7.19 ± 0.80** |
| Final accuracy, ER, full memory (%) | 70.89 ± 0.33 | 63.49 ± 0.52 | **+7.40 ± 0.62** |
| Final accuracy, PDCL, memory 200 (%) | 69.27 ± 0.34 | 61.29 ± 0.61 | **+7.98 ± 0.56** |
| Forgetting, Joint (ERM) (points) | 0.87 ± 0.30 | 0.47 ± 0.34 |  |
| Forgetting, Fine-tuning (points) | 4.84 ± 0.82 | 3.60 ± 0.63 |  |
| Forgetting, ER, full memory (points) | 0.62 ± 0.30 | 0.49 ± 0.53 |  |
| Forgetting, PDCL, memory 200 (points) | 3.06 ± 0.37 | 2.89 ± 0.56 |  |
| Joint − fine-tuning | **+2.94 ± 0.70** | **+2.47 ± 0.60** |  |
| ER − fine-tuning | **+2.94 ± 0.58** | **+2.73 ± 0.61** |  |
| PDCL − fine-tuning | **+1.33 ± 0.56** | +0.54 ± 0.39 |  |
| ER − fine-tuning, forgetting | **-4.22 ± 0.79** | **-3.12 ± 0.64** |  |
| PDCL − fine-tuning, forgetting | **-1.78 ± 0.83** | -0.71 ± 0.59 |  |
| Accuracy at the end of the own phase, fine-tuning (%) | 71.53 ± 0.33 | 63.07 ± 0.59 |  |
| Accuracy at the end of the own phase, ER (%) | 70.76 ± 0.33 | 63.03 ± 0.59 |  |

## M1: final seen − unseen accuracy of every method (points)

| Stream | Joint (ERM): final seen − unseen | Fine-tuning: final seen − unseen | ER, full memory: final seen − unseen | PDCL, memory 200: final seen − unseen | Joint: final train accuracy (%) |
|---|---|---|---|---|---|
| `seed` | **+8.08 ± 0.54** | **+6.69 ± 1.04** | **+8.64 ± 0.54** | **+6.67 ± 0.79** | 88.07 ± 0.21 |
| `seed:random` | **+8.37 ± 0.62** | **+6.70 ± 0.99** | **+8.23 ± 0.55** | **+7.19 ± 1.13** | 87.71 ± 0.37 |
| `rounds` | **+8.64 ± 0.60** | **+9.49 ± 0.81** | **+8.26 ± 0.59** | **+9.30 ± 0.62** | 88.86 ± 0.22 |
| `aglen` | **+8.01 ± 0.73** | **+6.82 ± 1.27** | **+7.82 ± 0.65** | **+7.12 ± 1.12** | 87.87 ± 0.27 |
| `family` | **+8.38 ± 0.65** | **+8.76 ± 0.83** | **+8.14 ± 0.63** | **+8.11 ± 0.78** | 87.50 ± 0.43 |
| `target` | **+7.65 ± 0.71** | **+7.19 ± 0.80** | **+7.40 ± 0.62** | **+7.98 ± 0.56** | 88.02 ± 0.29 |

## M3: what fine-tuning memorises, next to what it forgets

Own phase = accuracy of each task at the end of its own phase, averaged over the four tasks. Registered test for `aglen`, `family`, `target`: the hypothesis explains why the stream forgets less only if its own-phase gap is less than half of `seed`'s, or its forgetting on validation-seen is as large as `seed`'s (here: not below it beyond two standard errors, paired by seed); it does not if the gap is at least half of `seed`'s and forgetting on validation-seen is less than half of `seed`'s.

| Stream | Train, own phase (%) | Validation-seen, own phase (%) | Validation-unseen, own phase (%) | Own-phase gap seen − unseen (points) | Forgetting, seen | Forgetting, unseen | Gap / `seed`'s gap [95%] | Forgetting on seen / `seed`'s [95%] | Registered test |
|---|---|---|---|---|---|---|---|---|---|
| `seed` | 81.38 ± 0.26 | 72.83 ± 0.24 | 63.75 ± 0.56 | **+9.08 ± 0.56** | 7.91 ± 0.64 | 5.70 ± 0.96 | 1 | 1 | reference |
| `seed:random` | 84.32 ± 0.27 | 76.55 ± 0.37 | 60.13 ± 0.65 | **+16.42 ± 0.78** | 15.56 ± 0.71 | 4.42 ± 0.98 | 1.81 [1.58, 2.08] | 1.97 [1.65, 2.37] | explained: forgets as much as `seed` on validation-seen |
| `rounds` | 80.63 ± 0.22 | 70.01 ± 0.34 | 61.89 ± 0.48 | **+8.11 ± 0.68** | 2.13 ± 0.66 | 3.87 ± 0.93 | 0.89 [0.81, 0.99] | 0.27 [0.12, 0.40] | **not explained**: gap at least half of `seed`'s, forgetting on seen below half of `seed`'s |
| `aglen` | 79.14 ± 0.10 | 71.27 ± 0.35 | 63.13 ± 0.60 | **+8.14 ± 0.90** | 3.74 ± 0.49 | 2.55 ± 0.61 | 0.90 [0.77, 1.01] | 0.47 [0.35, 0.64] | **not explained**: gap at least half of `seed`'s, forgetting on seen below half of `seed`'s |
| `family` | 80.29 ± 0.20 | 70.76 ± 0.32 | 62.01 ± 0.65 | **+8.75 ± 0.79** | 3.09 ± 0.41 | 3.40 ± 0.38 | 0.96 [0.84, 1.08] | 0.39 [0.29, 0.52] | **not explained**: gap at least half of `seed`'s, forgetting on seen below half of `seed`'s |
| `target` | 80.16 ± 0.22 | 71.53 ± 0.33 | 63.07 ± 0.59 | **+8.46 ± 0.77** | 4.84 ± 0.82 | 3.60 ± 0.63 | 0.93 [0.77, 1.09] | 0.61 [0.44, 0.84] | neither: gap at least half of `seed`'s; forgetting on seen below `seed`'s but not below half of it |

### Per task

| Stream | Gap, task 0 | Gap, task 1 | Gap, task 2 | Gap, task 3 | Forgets on seen, task 0 | Forgets on seen, task 1 | Forgets on seen, task 2 | Forgets on unseen, task 0 | Forgets on unseen, task 1 | Forgets on unseen, task 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| `seed` | **+11.35 ± 2.78** | **+9.82 ± 1.93** | **+7.12 ± 1.19** | **+8.05 ± 1.57** | 6.27 ± 0.96 | 8.93 ± 1.14 | 8.51 ± 1.32 | 3.61 ± 2.15 | 7.43 ± 0.81 | 6.05 ± 1.33 |
| `seed:random` | **+15.93 ± 1.28** | **+17.07 ± 1.64** | **+16.68 ± 2.25** | **+16.01 ± 1.14** | 18.54 ± 0.84 | 16.65 ± 0.91 | 11.50 ± 1.16 | 8.04 ± 2.07 | 5.25 ± 1.52 | -0.01 ± 2.22 |
| `rounds` | **+7.12 ± 1.80** | **+8.16 ± 1.11** | **+8.67 ± 1.94** | **+8.50 ± 0.60** | 4.15 ± 1.17 | -0.01 ± 0.61 | 2.23 ± 1.65 | 7.21 ± 1.66 | -0.48 ± 0.71 | 4.87 ± 1.49 |
| `aglen` | **+5.86 ± 2.73** | **+13.67 ± 1.96** | **+6.29 ± 1.94** | **+6.74 ± 1.68** | 2.91 ± 0.65 | 3.13 ± 0.80 | 5.16 ± 1.01 | 1.21 ± 0.91 | 3.00 ± 1.07 | 3.43 ± 0.99 |
| `family` | **+9.68 ± 1.43** | **+7.29 ± 1.95** | **+8.81 ± 1.87** | **+9.23 ± 1.70** | 5.88 ± 0.98 | 0.85 ± 0.70 | 2.54 ± 0.86 | 5.07 ± 0.90 | 2.52 ± 0.58 | 2.60 ± 1.16 |
| `target` | **+6.49 ± 1.69** | **+7.73 ± 2.10** | **+11.17 ± 1.06** | **+8.45 ± 1.63** | 7.58 ± 2.74 | 2.94 ± 0.96 | 4.00 ± 0.78 | 5.67 ± 1.48 | 1.69 ± 0.67 | 3.46 ± 0.74 |
