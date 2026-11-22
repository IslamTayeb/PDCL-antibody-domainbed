# M2 tables

Written by `python -m domainbed.scripts.m2_analysis` from the raw runs under `outputs/m2` (200 runs: four methods, seeds 0-9, 4,000 steps, memory 200, streams `rehearse:R` for R in 0, 0.25, 0.5, 0.75, 1). Mean ± standard error over seeds; differences are paired by seed; bold = beyond two standard errors.

## Main table (per R; accuracies in %, forgetting and paired differences in points)

|  | R = 0 (swing 0.029) | R = 0.25 (swing 0.013) | R = 0.5 (swing 0.019) | R = 0.75 (swing 0.011) | R = 1 (swing 0.014) |
|---|---|---|---|---|---|
| Fine-tuning forgets | 14.73 ± 0.50 | 8.58 ± 0.36 | 3.60 ± 0.40 | 1.10 ± 0.31 | 0.47 ± 0.32 |
| Fine-tuning, learned accuracy | 75.72 ± 0.32 | 72.94 ± 0.24 | 69.85 ± 0.36 | 67.67 ± 0.28 | 67.88 ± 0.27 |
| Fine-tuning, final accuracy | 64.67 ± 0.40 | 66.53 ± 0.27 | 67.40 ± 0.37 | 67.55 ± 0.37 | 68.29 ± 0.26 |
| Joint (ERM), final accuracy | 69.54 ± 0.23 | 69.60 ± 0.21 | 69.51 ± 0.31 | 69.62 ± 0.30 | 70.17 ± 0.36 |
| ER, final accuracy | 65.60 ± 0.26 | 66.35 ± 0.31 | 66.98 ± 0.32 | 66.41 ± 0.32 | 66.44 ± 0.33 |
| PDCL, final accuracy | 65.19 ± 0.41 | 66.76 ± 0.32 | 67.42 ± 0.35 | 67.63 ± 0.36 | 68.39 ± 0.24 |
| Joint − fine-tuning | **+4.88 ± 0.42** | **+3.07 ± 0.25** | **+2.11 ± 0.29** | **+2.07 ± 0.29** | **+1.89 ± 0.31** |
| ER − fine-tuning | **+0.93 ± 0.39** | -0.18 ± 0.31 | -0.42 ± 0.28 | **-1.14 ± 0.33** | **-1.84 ± 0.34** |
| PDCL − fine-tuning | **+0.52 ± 0.16** | +0.23 ± 0.18 | +0.02 ± 0.10 | +0.08 ± 0.14 | +0.10 ± 0.12 |
| PDCL − ER | -0.41 ± 0.34 | +0.41 ± 0.33 | +0.44 ± 0.26 | **+1.22 ± 0.30** | **+1.95 ± 0.33** |
| Fine-tuning learned − joint final | **+6.17 ± 0.32** | **+3.34 ± 0.29** | +0.33 ± 0.31 | **-1.96 ± 0.34** | **-2.29 ± 0.44** |
| ER forgets | 10.56 ± 0.45 | 6.38 ± 0.60 | 2.55 ± 0.40 | 0.33 ± 0.27 | 1.53 ± 0.34 |
| PDCL forgets | 13.47 ± 0.49 | 8.07 ± 0.36 | 3.48 ± 0.40 | 0.84 ± 0.26 | 0.50 ± 0.33 |
| ER − fine-tuning, forgetting | **-4.17 ± 0.45** | **-2.21 ± 0.60** | **-1.05 ± 0.35** | -0.77 ± 0.42 | **+1.07 ± 0.36** |
| PDCL − fine-tuning, forgetting | **-1.26 ± 0.21** | **-0.51 ± 0.15** | -0.12 ± 0.13 | **-0.25 ± 0.10** | +0.04 ± 0.17 |
| ER − fine-tuning, learned accuracy | **-2.20 ± 0.17** | **-1.84 ± 0.24** | **-1.33 ± 0.24** | **-1.33 ± 0.24** | **-0.90 ± 0.25** |
| PDCL − fine-tuning, learned accuracy | **-0.42 ± 0.16** | -0.16 ± 0.14 | -0.12 ± 0.08 | -0.13 ± 0.09 | **+0.14 ± 0.07** |
| Joint, the forgetting formula applied to it (reference) | 0.44 ± 0.31 | 0.81 ± 0.21 | 0.46 ± 0.37 | 0.22 ± 0.25 | -0.12 ± 0.34 |
| Joint, accuracy of each task at the step its phase would end (reference) | 69.36 ± 0.42 | 69.73 ± 0.21 | 69.26 ± 0.36 | 69.31 ± 0.22 | 69.72 ± 0.24 |

"Learned accuracy": validation accuracy of each task at the end of its own phase, averaged. The last two rows apply the same formulas to joint training, which has no phases: they show what the formulas give for a model that sees all tasks all the time (the forgetting formula takes a maximum over checkpoints, so it is slightly positive from noise alone).

## Paired differences between values of R (the larger R minus the smaller, by seed, points)

|  | 0 → 0.25 | 0.25 → 0.5 | 0.5 → 0.75 | 0.75 → 1 | 0 → 0.5 | 0 → 1 |
|---|---|---|---|---|---|---|
| Fine-tuning, forgetting | **-6.15 ± 0.51** | **-4.98 ± 0.38** | **-2.50 ± 0.51** | -0.63 ± 0.45 | **-11.13 ± 0.67** | **-14.27 ± 0.75** |
| Fine-tuning, learned accuracy | **-2.78 ± 0.39** | **-3.09 ± 0.47** | **-2.18 ± 0.42** | +0.22 ± 0.34 | **-5.87 ± 0.50** | **-7.84 ± 0.48** |
| Fine-tuning, final accuracy | **+1.86 ± 0.44** | **+0.87 ± 0.41** | +0.15 ± 0.57 | +0.73 ± 0.43 | **+2.73 ± 0.49** | **+3.62 ± 0.60** |
| Joint, final accuracy | +0.05 ± 0.35 | -0.09 ± 0.42 | +0.11 ± 0.52 | +0.55 ± 0.43 | -0.03 ± 0.39 | +0.63 ± 0.42 |
| Joint − fine-tuning | **-1.81 ± 0.50** | **-0.96 ± 0.31** | -0.05 ± 0.35 | -0.18 ± 0.42 | **-2.76 ± 0.59** | **-2.99 ± 0.48** |
| ER, forgetting | **-4.18 ± 0.62** | **-3.82 ± 0.77** | **-2.23 ± 0.53** | **+1.20 ± 0.50** | **-8.01 ± 0.44** | **-9.03 ± 0.48** |
| PDCL, forgetting | **-5.40 ± 0.62** | **-4.59 ± 0.40** | **-2.63 ± 0.49** | -0.34 ± 0.49 | **-9.99 ± 0.73** | **-12.96 ± 0.72** |

## The registered prediction: fine-tuning's forgetting falls monotonically with R

| Criterion | Observed | Met |
|---|---|---|
| step 0 → 0.25 lowers forgetting or leaves it within two standard errors | **-6.15 ± 0.51** | yes |
| step 0.25 → 0.5 lowers forgetting or leaves it within two standard errors | **-4.98 ± 0.38** | yes |
| step 0.5 → 0.75 lowers forgetting or leaves it within two standard errors | **-2.50 ± 0.51** | yes |
| step 0.75 → 1 lowers forgetting or leaves it within two standard errors | -0.63 ± 0.45 | yes |
| R = 0.5 is below R = 0 beyond two standard errors | **-11.13 ± 0.67** | yes |
| R = 1 forgets less than 2 points | 0.47 ± 0.32 | yes |
| falls at every step (the means are strictly decreasing) | 14.73, 8.58, 3.60, 1.10, 0.47 | yes |
| **verdict against the registered criteria** |  | **held** |

Held = all of the first six rows; refuted = R = 0.5 not below R = 0 beyond two standard errors, or any step up in R raises forgetting beyond two standard errors.

## Fine-tuning per task

| R | Forgetting, task 0 | Forgetting, task 1 | Forgetting, task 2 | Final accuracy, task 0 | Final accuracy, task 1 | Final accuracy, task 2 | Final accuracy, task 3 |
|---|---|---|---|---|---|---|---|
| 0 | 17.43 ± 0.76 | 14.58 ± 0.62 | 12.18 ± 0.60 | 59.49 ± 0.59 | 59.74 ± 0.60 | 65.03 ± 0.66 | 74.43 ± 0.48 |
| 0.25 | 7.86 ± 0.73 | 9.27 ± 0.71 | 8.62 ± 0.50 | 64.27 ± 0.74 | 63.54 ± 0.58 | 65.77 ± 0.67 | 72.54 ± 0.67 |
| 0.5 | 2.82 ± 0.59 | 4.54 ± 0.72 | 3.44 ± 0.71 | 66.78 ± 0.73 | 66.71 ± 0.87 | 66.09 ± 0.55 | 70.02 ± 0.53 |
| 0.75 | 1.55 ± 0.31 | 0.98 ± 0.35 | 0.75 ± 0.55 | 66.11 ± 0.54 | 68.61 ± 0.47 | 68.36 ± 0.48 | 67.13 ± 0.59 |
| 1 | 0.82 ± 0.37 | 0.92 ± 0.54 | -0.35 ± 0.47 | 68.44 ± 0.70 | 68.34 ± 0.49 | 68.44 ± 0.52 | 67.93 ± 0.63 |

## PDCL's dual variables (mean over the checkpoints after the task's phase)

| R | Task 0 | Task 1 | Task 2 |
|---|---|---|---|
| 0 | 0.0595 ± 0.0051 | 0.0361 ± 0.0041 | 0.0497 ± 0.0044 |
| 0.25 | 0.0248 ± 0.0031 | 0.0364 ± 0.0052 | 0.0251 ± 0.0039 |
| 0.5 | 0.0073 ± 0.0023 | 0.0175 ± 0.0040 | 0.0165 ± 0.0036 |
| 0.75 | 0.0057 ± 0.0019 | 0.0070 ± 0.0027 | 0.0088 ± 0.0022 |
| 1 | 0.0036 ± 0.0015 | 0.0070 ± 0.0017 | 0.0087 ± 0.0025 |

## R = 0 against S3's `seed:random` (same stream, same seeds, runs repeated)

| Method | Metric | M2, R = 0 | S3, `seed:random` | M2 − S3 (paired) | Largest difference of a seed |
|---|---|---|---|---|---|
| Joint (ERM) | final accuracy | 69.54 ± 0.23 | 69.54 ± 0.23 | +0.00 ± 0.00 | 0.000 |
| Fine-tuning | final accuracy | 64.67 ± 0.40 | 64.67 ± 0.40 | +0.00 ± 0.00 | 0.000 |
| Fine-tuning | forgetting | 14.73 ± 0.50 | 14.73 ± 0.50 | -0.00 ± 0.00 | 0.000 |
| Fine-tuning | learned accuracy | 75.72 ± 0.32 | 75.72 ± 0.32 | +0.00 ± 0.00 | 0.000 |
| ER | final accuracy | 65.60 ± 0.26 | 65.72 ± 0.20 | -0.12 ± 0.23 | 1.272 |
| ER | forgetting | 10.56 ± 0.45 | 10.39 ± 0.41 | +0.17 ± 0.27 | 1.825 |
| ER | learned accuracy | 73.52 ± 0.21 | 73.51 ± 0.27 | +0.00 ± 0.16 | 0.895 |
| PDCL | final accuracy | 65.19 ± 0.41 | 65.21 ± 0.45 | -0.01 ± 0.16 | 0.992 |
| PDCL | forgetting | 13.47 ± 0.49 | 13.46 ± 0.54 | +0.01 ± 0.20 | 1.078 |
| PDCL | learned accuracy | 75.29 ± 0.29 | 75.30 ± 0.25 | -0.01 ± 0.10 | 0.710 |

Largest difference of any seed and metric: 1.825 points.
