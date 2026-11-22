# S3 tables

Written by `python -m domainbed.scripts.s3_analysis` from the raw runs under `outputs/s3` (80 runs: four methods, seeds 0-9, 4,000 steps, memory 200, streams `seed:rev` and `seed:random`) and, for the original `seed`, from `results/a7_runs.csv`. Mean ± standard error over seeds; differences are paired by seed; bold = beyond two standard errors.

## Main table (final accuracy, %, and paired differences in points)

|  | `seed` (swing 0.115), A7 | `seed:rev` (swing 0.115) | `seed:random` (swing 0.029) |
|---|---|---|---|
| Joint (ERM) | 69.62 ± 0.46 | 69.96 ± 0.37 | 69.54 ± 0.23 |
| Fine-tuning | 64.90 ± 0.38 | 65.85 ± 0.33 | 64.67 ± 0.40 |
| ER | 65.65 ± 0.36 | 65.70 ± 0.29 | 65.72 ± 0.20 |
| PDCL | 65.49 ± 0.39 | 66.67 ± 0.29 | 65.21 ± 0.45 |
| Fine-tuning forgets | 9.79 ± 0.53 | 8.55 ± 0.18 | 14.73 ± 0.50 |
| Joint − fine-tuning | **+4.72 ± 0.54** | **+4.11 ± 0.22** | **+4.88 ± 0.42** |
| ER − fine-tuning | +0.75 ± 0.48 | -0.15 ± 0.35 | **+1.05 ± 0.37** |
| PDCL − fine-tuning | **+0.59 ± 0.21** | **+0.82 ± 0.34** | **+0.54 ± 0.23** |
| PDCL − ER | -0.16 ± 0.55 | **+0.96 ± 0.29** | -0.51 ± 0.34 |
| ER − fine-tuning, forgetting | **-2.75 ± 0.64** | **-0.95 ± 0.42** | **-4.34 ± 0.49** |
| ER − fine-tuning, learned accuracy | **-1.37 ± 0.18** | **-0.86 ± 0.24** | **-2.20 ± 0.20** |
| ER − fine-tuning, last task | **-1.90 ± 0.71** | -0.87 ± 0.60 | **-3.37 ± 0.64** |
| PDCL − fine-tuning, forgetting | **-0.87 ± 0.32** | **-1.24 ± 0.43** | **-1.27 ± 0.22** |
| PDCL − fine-tuning, learned accuracy | -0.08 ± 0.10 | -0.11 ± 0.10 | **-0.41 ± 0.16** |

## The registered prediction, per variant

| Variant | Part | Observed | Outcome |
|---|---|---|---|
| `seed:rev` | fine-tuning forgets at least 6 points | 8.55 ± 0.18 | held |
|  | fine-tuning ends at least 3 points below joint training | **+4.11 ± 0.22** | held |
|  | ER gains less than 1 point over fine-tuning | -0.15 ± 0.35 | held |
|  | PDCL gains less than 1 point over fine-tuning | **+0.82 ± 0.34** | held |
|  | **the prediction as a whole** | 4 of 4 parts | held |
|  | refutation: fine-tuning forgets less than 4 points | 8.55 ± 0.18 | not refuted |
| `seed:random` | fine-tuning forgets at least 6 points | 14.73 ± 0.50 | held |
|  | fine-tuning ends at least 3 points below joint training | **+4.88 ± 0.42** | held |
|  | ER gains less than 1 point over fine-tuning | **+1.05 ± 0.37** | **failed** |
|  | PDCL gains less than 1 point over fine-tuning | **+0.54 ± 0.23** | held |
|  | **the prediction as a whole** | 3 of 4 parts | **failed** |
|  | refutation: fine-tuning forgets less than 4 points | 14.73 ± 0.50 | not refuted |

# Stream `seed:rev`

## Final accuracy, forgetting and learned accuracy

| Method | Final accuracy (%) | Forgetting (points) | Learned accuracy (%) | Task 0 final (%) | Task 1 final (%) | Task 2 final (%) | Task 3 final (%) |
|---|---|---|---|---|---|---|---|
| Joint (ERM) | 69.96 ± 0.37 | n/a | n/a | 69.68 ± 0.53 | 69.62 ± 0.71 | 72.06 ± 0.54 | 68.47 ± 0.97 |
| Fine-tuning | 65.85 ± 0.33 | 8.55 ± 0.18 | 72.26 ± 0.38 | 60.64 ± 0.55 | 66.26 ± 0.78 | 67.85 ± 0.61 | 68.66 ± 0.88 |
| ER | 65.70 ± 0.29 | 7.60 ± 0.37 | 71.41 ± 0.29 | 63.30 ± 0.64 | 64.14 ± 0.87 | 67.60 ± 0.80 | 67.78 ± 0.70 |
| PDCL | 66.67 ± 0.29 | 7.31 ± 0.42 | 72.15 ± 0.31 | 63.60 ± 0.70 | 65.86 ± 0.65 | 68.84 ± 0.60 | 68.37 ± 0.80 |

## Forgetting per task (points)

| Method | Task 0 | Task 1 | Task 2 |
|---|---|---|---|
| Fine-tuning | 12.07 ± 0.63 | 6.05 ± 0.49 | 7.53 ± 0.69 |
| ER | 9.47 ± 1.02 | 6.74 ± 0.76 | 6.59 ± 0.62 |
| PDCL | 9.11 ± 0.67 | 6.38 ± 0.57 | 6.44 ± 0.57 |

## PDCL's dual variables

| Task k | Dual, mean over checkpoints after its phase | Dual at the last step | Constraint level ε | Replay loss, last 250 steps |
|---|---|---|---|---|
| 0 | 0.0101 ± 0.0012 | 0.0012 ± 0.0008 | 0.5356 ± 0.0023 | 0.5082 ± 0.0066 |
| 1 | 0.0067 ± 0.0022 | 0.0020 ± 0.0012 | 0.4992 ± 0.0015 | 0.4619 ± 0.0114 |
| 2 | 0.0054 ± 0.0017 | 0.0038 ± 0.0020 | 0.4570 ± 0.0016 | 0.4324 ± 0.0084 |

# Stream `seed:random`

## Final accuracy, forgetting and learned accuracy

| Method | Final accuracy (%) | Forgetting (points) | Learned accuracy (%) | Task 0 final (%) | Task 1 final (%) | Task 2 final (%) | Task 3 final (%) |
|---|---|---|---|---|---|---|---|
| Joint (ERM) | 69.54 ± 0.23 | n/a | n/a | 70.95 ± 0.45 | 69.36 ± 0.58 | 71.46 ± 0.74 | 66.40 ± 0.83 |
| Fine-tuning | 64.67 ± 0.40 | 14.73 ± 0.50 | 75.72 ± 0.32 | 59.49 ± 0.59 | 59.74 ± 0.60 | 65.03 ± 0.66 | 74.43 ± 0.48 |
| ER | 65.72 ± 0.20 | 10.39 ± 0.41 | 73.51 ± 0.27 | 64.35 ± 0.40 | 61.23 ± 0.45 | 66.24 ± 0.84 | 71.05 ± 0.31 |
| PDCL | 65.21 ± 0.45 | 13.46 ± 0.54 | 75.30 ± 0.25 | 61.56 ± 0.68 | 60.02 ± 0.47 | 65.39 ± 0.78 | 73.86 ± 0.42 |

## Forgetting per task (points)

| Method | Task 0 | Task 1 | Task 2 |
|---|---|---|---|
| Fine-tuning | 17.43 ± 0.76 | 14.58 ± 0.62 | 12.18 ± 0.60 |
| ER | 12.66 ± 0.53 | 10.58 ± 0.60 | 7.93 ± 0.70 |
| PDCL | 15.36 ± 0.80 | 13.89 ± 0.59 | 11.14 ± 0.69 |

## PDCL's dual variables

| Task k | Dual, mean over checkpoints after its phase | Dual at the last step | Constraint level ε | Replay loss, last 250 steps |
|---|---|---|---|---|
| 0 | 0.0586 ± 0.0053 | 0.0183 ± 0.0037 | 0.4606 ± 0.0028 | 0.4587 ± 0.0041 |
| 1 | 0.0339 ± 0.0039 | 0.0084 ± 0.0013 | 0.4602 ± 0.0035 | 0.4530 ± 0.0049 |
| 2 | 0.0466 ± 0.0042 | 0.0244 ± 0.0052 | 0.4092 ± 0.0038 | 0.4060 ± 0.0036 |
