# P2 tables

Written by `python -m domainbed.scripts.p2_analysis` from the raw runs under `outputs/p2` (50 runs: five methods, seeds 0-9, 4,000 steps, memory 200, stream `active`). Mean ± standard error over seeds; differences are paired by seed; bold = beyond two standard errors.

## Predictions

"0e": registered in findings.md before the stream existed. "step 2": registered in findings_p2.md after the stream was measured and before any method was run.

| Registered | Prediction | Observed | Outcome |
|---|---|---|---|
| 0e | Binder rate falls from round 1 to round 3 | 0.754 → 0.515 → 0.290 | held |
| 0e | Swing at least 0.40 | 0.464 | held |
| 0e | ER gains over fine-tuning | -0.08 ± 0.41 | **failed** |
| 0e | PDCL gains over fine-tuning | +0.53 ± 0.16 | held |
| 0e | Balanced fine-tuning recovers at least half of ER's gain | not defined (ER − fine-tuning is not above two standard errors) | not tested (no real ER gain) |
| step 2 | Fine-tuning forgets 8 to 18 points | 2.20 ± 0.46 | **failed** |
| step 2 | Fine-tuning ends 3 to 7 points below joint training | -2.80 ± 0.26 | **failed** |
| step 2 | ER − fine-tuning: real, +1.5 to +4 | -0.08 ± 0.41 | **failed** (null, outside the range) |
| step 2 | PDCL − fine-tuning: real, +0.5 to +2.5 | +0.53 ± 0.16 | held (positive and real, inside the range) |
| step 2 | PDCL is below ER (0 to 2 points; no claim that the gap is real) | +0.61 ± 0.40 | **failed** |
| step 2 | Balanced − fine-tuning: real, +1 to +3.5 | -1.41 ± 0.36 | **failed** (negative and real, outside the range) |
| step 2 | Share recovered between 0.5 and 1.5 (below the 1.8 to 3.0 of `drift`) | not defined (ER − fine-tuning is not above two standard errors) | not tested (no real ER gain) |
| step 2 | PDCL's dual variables stay below 0.1 (mean after the phase, every round) | largest round mean 0.0056 | held |

## T1. Final accuracy, forgetting and learned accuracy

| Method | Final accuracy (%) | Forgetting (points) | Learned accuracy (%) | Round 0 final (%) | Round 1 final (%) | Round 2 final (%) | Round 3 final (%) |
|---|---|---|---|---|---|---|---|
| Joint (ERM) | 70.21 ± 0.24 | n/a | n/a | 71.43 ± 0.53 | 77.98 ± 0.23 | 60.55 ± 0.62 | 70.89 ± 0.33 |
| Fine-tuning | 67.41 ± 0.30 | 2.20 ± 0.46 | 68.55 ± 0.36 | 67.94 ± 0.69 | 74.72 ± 0.63 | 56.38 ± 0.46 | 70.60 ± 0.68 |
| Fine-tuning, balanced loss | 66.00 ± 0.19 | 2.40 ± 0.35 | 67.10 ± 0.29 | 67.15 ± 0.48 | 75.40 ± 0.38 | 56.19 ± 0.41 | 65.26 ± 0.46 |
| ER | 67.33 ± 0.42 | 2.26 ± 0.34 | 68.60 ± 0.37 | 67.96 ± 0.76 | 73.72 ± 0.41 | 57.28 ± 0.73 | 70.34 ± 0.57 |
| PDCL | 67.94 ± 0.28 | 1.65 ± 0.43 | 68.66 ± 0.35 | 68.64 ± 0.65 | 75.04 ± 0.64 | 57.23 ± 0.43 | 70.85 ± 0.63 |

Forgetting and learned accuracy are not defined for joint training. Majority-class accuracy of the rounds: 53.6, 75.4, 51.5, 71.0.

## T2. Paired differences (points)

| Difference | Final accuracy | Forgetting | Learned accuracy | Round 0 final | Round 1 final | Round 2 final | Round 3 final |
|---|---|---|---|---|---|---|---|
| Fine-tuning, balanced loss − Fine-tuning | **-1.41 ± 0.36** | +0.20 ± 0.47 | **-1.45 ± 0.20** | -0.79 ± 0.65 | +0.68 ± 0.62 | -0.19 ± 0.52 | **-5.34 ± 0.74** |
| ER − Fine-tuning | -0.08 ± 0.41 | +0.06 ± 0.53 | +0.05 ± 0.29 | +0.02 ± 0.91 | -1.00 ± 0.86 | +0.91 ± 0.81 | -0.26 ± 0.65 |
| PDCL − Fine-tuning | **+0.53 ± 0.16** | **-0.55 ± 0.22** | +0.10 ± 0.12 | +0.70 ± 0.48 | +0.32 ± 0.19 | **+0.85 ± 0.40** | +0.25 ± 0.30 |
| Joint (ERM) − Fine-tuning | **+2.80 ± 0.26** | n/a | n/a | **+3.49 ± 0.61** | **+3.26 ± 0.59** | **+4.17 ± 0.74** | +0.28 ± 0.57 |
| PDCL − ER | +0.61 ± 0.40 | -0.60 ± 0.42 | +0.06 ± 0.26 | +0.68 ± 0.89 | +1.32 ± 0.84 | -0.06 ± 0.67 | +0.51 ± 0.53 |
| Fine-tuning, balanced loss − ER | **-1.33 ± 0.42** | +0.14 ± 0.51 | **-1.50 ± 0.26** | -0.81 ± 0.58 | **+1.68 ± 0.53** | -1.09 ± 0.90 | **-5.08 ± 0.54** |
| Fine-tuning, balanced loss − PDCL | **-1.94 ± 0.35** | +0.75 ± 0.47 | **-1.55 ± 0.20** | **-1.49 ± 0.51** | +0.36 ± 0.60 | -1.04 ± 0.54 | **-5.58 ± 0.66** |

## T3. Forgetting per round (best accuracy at the end of a phase minus final accuracy, points)

| Method | Round 0 | Round 1 | Round 2 |
|---|---|---|---|
| Fine-tuning | 1.30 ± 0.66 | 2.58 ± 0.59 | 2.72 ± 0.67 |
| Fine-tuning, balanced loss | 2.49 ± 0.47 | -0.28 ± 0.88 | 5.00 ± 0.47 |
| ER | 1.04 ± 0.37 | 3.00 ± 0.49 | 2.74 ± 0.93 |
| PDCL | 0.58 ± 0.68 | 2.43 ± 0.50 | 1.94 ± 0.72 |

## T4. Share of ER's gain in final accuracy recovered by the balanced loss

| ER − fine-tuning | Balanced − fine-tuning | Share recovered [95%] |
|---|---|---|
| -0.08 ± 0.41 | **-1.41 ± 0.36** | not defined (ER − fine-tuning is not above two standard errors) |

## T5. PDCL's dual variables and memory

| Round k | Dual at the last step | Dual, mean over checkpoints after its phase | Largest over seeds (last step) | Constraint level ε | Replay loss, last 250 steps | Stored examples (PDCL) | Stored examples (ER) |
|---|---|---|---|---|---|---|---|
| 0 | 0.0036 ± 0.0016 | 0.0037 ± 0.0017 | 0.0111 | 0.5636 ± 0.0023 | 0.5230 ± 0.0124 | 62.8 | 66.0 |
| 1 | 0.0014 ± 0.0007 | 0.0050 ± 0.0020 | 0.0060 | 0.4515 ± 0.0032 | 0.4298 ± 0.0073 | 69.5 | 66.0 |
| 2 | 0.0054 ± 0.0022 | 0.0056 ± 0.0016 | 0.0242 | 0.6144 ± 0.0034 | 0.6013 ± 0.0062 | 67.7 | 68.0 |

ER weights every earlier round's replay loss by 1; PDCL weights it by the dual variable.
