# A6 tables

Written by `python -m domainbed.scripts.a6_analysis` from the raw runs under `outputs/a6` (240 runs: twelve arms, seeds 0-9, 4,000 steps, memory 200, streams `aglen` and `skew:0.9`). Mean ± standard error over seeds; differences are paired by seed; bold = beyond two standard errors. Masking: each time a stored example is replayed, each of its residues is replaced by the padding token with probability 0.15 or 0.30 (hparam `replay_mask`); current-task examples and all evaluation use the full input.

## Registered predictions (findings.md, section 0f, item A6)

| Whose | Prediction | Observed | Outcome |
|---|---|---|---|
| user (0f) | `aglen`: ER masked 0.15 is above plain ER beyond two standard errors | -0.71 ± 0.19 | **failed** (negative and real) |
| user (0f) | `aglen`: ER masked 0.30 is above plain ER beyond two standard errors | -1.21 ± 0.22 | **failed** (negative and real) |
| user (0f) | `skew:0.9`: PDCL masked 0.15 has a smaller shortfall to the split-seed best fixed weight than plain PDCL, beyond two standard errors | -1.25 ± 0.40 (plain shortfall -1.40 ± 0.44) | **failed** (negative and real) |
| user (0f) | `skew:0.9`: PDCL masked 0.30 has a smaller shortfall to the split-seed best fixed weight than plain PDCL, beyond two standard errors | -0.95 ± 0.35 (plain shortfall -1.40 ± 0.44) | **failed** (negative and real) |
| mine (0f) | `aglen`: masking 0.15 removes less than half of replay's harm | -0.34 [-0.71, -0.16] | held, but not as a partial effect: the share is negative, masking made it worse |
| mine (0f) | `aglen`: masking 0.30 removes less than half of replay's harm | -0.57 [-1.17, -0.34] | held, but not as a partial effect: the share is negative, masking made it worse |
| mine (0f) | `skew:0.9`: masking 0.15 removes less than half of PDCL's shortfall | -0.89 [-2.16, -0.39] | held, but not as a partial effect: the share is negative, masking made it worse |
| mine (0f) | `skew:0.9`: masking 0.30 removes less than half of PDCL's shortfall | -0.68 [-1.98, -0.18] | held, but not as a partial effect: the share is negative, masking made it worse |

# Stream `aglen`

## T1. Every arm: final accuracy, forgetting, and the arm minus fine-tuning

| Arm | Final accuracy (%) | Forgetting (points) | Learned accuracy (%) | Arm − fine-tuning, final accuracy | Arm − fine-tuning, forgetting |
|---|---|---|---|---|---|
| Fine-tuning | 68.00 ± 0.44 | 3.18 ± 0.55 | 70.23 ± 0.32 |  |  |
| ER (plain, weight 1) | 65.89 ± 0.49 | 4.27 ± 0.35 | 68.99 ± 0.44 | **-2.11 ± 0.50** | +1.09 ± 0.56 |
| ER, masked 0.15 | 65.19 ± 0.47 | 5.26 ± 0.61 | 69.04 ± 0.28 | **-2.81 ± 0.55** | **+2.09 ± 0.86** |
| ER, masked 0.30 | 64.69 ± 0.48 | 5.57 ± 0.54 | 68.76 ± 0.36 | **-3.31 ± 0.55** | **+2.40 ± 0.87** |
| PDCL (plain) | 68.13 ± 0.36 | 3.05 ± 0.33 | 70.26 ± 0.33 | +0.13 ± 0.22 | -0.12 ± 0.36 |
| PDCL, masked 0.15 | 68.49 ± 0.39 | 2.44 ± 0.40 | 70.22 ± 0.36 | +0.49 ± 0.29 | -0.73 ± 0.37 |
| PDCL, masked 0.30 | 68.34 ± 0.37 | 2.72 ± 0.40 | 70.28 ± 0.33 | +0.34 ± 0.42 | -0.46 ± 0.56 |
| ER, weight 0.01 | 68.38 ± 0.33 | 2.72 ± 0.33 | 70.23 ± 0.29 | +0.38 ± 0.37 | -0.46 ± 0.48 |
| ER, weight 0.03 | 67.21 ± 0.35 | 4.02 ± 0.39 | 70.10 ± 0.32 | -0.79 ± 0.40 | +0.85 ± 0.59 |
| ER, weight 0.1 | 66.12 ± 0.45 | 5.44 ± 0.48 | 70.10 ± 0.30 | **-1.88 ± 0.56** | **+2.27 ± 0.76** |
| ER, weight 0.3 | 65.76 ± 0.38 | 5.47 ± 0.46 | 69.80 ± 0.33 | **-2.23 ± 0.45** | **+2.29 ± 0.66** |
| ER, weight 3 | 65.21 ± 0.39 | 4.26 ± 0.37 | 68.30 ± 0.39 | **-2.79 ± 0.48** | +1.09 ± 0.67 |

## T2. Masked minus plain (paired, points)

| Difference | Final accuracy | Forgetting | Learned accuracy |
|---|---|---|---|
| ER, masked 0.15 − ER (plain, weight 1) | **-0.71 ± 0.19** | **+1.00 ± 0.37** | +0.06 ± 0.28 |
| ER, masked 0.30 − ER (plain, weight 1) | **-1.21 ± 0.22** | **+1.31 ± 0.36** | -0.23 ± 0.26 |
| PDCL, masked 0.15 − PDCL (plain) | **+0.36 ± 0.12** | **-0.61 ± 0.16** | -0.03 ± 0.11 |
| PDCL, masked 0.30 − PDCL (plain) | +0.21 ± 0.29 | -0.33 ± 0.37 | +0.02 ± 0.09 |
| ER, masked 0.30 − ER, masked 0.15 | **-0.50 ± 0.16** | +0.31 ± 0.22 | -0.29 ± 0.18 |
| PDCL, masked 0.30 − PDCL, masked 0.15 | -0.14 ± 0.26 | +0.28 ± 0.37 | +0.06 ± 0.09 |

## T3. Share of replay's harm removed by masking

Plain ER − fine-tuning: **-2.11 ± 0.50**. Share = mean(masked ER − plain ER) / mean(fine-tuning − plain ER), 95% paired bootstrap over seeds.

| Arm | Masked − plain ER | Masked ER − fine-tuning (harm left) | Share of the harm removed [95%] |
|---|---|---|---|
| ER, masked 0.15 | **-0.71 ± 0.19** | **-2.81 ± 0.55** | -0.34 [-0.71, -0.16] |
| ER, masked 0.30 | **-1.21 ± 0.22** | **-3.31 ± 0.55** | -0.57 [-1.17, -0.34] |

## T4. ER at fixed replay weights (unmasked)

| Weight | Final accuracy (%) | Minus plain ER | Minus fine-tuning |
|---|---|---|---|
| 0.01 | 68.38 ± 0.33 | **+2.49 ± 0.37** | +0.38 ± 0.37 |
| 0.03 | 67.21 ± 0.35 | **+1.32 ± 0.31** | -0.79 ± 0.40 |
| 0.1 | 66.12 ± 0.45 | +0.23 ± 0.28 | **-1.88 ± 0.56** |
| 0.3 | 65.76 ± 0.38 | -0.13 ± 0.16 | **-2.23 ± 0.45** |
| 1 (plain ER) | 65.89 ± 0.49 |  | **-2.11 ± 0.50** |
| 3 | 65.21 ± 0.39 | **-0.68 ± 0.16** | **-2.79 ± 0.48** |

Best weight on all ten seeds: 0.01; picked on seeds 0–4: 0.01; picked on seeds 5–9: 0.01. ER at the split-seed best weight: 68.38 ± 0.33.

## T5. Arm minus ER at the best fixed weight (negative = a shortfall)

| Arm | Split-seed best weight (0.01 / 0.01) | Weight picked on all ten seeds (0.01) |
|---|---|---|
| PDCL (plain) | -0.25 ± 0.23 | -0.25 ± 0.23 |
| PDCL, masked 0.15 | +0.10 ± 0.28 | +0.10 ± 0.28 |
| PDCL, masked 0.30 | -0.04 ± 0.35 | -0.04 ± 0.35 |
| ER (plain, weight 1) | **-2.49 ± 0.37** | **-2.49 ± 0.37** |
| ER, masked 0.15 | **-3.20 ± 0.39** | **-3.20 ± 0.39** |
| ER, masked 0.30 | **-3.70 ± 0.34** | **-3.70 ± 0.34** |
| Fine-tuning | -0.38 ± 0.37 | -0.38 ± 0.37 |

## T6. PDCL's shortfall to the split-seed best weight, plain against masked

| Arm | Plain PDCL − ER(best w) | Masked PDCL − ER(best w) | Paired difference of the two shortfalls | Share of the shortfall removed [95%] |
|---|---|---|---|---|
| PDCL, masked 0.15 | -0.25 ± 0.23 | +0.10 ± 0.28 | **+0.36 ± 0.12** | 1.41 [-13.12, 14.62] |
| PDCL, masked 0.30 | -0.25 ± 0.23 | -0.04 ± 0.35 | +0.21 ± 0.29 | 0.84 [-9.03, 11.54] |

Both shortfalls are taken against the same ER run of the same seed, so their paired difference equals masked PDCL − plain PDCL of T2. Share = that difference / (ER(best w) − plain PDCL), 95% paired bootstrap; it is unstable when the plain shortfall is not itself beyond two standard errors (here the plain shortfall is null).

## T7. Did masking stop the memorisation? Earlier tasks 0–2 at the last step

| Arm | Loss on stored examples (unmasked) | Accuracy on stored examples (%) | Validation loss | Validation accuracy (%) | Validation − stored loss | Training-split loss | Replay loss in training (masked where masking is on), last 250 steps |
|---|---|---|---|---|---|---|---|
| ER (plain, weight 1) | 0.012 ± 0.001 | 100.0 ± 0.0 | 1.125 ± 0.023 | 65.5 ± 0.5 | **+1.113 ± 0.023** | 0.975 ± 0.017 | 0.014 ± 0.001 |
| ER, masked 0.15 | 0.012 ± 0.001 | 100.0 ± 0.0 | 1.432 ± 0.043 | 64.6 ± 0.6 | **+1.420 ± 0.043** | 1.290 ± 0.031 | 0.048 ± 0.002 |
| ER, masked 0.30 | 0.037 ± 0.003 | 98.7 ± 0.3 | 1.603 ± 0.049 | 64.2 ± 0.6 | **+1.566 ± 0.049** | 1.470 ± 0.037 | 0.105 ± 0.004 |
| PDCL (plain) | 0.505 ± 0.007 | 74.6 ± 0.8 | 0.596 ± 0.004 | 68.0 ± 0.4 | **+0.091 ± 0.008** | 0.545 ± 0.002 | 0.502 ± 0.007 |
| PDCL, masked 0.15 | 0.473 ± 0.005 | 76.2 ± 0.4 | 0.597 ± 0.004 | 68.5 ± 0.5 | **+0.124 ± 0.007** | 0.547 ± 0.002 | 0.514 ± 0.005 |
| PDCL, masked 0.30 | 0.435 ± 0.005 | 78.8 ± 0.9 | 0.620 ± 0.007 | 68.3 ± 0.4 | **+0.185 ± 0.010** | 0.567 ± 0.003 | 0.511 ± 0.005 |
| ER, weight 0.01 | 0.404 ± 0.008 | 81.8 ± 1.0 | 0.598 ± 0.004 | 68.3 ± 0.4 | **+0.195 ± 0.010** | 0.546 ± 0.002 | 0.411 ± 0.008 |
| ER, weight 0.1 | 0.136 ± 0.005 | 98.5 ± 0.3 | 0.756 ± 0.013 | 65.5 ± 0.5 | **+0.620 ± 0.015** | 0.678 ± 0.006 | 0.147 ± 0.005 |
| ER, weight 3 | 0.004 ± 0.000 | 100.0 ± 0.0 | 1.295 ± 0.028 | 65.0 ± 0.4 | **+1.291 ± 0.028** | 1.123 ± 0.020 | 0.005 ± 0.000 |

Stored examples are evaluated with their full, unmasked input. "Training-split loss" is the loss on the whole training split of the earlier tasks, the population the stored examples were drawn from: a stored loss far below it is memorisation of the stored examples themselves.

Masked minus plain, paired:

| Difference | Stored loss | Validation loss | Stored accuracy (points) | Validation − stored loss |
|---|---|---|---|---|
| ER, masked 0.15 − ER (plain, weight 1) | +0.000 ± 0.000 | **+0.307 ± 0.022** | -0.0 ± 0.0 | **+0.307 ± 0.022** |
| ER, masked 0.30 − ER (plain, weight 1) | **+0.025 ± 0.003** | **+0.478 ± 0.029** | **-1.3 ± 0.3** | **+0.453 ± 0.029** |
| PDCL, masked 0.15 − PDCL (plain) | **-0.032 ± 0.008** | +0.001 ± 0.002 | +1.6 ± 0.9 | **+0.033 ± 0.009** |
| PDCL, masked 0.30 − PDCL (plain) | **-0.070 ± 0.007** | **+0.024 ± 0.006** | **+4.2 ± 1.4** | **+0.094 ± 0.011** |

By earlier task at the last step (stored examples unmasked; validation accuracy from the per-run table):

| Arm | Stored accuracy, task 0 (%) | Stored accuracy, task 1 (%) | Stored accuracy, task 2 (%) | Stored loss, task 0 | Stored loss, task 1 | Stored loss, task 2 | Validation accuracy, task 0 (%) | Validation accuracy, task 1 (%) | Validation accuracy, task 2 (%) | Validation accuracy, task 3 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| ER (plain, weight 1) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.006 ± 0.001 | 0.011 ± 0.001 | 0.018 ± 0.002 | 70.2 ± 0.8 | 62.5 ± 0.8 | 63.9 ± 1.0 | 67.0 ± 0.7 |
| ER, masked 0.15 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.1 | 0.006 ± 0.001 | 0.009 ± 0.001 | 0.021 ± 0.004 | 69.4 ± 1.0 | 61.5 ± 0.8 | 63.0 ± 0.9 | 66.8 ± 0.4 |
| ER, masked 0.30 | 100.0 ± 0.0 | 98.6 ± 0.2 | 97.4 ± 0.9 | 0.015 ± 0.003 | 0.029 ± 0.003 | 0.066 ± 0.012 | 69.6 ± 1.0 | 60.9 ± 0.8 | 61.9 ± 1.0 | 66.3 ± 0.4 |
| PDCL (plain) | 78.0 ± 1.3 | 73.0 ± 1.7 | 72.8 ± 1.4 | 0.447 ± 0.015 | 0.543 ± 0.010 | 0.526 ± 0.007 | 72.7 ± 0.5 | 64.6 ± 0.8 | 66.8 ± 1.2 | 68.5 ± 0.6 |
| PDCL, masked 0.15 | 80.4 ± 1.5 | 72.9 ± 1.6 | 75.4 ± 0.8 | 0.426 ± 0.014 | 0.519 ± 0.010 | 0.474 ± 0.008 | 72.7 ± 0.6 | 65.5 ± 0.8 | 67.2 ± 1.0 | 68.5 ± 0.7 |
| PDCL, masked 0.30 | 78.2 ± 1.5 | 77.8 ± 0.8 | 80.3 ± 1.2 | 0.430 ± 0.011 | 0.479 ± 0.005 | 0.395 ± 0.009 | 72.8 ± 0.7 | 65.0 ± 0.5 | 67.1 ± 0.8 | 68.5 ± 0.6 |

Loss on stored examples (unmasked), mean over the earlier tasks stored so far, by step (mean over seeds):

| Arm | 1250 | 2000 | 2250 | 3000 | 3250 | 3500 | 3750 | 3999 |
|---|---|---|---|---|---|---|---|---|
| ER (plain, weight 1) | 0.262 | 0.287 | 0.076 | 0.146 | 0.032 | 0.021 | 0.016 | 0.012 |
| ER, masked 0.15 | 0.313 | 0.321 | 0.120 | 0.164 | 0.042 | 0.025 | 0.017 | 0.012 |
| ER, masked 0.30 | 0.368 | 0.376 | 0.215 | 0.207 | 0.093 | 0.063 | 0.048 | 0.037 |
| PDCL (plain) | 0.457 | 0.483 | 0.491 | 0.488 | 0.489 | 0.495 | 0.501 | 0.505 |
| PDCL, masked 0.15 | 0.455 | 0.478 | 0.484 | 0.483 | 0.475 | 0.468 | 0.472 | 0.473 |
| PDCL, masked 0.30 | 0.451 | 0.464 | 0.461 | 0.456 | 0.451 | 0.434 | 0.431 | 0.435 |

Validation loss of the same tasks, by step (mean over seeds):

| Arm | 1250 | 2000 | 2250 | 3000 | 3250 | 3500 | 3750 | 3999 |
|---|---|---|---|---|---|---|---|---|
| ER (plain, weight 1) | 0.559 | 0.664 | 0.814 | 0.893 | 0.962 | 1.023 | 1.077 | 1.125 |
| ER, masked 0.15 | 0.581 | 0.678 | 0.862 | 1.025 | 1.150 | 1.260 | 1.348 | 1.432 |
| ER, masked 0.30 | 0.603 | 0.693 | 0.873 | 1.068 | 1.224 | 1.371 | 1.494 | 1.603 |
| PDCL (plain) | 0.501 | 0.547 | 0.556 | 0.575 | 0.575 | 0.580 | 0.590 | 0.596 |
| PDCL, masked 0.15 | 0.500 | 0.547 | 0.555 | 0.573 | 0.575 | 0.580 | 0.590 | 0.597 |
| PDCL, masked 0.30 | 0.502 | 0.556 | 0.565 | 0.584 | 0.587 | 0.597 | 0.614 | 0.620 |

## T8. PDCL's dual variables with and without masking

| Arm | Task k | Dual at the last step | Dual, mean over checkpoints after its phase | Largest over seeds (last step) | Constraint level ε | Replay loss in training, last 250 steps | Stored loss (unmasked), last step |
|---|---|---|---|---|---|---|---|
| PDCL (plain) | 0 | 0.0015 ± 0.0010 | 0.0017 ± 0.0005 | 0.0105 | 0.5012 ± 0.0032 | 0.4448 ± 0.0152 | 0.4468 ± 0.0154 |
| PDCL (plain) | 1 | 0.0009 ± 0.0006 | 0.0018 ± 0.0009 | 0.0056 | 0.5717 ± 0.0026 | 0.5403 ± 0.0079 | 0.5427 ± 0.0100 |
| PDCL (plain) | 2 | 0.0028 ± 0.0010 | 0.0046 ± 0.0017 | 0.0108 | 0.5370 ± 0.0019 | 0.5216 ± 0.0038 | 0.5256 ± 0.0071 |
| PDCL, masked 0.15 | 0 | 0.0015 ± 0.0009 | 0.0050 ± 0.0018 | 0.0091 | 0.5012 ± 0.0032 | 0.4701 ± 0.0127 | 0.4262 ± 0.0142 |
| PDCL, masked 0.15 | 1 | 0.0023 ± 0.0013 | 0.0068 ± 0.0020 | 0.0136 | 0.5715 ± 0.0026 | 0.5541 ± 0.0064 | 0.5192 ± 0.0102 |
| PDCL, masked 0.15 | 2 | 0.0011 ± 0.0010 | 0.0184 ± 0.0040 | 0.0098 | 0.5363 ± 0.0017 | 0.5172 ± 0.0038 | 0.4736 ± 0.0084 |
| PDCL, masked 0.30 | 0 | 0.0031 ± 0.0010 | 0.0232 ± 0.0055 | 0.0077 | 0.5012 ± 0.0032 | 0.4822 ± 0.0091 | 0.4299 ± 0.0107 |
| PDCL, masked 0.30 | 1 | 0.0021 ± 0.0006 | 0.0258 ± 0.0051 | 0.0061 | 0.5706 ± 0.0028 | 0.5568 ± 0.0043 | 0.4792 ± 0.0049 |
| PDCL, masked 0.30 | 2 | 0.0001 ± 0.0001 | 0.0735 ± 0.0112 | 0.0005 | 0.5366 ± 0.0019 | 0.4934 ± 0.0045 | 0.3951 ± 0.0087 |

Mean dual variable over the earlier tasks: PDCL (plain): last step 0.0017 ± 0.0006, last phase 0.0021 ± 0.0007, largest at any checkpoint 0.020, seeds with a last-step mean of at least 0.1: 0 of 10; PDCL, masked 0.15: last step 0.0016 ± 0.0005, last phase 0.0078 ± 0.0013, largest at any checkpoint 0.060, seeds with a last-step mean of at least 0.1: 0 of 10; PDCL, masked 0.30: last step 0.0017 ± 0.0004, last phase 0.0262 ± 0.0037, largest at any checkpoint 0.153, seeds with a last-step mean of at least 0.1: 0 of 10.

Masked minus plain PDCL, mean dual over the earlier tasks, paired: masked 0.15: last step -0.0001 ± 0.0009, last phase **+0.0057 ± 0.0011**; masked 0.30: last step +0.0000 ± 0.0009, last phase **+0.0240 ± 0.0034**.

Mean dual over the earlier tasks stored so far, by step (mean over seeds):

| Arm | 1250 | 2000 | 2250 | 3000 | 3250 | 3500 | 3750 | 3999 |
|---|---|---|---|---|---|---|---|---|
| PDCL (plain) | 0.0013 | 0.0002 | 0.0033 | 0.0009 | 0.0034 | 0.0020 | 0.0013 | 0.0017 |
| PDCL, masked 0.15 | 0.0115 | 0.0006 | 0.0147 | 0.0010 | 0.0166 | 0.0111 | 0.0019 | 0.0016 |
| PDCL, masked 0.30 | 0.0596 | 0.0171 | 0.0472 | 0.0046 | 0.0440 | 0.0433 | 0.0156 | 0.0017 |

# Stream `skew:0.9`

## T1. Every arm: final accuracy, forgetting, and the arm minus fine-tuning

| Arm | Final accuracy (%) | Forgetting (points) | Learned accuracy (%) | Arm − fine-tuning, final accuracy | Arm − fine-tuning, forgetting |
|---|---|---|---|---|---|
| Fine-tuning | 57.42 ± 0.51 | 43.97 ± 0.78 | 90.39 ± 0.11 |  |  |
| ER (plain, weight 1) | 62.98 ± 0.45 | 26.72 ± 0.78 | 83.02 ± 0.34 | **+5.56 ± 0.56** | **-17.25 ± 1.03** |
| ER, masked 0.15 | 62.55 ± 0.51 | 32.20 ± 0.87 | 86.70 ± 0.35 | **+5.13 ± 0.53** | **-11.77 ± 0.76** |
| ER, masked 0.30 | 61.38 ± 0.54 | 35.79 ± 0.76 | 88.22 ± 0.12 | **+3.96 ± 0.46** | **-8.18 ± 0.68** |
| PDCL (plain) | 61.84 ± 0.59 | 31.65 ± 1.02 | 85.58 ± 0.34 | **+4.42 ± 0.33** | **-12.32 ± 0.75** |
| PDCL, masked 0.15 | 60.60 ± 0.78 | 35.60 ± 1.20 | 87.29 ± 0.36 | **+3.18 ± 0.41** | **-8.37 ± 0.67** |
| PDCL, masked 0.30 | 60.89 ± 0.64 | 35.82 ± 1.09 | 87.75 ± 0.27 | **+3.47 ± 0.21** | **-8.15 ± 0.55** |
| ER, weight 0.01 | 58.94 ± 0.58 | 41.77 ± 0.85 | 90.25 ± 0.14 | **+1.52 ± 0.17** | **-2.20 ± 0.22** |
| ER, weight 0.03 | 61.12 ± 0.50 | 38.36 ± 0.73 | 89.89 ± 0.18 | **+3.70 ± 0.23** | **-5.61 ± 0.31** |
| ER, weight 0.1 | 62.76 ± 0.58 | 33.68 ± 0.86 | 88.02 ± 0.25 | **+5.34 ± 0.35** | **-10.29 ± 0.53** |
| ER, weight 0.3 | 62.94 ± 0.47 | 29.22 ± 0.78 | 84.86 ± 0.41 | **+5.52 ± 0.45** | **-14.75 ± 0.75** |
| ER, weight 3 | 63.25 ± 0.28 | 25.85 ± 0.52 | 82.63 ± 0.34 | **+5.83 ± 0.40** | **-18.12 ± 0.62** |

## T2. Masked minus plain (paired, points)

| Difference | Final accuracy | Forgetting | Learned accuracy |
|---|---|---|---|
| ER, masked 0.15 − ER (plain, weight 1) | -0.43 ± 0.39 | **+5.48 ± 0.93** | **+3.68 ± 0.38** |
| ER, masked 0.30 − ER (plain, weight 1) | **-1.60 ± 0.38** | **+9.07 ± 0.74** | **+5.20 ± 0.30** |
| PDCL, masked 0.15 − PDCL (plain) | **-1.25 ± 0.40** | **+3.95 ± 0.58** | **+1.71 ± 0.27** |
| PDCL, masked 0.30 − PDCL (plain) | **-0.95 ± 0.35** | **+4.17 ± 0.62** | **+2.17 ± 0.24** |
| ER, masked 0.30 − ER, masked 0.15 | **-1.17 ± 0.18** | **+3.59 ± 0.31** | **+1.52 ± 0.27** |
| PDCL, masked 0.30 − PDCL, masked 0.15 | +0.29 ± 0.26 | +0.22 ± 0.31 | +0.46 ± 0.23 |

## T3. Share of replay's harm removed by masking

Plain ER − fine-tuning: **+5.56 ± 0.56**. Plain ER is not below fine-tuning beyond two standard errors on this stream, so there is no harm to remove and no share is defined.

## T4. ER at fixed replay weights (unmasked)

| Weight | Final accuracy (%) | Minus plain ER | Minus fine-tuning |
|---|---|---|---|
| 0.01 | 58.94 ± 0.58 | **-4.04 ± 0.53** | **+1.52 ± 0.17** |
| 0.03 | 61.12 ± 0.50 | **-1.85 ± 0.55** | **+3.70 ± 0.23** |
| 0.1 | 62.76 ± 0.58 | -0.21 ± 0.45 | **+5.34 ± 0.35** |
| 0.3 | 62.94 ± 0.47 | -0.04 ± 0.29 | **+5.52 ± 0.45** |
| 1 (plain ER) | 62.98 ± 0.45 |  | **+5.56 ± 0.56** |
| 3 | 63.25 ± 0.28 | +0.27 ± 0.26 | **+5.83 ± 0.40** |

Best weight on all ten seeds: 3; picked on seeds 0–4: 3; picked on seeds 5–9: 3. ER at the split-seed best weight: 63.25 ± 0.28.

## T5. Arm minus ER at the best fixed weight (negative = a shortfall)

| Arm | Split-seed best weight (3 / 3) | Weight picked on all ten seeds (3) |
|---|---|---|
| PDCL (plain) | **-1.40 ± 0.44** | **-1.40 ± 0.44** |
| PDCL, masked 0.15 | **-2.65 ± 0.67** | **-2.65 ± 0.67** |
| PDCL, masked 0.30 | **-2.36 ± 0.52** | **-2.36 ± 0.52** |
| ER (plain, weight 1) | -0.27 ± 0.26 | -0.27 ± 0.26 |
| ER, masked 0.15 | -0.70 ± 0.37 | -0.70 ± 0.37 |
| ER, masked 0.30 | **-1.87 ± 0.37** | **-1.87 ± 0.37** |
| Fine-tuning | **-5.83 ± 0.40** | **-5.83 ± 0.40** |

## T6. PDCL's shortfall to the split-seed best weight, plain against masked

| Arm | Plain PDCL − ER(best w) | Masked PDCL − ER(best w) | Paired difference of the two shortfalls | Share of the shortfall removed [95%] |
|---|---|---|---|---|
| PDCL, masked 0.15 | **-1.40 ± 0.44** | **-2.65 ± 0.67** | **-1.25 ± 0.40** | -0.89 [-2.16, -0.39] |
| PDCL, masked 0.30 | **-1.40 ± 0.44** | **-2.36 ± 0.52** | **-0.95 ± 0.35** | -0.68 [-1.98, -0.18] |

Both shortfalls are taken against the same ER run of the same seed, so their paired difference equals masked PDCL − plain PDCL of T2. Share = that difference / (ER(best w) − plain PDCL), 95% paired bootstrap; it is unstable when the plain shortfall is not itself beyond two standard errors (here the plain shortfall is negative and real).

## T7. Did masking stop the memorisation? Earlier tasks 0–2 at the last step

| Arm | Loss on stored examples (unmasked) | Accuracy on stored examples (%) | Validation loss | Validation accuracy (%) | Validation − stored loss | Training-split loss | Replay loss in training (masked where masking is on), last 250 steps |
|---|---|---|---|---|---|---|---|
| ER (plain, weight 1) | 0.013 ± 0.001 | 100.0 ± 0.0 | 1.450 ± 0.041 | 56.4 ± 0.7 | **+1.437 ± 0.040** | 1.310 ± 0.032 | 0.015 ± 0.001 |
| ER, masked 0.15 | 0.198 ± 0.033 | 91.4 ± 2.2 | 1.566 ± 0.057 | 55.2 ± 0.8 | **+1.368 ± 0.031** | 1.474 ± 0.049 | 0.049 ± 0.002 |
| ER, masked 0.30 | 0.480 ± 0.044 | 76.4 ± 1.8 | 1.722 ± 0.046 | 53.1 ± 0.8 | **+1.242 ± 0.028** | 1.661 ± 0.037 | 0.106 ± 0.005 |
| PDCL (plain) | 0.189 ± 0.013 | 93.8 ± 1.0 | 1.327 ± 0.037 | 53.4 ± 0.8 | **+1.139 ± 0.029** | 1.237 ± 0.030 | 0.192 ± 0.006 |
| PDCL, masked 0.15 | 0.614 ± 0.055 | 68.4 ± 2.4 | 1.421 ± 0.062 | 51.5 ± 1.1 | **+0.808 ± 0.034** | 1.362 ± 0.051 | 0.205 ± 0.004 |
| PDCL, masked 0.30 | 0.656 ± 0.068 | 68.5 ± 3.0 | 1.593 ± 0.069 | 52.2 ± 1.0 | **+0.937 ± 0.034** | 1.541 ± 0.060 | 0.164 ± 0.003 |
| ER, weight 0.01 | 1.016 ± 0.025 | 51.4 ± 1.0 | 1.225 ± 0.024 | 48.7 ± 0.8 | **+0.209 ± 0.013** | 1.207 ± 0.017 | 1.021 ± 0.019 |
| ER, weight 0.1 | 0.174 ± 0.015 | 96.0 ± 1.1 | 1.189 ± 0.038 | 55.0 ± 0.9 | **+1.016 ± 0.027** | 1.123 ± 0.030 | 0.202 ± 0.005 |
| ER, weight 3 | 0.005 ± 0.000 | 100.0 ± 0.0 | 1.547 ± 0.026 | 56.9 ± 0.4 | **+1.543 ± 0.025** | 1.400 ± 0.014 | 0.006 ± 0.000 |

Stored examples are evaluated with their full, unmasked input. "Training-split loss" is the loss on the whole training split of the earlier tasks, the population the stored examples were drawn from: a stored loss far below it is memorisation of the stored examples themselves.

Masked minus plain, paired:

| Difference | Stored loss | Validation loss | Stored accuracy (points) | Validation − stored loss |
|---|---|---|---|---|
| ER, masked 0.15 − ER (plain, weight 1) | **+0.185 ± 0.032** | **+0.116 ± 0.056** | **-8.6 ± 2.2** | -0.068 ± 0.040 |
| ER, masked 0.30 − ER (plain, weight 1) | **+0.467 ± 0.043** | **+0.273 ± 0.041** | **-23.6 ± 1.8** | **-0.195 ± 0.038** |
| PDCL, masked 0.15 − PDCL (plain) | **+0.425 ± 0.045** | **+0.094 ± 0.028** | **-25.5 ± 1.8** | **-0.331 ± 0.029** |
| PDCL, masked 0.30 − PDCL (plain) | **+0.468 ± 0.058** | **+0.266 ± 0.038** | **-25.4 ± 2.4** | **-0.202 ± 0.038** |

By earlier task at the last step (stored examples unmasked; validation accuracy from the per-run table):

| Arm | Stored accuracy, task 0 (%) | Stored accuracy, task 1 (%) | Stored accuracy, task 2 (%) | Stored loss, task 0 | Stored loss, task 1 | Stored loss, task 2 | Validation accuracy, task 0 (%) | Validation accuracy, task 1 (%) | Validation accuracy, task 2 (%) | Validation accuracy, task 3 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| ER (plain, weight 1) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.014 ± 0.001 | 0.005 ± 0.001 | 0.020 ± 0.003 | 42.8 ± 1.3 | 83.1 ± 0.7 | 43.2 ± 1.3 | 82.8 ± 0.5 |
| ER, masked 0.15 | 90.2 ± 2.2 | 98.8 ± 0.8 | 85.3 ± 3.7 | 0.242 ± 0.034 | 0.033 ± 0.014 | 0.317 ± 0.056 | 40.6 ± 1.4 | 84.8 ± 0.8 | 40.2 ± 1.5 | 84.6 ± 0.8 |
| ER, masked 0.30 | 68.0 ± 2.5 | 96.8 ± 0.9 | 64.3 ± 3.5 | 0.634 ± 0.047 | 0.076 ± 0.024 | 0.732 ± 0.075 | 37.2 ± 1.4 | 86.1 ± 0.6 | 36.0 ± 1.1 | 86.2 ± 0.5 |
| PDCL (plain) | 91.5 ± 2.3 | 92.1 ± 0.9 | 97.9 ± 0.6 | 0.258 ± 0.023 | 0.161 ± 0.013 | 0.147 ± 0.011 | 36.7 ± 1.3 | 87.5 ± 0.4 | 36.0 ± 1.5 | 87.1 ± 0.4 |
| PDCL, masked 0.15 | 49.8 ± 4.1 | 93.8 ± 0.9 | 61.6 ± 4.0 | 0.985 ± 0.103 | 0.119 ± 0.018 | 0.737 ± 0.075 | 33.5 ± 1.8 | 88.0 ± 0.4 | 32.8 ± 1.9 | 88.0 ± 0.4 |
| PDCL, masked 0.30 | 53.5 ± 4.4 | 96.5 ± 1.0 | 55.3 ± 4.5 | 1.000 ± 0.103 | 0.074 ± 0.019 | 0.895 ± 0.099 | 35.1 ± 1.5 | 87.2 ± 0.5 | 34.3 ± 1.7 | 87.0 ± 0.5 |

Loss on stored examples (unmasked), mean over the earlier tasks stored so far, by step (mean over seeds):

| Arm | 1250 | 2000 | 2250 | 3000 | 3250 | 3500 | 3750 | 3999 |
|---|---|---|---|---|---|---|---|---|
| ER (plain, weight 1) | 0.373 | 0.215 | 0.085 | 0.081 | 0.033 | 0.019 | 0.020 | 0.013 |
| ER, masked 0.15 | 0.646 | 0.538 | 0.225 | 0.158 | 0.214 | 0.175 | 0.222 | 0.198 |
| ER, masked 0.30 | 1.348 | 0.831 | 0.539 | 0.318 | 0.535 | 0.492 | 0.542 | 0.480 |
| PDCL (plain) | 0.406 | 0.223 | 0.157 | 0.160 | 0.178 | 0.163 | 0.173 | 0.189 |
| PDCL, masked 0.15 | 0.550 | 0.454 | 0.255 | 0.191 | 0.284 | 0.380 | 0.480 | 0.614 |
| PDCL, masked 0.30 | 1.058 | 0.686 | 0.553 | 0.283 | 0.541 | 0.495 | 0.613 | 0.656 |

Validation loss of the same tasks, by step (mean over seeds):

| Arm | 1250 | 2000 | 2250 | 3000 | 3250 | 3500 | 3750 | 3999 |
|---|---|---|---|---|---|---|---|---|
| ER (plain, weight 1) | 0.735 | 0.833 | 0.960 | 0.873 | 1.118 | 1.186 | 1.438 | 1.450 |
| ER, masked 0.15 | 0.926 | 0.996 | 0.850 | 0.902 | 1.201 | 1.303 | 1.555 | 1.566 |
| ER, masked 0.30 | 1.538 | 1.080 | 1.027 | 0.991 | 1.399 | 1.518 | 1.726 | 1.722 |
| PDCL (plain) | 0.674 | 0.834 | 0.882 | 0.766 | 1.062 | 1.156 | 1.237 | 1.327 |
| PDCL, masked 0.15 | 0.742 | 0.861 | 0.765 | 0.790 | 1.043 | 1.231 | 1.317 | 1.421 |
| PDCL, masked 0.30 | 1.214 | 0.895 | 0.958 | 0.982 | 1.357 | 1.431 | 1.611 | 1.593 |

## T8. PDCL's dual variables with and without masking

| Arm | Task k | Dual at the last step | Dual, mean over checkpoints after its phase | Largest over seeds (last step) | Constraint level ε | Replay loss in training, last 250 steps | Stored loss (unmasked), last step |
|---|---|---|---|---|---|---|---|
| PDCL (plain) | 0 | 0.0184 ± 0.0044 | 0.3586 ± 0.0119 | 0.0523 | 0.2764 ± 0.0053 | 0.2752 ± 0.0055 | 0.2579 ± 0.0234 |
| PDCL (plain) | 1 | 0.0000 ± 0.0000 | 0.0964 ± 0.0040 | 0.0000 | 0.3596 ± 0.0069 | 0.1600 ± 0.0125 | 0.1606 ± 0.0130 |
| PDCL (plain) | 2 | 0.0593 ± 0.0097 | 0.2690 ± 0.0137 | 0.1141 | 0.1813 ± 0.0031 | 0.1402 ± 0.0060 | 0.1473 ± 0.0109 |
| PDCL, masked 0.15 | 0 | 0.0041 ± 0.0020 | 0.4160 ± 0.0239 | 0.0168 | 0.2764 ± 0.0053 | 0.2309 ± 0.0101 | 0.9849 ± 0.1026 |
| PDCL, masked 0.15 | 1 | 0.0001 ± 0.0001 | 0.5054 ± 0.0270 | 0.0008 | 0.2739 ± 0.0041 | 0.2191 ± 0.0094 | 0.1189 ± 0.0180 |
| PDCL, masked 0.15 | 2 | 0.0001 ± 0.0001 | 0.3236 ± 0.0110 | 0.0007 | 0.2506 ± 0.0048 | 0.1638 ± 0.0070 | 0.7372 ± 0.0751 |
| PDCL, masked 0.30 | 0 | 0.0025 ± 0.0020 | 0.6859 ± 0.0411 | 0.0199 | 0.2764 ± 0.0053 | 0.1614 ± 0.0064 | 0.9995 ± 0.1033 |
| PDCL, masked 0.30 | 1 | 0.2572 ± 0.0623 | 1.0509 ± 0.0613 | 0.6255 | 0.2706 ± 0.0032 | 0.1418 ± 0.0089 | 0.0741 ± 0.0193 |
| PDCL, masked 0.30 | 2 | 0.1673 ± 0.0307 | 0.5082 ± 0.0259 | 0.3081 | 0.2949 ± 0.0066 | 0.1888 ± 0.0072 | 0.8954 ± 0.0990 |

Mean dual variable over the earlier tasks: PDCL (plain): last step 0.0259 ± 0.0041, last phase 0.0971 ± 0.0053, largest at any checkpoint 1.193, seeds with a last-step mean of at least 0.1: 0 of 10; PDCL, masked 0.15: last step 0.0015 ± 0.0007, last phase 0.1527 ± 0.0090, largest at any checkpoint 1.281, seeds with a last-step mean of at least 0.1: 0 of 10; PDCL, masked 0.30: last step 0.1423 ± 0.0295, last phase 0.4975 ± 0.0421, largest at any checkpoint 1.568, seeds with a last-step mean of at least 0.1: 6 of 10.

Masked minus plain PDCL, mean dual over the earlier tasks, paired: masked 0.15: last step **-0.0244 ± 0.0040**, last phase **+0.0556 ± 0.0080**; masked 0.30: last step **+0.1164 ± 0.0292**, last phase **+0.4004 ± 0.0426**.

Mean dual over the earlier tasks stored so far, by step (mean over seeds):

| Arm | 1250 | 2000 | 2250 | 3000 | 3250 | 3500 | 3750 | 3999 |
|---|---|---|---|---|---|---|---|---|
| PDCL (plain) | 1.0721 | 0.3668 | 0.3233 | 0.0184 | 0.1775 | 0.1247 | 0.0604 | 0.0259 |
| PDCL, masked 0.15 | 1.1086 | 0.2482 | 0.8420 | 0.1897 | 0.3646 | 0.1898 | 0.0550 | 0.0015 |
| PDCL, masked 0.30 | 1.0034 | 0.2130 | 1.1574 | 0.7101 | 0.8462 | 0.6279 | 0.3737 | 0.1423 |
