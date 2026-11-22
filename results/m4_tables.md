# M4 tables

Written by `python -m domainbed.scripts.m4_analysis` from the raw runs under `outputs/m4` (40 runs: joint ERM, `rounds`, each round left out once, seeds 0-9, 15,000 steps, split `unseen_split`). Accuracy in percent; mean ± standard error over seeds after averaging over the four held-out rounds; changes are paired by seed; bold = beyond two standard errors. Examples per training round, on average: train 1703, validation-seen 425, validation-unseen 523.

## Accuracy over training

| Step | Training | Validation, Seen Antibodies | Validation, Unseen Antibodies | Held-Out Round | Loss, validation-seen | Loss, validation-unseen |
|---|---|---|---|---|---|---|
| 1 | 50.59 ± 0.26 | 50.00 ± 0.32 | 49.92 ± 0.54 | 48.84 ± 0.75 | 0.696 ± 0.002 | 0.696 ± 0.001 |
| 501 | 72.65 ± 0.16 | 69.42 ± 0.38 | 60.26 ± 0.43 | 64.77 ± 0.22 | 0.568 ± 0.003 | 0.660 ± 0.006 |
| 1001 | 74.89 ± 0.14 | 70.24 ± 0.34 | 60.96 ± 0.43 | 65.57 ± 0.18 | 0.556 ± 0.004 | 0.689 ± 0.008 |
| 1501 | 77.11 ± 0.12 | 70.74 ± 0.23 | 61.81 ± 0.52 | 66.16 ± 0.19 | 0.553 ± 0.004 | 0.710 ± 0.009 |
| 2001 | 79.46 ± 0.19 | 70.80 ± 0.34 | 61.70 ± 0.47 | 65.84 ± 0.16 | 0.558 ± 0.005 | 0.741 ± 0.009 |
| 2501 | 82.72 ± 0.18 | 70.87 ± 0.33 | 62.39 ± 0.34 | 65.78 ± 0.21 | 0.563 ± 0.005 | 0.761 ± 0.010 |
| 3001 | 85.36 ± 0.28 | 70.87 ± 0.31 | 62.53 ± 0.34 | 65.57 ± 0.17 | 0.581 ± 0.005 | 0.794 ± 0.011 |
| 3501 | 88.05 ± 0.18 | 70.95 ± 0.38 | 62.40 ± 0.34 | 65.28 ± 0.17 | 0.600 ± 0.006 | 0.837 ± 0.014 |
| 4001 | 90.55 ± 0.20 | 70.88 ± 0.32 | 62.70 ± 0.37 | 64.96 ± 0.19 | 0.625 ± 0.007 | 0.880 ± 0.015 |
| 4501 | 92.47 ± 0.18 | 70.68 ± 0.40 | 62.48 ± 0.23 | 64.79 ± 0.18 | 0.657 ± 0.008 | 0.947 ± 0.017 |
| 5001 | 94.05 ± 0.16 | 70.60 ± 0.42 | 62.65 ± 0.26 | 64.56 ± 0.22 | 0.695 ± 0.009 | 1.003 ± 0.019 |
| 5501 | 95.42 ± 0.09 | 70.48 ± 0.39 | 62.44 ± 0.29 | 64.38 ± 0.24 | 0.730 ± 0.008 | 1.069 ± 0.020 |
| 6001 | 96.24 ± 0.10 | 70.67 ± 0.35 | 62.44 ± 0.32 | 64.11 ± 0.25 | 0.774 ± 0.010 | 1.130 ± 0.024 |
| 6501 | 97.22 ± 0.10 | 70.47 ± 0.41 | 62.45 ± 0.33 | 64.07 ± 0.26 | 0.815 ± 0.010 | 1.203 ± 0.024 |
| 7001 | 97.49 ± 0.20 | 70.28 ± 0.43 | 62.58 ± 0.34 | 63.89 ± 0.21 | 0.873 ± 0.011 | 1.281 ± 0.025 |
| 7501 | 98.15 ± 0.09 | 70.17 ± 0.38 | 62.55 ± 0.31 | 63.81 ± 0.17 | 0.917 ± 0.011 | 1.354 ± 0.028 |
| 8001 | 98.24 ± 0.33 | 69.90 ± 0.50 | 62.56 ± 0.26 | 63.82 ± 0.25 | 0.975 ± 0.017 | 1.422 ± 0.031 |
| 8501 | 98.68 ± 0.11 | 69.97 ± 0.41 | 62.53 ± 0.28 | 63.78 ± 0.21 | 1.021 ± 0.013 | 1.498 ± 0.032 |
| 9001 | 98.96 ± 0.06 | 70.10 ± 0.45 | 62.67 ± 0.31 | 63.65 ± 0.21 | 1.072 ± 0.016 | 1.576 ± 0.035 |
| 9501 | 99.11 ± 0.09 | 70.20 ± 0.39 | 62.34 ± 0.24 | 63.72 ± 0.21 | 1.124 ± 0.017 | 1.667 ± 0.030 |
| 10001 | 99.22 ± 0.09 | 69.99 ± 0.42 | 62.21 ± 0.29 | 63.79 ± 0.18 | 1.174 ± 0.014 | 1.749 ± 0.035 |
| 10501 | 99.38 ± 0.05 | 69.89 ± 0.34 | 62.61 ± 0.28 | 63.60 ± 0.24 | 1.219 ± 0.017 | 1.803 ± 0.041 |
| 11001 | 99.53 ± 0.02 | 69.83 ± 0.45 | 62.45 ± 0.27 | 63.67 ± 0.20 | 1.271 ± 0.017 | 1.878 ± 0.043 |
| 11501 | 99.49 ± 0.04 | 69.79 ± 0.44 | 62.54 ± 0.30 | 63.54 ± 0.19 | 1.323 ± 0.017 | 1.952 ± 0.044 |
| 12001 | 99.53 ± 0.05 | 69.85 ± 0.38 | 62.55 ± 0.31 | 63.54 ± 0.26 | 1.366 ± 0.018 | 2.014 ± 0.042 |
| 12501 | 99.59 ± 0.03 | 69.69 ± 0.41 | 62.49 ± 0.27 | 63.45 ± 0.26 | 1.416 ± 0.016 | 2.088 ± 0.043 |
| 13001 | 99.62 ± 0.04 | 69.83 ± 0.41 | 62.60 ± 0.30 | 63.39 ± 0.25 | 1.463 ± 0.020 | 2.156 ± 0.049 |
| 13501 | 99.69 ± 0.03 | 69.68 ± 0.44 | 62.70 ± 0.29 | 63.58 ± 0.21 | 1.501 ± 0.019 | 2.195 ± 0.048 |
| 14001 | 99.71 ± 0.02 | 69.83 ± 0.47 | 62.47 ± 0.29 | 63.42 ± 0.19 | 1.546 ± 0.024 | 2.264 ± 0.048 |
| 14501 | 99.66 ± 0.04 | 69.67 ± 0.34 | 62.43 ± 0.24 | 63.38 ± 0.26 | 1.593 ± 0.023 | 2.321 ± 0.052 |
| 15000 | 99.73 ± 0.03 | 69.59 ± 0.41 | 62.41 ± 0.28 | 63.21 ± 0.22 | 1.624 ± 0.021 | 2.390 ± 0.053 |

## Change from the step of best test accuracy (step 1501) to step 15000

| Curve | At step 1501 | At step 15000 | Change (paired) |
|---|---|---|---|
| Training | 77.11 ± 0.12 | 99.73 ± 0.03 | **+22.62 ± 0.12** |
| Validation, Seen Antibodies | 70.74 ± 0.23 | 69.59 ± 0.41 | **-1.15 ± 0.43** |
| Validation, Unseen Antibodies | 61.81 ± 0.52 | 62.41 ± 0.28 | +0.60 ± 0.51 |
| Held-Out Round | 66.16 ± 0.19 | 63.21 ± 0.22 | **-2.95 ± 0.20** |
| Seen − unseen | **+8.93 ± 0.67** | **+7.18 ± 0.57** | **-1.75 ± 0.66** |
| Unseen − test | **-4.35 ± 0.61** | -0.80 ± 0.42 | **+3.55 ± 0.54** |

## The registered criteria

| Criterion | Observed | Outcome |
|---|---|---|
| validation-seen changes by at least −0.5 points | **-1.15 ± 0.43** | **not met** |
| validation-unseen falls by at least 1 point | +0.60 ± 0.51 | **not met** |
| validation-unseen falls by at least half of the fall in test accuracy | -0.60 against 1.47 (half of 2.95) | **not met** |
| refutation: validation-unseen falls by less than a third of the fall in test accuracy | -0.60 against 0.98 (a third of 2.95) | **applies** |
| refutation: validation-seen falls as much as validation-unseen (difference within two standard errors) | seen − unseen change **-1.75 ± 0.66** | does not apply |

Verdict: the prediction is **refuted**.

## Per held-out round (same steps, 1501 to 15000)

|  | Change, validation-seen | Change, validation-unseen | Change, held-out round | Test accuracy at step 1501 |
|---|---|---|---|---|
| Round 0 held out | **-2.82 ± 0.35** | -1.07 ± 0.70 | **-3.23 ± 0.68** | 61.85 ± 0.64 |
| Round 1 held out | -0.69 ± 0.64 | +0.45 ± 0.44 | **-1.73 ± 0.41** | 66.96 ± 0.36 |
| Round 2 held out | **+0.89 ± 0.43** | **+2.20 ± 0.70** | **-5.53 ± 0.58** | 70.72 ± 0.46 |
| Round 3 held out | **-1.97 ± 0.73** | +0.83 ± 0.79 | **-1.32 ± 0.26** | 65.11 ± 0.24 |

## Checks: other reference steps (change to the last step)

| From | Validation-seen | Validation-unseen | Held-out round | Criteria would give |
|---|---|---|---|---|
| Step 501 | +0.17 ± 0.33 | **+2.16 ± 0.36** | **-1.56 ± 0.30** | refuted |
| Step 1001 | -0.64 ± 0.42 | **+1.45 ± 0.34** | **-2.36 ± 0.25** | refuted |
| Step 1501 (best test) | **-1.15 ± 0.43** | +0.60 ± 0.51 | **-2.95 ± 0.20** | refuted |
| Step 2001 | **-1.20 ± 0.32** | +0.71 ± 0.40 | **-2.63 ± 0.21** | refuted |
| Step 3001 | **-1.28 ± 0.31** | -0.12 ± 0.37 | **-2.36 ± 0.20** | refuted |
| Step 5001 | **-1.01 ± 0.12** | -0.24 ± 0.14 | **-1.35 ± 0.14** | refuted |
| Each run's own best test step (mean step 2188; inflates the fall in test accuracy) | **-0.86 ± 0.35** | +0.46 ± 0.34 | **-3.69 ± 0.19** | refuted |

## Where each mean curve peaks

| Curve | Step of its highest mean | Mean there | Change from there to the last step |
|---|---|---|---|
| Training | 15000 | 99.73 | +0.00 ± 0.00 |
| Validation, Seen Antibodies | 3501 | 70.95 | **-1.36 ± 0.22** |
| Validation, Unseen Antibodies | 4001 | 62.70 | -0.29 ± 0.29 |
| Held-Out Round | 1501 | 66.16 | **-2.95 ± 0.20** |
