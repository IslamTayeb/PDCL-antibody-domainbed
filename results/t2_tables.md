# T2: constraints measured off the memory on a long stream

Recomputed from the raw runs by `domainbed/scripts/t2_analysis.py`. Streams
`seed:random:4` and `seed:random:16`, 1,000 steps per task, ten seeds, memory 200
and 1,000. **Every `±` in this file is two standard errors** (of the mean, or of
the paired difference); `*` marks a difference beyond two standard errors.

Runs read: 180.

## Final accuracy, forgetting and learned accuracy of every arm

### T = 4

| memory | arm | final accuracy | forgetting | learned accuracy |
|---|---|---|---|---|
| - | fine-tuning | 64.78 ± 0.86 | 14.44 ± 1.19 | 75.61 ± 0.63 |
| 200 | ER (weight 1) | 65.68 ± 0.70 | 10.65 ± 1.14 | 73.66 ± 0.52 |
| 200 | PDCL (default) | 65.47 ± 0.72 | 13.25 ± 0.97 | 75.41 ± 0.54 |
| 200 | PDCL split | 64.73 ± 0.52 | 11.68 ± 0.80 | 73.49 ± 0.51 |
| 200 | PDCL oracle | 65.47 ± 0.69 | 10.53 ± 1.13 | 73.37 ± 0.47 |
| 1000 | ER (weight 1) | 67.27 ± 0.65 | 6.59 ± 1.27 | 72.21 ± 0.92 |
| 1000 | PDCL (default) | 66.68 ± 0.68 | 10.95 ± 1.29 | 74.89 ± 0.59 |
| 1000 | PDCL split | 66.55 ± 0.66 | 7.87 ± 0.95 | 72.45 ± 0.59 |
| 1000 | PDCL oracle | 67.41 ± 0.56 | 7.15 ± 0.74 | 72.77 ± 0.80 |

### T = 16

| memory | arm | final accuracy | forgetting | learned accuracy |
|---|---|---|---|---|
| - | fine-tuning | 62.42 ± 0.36 | 18.16 ± 0.66 | 79.26 ± 0.51 |
| 200 | ER (weight 1) | 63.43 ± 0.79 | 14.17 ± 0.93 | 76.41 ± 0.54 |
| 200 | PDCL (default) | 62.78 ± 0.48 | 16.34 ± 0.84 | 77.88 ± 0.41 |
| 200 | PDCL split | 62.69 ± 0.55 | 15.22 ± 0.74 | 76.66 ± 0.56 |
| 200 | PDCL oracle | 64.04 ± 0.46 | 13.04 ± 0.46 | 75.89 ± 0.55 |
| 1000 | ER (weight 1) | 65.42 ± 0.83 | 9.56 ± 0.70 | 73.69 ± 0.50 |
| 1000 | PDCL (default) | 64.47 ± 0.66 | 13.18 ± 0.74 | 76.20 ± 0.47 |
| 1000 | PDCL split | 64.90 ± 0.45 | 9.95 ± 0.62 | 73.61 ± 0.60 |
| 1000 | PDCL oracle | 65.57 ± 0.66 | 8.20 ± 0.75 | 72.64 ± 0.53 |

## Paired differences in final accuracy (paired by seed)

| memory | difference | T = 4 | T = 16 |
|---|---|---|---|
| 200 | PDCL default - fine-tuning |  +0.69 ±  0.41 * |  +0.36 ±  0.67   |
| 200 | split - fine-tuning |  -0.05 ±  0.72   |  +0.27 ±  0.40   |
| 200 | oracle - fine-tuning |  +0.69 ±  0.99   |  +1.62 ±  0.68 * |
| 200 | ER - fine-tuning |  +0.89 ±  0.69 * |  +1.01 ±  0.86 * |
| 200 | split - PDCL default |  -0.74 ±  0.62 * |  -0.09 ±  0.82   |
| 200 | oracle - PDCL default |  +0.00 ±  0.73   |  +1.26 ±  0.65 * |
| 200 | oracle - split |  +0.74 ±  0.78   |  +1.36 ±  0.69 * |
| 200 | PDCL default - ER |  -0.21 ±  0.45   |  -0.65 ±  0.64 * |
| 200 | split - ER |  -0.95 ±  0.63 * |  -0.74 ±  0.96   |
| 200 | oracle - ER |  -0.21 ±  0.56   |  +0.62 ±  0.90   |
| 1000 | PDCL default - fine-tuning |  +1.89 ±  0.50 * |  +2.05 ±  0.81 * |
| 1000 | split - fine-tuning |  +1.76 ±  0.72 * |  +2.48 ±  0.51 * |
| 1000 | oracle - fine-tuning |  +2.62 ±  0.84 * |  +3.15 ±  0.61 * |
| 1000 | ER - fine-tuning |  +2.49 ±  1.06 * |  +3.00 ±  0.86 * |
| 1000 | split - PDCL default |  -0.13 ±  0.70   |  +0.43 ±  0.67   |
| 1000 | oracle - PDCL default |  +0.73 ±  0.89   |  +1.10 ±  0.89 * |
| 1000 | oracle - split |  +0.86 ±  0.55 * |  +0.67 ±  0.64 * |
| 1000 | PDCL default - ER |  -0.60 ±  0.99   |  -0.95 ±  1.07   |
| 1000 | split - ER |  -0.73 ±  0.66 * |  -0.52 ±  0.84   |
| 1000 | oracle - ER |  +0.14 ±  0.54   |  +0.15 ±  0.98   |

The same differences in forgetting (negative = forgets less):

| memory | difference | T = 4 | T = 16 |
|---|---|---|---|
| 200 | PDCL default - fine-tuning |  -1.19 ±  0.55 * |  -1.82 ±  0.73 * |
| 200 | split - fine-tuning |  -2.76 ±  0.84 * |  -2.94 ±  0.40 * |
| 200 | oracle - fine-tuning |  -3.91 ±  1.12 * |  -5.12 ±  0.87 * |
| 200 | ER - fine-tuning |  -3.79 ±  1.02 * |  -3.99 ±  1.04 * |
| 200 | split - PDCL default |  -1.57 ±  0.66 * |  -1.12 ±  0.99 * |
| 200 | oracle - PDCL default |  -2.72 ±  0.64 * |  -3.30 ±  0.88 * |
| 200 | oracle - split |  -1.15 ±  1.04 * |  -2.18 ±  1.04 * |
| 200 | PDCL default - ER |  +2.60 ±  0.57 * |  +2.17 ±  0.77 * |
| 200 | split - ER |  +1.03 ±  0.95 * |  +1.05 ±  1.32   |
| 200 | oracle - ER |  -0.12 ±  0.50   |  -1.13 ±  0.98 * |
| 1000 | PDCL default - fine-tuning |  -3.49 ±  0.85 * |  -4.98 ±  0.83 * |
| 1000 | split - fine-tuning |  -6.58 ±  0.97 * |  -8.20 ±  0.86 * |
| 1000 | oracle - fine-tuning |  -7.29 ±  1.25 * |  -9.95 ±  0.59 * |
| 1000 | ER - fine-tuning |  -7.85 ±  1.84 * |  -8.60 ±  1.01 * |
| 1000 | split - PDCL default |  -3.08 ±  0.91 * |  -3.23 ±  0.75 * |
| 1000 | oracle - PDCL default |  -3.80 ±  1.17 * |  -4.98 ±  0.93 * |
| 1000 | oracle - split |  -0.72 ±  0.89   |  -1.75 ±  0.87 * |
| 1000 | PDCL default - ER |  +4.36 ±  1.73 * |  +3.62 ±  1.16 * |
| 1000 | split - ER |  +1.28 ±  1.57   |  +0.40 ±  0.92   |
| 1000 | oracle - ER |  +0.56 ±  0.85   |  -1.35 ±  0.89 * |

## Dual variables, constraint levels and the three losses

Last step, averaged over the earlier tasks. `loss on measured` is the loss on the
examples the constraints are measured on: the replayed memory for default PDCL, the
half held back for split, the validation split for the oracle (then the same as the
validation column by construction). `largest dual's share` is the dual mass of the
largest task against a uniform 1/(T-1).

| T | memory | arm | dual | epsilon | loss on replayed | loss on measured | measured - epsilon | validation loss | replayed - validation | largest dual's share | replayed per task | measured per task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 200 | ER (weight 1) | 0.000 | 0.444 | 0.018 | - | - | 0.943 | -0.925 | - | 66.7 | all |
| 4 | 200 | PDCL (default) | 0.020 | 0.444 | 0.437 | 0.437 | -0.006 | 0.778 | -0.340 | 0.573 (uniform 0.333) | 66.7 | 66.7 |
| 4 | 200 | PDCL split | 5.899 | 0.463 | 0.024 | 0.949 | +0.486 | 1.018 | -0.994 | 0.563 (uniform 0.333) | 33.3 | 33.3 |
| 4 | 200 | PDCL oracle | 4.194 | 0.583 | 0.014 | 1.019 | +0.436 | 1.019 | -1.005 | 0.502 (uniform 0.333) | 66.7 | all |
| 4 | 1000 | ER (weight 1) | 0.000 | 0.474 | 0.089 | - | - | 0.782 | -0.693 | - | 333.3 | all |
| 4 | 1000 | PDCL (default) | 0.076 | 0.450 | 0.434 | 0.434 | -0.017 | 0.694 | -0.260 | 0.428 (uniform 0.333) | 333.3 | 333.3 |
| 4 | 1000 | PDCL split | 3.354 | 0.468 | 0.036 | 0.830 | +0.362 | 0.913 | -0.877 | 0.538 (uniform 0.333) | 166.7 | 166.7 |
| 4 | 1000 | PDCL oracle | 1.624 | 0.562 | 0.130 | 0.758 | +0.196 | 0.758 | -0.628 | 0.466 (uniform 0.333) | 333.3 | all |
| 16 | 200 | ER (weight 1) | 0.000 | 0.062 | 0.000 | - | - | 1.995 | -1.995 | - | 13.3 | all |
| 16 | 200 | PDCL (default) | 0.009 | 0.072 | 0.048 | 0.048 | -0.023 | 1.755 | -1.707 | 0.606 (uniform 0.067) | 13.3 | 13.3 |
| 16 | 200 | PDCL split | 101.276 | 0.056 | 0.000 | 1.934 | +1.878 | 2.271 | -2.271 | 0.163 (uniform 0.067) | 6.7 | 6.7 |
| 16 | 200 | PDCL oracle | 74.067 | 1.026 | 0.002 | 2.253 | +1.227 | 2.253 | -2.251 | 0.166 (uniform 0.067) | 13.3 | all |
| 16 | 1000 | ER (weight 1) | 0.000 | 0.067 | 0.001 | - | - | 1.953 | -1.952 | - | 66.7 | all |
| 16 | 1000 | PDCL (default) | 0.066 | 0.070 | 0.062 | 0.062 | -0.008 | 1.635 | -1.574 | 0.285 (uniform 0.067) | 66.7 | 66.7 |
| 16 | 1000 | PDCL split | 80.162 | 0.133 | 0.000 | 1.460 | +1.327 | 2.138 | -2.138 | 0.155 (uniform 0.067) | 33.3 | 33.3 |
| 16 | 1000 | PDCL oracle | 53.213 | 1.263 | 0.035 | 2.033 | +0.770 | 2.033 | -1.998 | 0.187 (uniform 0.067) | 66.7 | all |

## The registered predictions

**(a) FAILED.** m200: default eps falls +0.372 ± 0.004 * and its loss on stored examples +0.389 ± 0.008 *; split's eps falls +0.407 ± 0.036 *, 109% of the default's fall (needed: under 50%) -> fails; m1000: default eps falls +0.381 ± 0.004 * and its loss on stored examples +0.372 ± 0.009 *; split's eps falls +0.335 ± 0.046 *, 88% of the default's fall (needed: under 50%) -> fails

**(b) HELD.** m200: split 101.276 ± 11.619 against default 0.009 ± 0.002, ratio 10802.1 (needed: >= 3), paired difference +101.267 ± 11.619 * -> holds; m1000: split 80.162 ± 4.469 against default 0.066 ± 0.006, ratio 1211.4 (needed: >= 3), paired difference +80.096 ± 4.470 * -> holds

**(c) FAILED.** split - default PDCL at T = 16, memory 200: -0.09 ±  0.82

**(d) FAILED.** m200: deficit ER - default = +0.65 ±  0.64 *, split - default = -0.09 ±  0.82, -14% of it closed (needed: >= 50%), split - halfway -0.42 ±  0.83 -> fails; m1000: ER - default PDCL = +0.95 ±  1.07, no deficit to close (split - default +0.43 ±  0.67)

**(e) HELD.** T=4,m200: oracle - split +0.74, split - FT -0.05, oracle - FT +0.69; T=4,m1000: oracle - split +0.86*, split - FT +1.76*, oracle - FT +2.62*; T=16,m200: oracle - split +1.36*, split - FT +0.27, oracle - FT +1.62*; T=16,m1000: oracle - split +0.67*, split - FT +2.48*, oracle - FT +3.15*. Oracle nowhere below split. Neither below fine-tuning anywhere

