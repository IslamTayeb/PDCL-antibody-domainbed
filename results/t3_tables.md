# T3: is PDCL just weak replay on a long stream?

Recomputed from the raw runs by `domainbed/scripts/t3_analysis.py`. Streams
`seed:random:16` and `seed:random:4`, 1,000 steps per task, ten seeds, memory 200
and 1,000, ER at six fixed replay weights. **Every `±` in this file is two standard
errors** (of the mean, or of the paired difference); `*` marks a difference beyond
two standard errors.

Runs read: 300.

## The ER replay-weight dial

Final accuracy of ER at each fixed weight, with fine-tuning (no memory) and default
PDCL for reference. The matched weight of a cell is the grid weight nearest PDCL's
own mean final dual on the log scale.

### T = 4

| memory | arm | final accuracy | forgetting | learned accuracy |
|---|---|---|---|---|
| - | fine-tuning | 64.78 ± 0.86 | 14.44 ± 1.19 | 75.61 ± 0.63 |
| 200 | ER w=0.01 | 64.98 ± 0.89 | 14.28 ± 1.18 | 75.69 ± 0.59 |
| 200 | ER w=0.03 (matched) | 65.64 ± 0.76 | 13.28 ± 1.04 | 75.60 ± 0.60 |
| 200 | ER w=0.1 | 65.67 ± 0.79 | 12.45 ± 1.41 | 75.00 ± 0.46 |
| 200 | ER w=0.3 | 65.54 ± 0.53 | 11.64 ± 1.24 | 74.27 ± 0.59 |
| 200 | ER w=1 | 65.72 ± 0.49 | 10.67 ± 1.07 | 73.72 ± 0.45 |
| 200 | ER w=3 | 65.78 ± 0.57 | 9.71 ± 1.01 | 73.07 ± 0.38 |
| 200 | PDCL (default) | 65.24 ± 0.83 | 13.66 ± 1.02 | 75.48 ± 0.55 |
| 200 | *PDCL's mean final dual* | 0.0186 | matched weight 0.03 | |
| 1000 | ER w=0.01 | 65.01 ± 0.89 | 14.16 ± 1.03 | 75.62 ± 0.54 |
| 1000 | ER w=0.03 | 65.74 ± 0.86 | 13.19 ± 1.08 | 75.64 ± 0.55 |
| 1000 | ER w=0.1 (matched) | 66.77 ± 0.93 | 11.11 ± 1.19 | 75.10 ± 0.63 |
| 1000 | ER w=0.3 | 67.52 ± 0.73 | 8.75 ± 0.86 | 74.08 ± 0.57 |
| 1000 | ER w=1 | 67.17 ± 0.68 | 6.89 ± 1.26 | 72.33 ± 0.85 |
| 1000 | ER w=3 | 66.81 ± 0.75 | 5.04 ± 1.15 | 70.48 ± 1.10 |
| 1000 | PDCL (default) | 66.53 ± 0.69 | 10.95 ± 1.02 | 74.74 ± 0.57 |
| 1000 | *PDCL's mean final dual* | 0.0704 | matched weight 0.1 | |

### T = 16

| memory | arm | final accuracy | forgetting | learned accuracy |
|---|---|---|---|---|
| - | fine-tuning | 62.42 ± 0.36 | 18.16 ± 0.66 | 79.26 ± 0.51 |
| 200 | ER w=0.01 (matched) | 63.80 ± 0.83 | 15.78 ± 1.10 | 78.39 ± 0.48 |
| 200 | ER w=0.03 | 63.37 ± 0.69 | 15.95 ± 0.78 | 78.06 ± 0.42 |
| 200 | ER w=0.1 | 63.55 ± 0.77 | 15.29 ± 0.86 | 77.66 ± 0.33 |
| 200 | ER w=0.3 | 63.42 ± 0.65 | 15.04 ± 0.90 | 77.12 ± 0.54 |
| 200 | ER w=1 | 63.69 ± 0.74 | 14.00 ± 0.96 | 76.36 ± 0.72 |
| 200 | ER w=3 | 63.61 ± 0.86 | 13.75 ± 0.90 | 76.06 ± 0.68 |
| 200 | PDCL (default) | 63.24 ± 0.51 | 16.12 ± 0.43 | 78.03 ± 0.41 |
| 200 | *PDCL's mean final dual* | 0.0104 | matched weight 0.01 | |
| 1000 | ER w=0.01 | 65.21 ± 0.46 | 14.16 ± 0.39 | 78.23 ± 0.53 |
| 1000 | ER w=0.03 | 65.01 ± 0.66 | 12.90 ± 0.66 | 76.83 ± 0.60 |
| 1000 | ER w=0.1 (matched) | 65.77 ± 0.65 | 10.76 ± 0.59 | 75.46 ± 0.60 |
| 1000 | ER w=0.3 | 65.07 ± 0.68 | 10.74 ± 0.89 | 74.52 ± 0.70 |
| 1000 | ER w=1 | 65.48 ± 0.41 | 9.83 ± 0.34 | 73.83 ± 0.53 |
| 1000 | ER w=3 | 65.13 ± 0.49 | 9.31 ± 0.66 | 73.04 ± 0.46 |
| 1000 | PDCL (default) | 64.75 ± 0.54 | 12.78 ± 0.58 | 76.19 ± 0.61 |
| 1000 | *PDCL's mean final dual* | 0.0645 | matched weight 0.1 | |

## Paired differences in final accuracy (paired by seed)

| memory | difference | T = 4 | T = 16 |
|---|---|---|---|
| 200 | ER w=0.01 - fine-tuning |  +0.19 ±  0.33   |  +1.38 ±  0.82 * |
| 200 | ER w=0.03 - fine-tuning |  +0.85 ±  0.41 * |  +0.95 ±  0.73 * |
| 200 | ER w=0.1 - fine-tuning |  +0.88 ±  0.81 * |  +1.13 ±  0.75 * |
| 200 | ER w=0.3 - fine-tuning |  +0.76 ±  0.76   |  +1.00 ±  0.66 * |
| 200 | ER w=1 - fine-tuning |  +0.94 ±  0.85 * |  +1.27 ±  0.85 * |
| 200 | ER w=3 - fine-tuning |  +1.00 ±  0.92 * |  +1.20 ±  0.92 * |
| 200 | PDCL - fine-tuning |  +0.45 ±  0.46   |  +0.82 ±  0.41 * |
| 200 | PDCL - ER w=0.01 |  +0.26 ±  0.44   |  -0.57 ±  0.78   |
| 200 | PDCL - ER w=0.03 |  -0.40 ±  0.42   |  -0.13 ±  0.55   |
| 200 | PDCL - ER w=0.1 |  -0.43 ±  0.71   |  -0.32 ±  0.88   |
| 200 | PDCL - ER w=0.3 |  -0.31 ±  0.58   |  -0.19 ±  0.51   |
| 200 | PDCL - ER w=1 |  -0.49 ±  0.73   |  -0.45 ±  0.75   |
| 200 | PDCL - ER w=3 |  -0.55 ±  0.78   |  -0.38 ±  0.92   |
| 1000 | ER w=0.01 - fine-tuning |  +0.22 ±  0.45   |  +2.79 ±  0.43 * |
| 1000 | ER w=0.03 - fine-tuning |  +0.96 ±  0.41 * |  +2.59 ±  0.59 * |
| 1000 | ER w=0.1 - fine-tuning |  +1.98 ±  0.61 * |  +3.35 ±  0.62 * |
| 1000 | ER w=0.3 - fine-tuning |  +2.74 ±  1.20 * |  +2.65 ±  0.65 * |
| 1000 | ER w=1 - fine-tuning |  +2.38 ±  1.06 * |  +3.06 ±  0.59 * |
| 1000 | ER w=3 - fine-tuning |  +2.02 ±  0.82 * |  +2.71 ±  0.40 * |
| 1000 | PDCL - fine-tuning |  +1.74 ±  0.62 * |  +2.33 ±  0.53 * |
| 1000 | PDCL - ER w=0.01 |  +1.52 ±  0.70 * |  -0.46 ±  0.40 * |
| 1000 | PDCL - ER w=0.03 |  +0.79 ±  0.56 * |  -0.26 ±  0.58   |
| 1000 | PDCL - ER w=0.1 |  -0.24 ±  0.33   |  -1.02 ±  0.55 * |
| 1000 | PDCL - ER w=0.3 |  -0.99 ±  1.04   |  -0.32 ±  0.77   |
| 1000 | PDCL - ER w=1 |  -0.64 ±  1.02   |  -0.73 ±  0.63 * |
| 1000 | PDCL - ER w=3 |  -0.28 ±  0.94   |  -0.38 ±  0.58   |

The same differences in forgetting (negative = forgets less):

| memory | difference | T = 4 | T = 16 |
|---|---|---|---|
| 200 | ER w=0.01 - fine-tuning |  -0.16 ±  0.46   |  -2.38 ±  1.02 * |
| 200 | ER w=0.03 - fine-tuning |  -1.16 ±  0.59 * |  -2.21 ±  0.80 * |
| 200 | ER w=0.1 - fine-tuning |  -1.99 ±  1.11 * |  -2.87 ±  0.76 * |
| 200 | ER w=0.3 - fine-tuning |  -2.80 ±  1.14 * |  -3.12 ±  0.86 * |
| 200 | ER w=1 - fine-tuning |  -3.77 ±  1.01 * |  -4.16 ±  0.87 * |
| 200 | ER w=3 - fine-tuning |  -4.73 ±  1.03 * |  -4.41 ±  0.79 * |
| 200 | PDCL - fine-tuning |  -0.78 ±  0.68 * |  -2.04 ±  0.56 * |
| 200 | PDCL - ER w=0.01 |  -0.62 ±  0.63   |  +0.35 ±  0.96   |
| 200 | PDCL - ER w=0.03 |  +0.38 ±  0.63   |  +0.17 ±  0.56   |
| 200 | PDCL - ER w=0.1 |  +1.22 ±  0.94 * |  +0.83 ±  0.87   |
| 200 | PDCL - ER w=0.3 |  +2.02 ±  0.82 * |  +1.08 ±  0.79 * |
| 200 | PDCL - ER w=1 |  +3.00 ±  0.67 * |  +2.13 ±  0.80 * |
| 200 | PDCL - ER w=3 |  +3.95 ±  0.79 * |  +2.37 ±  0.86 * |
| 1000 | ER w=0.01 - fine-tuning |  -0.28 ±  0.68   |  -4.00 ±  0.50 * |
| 1000 | ER w=0.03 - fine-tuning |  -1.25 ±  0.66 * |  -5.25 ±  0.64 * |
| 1000 | ER w=0.1 - fine-tuning |  -3.33 ±  0.84 * |  -7.40 ±  0.52 * |
| 1000 | ER w=0.3 - fine-tuning |  -5.69 ±  1.40 * |  -7.41 ±  0.66 * |
| 1000 | ER w=1 - fine-tuning |  -7.56 ±  1.72 * |  -8.33 ±  0.63 * |
| 1000 | ER w=3 - fine-tuning |  -9.40 ±  1.61 * |  -8.85 ±  0.62 * |
| 1000 | PDCL - fine-tuning |  -3.49 ±  1.00 * |  -5.38 ±  0.62 * |
| 1000 | PDCL - ER w=0.01 |  -3.20 ±  0.99 * |  -1.38 ±  0.42 * |
| 1000 | PDCL - ER w=0.03 |  -2.24 ±  0.73 * |  -0.13 ±  0.68   |
| 1000 | PDCL - ER w=0.1 |  -0.15 ±  0.41   |  +2.02 ±  0.62 * |
| 1000 | PDCL - ER w=0.3 |  +2.21 ±  1.03 * |  +2.03 ±  0.87 * |
| 1000 | PDCL - ER w=1 |  +4.07 ±  1.51 * |  +2.95 ±  0.67 * |
| 1000 | PDCL - ER w=3 |  +5.91 ±  1.35 * |  +3.47 ±  0.80 * |

## Dual variables, constraint levels, buffers and the replay losses

Last step, averaged over the earlier tasks. `largest dual's share` is the dual mass
of the largest task against a uniform 1/(T-1).

| T | memory | arm | dual | epsilon | loss on stored | replay loss | validation loss | stored - validation | largest dual's share | stored per task | distinct stored |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 200 | ER w=0.01 | 0.000 | 0.443 | 0.626 | 0.627 | 0.798 | -0.172 | - | 66.7 | 65.5 |
| 4 | 200 | ER w=0.03 | 0.000 | 0.443 | 0.447 | 0.463 | 0.764 | -0.317 | - | 66.7 | 65.5 |
| 4 | 200 | ER w=0.1 | 0.000 | 0.444 | 0.206 | 0.224 | 0.779 | -0.573 | - | 66.7 | 65.5 |
| 4 | 200 | ER w=0.3 | 0.000 | 0.444 | 0.065 | 0.073 | 0.858 | -0.792 | - | 66.7 | 65.5 |
| 4 | 200 | ER w=1 | 0.000 | 0.444 | 0.018 | 0.021 | 0.943 | -0.925 | - | 66.7 | 65.5 |
| 4 | 200 | ER w=3 | 0.000 | 0.465 | 0.006 | 0.007 | 1.028 | -1.021 | - | 66.7 | 65.5 |
| 4 | 200 | PDCL (default) | 0.019 | 0.443 | 0.438 | 0.439 | 0.780 | -0.342 | 0.583 (uniform 0.333) | 66.7 | 65.3 |
| 4 | 1000 | ER w=0.01 | 0.000 | 0.443 | 0.706 | 0.707 | 0.790 | -0.083 | - | 333.3 | 308.7 |
| 4 | 1000 | ER w=0.03 | 0.000 | 0.443 | 0.610 | 0.614 | 0.735 | -0.125 | - | 333.3 | 308.7 |
| 4 | 1000 | ER w=0.1 | 0.000 | 0.446 | 0.455 | 0.464 | 0.682 | -0.227 | - | 333.3 | 308.7 |
| 4 | 1000 | ER w=0.3 | 0.000 | 0.452 | 0.249 | 0.265 | 0.685 | -0.436 | - | 333.3 | 308.7 |
| 4 | 1000 | ER w=1 | 0.000 | 0.474 | 0.088 | 0.097 | 0.785 | -0.697 | - | 333.3 | 308.7 |
| 4 | 1000 | ER w=3 | 0.000 | 0.543 | 0.041 | 0.045 | 0.888 | -0.847 | - | 333.3 | 308.7 |
| 4 | 1000 | PDCL (default) | 0.070 | 0.451 | 0.438 | 0.435 | 0.699 | -0.260 | 0.437 (uniform 0.333) | 333.3 | 308.4 |
| 16 | 200 | ER w=0.01 | 0.000 | 0.075 | 0.030 | 0.033 | 1.553 | -1.522 | - | 13.3 | 13.2 |
| 16 | 200 | ER w=0.03 | 0.000 | 0.073 | 0.009 | 0.010 | 1.654 | -1.645 | - | 13.3 | 13.2 |
| 16 | 200 | ER w=0.1 | 0.000 | 0.069 | 0.003 | 0.003 | 1.753 | -1.751 | - | 13.3 | 13.2 |
| 16 | 200 | ER w=0.3 | 0.000 | 0.065 | 0.001 | 0.001 | 1.921 | -1.920 | - | 13.3 | 13.2 |
| 16 | 200 | ER w=1 | 0.000 | 0.062 | 0.000 | 0.000 | 2.025 | -2.025 | - | 13.3 | 13.2 |
| 16 | 200 | ER w=3 | 0.000 | 0.063 | 0.000 | 0.000 | 2.146 | -2.145 | - | 13.3 | 13.2 |
| 16 | 200 | PDCL (default) | 0.010 | 0.072 | 0.050 | 0.048 | 1.753 | -1.703 | 0.602 (uniform 0.067) | 13.3 | 13.0 |
| 16 | 1000 | ER w=0.01 | 0.000 | 0.076 | 0.117 | 0.127 | 1.222 | -1.105 | - | 66.7 | 62.8 |
| 16 | 1000 | ER w=0.03 | 0.000 | 0.074 | 0.031 | 0.034 | 1.381 | -1.351 | - | 66.7 | 62.8 |
| 16 | 1000 | ER w=0.1 | 0.000 | 0.070 | 0.008 | 0.010 | 1.561 | -1.553 | - | 66.7 | 62.8 |
| 16 | 1000 | ER w=0.3 | 0.000 | 0.067 | 0.003 | 0.003 | 1.768 | -1.765 | - | 66.7 | 62.8 |
| 16 | 1000 | ER w=1 | 0.000 | 0.066 | 0.001 | 0.001 | 1.944 | -1.943 | - | 66.7 | 62.8 |
| 16 | 1000 | ER w=3 | 0.000 | 0.080 | 0.001 | 0.001 | 2.083 | -2.083 | - | 66.7 | 62.8 |
| 16 | 1000 | PDCL (default) | 0.064 | 0.070 | 0.061 | 0.059 | 1.609 | -1.547 | 0.295 (uniform 0.067) | 66.7 | 61.0 |

## The registered predictions

**(a) FAILED.** m200: dial 0.01: 63.80, 0.03: 63.37, 0.1: 63.55, 0.3: 63.42, 1: 63.69, 3: 63.61; steps 0.01->1 -0.43, +0.18, -0.13, +0.26 (not monotone); best weight 0.01 (neither 1 nor 3); ER(1) - ER(0.01) -0.12 ±  0.70 -> fails; m1000: dial 0.01: 65.21, 0.03: 65.01, 0.1: 65.77, 0.3: 65.07, 1: 65.48, 3: 65.13; steps 0.01->1 -0.20, +0.76, -0.70, +0.41 (not monotone); best weight 0.1 (neither 1 nor 3); ER(1) - ER(0.01) +0.27 ±  0.60 -> fails

**(b) FAILED.** T=4, m200: PDCL's mean final dual 0.0186, matched weight 0.03; PDCL - ER(0.03) = -0.40 ±  0.42 -> holds; T=4, m1000: PDCL's mean final dual 0.0704, matched weight 0.1; PDCL - ER(0.1) = -0.24 ±  0.33 -> holds; T=16, m200: PDCL's mean final dual 0.0104, matched weight 0.01; PDCL - ER(0.01) = -0.57 ±  0.78 -> holds; T=16, m1000: PDCL's mean final dual 0.0645, matched weight 0.1; PDCL - ER(0.1) = -1.02 ±  0.55 * -> fails

**(c) FAILED.** m200: ER(1) - PDCL = +0.45 ±  0.75, no deficit to reproduce (matched arm's deficit ER(1) - ER(0.01) = -0.12 ±  0.70); m1000: deficit ER(1) - PDCL = +0.73 ±  0.63 *, matched arm's deficit ER(1) - ER(0.1) = -0.29 ±  0.59, their difference -1.02 ±  0.55 * -> fails

**(d) FAILED.** T=16, m200: PDCL - fine-tuning = +0.82 ±  0.41 * (positive and real); ER(0.01) - fine-tuning = +1.38 ±  0.82 * (real)

**(e) FAILED.** m200: weight picked on seeds 0-4 is 0.01 (scored on 5-9: +0.75), picked on 5-9 is 1 (scored on 0-4: +0.14); split-seed best weight - PDCL = +0.44 ±  0.77; same-seed number (w = 0.01 on all ten) +0.57 ±  0.78 -> fails; m1000: weight picked on seeds 0-4 is 0.1 (scored on 5-9: +0.67), picked on 5-9 is 0.1 (scored on 0-4: +1.36); split-seed best weight - PDCL = +1.02 ±  0.55 *; same-seed number (w = 0.1 on all ten) +1.02 ±  0.55 * -> holds

