# A5 tables

Written by `python -m domainbed.scripts.a5_analysis` from the raw runs under `outputs/a5` (130 runs: fine-tuning, and ER with weight 1 and PDCL at six memory sizes; `skew:0.9`, 1,000 steps per task, ten seeds). Mean ± standard error over seeds; differences are paired by seed; **bold** = larger than two standard errors. Tasks are numbered 1 to 4; tasks 1 to 3 are the earlier tasks of the last phase.

## Registered prediction

| Item | Observed | Outcome |
|---|---|---|
| Crossover (smallest memory with mean final dual ≥ 0.1 in more than 5 of 10 seeds) at about 600; fails if below 400 or above 1,200 | 600. Seeds at or above 0.1, by memory: 200: 0, 400: 2, 600: 10, 800: 10, 1,200: 10, 2,000: 10 | held |
| Final duals increase with memory | mean final dual by memory: 0.028, 0.080, 0.125, 0.161, 0.215, 0.269; 5 of 5 steps up; 2,000 − 200 = **+0.242 ± 0.011** | held |
| Prediction as a whole |  | held |

## T1. PDCL: dual variable of each earlier task at the last step

| Memory | Task 1 | Task 2 | Task 3 | Mean over tasks | Range over seeds | Seeds with mean ≥ 0.1 | Seeds with mean > 0 |
|---|---|---|---|---|---|---|---|
| 200 | 0.018 ± 0.004 | 0.000 ± 0.000 | 0.064 ± 0.012 | 0.028 ± 0.005 | 0.010 to 0.058 | 0 of 10 | 10 of 10 |
| 400 | 0.035 ± 0.003 | 0.000 ± 0.000 | 0.204 ± 0.017 | 0.080 ± 0.006 | 0.062 to 0.110 | 2 of 10 | 10 of 10 |
| 600 | 0.045 ± 0.003 | 0.000 ± 0.000 | 0.331 ± 0.013 | 0.125 ± 0.004 | 0.108 to 0.142 | 10 of 10 | 10 of 10 |
| 800 | 0.076 ± 0.010 | 0.000 ± 0.000 | 0.408 ± 0.030 | 0.161 ± 0.009 | 0.112 to 0.203 | 10 of 10 | 10 of 10 |
| 1,200 | 0.137 ± 0.016 | 0.000 ± 0.000 | 0.507 ± 0.017 | 0.215 ± 0.007 | 0.174 to 0.246 | 10 of 10 | 10 of 10 |
| 2,000 | 0.227 ± 0.020 | 0.000 ± 0.000 | 0.581 ± 0.019 | 0.269 ± 0.008 | 0.236 to 0.306 | 10 of 10 | 10 of 10 |

## T2. PDCL: dual variable of each earlier task, averaged over the last phase

| Memory | Task 1 | Task 2 | Task 3 | Mean over tasks | Range over seeds | Seeds with mean ≥ 0.1 | Seeds with mean > 0 |
|---|---|---|---|---|---|---|---|
| 200 | 0.038 ± 0.005 | 0.000 ± 0.000 | 0.310 ± 0.015 | 0.116 ± 0.006 | 0.090 to 0.147 | 8 of 10 | 10 of 10 |
| 400 | 0.069 ± 0.004 | 0.000 ± 0.000 | 0.479 ± 0.018 | 0.183 ± 0.006 | 0.163 to 0.217 | 10 of 10 | 10 of 10 |
| 600 | 0.091 ± 0.005 | 0.000 ± 0.000 | 0.577 ± 0.011 | 0.223 ± 0.004 | 0.203 to 0.245 | 10 of 10 | 10 of 10 |
| 800 | 0.144 ± 0.019 | 0.000 ± 0.000 | 0.614 ± 0.027 | 0.253 ± 0.008 | 0.214 to 0.281 | 10 of 10 | 10 of 10 |
| 1,200 | 0.236 ± 0.028 | 0.000 ± 0.000 | 0.661 ± 0.014 | 0.299 ± 0.007 | 0.254 to 0.329 | 10 of 10 | 10 of 10 |
| 2,000 | 0.392 ± 0.038 | 0.000 ± 0.000 | 0.643 ± 0.016 | 0.345 ± 0.011 | 0.304 to 0.391 | 10 of 10 | 10 of 10 |

## T3. PDCL: change of the mean dual variable with memory size (paired by seed)

| Memory sizes | At the last step | Averaged over the last phase |
|---|---|---|
| 400 − 200 | **+0.052 ± 0.005** | **+0.067 ± 0.005** |
| 600 − 400 | **+0.046 ± 0.005** | **+0.040 ± 0.006** |
| 800 − 600 | **+0.036 ± 0.006** | **+0.030 ± 0.006** |
| 1,200 − 800 | **+0.054 ± 0.010** | **+0.046 ± 0.006** |
| 2,000 − 1,200 | **+0.054 ± 0.007** | **+0.046 ± 0.006** |
| 2,000 − 200 | **+0.242 ± 0.011** | **+0.229 ± 0.014** |

## T4. Loss on the stored examples of the earlier tasks at the last step, against the constraint level and the validation loss (mean over the three earlier tasks)

The constraint level of a task is 1.1 × its training loss when its phase ended; ER does not use it. A dual variable rises only while the loss on the replayed batch is above the level. Fine-tuning's validation loss on the earlier tasks at the last step: 1.328 ± 0.028.

| Method | Memory | Stored loss | Constraint level | Stored / level | Task-seed pairs with stored loss above level | Validation loss | Validation − stored |
|---|---|---|---|---|---|---|---|
| PDCL | 200 | 0.191 ± 0.014 | 0.272 ± 0.003 | 0.70 ± 0.05 | 20% | 1.334 ± 0.039 | 1.143 ± 0.029 |
| PDCL | 400 | 0.184 ± 0.011 | 0.315 ± 0.002 | 0.59 ± 0.04 | 10% | 1.195 ± 0.042 | 1.011 ± 0.033 |
| PDCL | 600 | 0.198 ± 0.015 | 0.347 ± 0.003 | 0.57 ± 0.04 | 10% | 1.083 ± 0.042 | 0.885 ± 0.029 |
| PDCL | 800 | 0.209 ± 0.011 | 0.367 ± 0.003 | 0.57 ± 0.03 | 13% | 1.020 ± 0.036 | 0.811 ± 0.027 |
| PDCL | 1,200 | 0.216 ± 0.007 | 0.385 ± 0.002 | 0.56 ± 0.01 | 3% | 0.861 ± 0.020 | 0.645 ± 0.016 |
| PDCL | 2,000 | 0.246 ± 0.005 | 0.396 ± 0.003 | 0.62 ± 0.01 | 3% | 0.743 ± 0.013 | 0.498 ± 0.012 |
| ER | 200 | 0.012 ± 0.001 | 0.283 ± 0.003 | 0.04 ± 0.00 | 0% | 1.421 ± 0.035 | 1.409 ± 0.034 |
| ER | 400 | 0.023 ± 0.001 | 0.318 ± 0.003 | 0.07 ± 0.00 | 0% | 1.290 ± 0.018 | 1.267 ± 0.018 |
| ER | 600 | 0.034 ± 0.002 | 0.342 ± 0.003 | 0.10 ± 0.01 | 0% | 1.138 ± 0.030 | 1.104 ± 0.029 |
| ER | 800 | 0.048 ± 0.001 | 0.357 ± 0.002 | 0.13 ± 0.00 | 0% | 1.071 ± 0.020 | 1.022 ± 0.019 |
| ER | 1,200 | 0.072 ± 0.003 | 0.368 ± 0.002 | 0.20 ± 0.01 | 0% | 0.908 ± 0.015 | 0.837 ± 0.015 |
| ER | 2,000 | 0.116 ± 0.003 | 0.377 ± 0.003 | 0.31 ± 0.01 | 0% | 0.792 ± 0.015 | 0.676 ± 0.014 |

## T5. PDCL, task by task at the last step (tasks 1 / 2 / 3; means over seeds)

Tasks 1 and 3 have a binder rate of 0.91, tasks 2 and 4 of 0.11, so the last task agrees with task 2 and conflicts with tasks 1 and 3.

| Memory | Stored loss | Constraint level | Validation loss | Dual variable |
|---|---|---|---|---|
| 200 | 0.261 / 0.166 / 0.145 | 0.276 / 0.359 / 0.179 | 1.820 / 0.362 / 1.820 | 0.018 / 0.000 / 0.064 |
| 400 | 0.248 / 0.193 / 0.111 | 0.276 / 0.476 / 0.192 | 1.591 / 0.397 / 1.597 | 0.035 / 0.000 / 0.204 |
| 600 | 0.252 / 0.224 / 0.118 | 0.276 / 0.561 / 0.204 | 1.405 / 0.425 / 1.417 | 0.045 / 0.000 / 0.331 |
| 800 | 0.263 / 0.228 / 0.136 | 0.276 / 0.608 / 0.216 | 1.300 / 0.438 / 1.323 | 0.076 / 0.000 / 0.408 |
| 1,200 | 0.243 / 0.253 / 0.153 | 0.276 / 0.639 / 0.239 | 1.049 / 0.485 / 1.050 | 0.137 / 0.000 / 0.507 |
| 2,000 | 0.230 / 0.310 / 0.197 | 0.276 / 0.642 / 0.271 | 0.848 / 0.557 / 0.825 | 0.227 / 0.000 / 0.581 |

## T6. Times a stored example is replayed in the last phase (1,000 steps, 32 stored examples per earlier task and step)

For comparison, a current-task example is seen about 15 times per phase (32,000 draws from about 2,120 training examples).

| Method | Memory | Registered estimate (96,000 / M) | Stored, tasks 1 / 2 / 3 | Distinct, tasks 1 / 2 / 3 | Replays per stored example, tasks 1 / 2 / 3 | Mean over tasks | Per distinct example |
|---|---|---|---|---|---|---|---|
| PDCL | 200 | 480 | 33 / 100 / 67 | 33 / 98 / 66 | 967 / 320 / 478 | 588 | 597 |
| PDCL | 400 | 240 | 66 / 200 / 134 | 65 / 191 / 130 | 485 / 160 / 239 | 295 | 302 |
| PDCL | 600 | 160 | 100 / 300 / 200 | 97 / 277 / 192 | 320 / 107 / 160 | 196 | 204 |
| PDCL | 800 | 120 | 172 / 361 / 267 | 165 / 331 / 254 | 205 / 92 / 120 | 139 | 145 |
| PDCL | 1,200 | 80 | 356 / 443 / 401 | 325 / 399 / 366 | 102 / 77 / 80 | 87 | 94 |
| PDCL | 2,000 | 48 | 712 / 621 / 668 | 608 / 534 / 574 | 46 / 52 / 48 | 49 | 57 |
| ER | 200 | 480 | 66 / 66 / 68 | 65 / 65 / 67 | 485 / 485 / 471 | 480 | 488 |
| ER | 400 | 240 | 133 / 133 / 134 | 129 / 129 / 130 | 241 / 241 / 239 | 240 | 247 |
| ER | 600 | 160 | 200 / 200 / 200 | 193 / 188 / 192 | 160 / 160 / 160 | 160 | 168 |
| ER | 800 | 120 | 266 / 266 / 268 | 251 / 249 / 255 | 120 / 120 / 119 | 120 | 127 |
| ER | 1,200 | 80 | 400 / 400 / 400 | 365 / 366 / 365 | 80 / 80 / 80 | 80 | 88 |
| ER | 2,000 | 48 | 666 / 666 / 668 | 574 / 568 / 575 | 48 / 48 / 48 | 48 | 56 |

## T7. Final accuracy (%)

| Memory | Fine-tuning | ER | PDCL | PDCL − fine-tuning | ER − fine-tuning | PDCL − ER |
|---|---|---|---|---|---|---|
| 200 | 57.42 ± 0.51 | 63.14 ± 0.41 | 62.04 ± 0.60 | **+4.62 ± 0.42** | **+5.72 ± 0.51** | **−1.10 ± 0.52** |
| 400 | 57.42 ± 0.51 | 64.74 ± 0.31 | 63.60 ± 0.60 | **+6.18 ± 0.24** | **+7.32 ± 0.39** | **−1.14 ± 0.44** |
| 600 | 57.42 ± 0.51 | 66.05 ± 0.45 | 65.16 ± 0.57 | **+7.74 ± 0.56** | **+8.63 ± 0.68** | −0.89 ± 0.48 |
| 800 | 57.42 ± 0.51 | 66.18 ± 0.26 | 65.78 ± 0.55 | **+8.36 ± 0.47** | **+8.76 ± 0.48** | −0.39 ± 0.37 |
| 1,200 | 57.42 ± 0.51 | 67.56 ± 0.36 | 66.97 ± 0.29 | **+9.55 ± 0.46** | **+10.14 ± 0.37** | −0.60 ± 0.30 |
| 2,000 | 57.42 ± 0.51 | 67.84 ± 0.30 | 68.12 ± 0.36 | **+10.70 ± 0.36** | **+10.42 ± 0.48** | +0.28 ± 0.29 |

## T8. Forgetting (points)

| Memory | Fine-tuning | ER | PDCL | PDCL − fine-tuning | ER − fine-tuning | PDCL − ER |
|---|---|---|---|---|---|---|
| 200 | 43.97 ± 0.78 | 26.48 ± 0.69 | 31.61 ± 1.04 | **−12.36 ± 0.73** | **−17.49 ± 0.83** | **+5.13 ± 0.70** |
| 400 | 43.97 ± 0.78 | 21.77 ± 0.50 | 26.61 ± 1.16 | **−17.36 ± 0.67** | **−22.20 ± 0.81** | **+4.84 ± 0.97** |
| 600 | 43.97 ± 0.78 | 17.59 ± 0.91 | 21.43 ± 1.01 | **−22.54 ± 0.90** | **−26.38 ± 1.34** | **+3.85 ± 1.12** |
| 800 | 43.97 ± 0.78 | 16.76 ± 0.69 | 18.72 ± 0.76 | **−25.25 ± 0.70** | **−27.21 ± 0.99** | **+1.97 ± 0.87** |
| 1,200 | 43.97 ± 0.78 | 13.87 ± 0.59 | 14.63 ± 0.76 | **−29.34 ± 0.82** | **−30.10 ± 0.73** | +0.76 ± 0.60 |
| 2,000 | 43.97 ± 0.78 | 12.23 ± 0.77 | 11.40 ± 0.62 | **−32.57 ± 0.62** | **−31.74 ± 0.85** | −0.83 ± 0.60 |
