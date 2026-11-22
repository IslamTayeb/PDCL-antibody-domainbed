# S3: the variants `seed:rev` and `seed:random` of the seed-antibody stream

Written by `python -m domainbed.scripts.s3_analysis --stream` from the dataset and `domainbed/streams.py`; no runs.

## Summary

| Stream | Examples per task | Binder rate of tasks 0 to 3 | Swing | Antigen seen earlier (tasks 1, 2, 3) | Family seen earlier | Antigen occurs later (mean share) | Binder-rate gap on those |
|---|---|---|---|---|---|---|---|
| `seed` | 2642, 2670, 2639, 2655 | 0.529, 0.546, 0.452, 0.567 | 0.115 | 0.03, 0.15, 0.30 | 0.43, 0.46, 0.62 | 0.36 | 0.354 |
| `seed:rev` | 2655, 2639, 2670, 2642 | 0.567, 0.452, 0.546, 0.529 | 0.115 | 0.33, 0.41, 0.34 | 0.48, 0.77, 0.52 | 0.16 | 0.363 |
| `seed:random` | 2634, 2678, 2639, 2655 | 0.537, 0.507, 0.528, 0.523 | 0.029 | 0.70, 0.87, 0.98 | 0.80, 0.89, 1.00 | 0.88 | 0.266 |

## Stream `seed` (the original, for reference)

| Task | Examples | Binder rate | Change | Seed antibodies | Antigens | Families | HIV-1 share | Share from env0 / env1 / env2 / env3 |
|---|---|---|---|---|---|---|---|---|
| 0 | 2642 | 0.529 |  | 191 | 45 | 41 | 0.076 | 0.32 / 0.29 / 0.18 / 0.22 |
| 1 | 2670 | 0.546 | +0.018 | 248 | 56 | 40 | 0.326 | 0.17 / 0.38 / 0.17 / 0.27 |
| 2 | 2639 | 0.452 | -0.094 | 218 | 65 | 60 | 0.030 | 0.00 / 0.41 / 0.16 / 0.43 |
| 3 | 2655 | 0.567 | +0.115 | 286 | 79 | 61 | 0.240 | 0.00 / 0.37 / 0.15 / 0.48 |

Swing (highest minus lowest task binder rate): **0.115**. Pattern: alternates (+0.018, -0.094, +0.115). Majority-class accuracy of the tasks: 52.9, 54.6, 54.8, 56.7.

Share of each later task's examples whose group occurs in an earlier task:

| Group | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| antigen | 0.031 | 0.153 | 0.296 |
| seed antibody (heavy and light seed) | 0.000 | 0.000 | 0.000 |
| antigen family | 0.432 | 0.458 | 0.620 |
| heavy seed chain | 0.000 | 0.082 | 0.032 |
| light seed chain | 0.025 | 0.067 | 0.097 |

Antigens that come back: share of each task's examples whose antigen occurs in a later task, and over those the mean absolute difference between the antigen's binder rate in the task and in the later tasks:

|  | Task 0 | Task 1 | Task 2 | Mean |
|---|---|---|---|---|
| Antigen occurs later (share) | 0.344 | 0.410 | 0.330 | 0.362 |
| Binder-rate gap on those antigens | 0.347 | 0.326 | 0.390 | 0.354 |

Antigens shared by each pair of tasks (number; share of the row task's examples on them / share of the column task's examples on them):

|  | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| Task 0 | 5 antigens; 0.161 / 0.031 | 9 antigens; 0.183 / 0.038 | 3 antigens; 0.027 / 0.005 |
| Task 1 |  | 9 antigens; 0.203 / 0.115 | 26 antigens; 0.239 / 0.193 |
| Task 2 |  |  | 26 antigens; 0.330 / 0.125 |

## Stream `seed:rev`

| Task | Examples | Binder rate | Change | Seed antibodies | Antigens | Families | HIV-1 share | Share from env0 / env1 / env2 / env3 |
|---|---|---|---|---|---|---|---|---|
| 0 | 2655 | 0.567 |  | 286 | 79 | 61 | 0.240 | 0.00 / 0.37 / 0.15 / 0.48 |
| 1 | 2639 | 0.452 | -0.115 | 218 | 65 | 60 | 0.030 | 0.00 / 0.41 / 0.16 / 0.43 |
| 2 | 2670 | 0.546 | +0.094 | 248 | 56 | 40 | 0.326 | 0.17 / 0.38 / 0.17 / 0.27 |
| 3 | 2642 | 0.529 | -0.018 | 191 | 45 | 41 | 0.076 | 0.32 / 0.29 / 0.18 / 0.22 |

Swing (highest minus lowest task binder rate): **0.115**. Pattern: alternates (-0.115, +0.094, -0.018). Majority-class accuracy of the tasks: 56.7, 54.8, 54.6, 52.9.

Share of each later task's examples whose group occurs in an earlier task:

| Group | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| antigen | 0.330 | 0.410 | 0.344 |
| seed antibody (heavy and light seed) | 0.000 | 0.000 | 0.000 |
| antigen family | 0.480 | 0.766 | 0.520 |
| heavy seed chain | 0.056 | 0.097 | 0.009 |
| light seed chain | 0.130 | 0.154 | 0.205 |

Antigens that come back: share of each task's examples whose antigen occurs in a later task, and over those the mean absolute difference between the antigen's binder rate in the task and in the later tasks:

|  | Task 0 | Task 1 | Task 2 | Mean |
|---|---|---|---|---|
| Antigen occurs later (share) | 0.296 | 0.153 | 0.031 | 0.160 |
| Binder-rate gap on those antigens | 0.320 | 0.377 | 0.391 | 0.363 |

Antigens shared by each pair of tasks (number; share of the row task's examples on them / share of the column task's examples on them):

|  | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| Task 0 | 26 antigens; 0.125 / 0.330 | 26 antigens; 0.193 / 0.239 | 3 antigens; 0.005 / 0.027 |
| Task 1 |  | 9 antigens; 0.115 / 0.203 | 9 antigens; 0.038 / 0.183 |
| Task 2 |  |  | 5 antigens; 0.031 / 0.161 |

## Stream `seed:random`

| Task | Examples | Binder rate | Change | Seed antibodies | Antigens | Families | HIV-1 share | Share from env0 / env1 / env2 / env3 |
|---|---|---|---|---|---|---|---|---|
| 0 | 2634 | 0.537 |  | 237 | 114 | 82 | 0.187 | 0.13 / 0.36 / 0.15 / 0.36 |
| 1 | 2678 | 0.507 | -0.029 | 235 | 116 | 82 | 0.180 | 0.13 / 0.35 / 0.18 / 0.35 |
| 2 | 2639 | 0.528 | +0.021 | 232 | 121 | 88 | 0.153 | 0.12 / 0.38 / 0.18 / 0.32 |
| 3 | 2655 | 0.523 | -0.005 | 239 | 116 | 84 | 0.154 | 0.11 / 0.38 / 0.15 / 0.36 |

Swing (highest minus lowest task binder rate): **0.029**. Pattern: alternates (-0.029, +0.021, -0.005). Majority-class accuracy of the tasks: 53.7, 50.7, 52.8, 52.3.

Share of each later task's examples whose group occurs in an earlier task:

| Group | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| antigen | 0.699 | 0.868 | 0.982 |
| seed antibody (heavy and light seed) | 0.000 | 0.000 | 0.000 |
| antigen family | 0.795 | 0.889 | 1.000 |
| heavy seed chain | 0.171 | 0.294 | 0.344 |
| light seed chain | 0.282 | 0.421 | 0.514 |

Antigens that come back: share of each task's examples whose antigen occurs in a later task, and over those the mean absolute difference between the antigen's binder rate in the task and in the later tasks:

|  | Task 0 | Task 1 | Task 2 | Mean |
|---|---|---|---|---|
| Antigen occurs later (share) | 0.963 | 0.908 | 0.769 | 0.880 |
| Binder-rate gap on those antigens | 0.249 | 0.268 | 0.282 | 0.266 |

Antigens shared by each pair of tasks (number; share of the row task's examples on them / share of the column task's examples on them):

|  | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| Task 0 | 76 antigens; 0.678 / 0.699 | 78 antigens; 0.752 / 0.644 | 76 antigens; 0.689 / 0.706 |
| Task 1 |  | 81 antigens; 0.751 / 0.703 | 86 antigens; 0.800 / 0.753 |
| Task 2 |  |  | 85 antigens; 0.769 / 0.786 |
