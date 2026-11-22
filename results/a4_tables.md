# A4: regression on the continuous label

Written by `python -m domainbed.scripts.a4_analysis`.

## 1. The label (no runs)

Column `ddG`: 10606 values, none missing, 9801 distinct. `is_binder` equals `ddG < 0` on every example: True.

| quantile | 0 | 0.001 | 0.01 | 0.05 | 0.25 | 0.5 | 0.75 | 0.95 | 0.99 | 0.999 | 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ddG | -11572.8 | -7161.0 | -3945.3 | -2297.6 | -248.3 | -0.3 | 46.5 | 1372.5 | 2668.7 | 5012.7 | 6972.6 |
| target (clipped, standardised) | -3.73 | -3.73 | -3.73 | -2.11 | -0.08 | 0.16 | 0.21 | 1.52 | 2.80 | 2.80 | 2.80 |

- mean -168.0, standard deviation 1106.6, median -0.32, interquartile range -248.3 to 46.5; excess kurtosis 8.3
- exact zeros: 0.0%; smallest |ddG| 0.100; |ddG| < 1: 10.4%, < 10: 28.7%, < 100: 46.9%, > 1000: 21.8%
- outliers: beyond 3 raw standard deviations 216 examples (2.0%), beyond 5: 31, most extreme -10.3 and 6.5; beyond 1.5 interquartile ranges of the quartiles: 30.7%
- by label: binders (ddG < 0, 52.4%) median -221.6, mean -726.0; non-binders median 63.3, mean 445.8
- repeated values: 12.0% of the examples share their ddG with another example

**Standardisation (fixed before any run).** ddG is clipped at its 1% and 99% quantiles over the whole dataset (-3945.3 and 2668.7), then centred and scaled by the mean (-165.0) and standard deviation (1012.6) of the clipped values. The target then ranges from -3.73 to 2.80 (excess kurtosis 3.3); ddG = 0 falls at 0.1629, so a prediction below that value is read as 'binder' for the sign accuracy. A predictor that always outputs the mean has MSE 1.000 on the whole dataset.

### Conflict of each stream

| stream | conflict (registered: raw ddG / overall SD) | expected with no shift | excess | conflict on the training target | expected with no shift | pairs sharing groups (of 6) | unweighted | same measure on the binary label |
|---|---|---|---|---|---|---|---|---|
| rounds | 0.528 | 0.351 | 0.177 | 0.551 | 0.360 | 6 (2354 group pairs) | 0.574 | 0.168 |
| aglen | 0.061 | 0.022 | 0.039 | 0.055 | 0.022 | 0 (0 group pairs) | 0.061 | 0.042 |
| target | 0.083 | 0.022 | 0.061 | 0.070 | 0.023 | 0 (0 group pairs) | 0.083 | 0.068 |
| agrate | 0.387 | 0.022 | 0.366 | 0.413 | 0.022 | 0 (0 group pairs) | 0.387 | 0.343 |
| seed (added) | 0.116 | 0.022 | 0.094 | 0.116 | 0.022 | 0 (0 group pairs) | 0.116 | 0.060 |

| stream | task means of ddG / SD | task means of the target | binder rates |
|---|---|---|---|
| rounds | -0.09 -0.25 0.05 -0.17 | 0.07 -0.10 0.20 -0.01 | 0.49 0.59 0.39 0.53 |
| aglen | -0.24 -0.13 -0.12 -0.12 | -0.07 0.02 0.02 0.04 | 0.52 0.51 0.58 0.50 |
| target | -0.06 -0.22 -0.14 -0.15 | 0.08 -0.06 0.00 0.00 | 0.62 0.50 0.52 0.49 |
| agrate | 0.19 -0.04 -0.24 -0.52 | 0.37 0.11 -0.09 -0.39 | 0.22 0.43 0.59 0.86 |
| seed | -0.24 -0.07 -0.06 -0.23 | -0.09 0.08 0.09 -0.08 | 0.53 0.55 0.45 0.57 |

Pairs (registered measure): rounds: 0<1 0.50, 0<2 0.71, 0<3 0.62, 1<2 0.51, 1<3 0.36, 2<3 0.48; aglen: 0<1 0.11, 0<2 0.12, 0<3 0.12, 1<2 0.01, 1<3 0.01, 2<3 0.00; target: 0<1 0.16, 0<2 0.09, 0<3 0.10, 1<2 0.07, 1<3 0.07, 2<3 0.01; agrate: 0<1 0.24, 0<2 0.43, 0<3 0.71, 1<2 0.19, 1<3 0.47, 2<3 0.28; seed: 0<1 0.17, 0<2 0.18, 0<3 0.02, 1<2 0.01, 1<3 0.16, 2<3 0.16

## 2. The runs

200 runs: 4 methods, 5 streams, seeds 0-9, 4,000 steps (1,000 per task), memory 200, one output, MSE on the standardised target. Mean ± standard error over seeds; differences are paired by seed; **bold** = beyond two standard errors. MSE is in units of the target's variance (a constant prediction at the dataset mean has MSE 1.000 on the whole dataset). Sign accuracy = share of validation examples whose predicted ddG is on the right side of zero, in percent. Forgetting (MSE) = for each task but the last, its validation MSE at the end of training minus its lowest validation MSE at the end of a phase (its own or a later one, before the last), averaged; positive = forgot. Forgetting (sign accuracy) is the same on accuracy, in points, as in the classification runs.

### 2.1 Main table

| Stream | Method | Final validation MSE | Final sign accuracy (%) | Forgetting (MSE) | Forgetting (sign accuracy, points) | MSE at the end of each task's own phase | Final training MSE |
|---|---|---|---|---|---|---|---|
| `rounds` | Joint (ERM) | 0.770 ± 0.016 | 60.10 ± 0.39 | n/a | n/a | n/a | 0.388 ± 0.005 |
| `rounds` | Fine-tuning | 0.861 ± 0.012 | 58.77 ± 0.56 | 0.134 ± 0.014 | 4.21 ± 0.53 | 0.761 ± 0.012 | 0.682 ± 0.010 |
| `rounds` | ER | 0.859 ± 0.018 | 59.36 ± 0.50 | 0.102 ± 0.006 | 3.30 ± 0.46 | 0.783 ± 0.016 | 0.612 ± 0.006 |
| `rounds` | PDCL | 0.834 ± 0.014 | 58.13 ± 0.64 | 0.098 ± 0.013 | 4.53 ± 0.67 | 0.761 ± 0.014 | 0.647 ± 0.013 |
| `aglen` | Joint (ERM) | 0.808 ± 0.015 | 59.85 ± 0.41 | n/a | n/a | n/a | 0.414 ± 0.004 |
| `aglen` | Fine-tuning | 0.922 ± 0.019 | 58.69 ± 0.34 | 0.194 ± 0.020 | 4.02 ± 0.56 | 0.777 ± 0.013 | 0.754 ± 0.011 |
| `aglen` | ER | 0.957 ± 0.013 | 58.87 ± 0.41 | 0.219 ± 0.008 | 3.24 ± 0.56 | 0.793 ± 0.015 | 0.716 ± 0.009 |
| `aglen` | PDCL | 0.902 ± 0.018 | 58.92 ± 0.37 | 0.167 ± 0.016 | 3.37 ± 0.47 | 0.777 ± 0.014 | 0.728 ± 0.012 |
| `target` | Joint (ERM) | 0.783 ± 0.018 | 58.61 ± 0.24 | n/a | n/a | n/a | 0.398 ± 0.006 |
| `target` | Fine-tuning | 0.952 ± 0.026 | 56.17 ± 0.51 | 0.282 ± 0.023 | 5.11 ± 0.41 | 0.740 ± 0.019 | 0.781 ± 0.013 |
| `target` | ER | 0.897 ± 0.015 | 57.23 ± 0.70 | 0.187 ± 0.015 | 3.91 ± 0.74 | 0.757 ± 0.015 | 0.659 ± 0.008 |
| `target` | PDCL | 0.879 ± 0.019 | 57.53 ± 0.56 | 0.184 ± 0.018 | 4.08 ± 0.46 | 0.741 ± 0.019 | 0.700 ± 0.009 |
| `agrate` | Joint (ERM) | 0.782 ± 0.017 | 59.42 ± 0.21 | n/a | n/a | n/a | 0.425 ± 0.005 |
| `agrate` | Fine-tuning | 1.312 ± 0.038 | 52.14 ± 0.46 | 0.790 ± 0.044 | 13.89 ± 0.98 | 0.719 ± 0.012 | 1.175 ± 0.029 |
| `agrate` | ER | 1.008 ± 0.028 | 57.53 ± 0.28 | 0.350 ± 0.024 | 5.88 ± 0.91 | 0.746 ± 0.015 | 0.791 ± 0.012 |
| `agrate` | PDCL | 1.061 ± 0.033 | 55.88 ± 0.54 | 0.453 ± 0.034 | 9.08 ± 1.06 | 0.721 ± 0.012 | 0.910 ± 0.018 |
| `seed` | Joint (ERM) | 0.802 ± 0.011 | 59.90 ± 0.54 | n/a | n/a | n/a | 0.435 ± 0.005 |
| `seed` | Fine-tuning | 0.902 ± 0.012 | 59.00 ± 0.50 | 0.218 ± 0.017 | 5.86 ± 0.47 | 0.740 ± 0.010 | 0.775 ± 0.009 |
| `seed` | ER | 0.952 ± 0.013 | 58.56 ± 0.55 | 0.228 ± 0.011 | 5.14 ± 0.52 | 0.781 ± 0.008 | 0.722 ± 0.008 |
| `seed` | PDCL | 0.889 ± 0.014 | 58.97 ± 0.50 | 0.199 ± 0.016 | 6.05 ± 0.27 | 0.740 ± 0.009 | 0.752 ± 0.010 |

MSE of a constant prediction, averaged over the four tasks (all examples of each task): `rounds` 0.958 at the dataset mean, 0.945 at each task's own mean; `aglen` 0.999 at the dataset mean, 0.997 at each task's own mean; `target` 0.966 at the dataset mean, 0.964 at each task's own mean; `agrate` 1.000 at the dataset mean, 0.923 at each task's own mean; `seed` 1.001 at the dataset mean, 0.994 at each task's own mean.

### 2.2 Per task (final validation MSE; forgetting of each earlier task)

| Stream | Method | Task 0 | Task 1 | Task 2 | Task 3 | Forgot task 0 | Forgot task 1 | Forgot task 2 |
|---|---|---|---|---|---|---|---|---|
| `rounds` | Joint (ERM) | 0.253 ± 0.010 | 0.842 ± 0.024 | 1.266 ± 0.047 | 0.720 ± 0.015 | n/a | n/a | n/a |
| `rounds` | Fine-tuning | 0.524 ± 0.025 | 0.877 ± 0.028 | 1.336 ± 0.033 | 0.707 ± 0.018 | 0.271 ± 0.023 | 0.033 ± 0.013 | 0.096 ± 0.029 |
| `rounds` | ER | 0.413 ± 0.018 | 0.908 ± 0.031 | 1.375 ± 0.047 | 0.739 ± 0.017 | 0.166 ± 0.020 | 0.059 ± 0.011 | 0.083 ± 0.014 |
| `rounds` | PDCL | 0.426 ± 0.022 | 0.872 ± 0.027 | 1.330 ± 0.035 | 0.709 ± 0.019 | 0.174 ± 0.025 | 0.029 ± 0.009 | 0.092 ± 0.029 |
| `aglen` | Joint (ERM) | 0.664 ± 0.027 | 0.865 ± 0.026 | 0.616 ± 0.015 | 1.088 ± 0.036 | n/a | n/a | n/a |
| `aglen` | Fine-tuning | 0.861 ± 0.035 | 0.987 ± 0.032 | 0.794 ± 0.026 | 1.046 ± 0.040 | 0.213 ± 0.027 | 0.181 ± 0.023 | 0.186 ± 0.023 |
| `aglen` | ER | 0.925 ± 0.024 | 1.077 ± 0.032 | 0.743 ± 0.013 | 1.082 ± 0.036 | 0.278 ± 0.022 | 0.253 ± 0.020 | 0.125 ± 0.015 |
| `aglen` | PDCL | 0.839 ± 0.030 | 0.974 ± 0.029 | 0.748 ± 0.020 | 1.046 ± 0.040 | 0.192 ± 0.025 | 0.165 ± 0.018 | 0.143 ± 0.020 |
| `target` | Joint (ERM) | 0.529 ± 0.033 | 0.663 ± 0.020 | 0.887 ± 0.041 | 1.051 ± 0.027 | n/a | n/a | n/a |
| `target` | Fine-tuning | 0.946 ± 0.065 | 0.814 ± 0.039 | 1.031 ± 0.044 | 1.016 ± 0.025 | 0.425 ± 0.048 | 0.210 ± 0.042 | 0.211 ± 0.023 |
| `target` | ER | 0.642 ± 0.026 | 0.889 ± 0.026 | 1.016 ± 0.038 | 1.042 ± 0.024 | 0.122 ± 0.023 | 0.262 ± 0.020 | 0.177 ± 0.013 |
| `target` | PDCL | 0.717 ± 0.032 | 0.788 ± 0.023 | 0.995 ± 0.048 | 1.015 ± 0.027 | 0.196 ± 0.023 | 0.182 ± 0.027 | 0.173 ± 0.024 |
| `agrate` | Joint (ERM) | 0.585 ± 0.021 | 1.021 ± 0.047 | 0.927 ± 0.015 | 0.594 ± 0.022 | n/a | n/a | n/a |
| `agrate` | Fine-tuning | 1.588 ± 0.071 | 1.868 ± 0.065 | 1.263 ± 0.031 | 0.527 ± 0.020 | 1.095 ± 0.071 | 0.935 ± 0.050 | 0.340 ± 0.030 |
| `agrate` | ER | 0.857 ± 0.030 | 1.377 ± 0.083 | 1.198 ± 0.037 | 0.602 ± 0.020 | 0.365 ± 0.019 | 0.420 ± 0.054 | 0.266 ± 0.033 |
| `agrate` | PDCL | 0.997 ± 0.051 | 1.516 ± 0.070 | 1.194 ± 0.033 | 0.537 ± 0.021 | 0.504 ± 0.044 | 0.585 ± 0.048 | 0.271 ± 0.031 |
| `seed` | Joint (ERM) | 1.135 ± 0.041 | 0.651 ± 0.025 | 0.751 ± 0.027 | 0.673 ± 0.014 | n/a | n/a | n/a |
| `seed` | Fine-tuning | 1.420 ± 0.035 | 0.769 ± 0.020 | 0.825 ± 0.030 | 0.594 ± 0.018 | 0.337 ± 0.021 | 0.164 ± 0.020 | 0.154 ± 0.022 |
| `seed` | ER | 1.413 ± 0.044 | 0.827 ± 0.038 | 0.907 ± 0.038 | 0.660 ± 0.018 | 0.324 ± 0.021 | 0.186 ± 0.024 | 0.173 ± 0.025 |
| `seed` | PDCL | 1.380 ± 0.041 | 0.764 ± 0.025 | 0.817 ± 0.031 | 0.594 ± 0.017 | 0.292 ± 0.024 | 0.161 ± 0.021 | 0.145 ± 0.022 |

### 2.3 Paired differences

**Final validation MSE (negative = better)**

| Stream | Joint − fine-tuning | ER − fine-tuning | PDCL − fine-tuning | PDCL − ER |
|---|---|---|---|---|
| `rounds` | **-0.091 ± 0.013** | -0.002 ± 0.013 | **-0.027 ± 0.006** | **-0.025 ± 0.012** |
| `aglen` | **-0.114 ± 0.015** | **+0.035 ± 0.015** | **-0.020 ± 0.008** | **-0.055 ± 0.015** |
| `target` | **-0.169 ± 0.014** | **-0.055 ± 0.021** | **-0.073 ± 0.018** | **-0.019 ± 0.008** |
| `agrate` | **-0.530 ± 0.033** | **-0.303 ± 0.040** | **-0.250 ± 0.020** | +0.053 ± 0.027 |
| `seed` | **-0.100 ± 0.011** | **+0.050 ± 0.011** | **-0.013 ± 0.005** | **-0.063 ± 0.010** |

**Final sign accuracy, points (positive = better)**

| Stream | Joint − fine-tuning | ER − fine-tuning | PDCL − fine-tuning | PDCL − ER |
|---|---|---|---|---|
| `rounds` | **+1.33 ± 0.54** | +0.59 ± 0.38 | **-0.64 ± 0.23** | **-1.23 ± 0.57** |
| `aglen` | **+1.16 ± 0.31** | +0.18 ± 0.52 | +0.23 ± 0.29 | +0.05 ± 0.54 |
| `target` | **+2.44 ± 0.53** | +1.05 ± 0.77 | **+1.35 ± 0.45** | +0.30 ± 0.56 |
| `agrate` | **+7.28 ± 0.38** | **+5.40 ± 0.51** | **+3.74 ± 0.32** | **-1.65 ± 0.57** |
| `seed` | **+0.90 ± 0.44** | -0.45 ± 0.49 | -0.04 ± 0.30 | +0.41 ± 0.37 |

**Forgetting, MSE (negative = forgets less)**

| Stream | Joint − fine-tuning | ER − fine-tuning | PDCL − fine-tuning | PDCL − ER |
|---|---|---|---|---|
| `rounds` | n/a | **-0.031 ± 0.014** | **-0.035 ± 0.008** | -0.004 ± 0.011 |
| `aglen` | n/a | +0.025 ± 0.017 | **-0.027 ± 0.010** | **-0.052 ± 0.015** |
| `target` | n/a | **-0.095 ± 0.028** | **-0.098 ± 0.025** | -0.003 ± 0.012 |
| `agrate` | n/a | **-0.440 ± 0.050** | **-0.337 ± 0.026** | **+0.103 ± 0.033** |
| `seed` | n/a | +0.010 ± 0.015 | **-0.019 ± 0.007** | **-0.029 ± 0.012** |

**Forgetting, sign accuracy, points (negative = forgets less)**

| Stream | Joint − fine-tuning | ER − fine-tuning | PDCL − fine-tuning | PDCL − ER |
|---|---|---|---|---|
| `rounds` | n/a | -0.91 ± 0.62 | +0.32 ± 0.47 | +1.23 ± 0.65 |
| `aglen` | n/a | -0.78 ± 0.79 | -0.65 ± 0.45 | +0.14 ± 0.57 |
| `target` | n/a | -1.20 ± 0.98 | -1.03 ± 0.60 | +0.17 ± 0.73 |
| `agrate` | n/a | **-8.01 ± 0.97** | **-4.81 ± 0.43** | **+3.20 ± 1.08** |
| `seed` | n/a | -0.71 ± 0.66 | +0.19 ± 0.36 | +0.90 ± 0.49 |

**MSE at the end of each task's own phase (negative = learns the current task better)**

| Stream | Joint − fine-tuning | ER − fine-tuning | PDCL − fine-tuning | PDCL − ER |
|---|---|---|---|---|
| `rounds` | n/a | **+0.022 ± 0.008** | -0.000 ± 0.002 | **-0.022 ± 0.006** |
| `aglen` | n/a | **+0.015 ± 0.006** | -0.000 ± 0.002 | **-0.015 ± 0.005** |
| `target` | n/a | **+0.017 ± 0.005** | +0.000 ± 0.001 | **-0.016 ± 0.005** |
| `agrate` | n/a | **+0.027 ± 0.006** | +0.002 ± 0.001 | **-0.024 ± 0.006** |
| `seed` | n/a | **+0.040 ± 0.005** | -0.000 ± 0.001 | **-0.040 ± 0.005** |

### 2.4 PDCL: dual variables, constraint levels and stored-example loss

Dual variable of each earlier task: at the last step, its mean over the checkpoints after the task's phase, and the largest value at any checkpoint (mean over seeds of each). ε = 1.1 × mean training loss over the last 200 steps of the phase. Stored = MSE on the stored examples of the task at the last step; validation = MSE on its validation examples.

| Stream | Task | Dual, last step | Dual, mean after the phase | Dual, largest checkpoint | ε | PDCL stored | PDCL validation | ER stored | ER validation |
|---|---|---|---|---|---|---|---|---|---|
| `rounds` | 0 | 0.016 ± 0.004 | 0.079 ± 0.006 | 0.189 ± 0.010 | 0.180 ± 0.005 | 0.163 ± 0.008 | 0.426 ± 0.022 | 0.004 ± 0.000 | 0.413 ± 0.018 |
| `rounds` | 1 | 0.002 ± 0.001 | 0.013 ± 0.002 | 0.060 ± 0.012 | 0.749 ± 0.010 | 0.644 ± 0.037 | 0.872 ± 0.027 | 0.005 ± 0.000 | 0.908 ± 0.031 |
| `rounds` | 2 | 0.009 ± 0.004 | 0.011 ± 0.003 | 0.025 ± 0.007 | 0.721 ± 0.012 | 0.679 ± 0.018 | 1.330 ± 0.035 | 0.007 ± 0.001 | 1.375 ± 0.047 |
| `aglen` | 0 | 0.005 ± 0.002 | 0.007 ± 0.004 | 0.050 ± 0.034 | 0.636 ± 0.010 | 0.602 ± 0.030 | 0.839 ± 0.030 | 0.007 ± 0.001 | 0.925 ± 0.024 |
| `aglen` | 1 | 0.003 ± 0.001 | 0.010 ± 0.002 | 0.050 ± 0.017 | 0.665 ± 0.008 | 0.605 ± 0.022 | 0.974 ± 0.029 | 0.007 ± 0.001 | 1.077 ± 0.032 |
| `aglen` | 2 | 0.004 ± 0.002 | 0.013 ± 0.003 | 0.040 ± 0.013 | 0.459 ± 0.005 | 0.434 ± 0.011 | 0.748 ± 0.020 | 0.006 ± 0.001 | 0.743 ± 0.013 |
| `target` | 0 | 0.001 ± 0.001 | 0.011 ± 0.003 | 0.054 ± 0.012 | 0.494 ± 0.010 | 0.476 ± 0.008 | 0.717 ± 0.032 | 0.006 ± 0.003 | 0.642 ± 0.026 |
| `target` | 1 | 0.008 ± 0.003 | 0.011 ± 0.003 | 0.037 ± 0.008 | 0.479 ± 0.008 | 0.478 ± 0.018 | 0.788 ± 0.023 | 0.006 ± 0.002 | 0.889 ± 0.026 |
| `target` | 2 | 0.010 ± 0.004 | 0.010 ± 0.003 | 0.022 ± 0.006 | 0.614 ± 0.009 | 0.604 ± 0.016 | 0.995 ± 0.048 | 0.007 ± 0.002 | 1.016 ± 0.038 |
| `agrate` | 0 | 0.003 ± 0.001 | 0.017 ± 0.003 | 0.080 ± 0.018 | 0.483 ± 0.007 | 0.482 ± 0.013 | 0.997 ± 0.051 | 0.007 ± 0.002 | 0.857 ± 0.030 |
| `agrate` | 1 | 0.004 ± 0.001 | 0.010 ± 0.002 | 0.040 ± 0.011 | 0.789 ± 0.011 | 0.777 ± 0.033 | 1.516 ± 0.070 | 0.008 ± 0.002 | 1.377 ± 0.083 |
| `agrate` | 2 | 0.004 ± 0.001 | 0.010 ± 0.002 | 0.025 ± 0.006 | 0.781 ± 0.005 | 0.764 ± 0.013 | 1.194 ± 0.033 | 0.011 ± 0.004 | 1.198 ± 0.037 |
| `seed` | 0 | 0.002 ± 0.001 | 0.005 ± 0.001 | 0.025 ± 0.007 | 1.126 ± 0.012 | 1.022 ± 0.016 | 1.380 ± 0.041 | 0.005 ± 0.001 | 1.413 ± 0.044 |
| `seed` | 1 | 0.003 ± 0.002 | 0.009 ± 0.003 | 0.039 ± 0.013 | 0.519 ± 0.009 | 0.452 ± 0.015 | 0.764 ± 0.025 | 0.005 ± 0.001 | 0.827 ± 0.038 |
| `seed` | 2 | 0.002 ± 0.001 | 0.010 ± 0.003 | 0.027 ± 0.007 | 0.508 ± 0.010 | 0.476 ± 0.017 | 0.817 ± 0.031 | 0.005 ± 0.001 | 0.907 ± 0.038 |

Share of (seed, earlier task) pairs whose stored-example loss ends below ε (constraint met on the memory): `rounds` PDCL 83%, ER 100%; `aglen` PDCL 83%, ER 100%; `target` PDCL 47%, ER 100%; `agrate` PDCL 57%, ER 100%; `seed` PDCL 93%, ER 100%.

### 2.5 Forgetting against conflict

| Stream | Conflict (registered) | Excess over no shift | Fine-tuning forgets (MSE) | as a share of the MSE it had reached | Fine-tuning forgets (sign accuracy, points) | Binary label: fine-tuning forgets (points) |
|---|---|---|---|---|---|---|
| `rounds` | 0.528 | 0.177 | 0.134 ± 0.014 | 17.7 ± 2.0% | 4.21 ± 0.53 | 3.80 ± 0.67 |
| `aglen` | 0.061 | 0.039 | 0.194 ± 0.020 | 25.0 ± 2.6% | 4.02 ± 0.56 | 3.18 ± 0.55 |
| `target` | 0.083 | 0.061 | 0.282 ± 0.023 | 38.3 ± 3.1% | 5.11 ± 0.41 | 3.44 ± 0.60 |
| `agrate` | 0.387 | 0.366 | 0.790 ± 0.044 | 109.9 ± 6.0% | 13.89 ± 0.98 | 22.15 ± 0.62 |
| `seed` (added) | 0.116 | 0.094 | 0.218 ± 0.017 | 29.6 ± 2.5% | 5.86 ± 0.47 | 9.79 ± 0.53 |

Registered streams, order by forgetting (fine-tuning, MSE): `agrate` > `target` > `aglen` > `rounds`.
Order by registered conflict: `rounds` > `agrate` > `target` > `aglen`. Equal: **False**.
Order by excess conflict (second reading, declared before the runs): `agrate` > `rounds` > `target` > `aglen`. Equal: **False**.

Spearman rank correlation of forgetting (four registered streams): with registered conflict -0.20, with excess conflict +0.40, with the binary label's fine-tuning forgetting +0.40.
Spearman rank correlation of forgetting (five streams, with `seed`): with registered conflict -0.10, with excess conflict +0.30, with the binary label's fine-tuning forgetting +0.50.

Paired differences of fine-tuning forgetting (MSE) between streams, by seed (row − column):

| | `rounds` | `aglen` | `target` | `agrate` | `seed` |
|---|---|---|---|---|---|
| `rounds` |  | **-0.060 ± 0.024** | **-0.148 ± 0.030** | **-0.656 ± 0.050** | **-0.085 ± 0.021** |
| `aglen` | **+0.060 ± 0.024** |  | **-0.088 ± 0.012** | **-0.596 ± 0.058** | -0.024 ± 0.025 |
| `target` | **+0.148 ± 0.030** | **+0.088 ± 0.012** |  | **-0.508 ± 0.057** | **+0.064 ± 0.031** |
| `agrate` | **+0.656 ± 0.050** | **+0.596 ± 0.058** | **+0.508 ± 0.057** |  | **+0.572 ± 0.053** |
| `seed` | **+0.085 ± 0.021** | +0.024 ± 0.025 | **-0.064 ± 0.031** | **-0.572 ± 0.053** |  |

The same for all sequential methods (forgetting, MSE):

| Stream | Fine-tuning | ER | PDCL |
|---|---|---|---|
| `rounds` | 0.134 ± 0.014 | 0.102 ± 0.006 | 0.098 ± 0.013 |
| `aglen` | 0.194 ± 0.020 | 0.219 ± 0.008 | 0.167 ± 0.016 |
| `target` | 0.282 ± 0.023 | 0.187 ± 0.015 | 0.184 ± 0.018 |
| `agrate` | 0.790 ± 0.044 | 0.350 ± 0.024 | 0.453 ± 0.034 |
| `seed` | 0.218 ± 0.017 | 0.228 ± 0.011 | 0.199 ± 0.016 |

### 2.6 Against the binary-label runs

Binary label: `results/e1_runs_main.csv` (`rounds`, `aglen`, `target`, `agrate`) and `results/a7_runs.csv` (`seed`); same streams, seeds, steps and memory, cross-entropy on `is_binder`. Accuracy in percent, differences in points. "Regression" is the sign accuracy of the regression runs.

| Stream | Label | Joint accuracy | Fine-tuning accuracy | Fine-tuning forgets | ER − fine-tuning (accuracy) | PDCL − fine-tuning (accuracy) | ER − fine-tuning (forgetting) | PDCL − fine-tuning (forgetting) | PDCL − ER (accuracy) |
|---|---|---|---|---|---|---|---|---|---|
| `rounds` | binary | 70.10 ± 0.28 | 66.54 ± 0.56 | 3.80 ± 0.67 | +0.30 ± 0.35 | +0.08 ± 0.24 | **-1.49 ± 0.61** | -0.24 ± 0.33 | -0.22 ± 0.24 |
| `rounds` | regression | 60.10 ± 0.39 | 58.77 ± 0.56 | 4.21 ± 0.53 | +0.59 ± 0.38 | **-0.64 ± 0.23** | -0.91 ± 0.62 | +0.32 ± 0.47 | **-1.23 ± 0.57** |
| `aglen` | binary | 69.83 ± 0.25 | 68.00 ± 0.44 | 3.18 ± 0.55 | **-2.48 ± 0.49** | +0.24 ± 0.15 | **+1.48 ± 0.56** | -0.28 ± 0.24 | **+2.72 ± 0.45** |
| `aglen` | regression | 59.85 ± 0.41 | 58.69 ± 0.34 | 4.02 ± 0.56 | +0.18 ± 0.52 | +0.23 ± 0.29 | -0.78 ± 0.79 | -0.65 ± 0.45 | +0.05 ± 0.54 |
| `target` | binary | 69.51 ± 0.32 | 67.48 ± 0.60 | 3.44 ± 0.60 | **-1.62 ± 0.60** | **+0.84 ± 0.37** | +0.94 ± 0.83 | **-1.21 ± 0.53** | **+2.46 ± 0.36** |
| `target` | regression | 58.61 ± 0.24 | 56.17 ± 0.51 | 5.11 ± 0.41 | +1.05 ± 0.77 | **+1.35 ± 0.45** | -1.20 ± 0.98 | -1.03 ± 0.60 | +0.30 ± 0.56 |
| `agrate` | binary | 69.89 ± 0.23 | 54.05 ± 0.23 | 22.15 ± 0.62 | **+10.31 ± 0.50** | **+5.65 ± 0.33** | **-15.28 ± 0.71** | **-7.56 ± 0.40** | **-4.66 ± 0.48** |
| `agrate` | regression | 59.42 ± 0.21 | 52.14 ± 0.46 | 13.89 ± 0.98 | **+5.40 ± 0.51** | **+3.74 ± 0.32** | **-8.01 ± 0.97** | **-4.81 ± 0.43** | **-1.65 ± 0.57** |
| `seed` | binary | 69.62 ± 0.46 | 64.90 ± 0.38 | 9.79 ± 0.53 | +0.75 ± 0.48 | **+0.59 ± 0.21** | **-2.75 ± 0.64** | **-0.87 ± 0.32** | -0.16 ± 0.55 |
| `seed` | regression | 59.90 ± 0.54 | 59.00 ± 0.50 | 5.86 ± 0.47 | -0.45 ± 0.49 | -0.04 ± 0.30 | -0.71 ± 0.66 | +0.19 ± 0.36 | +0.41 ± 0.37 |

PDCL dual variables, mean after the phase, averaged over the three earlier tasks: `rounds` binary 0.015, regression 0.034; `aglen` binary 0.002, regression 0.010; `target` binary 0.003, regression 0.010; `agrate` binary 0.013, regression 0.012; `seed` binary 0.008, regression 0.008.

Count of paired differences tested in 2.3 (final and forgetting, MSE and sign accuracy): 70, of which 43 are beyond two standard errors; about 5 would be by chance alone (7.7% at ten seeds), though the cells are not independent.

