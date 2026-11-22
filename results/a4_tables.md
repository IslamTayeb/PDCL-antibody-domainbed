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

