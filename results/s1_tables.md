# S1 tables

Written by `python -m domainbed.scripts.s1_analysis` from the dataset, `domainbed/streams.py`, the features of one joint ERM model (`results/s1_features.npz`: seed 0, 4000 steps on `rounds`, accuracy 83.2% on its training and 68.3% on its validation examples) and fine-tuning's forgetting in `results/e1_runs_main.csv`, `results/a7_runs.csv`, `results/p2_runs.csv` (ten seeds, mean ± standard error). Definitions: the docstring of the script. Intervals: 95% percentile bootstrap over the 943 seed antibodies, 2000 replicates, paired across streams; "refit": 100 replicates with neighbours and threshold recomputed.

## Overall verdict

Model-free version: **refuted**. Model-based version: **refuted**. The two versions agree, so by the registered rule the explanation is **refuted**.

# Model-free (sequence distance)

## Shares per stream

| Stream | Fine-tuning forgets (points) | Conflict share [95%] | Agreement share [95%] | Agreement − conflict [95%] | Close (either label) | Conflict among close | "Close" threshold | Median distance to the later nearest neighbour | Conflict share, first-index tie-break | Conflict share, refit bootstrap [95%] |
|---|---|---|---|---|---|---|---|---|---|---|
| `seed` | 9.79 ± 0.53 | 0.141 [0.121, 0.162] | 0.192 [0.166, 0.219] | 0.051 [0.022, 0.079] | 0.333 | 0.424 | 0.0875 | 0.2320 | 0.142 | [0.089, 0.145] |
| `aglen` | 3.18 ± 0.55 | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.002] | 0.000 [-0.000, 0.001] | 0.001 | 0.444 | 0.0830 | 0.3782 | 0.001 | [0.000, 0.001] |
| `family` | 2.98 ± 0.42 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | n/a | 0.0830 | 0.3744 | 0.000 | [0.000, 0.000] |
| `target` | 3.44 ± 0.60 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | n/a | 0.0830 | 0.3726 | 0.000 | [0.000, 0.000] |
| `rounds` | 3.80 ± 0.67 | 0.292 [0.275, 0.309] | 0.583 [0.564, 0.600] | 0.291 [0.258, 0.324] | 0.874 | 0.334 | 0.1010 | 0.0404 | 0.293 | [0.260, 0.301] |
| `active` | 2.20 ± 0.46 | 0.225 [0.208, 0.243] | 0.358 [0.341, 0.376] | 0.133 [0.109, 0.157] | 0.584 | 0.386 | 0.1009 | 0.0765 | 0.225 | [0.188, 0.239] |
| `skew:0.9` (control) | 43.97 ± 0.78 | 0.407 [0.388, 0.425] | 0.506 [0.488, 0.523] | 0.099 [0.064, 0.134] | 0.913 | 0.446 | 0.1122 | 0.0314 | 0.410 | [0.366, 0.419] |
| `agrate` (control) | 22.15 ± 0.62 | 0.038 [0.026, 0.050] | 0.051 [0.037, 0.065] | 0.013 [0.002, 0.024] | 0.088 | 0.428 | 0.0831 | 0.3603 | 0.038 | [0.022, 0.050] |

## Conflict share of `seed` against every other stream (paired bootstrap)

| Difference | Conflict share difference [95%] | Above zero beyond the interval | Refit bootstrap [95%] | Ratio |
|---|---|---|---|---|
| `seed` − `aglen` | +0.141 [+0.121, +0.162] | yes | [+0.089, +0.144] | 280.34 |
| `seed` − `family` | +0.141 [+0.121, +0.162] | yes | [+0.089, +0.145] | inf |
| `seed` − `target` | +0.141 [+0.121, +0.162] | yes | [+0.089, +0.145] | inf |
| `seed` − `rounds` | -0.151 [-0.177, -0.123] | no | [-0.191, -0.134] | 0.48 |
| `seed` − `active` | -0.084 [-0.109, -0.058] | no | [-0.134, -0.066] | 0.63 |
| `seed` − `skew:0.9` | -0.265 [-0.294, -0.236] | no | [-0.312, -0.243] | 0.35 |
| `seed` − `agrate` | +0.103 [+0.080, +0.128] | yes | [+0.049, +0.113] | 3.74 |

## Rank order of the six natural streams

By conflict share: `rounds` (0.292), `active` (0.225), `seed` (0.141), `aglen` (0.001), `family` (0.000), `target` (0.000).

By fine-tuning's forgetting: `seed` (9.8), `rounds` (3.8), `target` (3.4), `aglen` (3.2), `family` (3.0), `active` (2.2).

Spearman rank correlation of conflict share and forgetting over the six: +0.20 (over all eight streams: +0.46).

## The registered prediction, part by part

| Part | Observed | Outcome |
|---|---|---|
| `seed` has the highest conflict share of the six natural streams | highest: `rounds` (0.292); `seed` 0.141, rank 3 | **failed** |
| at least twice that of `aglen` and of `family` | `seed` 0.141; `aglen` 0.001; `family` 0.000 | held |
| above that of `rounds` and `active` | `seed` 0.141; `rounds` 0.292; `active` 0.225 | **failed** |
| on `rounds` the agreement share exceeds the conflict share by more than on `seed` | `rounds` +0.291; `seed` +0.051; difference +0.240 [+0.201, +0.281] | held |

## The registered refutation criteria

| Criterion (what refutes) | Observed | Verdict |
|---|---|---|
| `seed`'s conflict share is not above `aglen`'s and `family`'s beyond the bootstrap interval | `seed` − `aglen` +0.141 [+0.121, +0.162]; `seed` − `family` +0.141 [+0.121, +0.162] | not met (explanation stands) |
| `rounds` or `active` have a conflict share as high as `seed`'s | `seed` − `rounds` -0.151 [-0.177, -0.123]; `seed` − `active` -0.084 [-0.109, -0.058] | **met (explanation refuted)** |
| the rank order by conflict share does not put the stream with the most forgetting first | most forgetting: `seed`; highest conflict share: `rounds` | **met (explanation refuted)** |

**This version alone: the explanation is refuted** (2 of 3 refutation criteria met; 2 of 4 parts of the prediction held).

# Model-based (joint ERM features)

## Shares per stream

| Stream | Fine-tuning forgets (points) | Conflict share [95%] | Agreement share [95%] | Agreement − conflict [95%] | Close (either label) | Conflict among close | "Close" threshold | Median distance to the later nearest neighbour | Conflict share, first-index tie-break | Conflict share, refit bootstrap [95%] |
|---|---|---|---|---|---|---|---|---|---|---|
| `seed` | 9.79 ± 0.53 | 0.118 [0.099, 0.137] | 0.184 [0.158, 0.210] | 0.066 [0.040, 0.093] | 0.302 | 0.390 | 1.0348 | 1.2937 | 0.118 | [0.070, 0.119] |
| `aglen` | 3.18 ± 0.55 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 1.0169 | 1.4794 | 0.000 | [0.000, 0.001] |
| `family` | 2.98 ± 0.42 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.001] | 0.000 [0.000, 0.001] | 0.000 | 0.000 | 1.0169 | 1.4304 | 0.000 | [0.000, 0.001] |
| `target` | 3.44 ± 0.60 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | n/a | 1.0169 | 1.4721 | 0.000 | [0.000, 0.001] |
| `rounds` | 3.80 ± 0.67 | 0.231 [0.217, 0.245] | 0.633 [0.617, 0.649] | 0.402 [0.374, 0.430] | 0.864 | 0.267 | 1.0955 | 0.8171 | 0.231 | [0.208, 0.240] |
| `active` | 2.20 ± 0.46 | 0.154 [0.141, 0.169] | 0.399 [0.380, 0.419] | 0.244 [0.223, 0.266] | 0.553 | 0.279 | 1.0783 | 1.0207 | 0.154 | [0.136, 0.168] |
| `skew:0.9` (control) | 43.97 ± 0.78 | 0.337 [0.319, 0.355] | 0.569 [0.551, 0.586] | 0.232 [0.197, 0.267] | 0.906 | 0.372 | 1.1213 | 0.7251 | 0.337 | [0.305, 0.356] |
| `agrate` (control) | 22.15 ± 0.62 | 0.011 [0.006, 0.017] | 0.021 [0.013, 0.030] | 0.010 [0.003, 0.017] | 0.033 | 0.345 | 1.0174 | 1.4267 | 0.011 | [0.006, 0.020] |

## Conflict share of `seed` against every other stream (paired bootstrap)

| Difference | Conflict share difference [95%] | Above zero beyond the interval | Refit bootstrap [95%] | Ratio |
|---|---|---|---|---|
| `seed` − `aglen` | +0.118 [+0.099, +0.137] | yes | [+0.070, +0.118] | inf |
| `seed` − `family` | +0.118 [+0.099, +0.137] | yes | [+0.070, +0.118] | inf |
| `seed` − `target` | +0.118 [+0.099, +0.137] | yes | [+0.070, +0.118] | inf |
| `seed` − `rounds` | -0.114 [-0.137, -0.089] | no | [-0.153, -0.100] | 0.51 |
| `seed` − `active` | -0.037 [-0.060, -0.015] | no | [-0.090, -0.030] | 0.76 |
| `seed` − `skew:0.9` | -0.219 [-0.245, -0.193] | no | [-0.267, -0.204] | 0.35 |
| `seed` − `agrate` | +0.106 [+0.087, +0.126] | yes | [+0.055, +0.108] | 10.47 |

## Rank order of the six natural streams

By conflict share: `rounds` (0.231), `active` (0.154), `seed` (0.118), `aglen` (0.000), `family` (0.000), `target` (0.000).

By fine-tuning's forgetting: `seed` (9.8), `rounds` (3.8), `target` (3.4), `aglen` (3.2), `family` (3.0), `active` (2.2).

Spearman rank correlation of conflict share and forgetting over the six: +0.21 (over all eight streams: +0.46).

## The registered prediction, part by part

| Part | Observed | Outcome |
|---|---|---|
| `seed` has the highest conflict share of the six natural streams | highest: `rounds` (0.231); `seed` 0.118, rank 3 | **failed** |
| at least twice that of `aglen` and of `family` | `seed` 0.118; `aglen` 0.000; `family` 0.000 | held |
| above that of `rounds` and `active` | `seed` 0.118; `rounds` 0.231; `active` 0.154 | **failed** |
| on `rounds` the agreement share exceeds the conflict share by more than on `seed` | `rounds` +0.402; `seed` +0.066; difference +0.336 [+0.302, +0.370] | held |

## The registered refutation criteria

| Criterion (what refutes) | Observed | Verdict |
|---|---|---|
| `seed`'s conflict share is not above `aglen`'s and `family`'s beyond the bootstrap interval | `seed` − `aglen` +0.118 [+0.099, +0.137]; `seed` − `family` +0.118 [+0.099, +0.137] | not met (explanation stands) |
| `rounds` or `active` have a conflict share as high as `seed`'s | `seed` − `rounds` -0.114 [-0.137, -0.089]; `seed` − `active` -0.037 [-0.060, -0.015] | **met (explanation refuted)** |
| the rank order by conflict share does not put the stream with the most forgetting first | most forgetting: `seed`; highest conflict share: `rounds` | **met (explanation refuted)** |

**This version alone: the explanation is refuted** (2 of 3 refutation criteria met; 2 of 4 parts of the prediction held).
