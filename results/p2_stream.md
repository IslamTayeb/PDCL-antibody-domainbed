# P2: the stream `active`

Written by `python -m domainbed.scripts.p2_analysis` from `domainbed/active_stream.txt`, the dataset and `results/p2_scoring.json`.

## S1. Rounds

| Round | Examples | Binder rate | Change from the round before | Distinct antigens (of 172) | Distinct seed antibodies (of 943) | Binder rate expected from its antigen mix | HIV-1 share | Mean edit distance to seed |
|---|---|---|---|---|---|---|---|---|
| 0 | 2652 | 0.536 |  | 169 | 775 | 0.530 | 0.158 | 40.5 |
| 1 | 2652 | 0.754 | +0.218 | 60 | 345 | 0.760 | 0.254 | 35.9 |
| 2 | 2651 | 0.515 | -0.238 | 113 | 518 | 0.498 | 0.124 | 41.4 |
| 3 | 2651 | 0.290 | -0.225 | 114 | 514 | 0.307 | 0.137 | 41.3 |

All examples: 10606, binder rate 0.524. Swing (highest minus lowest round binder rate): **0.464**. Rate from round 1 to round 3: 0.754 → 0.515 → 0.290. Pattern: neither: one rise, then a monotone fall. "Expected from its antigen mix" is the mean over the round's examples of their antigen's binder rate in the whole dataset.

## S2. Where each round's examples come from (share of the original design rounds)

| Round | env0 (binder rate 0.49) | env1 (binder rate 0.59) | env2 (binder rate 0.39) | env3 (binder rate 0.53) |
|---|---|---|---|---|
| 0 | 0.117 | 0.360 | 0.171 | 0.352 |
| 1 | 0.132 | 0.416 | 0.108 | 0.343 |
| 2 | 0.116 | 0.389 | 0.151 | 0.344 |
| 3 | 0.126 | 0.295 | 0.228 | 0.352 |

## S3. Shared antigens

| Rounds a, b | Shared (count) | Shared / in either | Examples of b on a shared one | Examples of a on a shared one |
|---|---|---|---|---|
| 0, 1 | 58 | 0.339 | 0.999 | 0.465 |
| 0, 2 | 110 | 0.640 | 0.993 | 0.702 |
| 0, 3 | 111 | 0.645 | 0.998 | 0.691 |
| 1, 2 | 36 | 0.263 | 0.290 | 0.554 |
| 1, 3 | 17 | 0.108 | 0.091 | 0.249 |
| 2, 3 | 80 | 0.544 | 0.553 | 0.845 |

In all four rounds: 15 of 172. Examples of rounds 1, 2, 3 whose antigen occurs in an earlier round: 0.999, 0.998, 1.000.

## S4. Shared seed antibodies (heavy and light seed)

| Rounds a, b | Shared (count) | Shared / in either | Examples of b on a shared one | Examples of a on a shared one |
|---|---|---|---|---|
| 0, 1 | 297 | 0.361 | 0.951 | 0.440 |
| 0, 2 | 444 | 0.523 | 0.931 | 0.609 |
| 0, 3 | 433 | 0.506 | 0.901 | 0.587 |
| 1, 2 | 153 | 0.215 | 0.234 | 0.374 |
| 1, 3 | 69 | 0.087 | 0.074 | 0.143 |
| 2, 3 | 284 | 0.380 | 0.476 | 0.678 |

In all four rounds: 56 of 943. Examples of rounds 1, 2, 3 whose seed antibody occurs in an earlier round: 0.951, 0.942, 0.922.

## S5. The scoring models (from results/p2_scoring.json)

| Chooses round | Trained on rounds | Steps | Validation accuracy on its training rounds | Pool size | Pool binder rate | Accuracy on the pool | AUC on the pool | Pool share predicted binder | Binder rate of the chosen quarter | Binder rate of what is left |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 1000 | 69.1 | 7954 | 0.520 | 67.2 | 0.738 | 0.481 | 0.754 | 0.403 |
| 2 | 0, 1 | 2000 | 74.0 | 5302 | 0.403 | 62.3 | 0.662 | 0.187 | 0.515 | 0.290 |
