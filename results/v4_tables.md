# V4 tables (written by domainbed/scripts/v4_analysis.py)

Final accuracy (%), seeds 0–4, mean ± SE. Difference = reference − batched, paired by seed.

| stream | method | reference | batched | paired difference | within 2 SE | below 0.5 | agrees |
|---|---|---|---|---|---|---|---|
| aglen | Finetune | 67.88 ± 0.21 | 68.21 ± 0.33 | -0.33 ± 0.25 | yes | yes | yes |
| aglen | ER | 66.06 ± 0.46 | 65.31 ± 0.27 | +0.75 ± 0.73 | yes | no | yes |
| aglen | PDCL_RS | 68.34 ± 0.35 | 68.43 ± 0.23 | -0.09 ± 0.38 | yes | yes | yes |
| skew0.9 | Finetune | 57.22 ± 1.01 | 57.03 ± 0.94 | +0.20 ± 0.27 | yes | yes | yes |
| skew0.9 | ER | 63.77 ± 0.50 | 62.74 ± 0.76 | +1.03 ± 0.58 | yes | no | yes |
| skew0.9 | PDCL_RS | 61.81 ± 0.60 | 61.29 ± 1.03 | +0.52 ± 0.65 | yes | no | yes |

Headline differences (paired by seed, mean ± SE; class = sign if beyond 2 SE, else null).

| stream | difference | registered | reference | class | batched (same 5 seeds) | class | same class | reference matches registered |
|---|---|---|---|---|---|---|---|---|
| aglen | ER − Finetune | negative | -1.82 ± 0.52 | negative | -2.90 ± 0.44 | negative | yes | yes |
| aglen | PDCL_RS − Finetune | null | +0.46 ± 0.20 | positive | +0.22 ± 0.23 | null | NO | NO |
| skew0.9 | ER − Finetune | positive | +6.55 ± 0.52 | positive | +5.71 ± 0.78 | positive | yes | yes |
| skew0.9 | PDCL_RS − Finetune | positive | +4.59 ± 0.60 | positive | +4.26 ± 0.32 | positive | yes | yes |
| skew0.9 | ER − PDCL_RS | positive | +1.96 ± 0.31 | positive | +1.45 ± 0.66 | positive | yes | yes |

Per-seed final accuracy (%).

| stream | method | trainer | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|---|---|
| aglen | Finetune | reference | 67.44 | 68.65 | 67.68 | 67.87 | 67.77 |
| aglen | Finetune | batched | 68.44 | 69.21 | 67.83 | 68.34 | 67.25 |
| aglen | ER | reference | 66.72 | 65.89 | 64.37 | 66.31 | 67.01 |
| aglen | ER | batched | 64.84 | 65.33 | 66.35 | 65.11 | 64.92 |
| aglen | PDCL_RS | reference | 68.10 | 69.68 | 68.29 | 67.77 | 67.87 |
| aglen | PDCL_RS | batched | 68.57 | 68.60 | 68.35 | 69.00 | 67.63 |
| skew0.9 | Finetune | reference | 60.41 | 58.24 | 55.93 | 57.04 | 54.51 |
| skew0.9 | Finetune | batched | 59.45 | 58.05 | 55.89 | 57.73 | 54.01 |
| skew0.9 | ER | reference | 65.08 | 64.59 | 63.03 | 63.84 | 62.30 |
| skew0.9 | ER | batched | 65.13 | 63.12 | 63.27 | 60.90 | 61.28 |
| skew0.9 | PDCL_RS | reference | 63.18 | 62.07 | 60.46 | 62.98 | 60.37 |
| skew0.9 | PDCL_RS | batched | 64.62 | 61.54 | 60.71 | 61.40 | 58.16 |

All six cells agree: True. Headline classes equal under both trainers: False. Reference classes equal the registered ones: False.

## Diagnostics (not part of the registered criteria)

Trainer effect on each headline difference: (a − b under reference) − (a − b under batched), paired by seed.

| stream | difference | reference − batched | beyond 2 SE |
|---|---|---|---|
| aglen | ER − Finetune | +1.08 ± 0.78 | no |
| aglen | PDCL_RS − Finetune | +0.24 ± 0.41 | no |
| skew0.9 | ER − Finetune | +0.83 ± 0.80 | no |
| skew0.9 | PDCL_RS − Finetune | +0.32 ± 0.82 | no |
| skew0.9 | ER − PDCL_RS | +0.51 ± 0.49 | no |

All 30 pairs pooled: reference − batched = +0.35 ± 0.21; SD of the difference of one pair of runs = 1.15 points.

Largest gap between the two trainers over the five seeds at a checkpoint: accuracy over the eight train/validation parts (points) / mean validation loss.

| stream | method | step 0 | step 250 | step 500 | step 1000 | step 2000 | step 3999 |
|---|---|---|---|---|---|---|---|
| aglen | Finetune | 0.05 / 0.0000 | 0.77 / 0.0002 | 2.26 / 0.0008 | 2.07 / 0.0023 | 2.07 / 0.0045 | 3.95 / 0.0074 |
| aglen | ER | 0.05 / 0.0000 | 0.77 / 0.0002 | 2.26 / 0.0008 | 1.50 / 0.0027 | 4.32 / 0.0289 | 4.25 / 0.0832 |
| aglen | PDCL_RS | 0.05 / 0.0000 | 0.77 / 0.0002 | 2.26 / 0.0008 | 2.07 / 0.0023 | 1.45 / 0.0047 | 3.38 / 0.0141 |
| skew0.9 | Finetune | 0.00 / 0.0000 | 0.00 / 0.0004 | 0.00 / 0.0008 | 0.18 / 0.0009 | 0.64 / 0.0050 | 2.36 / 0.0140 |
| skew0.9 | ER | 0.00 / 0.0000 | 0.00 / 0.0004 | 0.00 / 0.0008 | 0.10 / 0.0046 | 8.63 / 0.0868 | 5.64 / 0.0943 |
| skew0.9 | PDCL_RS | 0.00 / 0.0000 | 0.00 / 0.0004 | 0.00 / 0.0008 | 0.18 / 0.0009 | 13.14 / 0.0844 | 4.91 / 0.1203 |

Follow-up (not registered): PDCL_RS − Finetune on aglen with five more seeds.

| seeds | reference | class | batched | class | reference − batched |
|---|---|---|---|---|---|
| 0–4 | +0.46 ± 0.20 | positive | +0.22 ± 0.23 | null | +0.24 ± 0.41 |
| 5–9 | +0.47 ± 0.25 | null | +0.25 ± 0.24 | null | +0.21 ± 0.37 |
| 0–9 | +0.46 ± 0.15 | positive | +0.24 ± 0.15 | null | +0.23 ± 0.26 |
