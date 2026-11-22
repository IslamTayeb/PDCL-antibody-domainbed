# S3. Robustness of the seed-antibody stream (`seed:rev`, `seed:random`)

Design, prediction and refutation criterion: `findings.md`, section 0g, item S3, followed
without change. Sections 1 and 2 of this file were written and committed **after the two
variants were built and measured and before any method was run on them**. Results follow
from section 3 on.

Every number is recomputed by `python -m domainbed.scripts.s3_analysis`
(`results/s3_stream.md`, `results/s3_tables.md`, `results/s3_runs.csv`). "a ± b" is mean ±
standard error over ten seeds; differences are paired by seed; real = beyond two standard
errors.

## 1. The two variants, measured before any run

Both are in `domainbed/streams.py`, use no labels and keep whole seed antibodies (the pair
of heavy and light seed chain, 943 of them) together.

- `seed:rev`: the four tasks of `seed` in the reverse order.
- `seed:random`: the 943 seed antibodies are put in a random order (assignment seed 0,
  fixed for every run) and the list is cut where the running count of examples passes the
  cumulative task sizes of `seed` (a seed antibody goes to the task its middle example
  falls in, the rule of `group_tasks`). Whole groups cannot hit the sizes exactly: the
  tasks have 2,634, 2,678, 2,639 and 2,655 examples against 2,642, 2,670, 2,639 and 2,655
  on `seed`.

`python -m domainbed.scripts.s3_analysis --stream` (full tables: `results/s3_stream.md`).

| Stream | Examples per task | Binder rate of tasks 0 to 3 | Swing | Antigen seen earlier (tasks 1, 2, 3) | Family seen earlier | Antigen occurs later (mean share of tasks 0 to 2) | Binder-rate gap on those antigens |
|---|---|---|---|---|---|---|---|
| `seed` (original) | 2642, 2670, 2639, 2655 | 0.529, 0.546, 0.452, 0.567 | 0.115 | 0.03, 0.15, 0.30 | 0.43, 0.46, 0.62 | 0.36 | 0.354 |
| `seed:rev` | 2655, 2639, 2670, 2642 | 0.567, 0.452, 0.546, 0.529 | 0.115 | 0.33, 0.41, 0.34 | 0.48, 0.77, 0.52 | 0.16 | 0.363 |
| `seed:random` | 2634, 2678, 2639, 2655 | 0.537, 0.507, 0.528, 0.523 | 0.029 | 0.70, 0.87, 0.98 | 0.80, 0.89, 1.00 | 0.88 | 0.266 |

"Antigen seen earlier": share of a later task's examples whose antigen occurs in an
earlier task. "Antigen occurs later": share of the examples of a task whose antigen occurs
in a later task, and over those the mean absolute difference between the antigen's binder
rate in the task and in the later tasks (the quantity of `findings_a7.md`, section 7).

Shares of antigens shared between each pair of tasks (number of shared antigens; share of
the earlier task's examples on them / share of the later task's examples on them):

| Stream | Tasks 0, 1 | Tasks 0, 2 | Tasks 0, 3 | Tasks 1, 2 | Tasks 1, 3 | Tasks 2, 3 |
|---|---|---|---|---|---|---|
| `seed` | 5; 0.161 / 0.031 | 9; 0.183 / 0.038 | 3; 0.027 / 0.005 | 9; 0.203 / 0.115 | 26; 0.239 / 0.193 | 26; 0.330 / 0.125 |
| `seed:rev` | 26; 0.125 / 0.330 | 26; 0.193 / 0.239 | 3; 0.005 / 0.027 | 9; 0.115 / 0.203 | 9; 0.038 / 0.183 | 5; 0.031 / 0.161 |
| `seed:random` | 76; 0.678 / 0.699 | 78; 0.752 / 0.644 | 76; 0.689 / 0.706 | 81; 0.751 / 0.703 | 86; 0.800 / 0.753 | 85; 0.769 / 0.786 |

What the measurement shows, before any run:

- `seed:rev` has the swing of `seed` (0.115) by construction. Reversal changes which way
  the antigens recur: on `seed` 36% of an earlier task's examples sit on an antigen that
  comes back later, on `seed:rev` 16% (the two late tasks of `seed`, which share 26
  antigens, now come first).
- `seed:random` has almost no swing (0.029) and the tasks are alike in everything the
  metadata holds (design rounds, HIV-1 share, number of antigens). Nearly every antigen is
  in every task: 88% of an earlier task's examples sit on an antigen that comes back, with
  a binder-rate gap of 0.27 on it. No seed antibody is shared, as in `seed`.

## 2. The registered prediction (section 0g, unchanged) and how it is scored

*The forgetting comes from the grouping: fine-tuning forgets at least 6 points in both
variants and ends at least 3 points below joint training; ER and PDCL gain less than 1
point over fine-tuning in both. Refuted for a variant if fine-tuning forgets less than 4
points there.*

Scored per variant on the means over ten seeds: four parts (forgetting ≥ 6; joint −
fine-tuning ≥ 3; ER − fine-tuning < 1; PDCL − fine-tuning < 1); the prediction holds for a
variant only if all four do; the grouping explanation is refuted for a variant if
fine-tuning forgets less than 4 points. Runs: `ERM`, `Finetune`, `ER`, `PDCL_RS`, memory
200 (default pool 1,000), seeds 0 to 9, 4,000 steps (1,000 per task), GPU 6, one process;
spec `results/s3_sweeps.json`. The numbers of the original `seed` are those of A7
(`results/a7_runs.csv`, same settings).

The prediction was registered before the table of section 1 existed. Having seen the
table I note, without changing the prediction, that `seed:random` is the harder case for
it: its tasks are statistically alike, so if forgetting there is as large as on `seed`, it
is a property of keeping seed antibodies whole and not of the order in which they arrive.

## 3. Results

80 runs (two variants, four methods, seeds 0 to 9, 4,000 steps, memory 200), GPU 6, one
process, all made after sections 1 and 2 were committed. All tables:
`results/s3_tables.md`; runs: `results/s3_runs.csv`; raw logs: `results/runs_s3.tar.xz`;
spec: `results/s3_sweeps.json`. The column `seed` is A7 (`results/a7_runs.csv`).

### Main table (final accuracy, %, and paired differences in points)

| | `seed` (swing 0.115), A7 | `seed:rev` (swing 0.115) | `seed:random` (swing 0.029) |
|---|---|---|---|
| Joint (ERM) | 69.62 ± 0.46 | 69.96 ± 0.37 | 69.54 ± 0.23 |
| Fine-tuning | 64.90 ± 0.38 | 65.85 ± 0.33 | 64.67 ± 0.40 |
| ER | 65.65 ± 0.36 | 65.70 ± 0.29 | 65.72 ± 0.20 |
| PDCL | 65.49 ± 0.39 | 66.67 ± 0.29 | 65.21 ± 0.45 |
| **Fine-tuning forgets** | 9.79 ± 0.53 | **8.55 ± 0.18** | **14.73 ± 0.50** |
| Joint − fine-tuning | **+4.72 ± 0.54** | **+4.11 ± 0.22** | **+4.88 ± 0.42** |
| ER − fine-tuning | +0.75 ± 0.48 (null) | −0.15 ± 0.35 (null) | **+1.05 ± 0.37** |
| PDCL − fine-tuning | **+0.59 ± 0.21** | **+0.82 ± 0.34** | **+0.54 ± 0.23** |
| PDCL − ER | −0.16 ± 0.55 (null) | **+0.96 ± 0.29** | −0.51 ± 0.34 (null) |
| ER − fine-tuning, forgetting | **−2.75 ± 0.64** | **−0.95 ± 0.42** | **−4.34 ± 0.49** |
| ER − fine-tuning, learned accuracy | **−1.37 ± 0.18** | **−0.86 ± 0.24** | **−2.20 ± 0.20** |
| ER − fine-tuning, last task | **−1.90 ± 0.71** | −0.87 ± 0.60 (null) | **−3.37 ± 0.64** |
| PDCL − fine-tuning, forgetting | **−0.87 ± 0.32** | **−1.24 ± 0.43** | **−1.27 ± 0.22** |
| PDCL − fine-tuning, learned accuracy | −0.08 ± 0.10 (null) | −0.11 ± 0.10 (null) | **−0.41 ± 0.16** |
| PDCL's largest mean dual after a phase | 0.0105 | 0.0101 | 0.0586 |

Fine-tuning's forgetting per task (0, 1, 2): `seed` 6.3, 11.6, 11.4; `seed:rev` 12.1, 6.1,
7.5; `seed:random` 17.4, 14.6, 12.2. Fine-tuning's learned accuracy (each task at the end
of its own phase): `seed:rev` 72.3%, `seed:random` 75.7%, against 70.0% and 69.5% for joint
training at the end.

### The registered prediction, per variant

| Variant | Part | Observed | Outcome |
|---|---|---|---|
| `seed:rev` | fine-tuning forgets at least 6 points | 8.55 ± 0.18 | held |
| | fine-tuning ends at least 3 points below joint training | +4.11 ± 0.22 | held |
| | ER gains less than 1 point over fine-tuning | −0.15 ± 0.35 | held |
| | PDCL gains less than 1 point over fine-tuning | +0.82 ± 0.34 | held |
| | **the prediction as a whole** | 4 of 4 parts | **held** |
| | refutation: fine-tuning forgets less than 4 points | 8.55 ± 0.18 | not refuted |
| `seed:random` | fine-tuning forgets at least 6 points | 14.73 ± 0.50 | held |
| | fine-tuning ends at least 3 points below joint training | +4.88 ± 0.42 | held |
| | ER gains less than 1 point over fine-tuning | +1.05 ± 0.37 | **failed** |
| | PDCL gains less than 1 point over fine-tuning | +0.54 ± 0.23 | held |
| | **the prediction as a whole** | 3 of 4 parts | **failed** |
| | refutation: fine-tuning forgets less than 4 points | 14.73 ± 0.50 | not refuted |

Plainly: **the prediction held on `seed:rev` and failed on `seed:random`**, on one part:
ER gains 1.05 ± 0.37 points over fine-tuning there, a real gain and just above the
registered bound of 1 point (the bound lies inside one standard error of the mean, so
"about 1 point" is all the data say). The refutation criterion is met for neither variant:
fine-tuning forgets 8.6 and 14.7 points, well above 4.

## 4. What the two variants show

- **The forgetting comes from the grouping, not from the order.** Reversing the tasks
  leaves it where it was (8.55 ± 0.18 against 9.79 ± 0.53, 4.1 against 4.7 points below
  joint training). Dealing the seed antibodies at random makes it *larger*: 14.73 ± 0.50
  points with a swing of 0.029 and tasks that are alike in every column of the metadata.
  This is the largest forgetting of any label-free stream of the study, on the stream with
  the smallest swing.
- **The gap to joint training does not grow with it**: 4.7, 4.1 and 4.9 points. On
  `seed:random` fine-tuning forgets more because it first learns more: each task reaches
  75.7% at the end of its phase (72.3% on `seed:rev`), far above what joint training
  reaches on any task (66 to 72%), and then falls back to 59 to 65%. What is lost is
  mostly accuracy that was specific to the task's own seed antibodies; the final accuracy
  of fine-tuning is within about a point on all three streams (64.7 to 65.9%).
- **Memory of 200 repairs little in every variant.** PDCL − fine-tuning is real and small
  on all three (+0.59, +0.82, +0.54; 12%, 20% and 11% of the gap to joint training). ER −
  fine-tuning is a null on `seed` and `seed:rev` and +1.05 ± 0.37 on `seed:random` (22% of
  the gap). ER's pattern is the one of A7 in all three: it forgets less (−2.75, −0.95,
  −4.34) and learns less (−1.37, −0.86, −2.20), and on `seed:random`, where almost every
  antigen recurs and there is the most to forget, the first outweighs the second by one
  point.
- **PDCL against ER changes sign with the variant**: +0.96 ± 0.29 on `seed:rev` (real),
  −0.16 ± 0.55 on `seed`, −0.51 ± 0.34 on `seed:random` (both nulls). PDCL's dual
  variables stay small (largest task mean 0.010 on `seed:rev`, 0.059 on `seed:random`), so
  it acts as replay at a weight of 0.01 to 0.06: on `seed:rev` that avoids ER's lost
  learning, on `seed:random` it leaves most of ER's cut in forgetting unused.
- For S1's question: `seed:random` has the most recurring antigens (88% of an earlier
  task's examples sit on an antigen that comes back) and the most forgetting, `seed:rev`
  the fewest (16%) and the least; three streams are not a test, and S1 (`findings_s1.md`)
  shows that close later neighbours with the opposite label do not order the natural
  streams.

## 5. Limits

- One random assignment (seed 0) and one reversed order; other draws of `seed:random`
  were not run.
- Memory 200, ER at its default weight 1, 1,000 steps per task only. "Repairs little" is
  a statement about these settings; larger memories and tuned weights are S2.
- The `seed` column is A7's runs (same settings, GPU 5), not rerun here.
- The failed part on `seed:random` rests on a mean 0.05 above its bound with a standard
  error of 0.37.
- Section 4's reading (forgetting of seed-antibody-specific accuracy) is post hoc.

## Five-line summary

1. `seed:rev` keeps the swing of `seed` (0.115) and has fewer recurring antigens (16% against 36%); `seed:random` has almost no swing (0.029), tasks alike in all metadata, and nearly every antigen in every task (88% recur).
2. Fine-tuning forgets 8.55 ± 0.18 points on `seed:rev` and 14.73 ± 0.50 on `seed:random` (9.79 on `seed`) and ends 4.11 ± 0.22 and 4.88 ± 0.42 below joint training (4.72): the forgetting comes from keeping seed antibodies whole, not from their order, and the refutation criterion (less than 4 points) is met for neither variant.
3. The registered prediction held in full on `seed:rev` (ER −0.15 ± 0.35, PDCL +0.82 ± 0.34 over fine-tuning) and failed on `seed:random` on one of four parts: ER gains +1.05 ± 0.37, real and just above the 1-point bound; PDCL gains +0.54 ± 0.23.
4. In no variant does a memory of 200 close more than about a fifth of the gap to joint training; ER forgets less but learns less everywhere, and PDCL stays replay at a weight of 0.01 to 0.06 (PDCL − ER: +0.96 ± 0.29 on `seed:rev`, nulls elsewhere).
5. The random variant forgets most because fine-tuning learns each task's own seed antibodies best there (75.7% at the end of a phase against 69.5% for joint training) and loses that afterwards; final accuracy of fine-tuning is within about a point on all three streams (64.7 to 65.9%).
