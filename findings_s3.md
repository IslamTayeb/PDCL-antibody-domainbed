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
