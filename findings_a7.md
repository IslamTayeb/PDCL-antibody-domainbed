# A7. More natural streams (`seed`, `family`)

Design and the rule under test: `findings.md`, section 0f, item A7, followed without change.
Sections 1 to 4 of this file were written and committed **after the streams were built and
measured and before any method was run on them**. Results follow from section 5 on.

Every number is recomputed by `python -m domainbed.scripts.a7_analysis`
(`results/a7_stream.md`, `results/a7_tables.md`, `results/a7_runs.csv`). "a ± b" is mean ±
standard error over ten seeds; differences are paired by seed; real = beyond two standard
errors.

## 1. What the metadata holds

The data frame (`streams.frame`) has 16 columns: the design round (`env`, four values), a
target label (`target`, two values), the antigen sequence (`ag`, 172 distinct), the
structure it came from (`pdb`, 175), the heavy and the light chain of the seed antibody
(`fv_heavy_aho_seed`, 747 distinct; `fv_light_aho_seed`, 485), the designed chains, the
edit distance to the seed (`edist`), the computed energy change (`ddG`), the label
(`is_binder`, equal to `is_more_stable`) and identifiers.

- **Seed antibody.** No single column; it is the pair of heavy and light seed chain, 943
  distinct pairs, 1 to 51 examples each (median 9). 940 of the 943 are designed against one
  antigen only. A seed antibody first appears in round 0 (349), 1 (497), 2 (38) or 3 (59).
- **Antigen.** 172 sequences; 168 of them first appear in round 0 or 1.
- **Antigen family / target.** The only such column is `target`, with two values: HIV1
  (1,785 examples, 16.8%, 19 antigens) and SARS_CoV_2 (8,821 examples, 83.2%, 153
  antigens). **Too few and too unequal for four tasks**, and the larger label covers plainly
  unrelated proteins (antigens of 55 to 915 residues from about 150 different structures).
  Best label-free grouping available, used instead: **families by antigen sequence**. Two
  antigens are linked when the 4-mers they share are at least 30% of the distinct 4-mers of
  the shorter one (fragments and variants of one protein); a family is a connected group of
  linked antigens (`streams.antigen_families`). Unrelated antigens share almost no 4-mers
  (the median pair shares none), so the result changes little with the two constants: 118 to
  128 families for k = 4 or 5 and thresholds 0.2 to 0.5. At k = 4 and 0.3 there are **122
  families**, 24 with more than one antigen; the largest has 18 antigens and 1,492 examples
  (the HIV-1 envelope family, 94% labelled HIV1), the next 418, 390, 320.
- **Design method.** **No such column exists** (nothing names a generator, a sampler or a
  model; `edist` is a property of a design, not a method). No `method` stream is built.

## 2. How the streams are built

Both are in `domainbed/streams.py` and use no labels. Groups are ordered by the first
design round they appear in, ties by name (the seed pair's sequence string; for a family
the alphabetically first of its antigen sequences); the ordered list is cut where the
running count of examples passes each quarter, a group going to the task its middle example
falls in (`streams.group_tasks`, the rule `aglen` already uses).

- `seed`: whole seed antibodies. Because most seed antibodies first appear in rounds 0 and
  1, tasks 0 and 1 hold the seed antibodies of round 0 and the start of round 1's, tasks 2
  and 3 those first seen in round 1 or later; within a round the order is alphabetical,
  i.e. arbitrary with respect to the label.
- `family`: whole antigen families, so no antigen and no seed antibody is shared either.

## 3. The streams, measured before any method was run

`python -m domainbed.scripts.a7_analysis --stream` (also `results/a7_stream.md`).

### `seed`

| Task | Examples | Binder rate | Change | Seed antibodies | Antigens | Families | HIV-1 share | Share from env0 / env1 / env2 / env3 |
|---|---|---|---|---|---|---|---|---|
| 0 | 2642 | 0.529 |  | 191 | 45 | 41 | 0.076 | 0.32 / 0.29 / 0.18 / 0.22 |
| 1 | 2670 | 0.546 | +0.018 | 248 | 56 | 40 | 0.326 | 0.17 / 0.38 / 0.17 / 0.27 |
| 2 | 2639 | 0.452 | -0.094 | 218 | 65 | 60 | 0.030 | 0.00 / 0.41 / 0.16 / 0.43 |
| 3 | 2655 | 0.567 | +0.115 | 286 | 79 | 61 | 0.240 | 0.00 / 0.37 / 0.15 / 0.48 |

Swing **0.115**. The rate alternates in sign (+0.018, −0.094, +0.115) but the first step is
nothing; in substance two flat tasks, a dip and a return.

Share of each later task's examples whose group occurs in an earlier task:

| Group | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| antigen | 0.031 | 0.153 | 0.296 |
| seed antibody (heavy and light seed) | 0.000 | 0.000 | 0.000 |
| antigen family | 0.432 | 0.458 | 0.620 |
| heavy seed chain | 0.000 | 0.082 | 0.032 |
| light seed chain | 0.025 | 0.067 | 0.097 |

### `family`

| Task | Examples | Binder rate | Change | Seed antibodies | Antigens | Families | HIV-1 share | Share from env0 / env1 / env2 / env3 |
|---|---|---|---|---|---|---|---|---|
| 0 | 2642 | 0.584 |  | 284 | 33 | 9 | 0.530 | 0.14 / 0.40 / 0.17 / 0.29 |
| 1 | 2676 | 0.499 | -0.084 | 204 | 45 | 30 | 0.098 | 0.23 / 0.33 / 0.16 / 0.29 |
| 2 | 2641 | 0.484 | -0.015 | 229 | 46 | 37 | 0.047 | 0.12 / 0.35 / 0.18 / 0.34 |
| 3 | 2647 | 0.529 | +0.044 | 226 | 48 | 46 | 0.000 | 0.00 / 0.38 / 0.15 / 0.47 |

Swing **0.099**. Neither alternation nor drift (−0.084, −0.015, +0.044): one fall after the
first task, then flat. Task 0 is nine large families, more than half of it the HIV-1
envelope family.

Share of each later task's examples whose group occurs in an earlier task: antigen 0, 0, 0;
seed antibody 0, 0, 0; antigen family 0, 0, 0; heavy seed chain 0, 0, 0; light seed chain
0, 0.011, 0.

### Next to the earlier streams

| Stream | Binder rate of tasks 0 to 3 | Swing | Antigen seen earlier (tasks 1, 2, 3) | Seed antibody seen earlier | Family seen earlier |
|---|---|---|---|---|---|
| `seed` | 0.529, 0.546, 0.452, 0.567 | 0.115 | 0.03, 0.15, 0.30 | 0.00, 0.00, 0.00 | 0.43, 0.46, 0.62 |
| `family` | 0.584, 0.499, 0.484, 0.529 | 0.099 | 0.00, 0.00, 0.00 | 0.00, 0.00, 0.00 | 0.00, 0.00, 0.00 |
| `aglen` | 0.517, 0.507, 0.575, 0.495 | 0.080 | 0.00, 0.00, 0.00 | 0.00, 0.00, 0.00 | 0.00, 0.63, 0.11 |
| `rounds` | 0.488, 0.594, 0.391, 0.526 | 0.203 | 0.49, 0.99, 0.99 | 0.39, 0.95, 0.96 | 0.72, 0.99, 0.99 |
| `active` | 0.536, 0.754, 0.515, 0.290 | 0.464 | 1.00, 1.00, 1.00 | 0.95, 0.94, 0.92 | 1.00, 1.00, 1.00 |

## 4. Registration: place on the dial and what each method should do

Written now, with sections 1 to 3 measured and no method yet run on `seed` or `family`.
(A sweep was started by mistake a few seconds before this file was committed; it was
stopped inside its first batch, its output directory deleted unread, and it was restarted
from nothing after the commit.)

**The rule registered in section 0f.** Both swings (0.115 and 0.099) are below 0.40, so the
rule says both streams behave like `aglen`: **ER below fine-tuning, PDCL at fine-tuning**.
I count the rule as held on a stream if ER − fine-tuning is negative beyond two standard
errors and PDCL − fine-tuning is within two standard errors of zero.

**P2's lesson, applied.** P2 showed that the swing does not place a stream by itself: what
matters as well is whether a later task brings inputs the earlier tasks did not cover. Here
the two readings agree. The swing is small, so there is no label conflict to forget by; and
the later tasks are mostly new inputs (`family`: nothing shared at all, a stricter `aglen`;
`seed`: no seed antibody shared and only 3%, 15%, 30% of the examples on an antigen seen
before), which is the situation of `aglen` and `target` (fine-tuning forgets about 3
points, ER loses 2.5 and 1.6 points, PDCL at fine-tuning or slightly above, balancing −1.0
on `aglen`), not that of `rounds` or `active` (inputs shared, ER at fine-tuning). `seed`
shares some antigens and many families, so I expect it to sit between `aglen` and
`rounds`: a smaller loss for ER than on `family`.

**Predictions (final accuracy, ten seeds, paired by seed, memory 200, 4,000 steps):**

| # | Prediction | `seed` | `family` |
|---|---|---|---|
| A7.1 | Fine-tuning forgets (points) | 2 to 5 | 2.5 to 6 |
| A7.2 | ER − fine-tuning: negative and real | −2.5 to −0.5 | −3 to −1 |
| A7.3 | PDCL − fine-tuning: a null, mean within ±0.5 | same | same |
| A7.4 | Balanced fine-tuning − fine-tuning: not a real gain; mean between −1.5 and +0.3 | same | same |
| A7.5 | Joint − fine-tuning: real, +1.5 to +3.5 | same | same |
| A7.6 | PDCL's dual variables stay small: every task's mean dual after its phase below 0.1 | same | same |
| A7.7 | **No natural grouping produces forgetting that a memory method repairs**: on neither stream does fine-tuning forget 6 points or more with ER or PDCL at least 1 point above fine-tuning beyond two standard errors | | |

A range is held only if the sign and significance are as stated and the mean falls in the
range. Nulls are reported as plainly as wins.
