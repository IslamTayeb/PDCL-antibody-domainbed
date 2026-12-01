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

## 5. Results

100 runs (two streams, five methods, seeds 0 to 9, 4,000 steps, memory 200), GPU 5, one
process. All tables: `results/a7_tables.md`; runs: `results/a7_runs.csv`; raw logs:
`results/runs_a7.tar.xz`; spec: `results/a7_sweeps.json`.

### Main table (final accuracy, %, and paired differences in points)

| | `seed` (swing 0.115) | `family` (swing 0.099) |
|---|---|---|
| Joint (ERM) | 69.62 ± 0.46 | 69.79 ± 0.18 |
| Fine-tuning | 64.90 ± 0.38 | 67.95 ± 0.30 |
| Fine-tuning, balanced loss | 65.12 ± 0.44 | 67.12 ± 0.36 |
| ER | 65.65 ± 0.36 | 66.01 ± 0.32 |
| PDCL | 65.49 ± 0.39 | 67.88 ± 0.35 |
| **Fine-tuning forgets** | **9.79 ± 0.53** | 2.98 ± 0.42 |
| Joint − fine-tuning | **+4.72 ± 0.54** | **+1.84 ± 0.41** |
| ER − fine-tuning | +0.75 ± 0.48 (null) | **−1.95 ± 0.45** |
| PDCL − fine-tuning | **+0.59 ± 0.21** | −0.08 ± 0.16 (null) |
| Balanced − fine-tuning | +0.22 ± 0.34 (null) | **−0.83 ± 0.35** |
| PDCL − ER | −0.16 ± 0.55 (null) | **+1.87 ± 0.44** |
| ER − fine-tuning, forgetting | **−2.75 ± 0.64** | +1.20 ± 0.62 (null) |
| ER − fine-tuning, learned accuracy | **−1.37 ± 0.18** | **−0.90 ± 0.27** |
| PDCL − fine-tuning, forgetting | **−0.87 ± 0.32** | +0.03 ± 0.22 (null) |
| PDCL's largest mean dual after a phase | 0.0105 | 0.0034 |

### `family` behaves as registered: it is `aglen` again

All eight predictions held. Fine-tuning forgets 3.0 points, ER ends 1.95 points below
fine-tuning (on `aglen` 2.5), PDCL sits on fine-tuning (−0.08 ± 0.16) with dual variables
near zero, and the balanced loss costs 0.8 points. Joint training is 1.8 points above
fine-tuning. There is little to forget and the memory of 200 only hurts.

### `seed` does not: it forgets 10 points at a swing of 0.115

Five of the eight predictions failed, including both halves of the rule of section 0f.

- **Fine-tuning forgets 9.79 ± 0.53 points** (registered: 2 to 5), task by task 6.3, 11.6
  and 11.4, and ends **4.72 ± 0.54 points below joint training** (registered: 1.5 to 3.5).
  On the gradual dial this much forgetting belongs to a swing of about 0.4
  (`drift:0.4`: 9.5 points); on the alternating dial to 0.4 (`skew:0.7`: 10.2). The swing
  here is 0.115.
- **ER is not below fine-tuning**: +0.75 ± 0.48, a null (registered: −2.5 to −0.5). It
  forgets 2.75 ± 0.64 points less but learns 1.37 ± 0.18 points less, and its last task
  ends 1.90 ± 0.71 points lower; the two cancel.
- **PDCL is above fine-tuning**: +0.59 ± 0.21, real but small (registered: a null within
  ±0.5). It forgets 0.87 ± 0.32 points less and loses nothing on the last task. Its dual
  variables stay near zero (largest task mean 0.0105), so this is replay at a weight of
  about 0.01, as in every earlier experiment. PDCL − ER is a null (−0.16 ± 0.55).
- **The balanced loss does nothing** (+0.22 ± 0.34), as registered: there is no shift in
  the binder rate for it to correct.

So neither reading registered in section 4 placed this stream. The swing rule said
"`aglen`"; my reading of P2 (new inputs, hence `aglen`-like) said the same; both were
wrong about the forgetting and about ER.

### A7.7: does any natural grouping produce forgetting that a memory method repairs?

**No, as registered, but for a reason I did not expect on `seed`.** `family` (and before
it `aglen`, `target`, `rounds`, `active`) produces little forgetting, and a memory of 200
does not help or hurts. `seed` does produce forgetting, 9.8 points and a gap of 4.7 points
to joint training, the largest of any label-free stream of this study; but the memory
methods repair almost none of it: ER +0.75 ± 0.48 (a null), PDCL +0.59 ± 0.21 (real,
about one eighth of the gap to joint training). The registered bar (a real gain of at
least 1 point) is not reached by either. Plainly: **a natural grouping that forgets
exists; a memory of 200 used by ER or PDCL does not repair it.** Whether a larger memory
or a tuned replay weight would is not tested here.

## 6. Every prediction and its outcome

| Registered | Prediction | `seed` | `family` |
|---|---|---|---|
| 0f | Swing below 0.40, so ER below fine-tuning | **failed**: +0.75 ± 0.48 (null) | held: −1.95 ± 0.45 |
| 0f | and PDCL at fine-tuning | **failed**: +0.59 ± 0.21 (real) | held: −0.08 ± 0.16 |
| A7.1 | Fine-tuning forgets 2 to 5 / 2.5 to 6 points | **failed**: 9.79 ± 0.53 | held: 2.98 ± 0.42 |
| A7.2 | ER − fine-tuning negative and real, −2.5 to −0.5 / −3 to −1 | **failed**: +0.75 ± 0.48 | held: −1.95 ± 0.45 |
| A7.3 | PDCL − fine-tuning a null within ±0.5 | **failed**: +0.59 ± 0.21 | held: −0.08 ± 0.16 |
| A7.4 | Balanced − fine-tuning not a real gain, −1.5 to +0.3 | held: +0.22 ± 0.34 | held: −0.83 ± 0.35 |
| A7.5 | Joint − fine-tuning real, +1.5 to +3.5 | **failed**: +4.72 ± 0.54 | held: +1.84 ± 0.41 |
| A7.6 | PDCL's mean duals below 0.1 | held: 0.0105 | held: 0.0034 |
| A7.7 | No natural grouping produces forgetting that a memory method repairs | held as worded (no real gain of 1 point), but `seed` does forget 9.8 points | held |

Count: 11 of 17 held; all six failures are on `seed`.

## 7. Why `seed` forgets (not registered; looked at after the results)

Tables X1 to X3 of `results/a7_tables.md`. These are descriptions after the fact, not
tests.

- **The label lives at the seed antibody.** The share of the label variance that lies
  between groups is 2% for design rounds, 18% for antigen families, 24% for antigens and
  **60% for seed antibodies**; the majority label of an example's seed antibody (the
  example left out) is right 83.2% of the time, that of its antigen 68.9%. A task of
  `seed` is therefore learned as "which of these seed antibodies bind", knowledge that is
  specific to its own seed antibodies: accuracy on a task rises to 74% at the end of its
  phase, above the 68 to 72% joint training reaches on the tasks of `seed`, and tasks not yet seen stay at chance (45 to
  54%) in both streams, so nothing transfers forward in either.
- **In `seed` the same antigens come back with other labels.** 36% of the examples of a
  task sit on an antigen that occurs again in a later task, 59% on a family that does; on
  those the binder rate of the antigen differs by 0.35 between the task and the later ones
  (family: 0.28), because another set of seed antibodies is paired with it. In `family`
  nothing comes back at all, and in `rounds` everything comes back but with the same seed
  antibodies and a gap of 0.16. So `seed` has a label conflict that the task-level binder
  rate does not show: it is local, per antigen, and averages out over a task (swing
  0.115).
- This is the third way a stream of this data can be placed wrongly by the swing. P2:
  large swing, little forgetting, because the first task covered the inputs. `seed`: small
  swing, much forgetting, because inputs recur with conflicting labels. The quantity that
  would cover both is the one A4 defines for continuous labels (label difference within
  groups of similar inputs), not the swing; it was not registered for A7 and is offered
  here as a hypothesis only.
- **Why replay does not repair it** is not settled by these runs. What they show: ER cuts
  forgetting by 2.75 points and pays 1.37 in learned accuracy plus 1.9 on the last task;
  PDCL's constraints are met on the stored examples (replay loss below ε on all three
  tasks), so its dual variables stay at about 0.005 and it acts as replay at a weight near
  0.01. That is the memorised-memory pattern of R1 and F1, now on a stream with real
  forgetting to repair.

## 8. Limits

- Two streams, one memory size (200), one replay weight for ER; no weight sweep, no larger
  memory, no split-seed best weight. "Not repaired" is a statement about these settings.
- `family` is a sequence clustering of my own (4-mers, 30%), not a curated family label;
  the metadata has none. There is no design-method column, so `method` was not run.
- Within a design round the order of seed antibodies and families is alphabetical, which
  is label-free but arbitrary; another tie-break would give other tasks. One ordering was
  run.
- A seed antibody is the pair of heavy and light seed chain; up to 8% of the examples of
  later tasks share a heavy chain with an earlier task, up to 10% a light chain.
- Section 7 is post hoc.
- A sweep was started by mistake seconds before the registration was committed; it was
  killed inside its first batch (joint ERM on `seed`), its output deleted unread, and all
  100 runs were made after the commit.

## Five-line summary

1. The metadata has seed antibodies (943 heavy and light pairs) and antigens (172), a target label with only two values (17% / 83%), and no design-method column; `family` is therefore a sequence clustering (122 families) and `method` was not run.
2. `family` (swing 0.099, nothing shared between tasks) is `aglen` again and all eight predictions held: fine-tuning forgets 3.0 points, ER is 1.95 ± 0.45 below fine-tuning, PDCL equals fine-tuning, balancing costs 0.8.
3. `seed` (swing 0.115) broke the swing rule and my own registration: fine-tuning forgets 9.79 ± 0.53 points and ends 4.72 ± 0.54 below joint training, as much as a swing of 0.4 gives on the dials.
4. The memory methods repair almost none of it at memory 200: ER +0.75 ± 0.48 (null; less forgetting, less learning), PDCL +0.59 ± 0.21 (real, an eighth of the gap, duals near zero), balanced loss +0.22 ± 0.34 (null).
5. So a natural grouping that forgets exists, but none whose forgetting a memory method repairs; post hoc, `seed` forgets because 60% of the label variance sits between seed antibodies and its antigens recur under new seed antibodies with binder rates 0.35 apart, a conflict the task-level swing cannot see.
