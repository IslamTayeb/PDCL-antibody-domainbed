# M1 and M3: is the forgetting on the seed-antibody streams loss of memorised antibodies?

Registered in `findings.md`, section 0h, before any run. All numbers below are recomputed
from the raw runs by `python -m domainbed.scripts.m1_analysis` (240 runs, archived as
`results/runs_m1.tar.xz`; spec `results/m1_sweeps.json`; full tables
`results/m1_tables.md`; one row per run `results/m1_runs.csv`; mean curves
`results/m1_curves.csv`). Ten seeds; "a ± b" is mean ± standard error; differences are
paired by seed; bold = beyond two standard errors; ratios are ratios of means over seeds
with a 95% bootstrap interval (seeds resampled, 10,000 times).

**Short answer.** The hypothesis is **not supported** by the registered bar. On `seed` it
is **refuted** (narrowly): fine-tuning forgets 5.7 points on antibodies it never trained
on, 0.72 of the 7.9 it forgets on trained antibodies. On `seed:random` the forgetting part
is met (0.28) but the joint − fine-tuning part is not (0.70, bar 0.50): **does not hold,
not refuted**. M3: the hypothesis does **not** explain why `aglen` and `family` forget
less (they memorise as much as `seed` and forget less than half as much); on `target`
neither registered criterion is met.

## What was run

New hparam of `domainbed/scripts/train_batched.py`, `unseen_split` (off by default):

- per run seed, 20% of all 943 seed antibodies (188) are held out of every training split;
  the draw depends only on the run seed, so the same antibodies are held out on every
  stream;
- of a task's other examples, 20% are held out at random (same rule as the usual split);
- each task then has train (`env<k>_in_*`), **validation-seen** (`env<k>_out_*`, held-out
  designs of antibodies that are trained on) and **validation-unseen** (`env<k>_unseen_*`,
  all the task's designs of held-out antibodies).

Logging choice: the existing validation keys (`env<k>_out_acc`, `env<k>_out_loss`,
`agg_val_acc`, `agg_val_loss`, `val_loss_<k>`) are validation-seen, which is what they
measured before (the usual validation split shares seed antibodies with training). New
keys, written only when the option is on: `env<k>_unseen_acc`, `env<k>_unseen_loss`,
`agg_unseen_acc`, `agg_unseen_loss`, and the sizes `env<k>_in_n`, `env<k>_out_n`,
`env<k>_unseen_n`. `agg_test_acc` of a left-out task covers all its examples, as before.

Default runs are unchanged: 26 short runs (ERM, Finetune, ER, PDCL_RS, rounds with and
without a left-out round, `seed` with full memory and with `dual_source: val`; 182
checkpoint records) gave identical values in every field before and after the change
(only `code_hash`, `step_time`, `mem_gb` differ).

Streams `seed`, `seed:random`, `rounds`, `aglen`, `family`, `target`; joint ERM,
fine-tuning, ER at weight 1 with `full_memory`, PDCL_RS at memory 200; 4,000 steps (1,000
per task), checkpoints every 250 steps. Per task on average: 1,703 training examples (64%),
425 validation-seen, 523 validation-unseen; the smallest validation-unseen set of any task
and seed has 212 examples.

One fact about the streams, measured here: `seed`, `seed:random`, `aglen`, `family` and
`target` share no seed antibody between tasks (0 of 943), but on `rounds` 814 of the 943
seed antibodies occur in more than one round, and about 95% of a round's examples have a
seed antibody that comes back in a later round.

## M1 main table

| Stream | Fine-tuning forgets, seen | Fine-tuning forgets, unseen | Seen − unseen (paired) | Ratio unseen / seen [95%] | Joint − fine-tuning, seen | Joint − fine-tuning, unseen | Ratio unseen / seen [95%] | Registered bar |
|---|---|---|---|---|---|---|---|---|
| `seed` | 7.91 ± 0.64 | 5.70 ± 0.96 | +2.21 ± 1.26 | 0.72 [0.49, 1.05] | **+3.70 ± 0.48** | **+2.30 ± 0.64** | 0.62 [0.32, 1.00] | **refuted** |
| `seed:random` | 15.56 ± 0.71 | 4.42 ± 0.98 | **+11.14 ± 1.32** | 0.28 [0.15, 0.40] | **+5.56 ± 0.50** | **+3.88 ± 0.70** | 0.70 [0.49, 0.90] | **does not hold, not refuted** |
| `rounds` | 2.13 ± 0.66 | 3.87 ± 0.93 | -1.74 ± 1.25 | 1.82 [0.86, 4.99] | **+2.49 ± 0.32** | **+3.34 ± 0.71** | 1.34 [0.68, 2.29] | not registered |
| `aglen` | 3.74 ± 0.49 | 2.55 ± 0.61 | +1.19 ± 0.89 | 0.68 [0.34, 1.12] | **+1.75 ± 0.58** | +0.56 ± 0.38 | 0.32 [-0.06, 1.11] | not registered |
| `family` | 3.09 ± 0.41 | 3.40 ± 0.38 | -0.31 ± 0.39 | 1.10 [0.90, 1.43] | **+1.79 ± 0.50** | **+2.16 ± 0.23** | 1.21 [0.79, 2.35] | not registered |
| `target` | 4.84 ± 0.82 | 3.60 ± 0.63 | +1.24 ± 1.04 | 0.74 [0.47, 1.18] | **+2.94 ± 0.70** | **+2.47 ± 0.60** | 0.84 [0.40, 1.68] | not registered |

Final accuracy (%) and the other paired differences (points) on the two registered streams:

| | `seed`, seen | `seed`, unseen | `seed:random`, seen | `seed:random`, unseen |
|---|---|---|---|---|
| Joint (ERM) | 70.59 ± 0.29 | 62.52 ± 0.38 | 70.44 ± 0.29 | 62.07 ± 0.44 |
| Fine-tuning | 66.90 ± 0.54 | 60.21 ± 0.78 | 64.88 ± 0.48 | 58.18 ± 0.90 |
| ER, full memory | 70.38 ± 0.28 | 61.75 ± 0.35 | 70.78 ± 0.22 | 62.55 ± 0.49 |
| PDCL, memory 200 | 67.59 ± 0.41 | 60.92 ± 0.67 | 66.05 ± 0.38 | 58.86 ± 0.91 |
| Forgetting, joint | 0.51 ± 0.40 | 0.23 ± 0.20 | 1.32 ± 0.46 | 0.48 ± 0.41 |
| Forgetting, fine-tuning | 7.91 ± 0.64 | 5.70 ± 0.96 | 15.56 ± 0.71 | 4.42 ± 0.98 |
| Forgetting, ER | 0.87 ± 0.40 | 2.59 ± 0.67 | 3.39 ± 0.47 | 1.26 ± 0.60 |
| Forgetting, PDCL | 6.99 ± 0.56 | 4.57 ± 1.00 | 13.75 ± 0.51 | 4.84 ± 0.99 |
| Joint − fine-tuning | **+3.70 ± 0.48** | **+2.30 ± 0.64** | **+5.56 ± 0.50** | **+3.88 ± 0.70** |
| ER − fine-tuning | **+3.49 ± 0.66** | +1.53 ± 0.83 | **+5.90 ± 0.54** | **+4.36 ± 0.74** |
| PDCL − fine-tuning | **+0.69 ± 0.30** | +0.71 ± 0.39 | **+1.17 ± 0.47** | +0.68 ± 0.42 |

The same table for the other four streams is in `results/m1_tables.md`.

## Verdict against the registered bar

The bar: **holds** if fine-tuning's forgetting on validation-unseen is at most 40% of that
on validation-seen and joint − fine-tuning on validation-unseen is at most half of that on
validation-seen; **refuted** if the forgetting ratio is at least 70%; **undecided** if the
interval spans both bars; it must hold on both streams.

- **`seed`: refuted.** Forgetting ratio 0.72 [0.49, 1.05]. The estimate is just above the
  0.70 bar and the interval reaches below it, but not down to 0.40, so by the registered
  rule this is "refuted" and not "undecided". It is a narrow call: the difference in
  forgetting, seen − unseen, is +2.21 ± 1.26 points, not beyond two standard errors.
  Fine-tuning forgets 5.70 ± 0.96 points on antibodies it never saw, so most of the
  forgetting on this stream is not loss of memorised antibodies. The second part fails
  too: joint − fine-tuning on unseen is 0.62 [0.32, 1.00] of that on seen (bar 0.50).
- **`seed:random`: does not hold, not refuted.** The forgetting part is met: 0.28
  [0.15, 0.40]; fine-tuning forgets 15.56 points on seen and 4.42 on unseen, a difference
  of **+11.14 ± 1.32**. The second part is not: joint − fine-tuning on unseen is **+3.88 ±
  0.70**, 0.70 [0.49, 0.90] of the +5.56 on seen (bar 0.50). So about 11 of the 15.6
  points of forgetting are specific to trained antibodies here, but most of the final
  shortfall against joint training (0.70) is still there on antibodies never trained on.
- **Overall: not supported.** It had to hold on both streams and holds on neither.
- My registered expectation (holds on both; replay's gain on unseen less than half of its
  gain on seen) **failed** on both counts.

What the two streams do show, without changing the verdict: forgetting has two parts. One
is present on unseen antibodies (4.4 to 5.7 points on the two streams, 2.6 to 3.9 on the
other four) and so cannot be memorisation of the validation antibodies. The other is
specific to trained antibodies: +11.1 points on `seed:random`, +2.2 ± 1.3 on `seed` (not
real), and absent or reversed on `rounds` and `family`. The hypothesis describes the
second part, which is large only on `seed:random`.

## Does full-memory replay's gain survive on validation-unseen?

Gain over fine-tuning in final accuracy, points:

| Stream | Method | Gain, seen | Gain, unseen | Seen − unseen (paired) | Ratio unseen / seen [95%] | Outcome |
|---|---|---|---|---|---|---|
| `seed` | ER, full memory | **+3.49 ± 0.66** | +1.53 ± 0.83 | +1.95 ± 1.19 | 0.44 [-0.00, 1.15] | real on seen only |
| `seed` | PDCL, memory 200 | **+0.69 ± 0.30** | +0.71 ± 0.39 | -0.01 ± 0.48 | 1.02 [-0.16, 4.56] | real on seen only |
| `seed:random` | ER, full memory | **+5.90 ± 0.54** | **+4.36 ± 0.74** | **+1.54 ± 0.70** | 0.74 [0.53, 0.97] | survives on unseen |
| `seed:random` | PDCL, memory 200 | **+1.17 ± 0.47** | +0.68 ± 0.42 | +0.49 ± 0.36 | 0.58 [-0.04, 1.18] | real on seen only |
| `rounds` | ER, full memory | **+2.45 ± 0.22** | **+3.68 ± 0.62** | -1.23 ± 0.74 | 1.50 [0.89, 2.13] | survives on unseen |
| `aglen` | ER, full memory | **+1.66 ± 0.59** | +0.65 ± 0.62 | +1.00 ± 0.80 | 0.39 [-0.39, 1.52] | real on seen only |
| `family` | ER, full memory | **+1.13 ± 0.43** | **+1.75 ± 0.22** | -0.62 ± 0.46 | 1.54 [0.87, 4.87] | survives on unseen |
| `target` | ER, full memory | **+2.94 ± 0.58** | **+2.73 ± 0.61** | +0.21 ± 0.83 | 0.93 [0.52, 1.58] | survives on unseen |

- On `seed:random` the gain **survives**: **+4.36 ± 0.74** on unseen, 0.74 of the gain on
  seen; the part confined to seen antibodies is **+1.54 ± 0.70**.
- On `seed` the gain on unseen is +1.53 ± 0.83, positive but **not beyond two standard
  errors**; the gain on seen is real. "Real on seen only" means the unseen gain did not
  reach two standard errors, not that it was shown to be zero (the seen − unseen
  difference, +1.95 ± 1.19, is not real either). ER does cut fine-tuning's forgetting on
  unseen on this stream (**−3.11 ± 1.08**).
- On `rounds`, `family`, `target` the gain survives in full; on `aglen` it is not real on
  unseen.
- PDCL at memory 200 gains at most 1.3 points on seen and nothing real on unseen on any
  stream.

Full-memory replay is therefore not just re-memorising the stored antibodies: on four of
six streams it helps as much, or nearly as much, on antibodies it never stored.

## M3: the streams the hypothesis must also cover

Fine-tuning; own phase = accuracy of each task at the end of its own phase, averaged over
the four tasks. The own-phase gap (validation-seen − validation-unseen) measures how much
is memorised.

| Stream | Train, own phase (%) | Val-seen, own phase (%) | Val-unseen, own phase (%) | Own-phase gap (points) | Forgetting, seen | Forgetting, unseen | Gap / `seed`'s gap [95%] | Forgetting on seen / `seed`'s [95%] | Registered test |
|---|---|---|---|---|---|---|---|---|---|
| `seed` | 81.38 ± 0.26 | 72.83 ± 0.24 | 63.75 ± 0.56 | **+9.08 ± 0.56** | 7.91 ± 0.64 | 5.70 ± 0.96 | 1 | 1 | reference |
| `seed:random` | 84.32 ± 0.27 | 76.55 ± 0.37 | 60.13 ± 0.65 | **+16.42 ± 0.78** | 15.56 ± 0.71 | 4.42 ± 0.98 | 1.81 [1.58, 2.08] | 1.97 [1.65, 2.37] | (forgets more, memorises more) |
| `rounds` | 80.63 ± 0.22 | 70.01 ± 0.34 | 61.89 ± 0.48 | **+8.11 ± 0.68** | 2.13 ± 0.66 | 3.87 ± 0.93 | 0.89 [0.81, 0.99] | 0.27 [0.12, 0.40] | (not registered; seed antibodies recur) |
| `aglen` | 79.14 ± 0.10 | 71.27 ± 0.35 | 63.13 ± 0.60 | **+8.14 ± 0.90** | 3.74 ± 0.49 | 2.55 ± 0.61 | 0.90 [0.77, 1.01] | 0.47 [0.35, 0.64] | **not explained** |
| `family` | 80.29 ± 0.20 | 70.76 ± 0.32 | 62.01 ± 0.65 | **+8.75 ± 0.79** | 3.09 ± 0.41 | 3.40 ± 0.38 | 0.96 [0.84, 1.08] | 0.39 [0.29, 0.52] | **not explained** |
| `target` | 80.16 ± 0.22 | 71.53 ± 0.33 | 63.07 ± 0.59 | **+8.46 ± 0.77** | 4.84 ± 0.82 | 3.60 ± 0.63 | 0.93 [0.77, 1.09] | 0.61 [0.44, 0.84] | neither criterion met |

**Verdict, as required by the registration.** The hypothesis explains the difference only
if these streams memorise less (own-phase gap below half of `seed`'s) or forget as much as
`seed` on validation-seen. Neither is the case:

- All three memorise as much as `seed`: own-phase gaps of 8.1 to 8.8 points against 9.1
  (0.90, 0.96, 0.93 of `seed`'s gap; every interval lies above 0.77).
- None forgets as much as `seed` on validation-seen; nothing was hidden by the old split.
- `aglen` and `family` forget less than half as much on validation-seen (0.47 and 0.39 of
  `seed`'s) with a gap at least half of `seed`'s: by the registered rule the hypothesis
  **does not explain why they forget less**. For `aglen` the interval of the forgetting
  ratio, [0.35, 0.64], crosses the 0.5 line, so that call is narrow; for `family` it
  nearly does ([0.29, 0.52]).
- `target` forgets 0.61 [0.44, 0.84] of `seed`'s on validation-seen: not below half, so
  the "not explained" clause is not triggered, and neither "explained" clause is met.
  Stated plainly: the hypothesis gives no account of `target` either, because `target`
  memorises as much as `seed` and still forgets less on validation-seen (−3.07 ± 0.93
  points against `seed`, paired by seed).

The same amount of memorisation (about 8 to 9 points on five of six streams) goes with
forgetting on seen that ranges from 2.1 to 7.9 points, so the amount memorised does not
predict the amount forgotten across streams. Only `seed:random` stands apart, with twice
the gap (16.4) and twice the forgetting on seen (15.6); its forgetting on unseen (4.4) is
in line with the others. I have no tested explanation for why `seed:random` memorises
twice as much as `seed`, and none is offered.

## Limits

- The training split is about 64% of a task instead of 80%, so absolute numbers differ
  from earlier experiments (fine-tuning's forgetting on validation-seen: 7.9 on `seed` and
  15.6 on `seed:random`, against 9.8 and 14.7 with the usual split).
- "Unseen" means the seed antibody is in no training split. Its antigen usually is, and
  other seed antibodies with similar sequences may be; similarity between seen and unseen
  antibodies was not controlled.
- A few validation-seen examples (0 to 5 seed antibodies per task on the antibody-disjoint
  streams, checked on seeds 0 and 1) belong to antibodies all of whose non-held-out
  designs fell into validation.
- Ratios with a small denominator (`rounds`, `aglen`) have wide intervals.
- The `seed` verdict rests on an estimate of 0.72 against a bar of 0.70 with ten seeds.

## Five-line summary

1. Registered bar: **not supported**. `seed` refuted (unseen/seen forgetting 0.72 [0.49, 1.05], narrowly), `seed:random` does not hold and is not refuted (forgetting 0.28 [0.15, 0.40] meets the bar, joint − fine-tuning 0.70 [0.49, 0.90] does not).
2. Fine-tuning forgets 4.4 to 5.7 points on antibodies it never trained on; the part specific to trained antibodies is +11.1 ± 1.3 on `seed:random` and +2.2 ± 1.3 (not real) on `seed`.
3. Full-memory replay's gain survives on unseen antibodies on `seed:random` (+4.36 ± 0.74, 0.74 of the seen gain), `rounds`, `family`, `target`; on `seed` it is +1.53 ± 0.83, not real.
4. M3: `aglen`, `family`, `target` memorise as much as `seed` (own-phase gap 8.1 to 8.8 against 9.1 points) and forget less; the hypothesis does not explain `aglen` and `family`, and meets neither criterion on `target`.
5. New trainer option `unseen_split` (off by default, default runs value-for-value identical); on `rounds`, 814 of 943 seed antibodies recur across rounds.
