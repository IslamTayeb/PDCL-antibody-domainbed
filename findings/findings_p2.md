# P2. A simulated active-learning stream (`active`)

Design and prediction: `findings.md`, section 0e, item P2, followed without change.
Sections 1 to 4 of this file were written and committed **after the stream was built and
measured and before any method was run on it**. Results follow from section 5 on.

Every number is recomputed by `python -m domainbed.scripts.p2_analysis`
(`results/p2_stream.md`, `results/p2_tables.md`, `results/p2_runs.csv`). "a +/- b" is mean
+/- standard error over ten seeds; differences are paired by seed; real = beyond two
standard errors.

## 1. How the stream was built

`python -m domainbed.scripts.p2_build_stream` (GPU 6) writes `domainbed/active_stream.txt`,
one character per example giving its round, in the row order of `streams.frame()`.
`domainbed/streams.py` reads that file for the stream name `active`, so the grouping is
fixed and reproducible.

- Round 0: a random quarter of the 10,606 examples (`numpy.random.RandomState(0)`), 2,652
  examples.
- Round 1: joint ERM (default settings, seed 0, 1,000 steps) trained on round 0; the 7,954
  remaining examples are scored by predicted binder probability; the 2,652 highest-scored
  become round 1.
- Round 2: joint ERM (seed 0, 2,000 steps, one batch of 32 per chosen round per step)
  trained on rounds 0 and 1; of the 5,302 left, the 2,651 highest-scored become round 2.
- Round 3: the 2,651 examples left over.

Choices the registered design left open, fixed before the build was run: "1,000 steps per
round" means 1,000 x (number of rounds chosen so far) steps of joint training, the way the
joint baseline gets 4,000 steps on four tasks; the scoring model trains on the trainer's
usual 80% split of each chosen round (seed 0) and is trained from scratch for each round.
It uses the network, initial weights, splits, minibatch stream and optimizer of
`train_batched.py`'s joint ERM, in a loop of its own because that trainer keeps no weights.
Labels enter only through the scoring model's training; they never group examples. The
build was run once.

## 2. The stream, measured before any method was run

Tables S1 to S5 below are the output of `python -m domainbed.scripts.p2_analysis --stream`
(also in `results/p2_stream.md`). In words:

- **Swing 0.464** (0.754 - 0.290); the whole dataset's binder rate is 0.524.
- **Shape: neither alternation nor a single monotone drift.** The rate rises once, from the
  random round to the first chosen round, and then falls in two near-equal steps. From
  round 1 on it is a gradual fall of 0.46 that ends, as the `drift` streams do, at the most
  extreme rate of the stream.
- **The shift in binder rate is a shift in antigens.** The column "binder rate expected from
  its antigen mix" (each example counted at its antigen's dataset-wide binder rate) matches
  the measured rate within 0.02 in every round: the scoring model ranks largely by antigen.
- **Antigens.** Round 0 holds 169 of the 172 antigens, so 99.8% to 100% of the examples of
  every later round sit on an antigen seen before. Between the chosen rounds the overlap is
  much smaller: round 1 holds 60 antigens; 29.0% of round 2's examples and 9.1% of round
  3's are on an antigen of round 1, and 55.3% of round 3's are on an antigen of round 2.
  Fifteen antigens occur in all four rounds.
- **Seed antibodies** (heavy and light seed pair, 943 distinct): 95.1%, 94.2% and 92.2% of
  the examples of rounds 1, 2, 3 have a seed antibody that occurs in an earlier round,
  mostly round 0. Round 2 against round 1: 23.4%; round 3 against round 1: 7.4%; round 3
  against round 2: 47.6%. Fifty-six occur in all four rounds.
- **The original design rounds** are mixed into each new round in close to their dataset
  shares (S2), so the new grouping is not the old one in disguise.
- **Scoring models**: 69.1% and 74.0% validation accuracy on the rounds they were trained
  on, about the benchmark's joint accuracy; AUC 0.738 and 0.662 on their pools. Selection
  enriches binders both times (0.52 -> 0.75, 0.40 -> 0.52).

## 3. Outcome of the prediction registered in section 0e about the stream itself

| Prediction (section 0e, before the stream existed) | Measured | Outcome |
|---|---|---|
| The binder rate falls from round 1 to round 3 | 0.754 -> 0.515 -> 0.290 | **held** |
| Swing at least 0.40 | **0.464** | **held** |
| "a gradual drift" | one rise, then a monotone fall over rounds 1 to 3 | **partly**: gradual and monotone from round 1 on, but round 0 (the random round) is in the middle, so the stream as a whole is not a single drift |

## 4. Registration: where the stream sits on the dial, and what each method should do

Written now, with sections 1 to 3 measured and no method yet run on `active`.

**Place on the dial of `findings_f3.md`.** Swing 0.464, falling gradually over rounds 1 to
3 and ending at the extreme rate: this is the gradual dial, a little above `drift:0.4`
(swing 0.40) and below `drift:0.6`. Both ER and PDCL are above their gradual threshold
("0.40 or lower"), so memory should help. Two things should hold the gains below the
`drift` line at equal swing: the first step of the stream is a rise rather than a fall, so
only three of the four rounds drift; and round 0, a random quarter, is close to the pooled
distribution, so it is cheap to retain. Against that, unlike `skew` and `drift` the shift
here comes with the antigens (as in `agrate`, where balancing recovered only 6% of ER's
gain), which should push ER's gain up and balancing's share down. I expect this stream to
sit between `drift:0.4` and `agrate`, nearer `drift:0.4`.

**Predictions (final accuracy, ten seeds, paired by seed, memory 200, 4,000 steps):**

| # | Prediction |
|---|---|
| P2.1 | Fine-tuning forgets 8 to 18 points |
| P2.2 | Fine-tuning ends 3 to 7 points below joint ERM |
| P2.3 | ER - fine-tuning: positive and real, +1.5 to +4 points |
| P2.4 | PDCL - fine-tuning: positive and real, +0.5 to +2.5 points |
| P2.5 | PDCL is below ER, by 0 to 2 points (no claim that the gap is real) |
| P2.6 | Balanced fine-tuning - fine-tuning: positive and real, +1 to +3.5 points |
| P2.7 | The share of ER's gain recovered by balancing is between 0.5 and 1.5, i.e. at least half (as registered in 0e) but below the 1.8 to 3.0 of the `drift` streams, because part of the shift here is carried by the antigens |
| P2.8 | PDCL's dual variables stay small: every round's mean dual after its phase is below 0.1, as on `rounds` and `agrate` |

A real difference is one beyond two standard errors; a "range" is held only if the
difference is real and its mean falls in the range. Nulls are reported as plainly as wins.

## The stream in tables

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


## 5. Results

50 runs (`results/p2_sweeps.json`, spec run as one process on GPU 6): joint ERM,
fine-tuning, fine-tuning with `balanced_loss: true`, ER and PDCL_RS, memory 200, seeds
0-9, 4,000 steps (1,000 per round). Raw logs: `results/runs_p2.tar.xz`. Tables below are
the output of `python -m domainbed.scripts.p2_analysis` (`results/p2_tables.md`).

### Main table

| Method | Final accuracy (%) | Forgetting (points) | Minus fine-tuning (points) |
|---|---|---|---|
| Joint (ERM) | 70.21 +/- 0.24 | n/a | **+2.80 +/- 0.26** |
| Fine-tuning | 67.41 +/- 0.30 | 2.20 +/- 0.46 | - |
| Fine-tuning, balanced loss | 66.00 +/- 0.19 | 2.40 +/- 0.35 | **-1.41 +/- 0.36** |
| ER | 67.33 +/- 0.42 | 2.26 +/- 0.34 | -0.08 +/- 0.41 |
| PDCL | 67.94 +/- 0.28 | 1.65 +/- 0.43 | **+0.53 +/- 0.16** |

### Answer

**No: a realistic, model-chosen stream does not move the benchmark off the easy end of the
dial.** Fine-tuning forgets 2.20 +/- 0.46 points on `active`, about what it forgets on the
real design rounds (3.80 +/- 0.67) and a quarter of what it forgets at the same swing on
the constructed gradual dial (`drift:0.4`, swing 0.40: 9.50 +/- 0.90). With nothing to
recover, ER is a null (-0.08 +/- 0.41), PDCL's gain is real but a third of a point
(+0.53 +/- 0.16), and the class-balanced loss, which recovered all of replay's gain on
`skew` and `drift`, costs 1.41 +/- 0.36 points here. The share of ER's gain recovered by
balancing is not defined, because ER has no real gain to recover.

So swing alone does not place a stream on the dial. `active` has swing 0.464 and the
gradual shape that made `drift:0.4` costly, and yet it behaves like `rounds`. The
difference is in how the rounds are built: `drift` deals a fixed binder share of the whole
dataset to each task, so each task's inputs are a random sample and only the label balance
moves, while `active` picks examples by antigen (section 2: each round's binder rate is
within 0.02 of what its antigen mix predicts), and almost every antigen and seed antibody
of the later rounds already appears in the random first round. Each round is therefore a
reweighting of a distribution the model has already seen rather than a new one, and the
head that fits the last round keeps most of its accuracy on the earlier ones.

Three more things the runs show:

- **Balanced fine-tuning is harmful here, and in a readable way.** It loses
  5.34 +/- 0.74 points on the last round (binder rate 0.29, where the majority class is
  worth 71.0% on its own) and is level on the other three. Where the last round's label
  balance is informative about its own validation set, removing the incentive to use it
  costs accuracy. This is the same mechanism as the gains in H2 with the sign reversed.
- **PDCL's gain is real but tiny, and it comes from forgetting** (-0.55 +/- 0.22 points of
  forgetting against fine-tuning, +0.85 +/- 0.40 on round 2). PDCL is above ER by
  0.61 +/- 0.40, a null, which is the opposite order from the streams where memory pays.
- **The dual variables stay near zero** (mean after a round's phase: 0.0037, 0.0050,
  0.0056; largest over all seeds and rounds 0.024), with replay losses at or just below
  their constraint levels. PDCL is close to fine-tuning by construction here, which is why
  it costs so little and gains so little. This is the `rounds` and `agrate` picture of
  `findings_e1.md`, not the `skew:0.9` one.

### Every registered prediction

"0e": registered in findings.md before the stream existed. "step 2": registered in findings_p2.md after the stream was measured and before any method was run.

| Registered | Prediction | Observed | Outcome |
|---|---|---|---|
| 0e | Binder rate falls from round 1 to round 3 | 0.754 → 0.515 → 0.290 | held |
| 0e | Swing at least 0.40 | 0.464 | held |
| 0e | ER gains over fine-tuning | -0.08 ± 0.41 | **failed** |
| 0e | PDCL gains over fine-tuning | +0.53 ± 0.16 | held |
| 0e | Balanced fine-tuning recovers at least half of ER's gain | not defined (ER − fine-tuning is not above two standard errors) | not tested (no real ER gain) |
| step 2 | Fine-tuning forgets 8 to 18 points | 2.20 ± 0.46 | **failed** |
| step 2 | Fine-tuning ends 3 to 7 points below joint training | -2.80 ± 0.26 | **failed** |
| step 2 | ER − fine-tuning: real, +1.5 to +4 | -0.08 ± 0.41 | **failed** (null, outside the range) |
| step 2 | PDCL − fine-tuning: real, +0.5 to +2.5 | +0.53 ± 0.16 | held (positive and real, inside the range) |
| step 2 | PDCL is below ER (0 to 2 points; no claim that the gap is real) | +0.61 ± 0.40 | **failed** |
| step 2 | Balanced − fine-tuning: real, +1 to +3.5 | -1.41 ± 0.36 | **failed** (negative and real, outside the range) |
| step 2 | Share recovered between 0.5 and 1.5 (below the 1.8 to 3.0 of `drift`) | not defined (ER − fine-tuning is not above two standard errors) | not tested (no real ER gain) |
| step 2 | PDCL's dual variables stay below 0.1 (mean after the phase, every round) | largest round mean 0.0056 | held |


## 6. Limits

- One stream, built once, with a single scoring seed. The build is deterministic given
  seed 0; a different seed, a different scoring budget or a different acquisition rule
  (uncertainty rather than predicted binding) would give another grouping, and none was
  run.
- The acquisition rule is greedy top-scored, the extreme of exploitation. An
  active-learning campaign that balanced exploration would shift the rounds less, not
  more, so this is close to the worst case for a stream chosen this way.
- The scoring model is the benchmark's own network at its own accuracy (about 70%). A
  stronger scorer would separate the rounds further; whether that is enough to create
  forgetting is untested.
- 1,000 steps per round, memory 200, default hyperparameters, ten seeds. No budget or
  memory sweep on this stream, so the nulls are nulls at this setting.
- The predictions of section 4 were made from swing and shape alone. Their failure is the
  result: swing is not sufficient to place a stream on the dial, and nothing in sections 2
  and 3 told me so before the runs.
