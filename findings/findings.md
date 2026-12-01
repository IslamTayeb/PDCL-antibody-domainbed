# Where does PDCL's idea help on Antibody DomainBed?

Branch `pdcl-scope`. The paper's results are untouched. Everything here is new: about
5,500 runs made with `domainbed/scripts/train_batched.py`, in eleven experiments whose
designs and predictions were written down before their runs existed (sections 0 to 0d,
kept verbatim at the end of this file). Each experiment has its own report
(`findings_e1.md` … `findings_r1.md`), tables (`results/*_tables.md`) and an analysis
script that recomputes every number from the raw runs. The raw logs of all runs are in
`results/runs_scope.tar.xz` (`tar xJf results/runs_scope.tar.xz -C outputs`).

**Fifth round (2026-11-22), folded in below:** V1 positive control, V2 (H4 with the
paper's rule), V3 split-seed weights, V4 reference trainer, A1 chance count, A5 memory
crossover, P1 held-out constraints at larger memory, P2 simulated active-learning
stream, A7 more natural streams, A8 balanced loss at long training; about 2,400
further runs, designs in sections 0e and 0f, reports `findings_v1.md`, `_v2`, `_v4`,
`_a5`, `_a7`, `_a8`, `_p1`, `_p2`, tables `results/v3_tables.md`,
`results/a1_tables.md`. Still running or on hold when this was written: A2, A3, A4, A6,
G1. The follow-up S1–S3 on the seed-antibody stream (section 0g; `findings_s1.md`,
`_s2`, `_s3`; about 500 runs) is folded in as well, and so are A4 (regression labels),
A6 (masked memory) and M1–M4 (the memorised-antibody hypothesis; section 0h;
`findings_a4.md`, `_a6`, `_m1`, `_m2`, `_m4`; about 1,200 runs), and A2 (the paper's
metric, 3,320 runs, `findings_a2.md`; section 10) and U1 (unseen antibodies, 360 runs,
`findings_u1.md`) and U2 (the paper's metric on the later natural streams, 1,600 runs,
`findings_u2.md`) and A3 (a second backbone, 335 runs, `findings_a3.md`).

**Stream length (sections 0k to 0m), folded in below:** T1 (2, 4, 8 and 16 tasks on
`seed:random`, 320 runs, `findings_t1.md`) and T2 (constraints measured off the memory
on the same stream, 180 runs, `findings_t2.md`), with figures `fig_t1_tasks` and
`fig_t2_constraints`. Both report "±" as two standard errors, unlike the rest of this
file. T3 (the ER weight dial on the same stream, 300 runs,
`findings_t3.md`) is folded in too: it asked whether PDCL on a long stream is simply
replay at a very small weight, and all five of its predictions failed. T4 (a ladder from
replay to PDCL on the same stream, 130 runs, `findings_t4.md`, section 0n) is folded in
as well: the recency skew of the duals is not the cause either, and T4 is the third
repeat of the T = 16 configuration, which showed that single ten-seed runs of it are
noisier than their standard errors suggest (section 8). What these rounds changed in earlier claims is
listed in section 9.

Conventions: whole stream of four tasks, 1,000 steps per task, memory of 200 stored
examples, ten seeds, unless stated. Final accuracy is validation accuracy at the last
step averaged over the tasks. "a ± b" is mean ± standard error over seeds; differences
are paired by seed; a difference is called real only beyond two standard errors, and
everything else is reported as a null. PDCL is the published method (`PDCL_RS`); ER is
replay with weight 1 unless a weight is given.

## The story in one paragraph

On this data a model forgets when a later task's labels contradict an earlier one's for
similar inputs, and the design rounds do not do that; nor does a stream chosen by a
model's own predictions (P2). One natural grouping does: when whole seed antibodies
arrive task by task, fine-tuning forgets 9.8 points and ends 4.7 below joint training,
although the binder rate barely moves (swing 0.12). The forgetting comes from keeping
seed antibodies whole, not from their order (S3); it falls step by step as an
antibody's designs are spread over tasks (M2). Its cause is unknown: two explanations
were tested and neither is supported, conflicting neighbours (S1, refuted) and loss of
memorised antibodies (M1: on antibodies never trained on, fine-tuning still forgets 4
to 6 points and ends 2 to 4 below joint training; M3: the antigen groupings memorise as
much and forget half as much). Memory size decides whether it is repaired: with 200 stored
examples nothing closes a third of the gap, with every earlier example stored replay
closes all of it and PDCL 85% (A7, S2). On the rounds, with a small memory, there is nothing
for PDCL to protect, and it correctly does nothing. **Everything in this paragraph is
about retention, measured as final accuracy on tasks the model was trained on. On the
paper's own metric, accuracy on a held-out task, much of it does not carry over
(A2, section 10):** on the real rounds that metric shows the paper's claim (replay 1.8
points below fine-tuning, PDCL at fine-tuning) and larger memory only removes replay's
cost; on new-antigen streams every method is below 50% and the differences reverse or
vanish; on the skewed streams and `agrate` held-out accuracy mostly measures the label
prior of the last task trained. That restraint is PDCL's real merit
here: replay with 200 stored examples loses 2 to 2.5 points on streams with new
antigens, because it fits the stored examples and gets worse on the tasks they came
from, and PDCL avoids the loss without any tuning. With a small memory the same
memorisation is also PDCL's limit: its constraints are measured on memorised examples,
its dual variables stay too small, and it ends 1 to 2 points below replay where
forgetting is real; measuring the constraints on unseen data removes that shortfall.
This account covers a small memory and shift that is tied to the inputs, not
everything: from a memory of about 600 on the skewed streams PDCL's duals no longer
vanish and it is level with tuned replay, the oracle stops helping, and held-out
constraints help only on `agrate` (A5, P1). PDCL does not beat replay that is tuned,
given more memory or trained longer; its memory allocation at the default setting is a
null at every stream length from two to sixteen tasks, where its deficit against
replay in fact grows and has no account, since measuring the constraints off the memory
closes none of it (T1, T2); and sample-level selection by the paper's own rule is a null in 13 of 16 cells and
slightly negative on average (V2). On the paper's own MNIST benchmark our PDCL works
(V1), so none of this comes from a broken implementation.

## 1. Why the rounds are easy

- **The rounds share what determines the label.** 97 to 100% of a later round's examples
  have an antigen that also occurs in round 1 or 3, and the binder rate of the rounds
  moves only between 0.39 and 0.59. Fine-tuning forgets 3.8 ± 0.7 points.
- **New antigens alone cause no extra forgetting; conflicting labels do** (E1,
  two-by-two, fine-tuning's forgetting in points):

  | | Binder rate stable | Binder rate shifting |
  |---|---|---|
  | Antigens shared | −0.3 (`skew:0.5`), 3.8 (`rounds`) | 44.0 (`skew:0.9`) |
  | Antigens new | 3.2 (`aglen`), 3.4 (`target`) | 22.1 (`agrate`) |

- **When only the binder rate shifts, the forgetting is a shifted output bias** (H2). A
  class-balanced loss with no memory recovers 99% to 295% of replay's gain on the six
  `skew` and `drift` streams where replay has one, and beats ER on five of them
  (`skew:0.9`: balanced +9.2 ± 0.6, ER +5.5 ± 0.4, PDCL +4.2 ± 0.3 over fine-tuning).
  When the shift comes with new antigens (`agrate`) balancing recovers 6% and ER is
  9.6 ± 0.5 points above it. `agrate` is the only stream here where a memory does
  something that a change of loss does not.
- **A shifting binder rate is not enough by itself** (P2). A stream whose rounds are
  chosen by a model's own predictions (top-scored candidates first) has a swing of 0.46
  with a gradual fall, yet fine-tuning forgets only 2.2 ± 0.5 points on it, against 9.5
  on the constructed `drift:0.4`. Its first, random round already holds 169 of the 172
  antigens, and the rate shift is a shift in antigen mix, so later rounds reweight inputs
  the model has seen and can tell apart. ER is a null there (−0.1 ± 0.4), PDCL gains
  +0.5 ± 0.2 with duals near zero, and balanced fine-tuning loses 1.4 ± 0.4 because the
  round's label balance carries information. Six of the eleven testable predictions made
  for this stream from swing and shape failed, mine included (ER would gain).
- **One natural grouping forgets: by seed antibody** (A7). With whole seed antibodies
  (943 pairs of seed chains) dealt to four tasks in order of first appearance, the swing
  is 0.115 and fine-tuning forgets 9.8 ± 0.5 points, ending 4.7 ± 0.5 below joint
  training. At memory 200 nothing repairs it: ER +0.75 ± 0.48 (a null: 2.8 points less
  forgetting, 1.4 less learned), PDCL +0.59 ± 0.21 (an eighth of the gap, duals near
  0.005), balanced loss +0.22 ± 0.34 (a null). Grouping by antigen family (a label-free
  sequence clustering, 122 families, swing 0.10) behaves like `aglen`: fine-tuning
  forgets 3.0, ER is 1.95 ± 0.45 below it, PDCL equals it. The rule I had registered
  (swing below 0.40 behaves like `aglen`) failed on `seed`, as did six of the agent's
  predictions for it. There is no design-method column in the data, so that stream does
  not exist.
- **Why `seed` forgets is not explained** (S1). The explanation offered after A7 (antigens
  recur under other seed antibodies with the opposite label) was tested with a measure
  registered in advance: the share of earlier-task examples whose nearest later-task
  neighbour is close and has the opposite label. `seed` scores 0.14, far above the
  antigen groupings (0.00, no close later neighbours at all), but below the real rounds
  (0.29) and the model-chosen stream (0.23), which forget 3.8 and 2.2 points. Two of
  three refutation criteria are met, identically with sequence distances and with model
  features; the explanation is refuted. Described after the fact, not tested: among
  close neighbours agreement exceeds conflict by 0.05 on `seed` and by 0.29 on the
  rounds; and 60% of the label variance lies between seed antibodies.
- **Is it loss of memorised antibodies? Not supported by the registered bar** (M1; the
  user's hypothesis). With 20% of seed antibodies held out of all training (validation
  *unseen*) and 20% of the remaining designs held out per task (validation *seen*):

  | Stream | Fine-tuning forgets, seen | unseen | ratio [95%] | Joint − fine-tuning, seen | unseen | ratio [95%] |
  |---|---|---|---|---|---|---|
  | `seed` | 7.9 ± 0.6 | 5.7 ± 1.0 | 0.72 [0.49, 1.05] | +3.70 ± 0.48 | +2.30 ± 0.64 | 0.62 [0.32, 1.00] |
  | `seed:random` | 15.6 ± 0.7 | 4.4 ± 1.0 | 0.28 [0.15, 0.40] | +5.56 ± 0.50 | +3.88 ± 0.70 | 0.70 [0.49, 0.90] |

  Bar: holds if the forgetting ratio is at most 0.40 and the gap ratio at most 0.50;
  refuted if the forgetting ratio is at least 0.70. `seed`: refuted, narrowly (0.72; the
  seen − unseen difference in forgetting, +2.2 ± 1.3, is not real). `seed:random`: the
  forgetting part holds clearly (seen − unseen +11.1 ± 1.3) but the gap part fails. So
  memorisation is real and large on `seed:random`, but on antibodies the model never
  trained on fine-tuning still forgets 4.4 to 5.7 points and ends 2.3 to 3.9 below joint
  training; that part cannot be memorised antibodies. My expectation (it would hold on
  both) failed. Full-memory replay's gain survives on unseen antibodies on
  `seed:random` (+4.36 ± 0.74), `rounds`, `family` and `target`; on `seed` it is
  +1.53 ± 0.83, not real, and on `aglen` +0.65 ± 0.62. PDCL at memory 200 has no real
  gain on unseen antibodies on any stream.
- **The hypothesis does not explain the streams that forget less** (M3). At the end of
  a task's own phase fine-tuning's accuracy is 8.1 to 9.1 points higher on seen than on
  unseen antibodies on `seed`, `rounds`, `aglen`, `family` and `target` alike (16.4 on
  `seed:random`). `aglen` and `family` memorise as much as `seed` (0.90 and 0.96 of its
  gap) and forget 0.47 and 0.39 as much on validation-seen. The amount memorised does
  not predict the amount forgotten.
- **Rehearsal dose-response** (M2, the user's prediction, held). Starting from
  `seed:random` and moving a fraction R of each antibody's designs to random tasks,
  fine-tuning forgets 14.7, 8.6, 3.6, 1.1, 0.5 points at R = 0, 0.25, 0.5, 0.75, 1 (the
  first three steps real, the last a null). Accuracy at the end of a task's own phase
  falls from 75.7% to 67.9%, and joint − fine-tuning from +4.9 to +1.9, where it stays
  from R = 0.5 on. At R = 0.25, 83% of early examples already have their seed antibody
  coming back, yet forgetting falls by only 42%: it follows how many designs come back,
  not whether the antibody recurs. ER goes from +0.9 ± 0.4 to −1.8 ± 0.3 against
  fine-tuning as R rises; PDCL from +0.5 ± 0.2 to a null.
- **Validation accuracy is about 8 points higher on seen antibodies than on unseen ones,
  for every method** (M1: joint 70.6% against 62.5% on `seed`). The usual validation
  split shares seed antibodies with training, so every final accuracy in this study
  contains that advantage. It does not explain the paper's first finding (M4, the
  user's prediction, refuted): on `rounds`, joint ERM from step 1,501 to 15,000, the
  held-out round falls 2.95 ± 0.20, validation on *unseen* antibodies does not fall
  (+0.60 ± 0.51) and validation on seen antibodies falls 1.15 ± 0.43. The held-out
  round (66.2% at its peak) sits between the two validation sets (70.7 and 61.8),
  because 814 of the 943 seed antibodies occur in more than one round.
- **Memory repairs the seed-antibody streams on unseen antibodies too** (U1; one of my
  five predictions held). Scored on antibodies never trained on, the gap between joint
  training and fine-tuning is +2.3 ± 0.6 on `seed` and +3.9 ± 0.7 on `seed:random`.
  ER at weight 1 with every earlier example stored closes all of it (+2.25 ± 0.65 and
  +3.90 ± 0.81; shares 0.98 and 1.00), about the same proportion as on seen antibodies.
  PDCL gains from memory 1,000 on `seed` (up to +1.40 ± 0.43, 61% of the gap) and from
  3,000 on `seed:random` (up to +2.83 ± 0.79, 73%). Against ER at the split-seed best
  weight chosen on validation-seen, PDCL is level on `seed` at every size (+0.33, +0.39,
  +0.06, +0.07, all nulls) and 1.1 to 1.5 points behind on `seed:random` at every size.
  At memory 200 nothing gains on `seed`; on `seed:random` tuned replay already gains
  +1.45 ± 0.54, against my prediction. Replay's cost on the newest task is mostly a
  seen-antibody effect: ER at weight 1 loses 3 to 5.6 points there on validation-seen
  in all 8 cells and has a real loss on unseen antibodies in 1 of 8, so the advantage
  S2 gave PDCL on the newest task largely disappears on unseen antibodies. Only three
  replay weights were run, and standard errors on unseen antibodies are about twice
  those on seen ones.
- **The forgetting comes from the grouping, not the order** (S3, prediction held).
  Reversing the task order: fine-tuning forgets 8.6 ± 0.2 and ends 4.1 ± 0.2 below
  joint. Assigning whole seed antibodies to tasks at random: swing 0.03, forgets
  14.7 ± 0.5, 4.9 ± 0.4 below joint. Much of this forgetting is the loss of knowledge
  specific to a task's own seed antibodies: on the random variant fine-tuning reaches
  75.7% on each task at the end of its phase, above the 69.5% joint training ends at,
  and its final accuracy is within about a point on all three variants (64.7 to 65.9%).
  The gap to joint training, 4 to 5 points, is the steadier number. One part of the
  prediction failed narrowly: ER gains +1.05 ± 0.37 on the random variant, above my
  bound of 1.
- **Memory size decides whether it is repaired** (S2). Share of the 4.7-point gap to
  joint training closed at memory 200 / 1,000 / 3,000 / full: ER at the split-seed best
  weight 30% / 51% / 63% / 112%; default PDCL 22% / 42% / 56% / 85%; oracle 10% / 65% /
  72%; held-out constraints −2% / 44% / 79%. At memory 200 the best replay weight is
  0.03 (+1.41 ± 0.17 over fine-tuning), so A7's null for replay was a null for weight 1.
  With every earlier example stored, ER at weight 1 ends above joint training
  (+0.54 ± 0.23). PDCL is never above tuned replay (−0.37 ± 0.19 at 200, nulls at 1,000
  and 3,000, −1.25 ± 0.33 at full); its duals grow from 0.008 to 0.13, far below the
  best weight of 1. Its one advantage: it loses nothing on the newest task at any size,
  while ER at weight 1 loses 3.4, 4.7 and 2.8 points there at 1,000, 3,000 and full.
  Honest constraints do not help at memory 200 here (oracle − default −0.55 ± 0.51,
  split −1.15 ± 0.62: the duals rise to 3 or 4 on about 67 examples per task and overfit
  them) and help only at 3,000 (+0.76 ± 0.31, +1.09 ± 0.45). So the memorised-constraint
  account of the skew streams does not carry over to this stream at small memory.
- **Nothing helps predict the next round** (G2, exploratory): at the end of each round's
  phase, accuracy on the next, unseen round is the same for PDCL and fine-tuning
  (+0.03 ± 0.11) and for ER and fine-tuning (+0.64 ± 0.61).

## 2. Where the benchmark sits on the dial

Swing = highest minus lowest binder rate among the tasks. Gain over fine-tuning in points
(E1, F3; figure `findings/figures/fig_f3_dial`):

| Swing | Alternating: ER | Alternating: PDCL | Gradual: ER | Gradual: PDCL |
|---|---|---|---|---|
| 0.20 (the real rounds) | +0.3 ± 0.4 | +0.1 ± 0.2 | not run | not run |
| 0.40 | +0.1 ± 0.6 | +0.2 ± 0.2 | **+1.5 ± 0.6** | **+0.6 ± 0.2** |
| 0.60 | +1.0 ± 0.6 | 0.0 ± 0.5 | **+2.4 ± 0.6** | **+1.6 ± 0.3** |
| 0.70 | **+3.3 ± 0.7** | **+2.5 ± 0.4** | not run | not run |
| 0.80 | **+5.4 ± 0.4** | **+4.1 ± 0.3** | **+3.9 ± 0.6** | **+3.0 ± 0.5** |
| 0.90 | **+8.9 ± 0.5** | **+7.4 ± 0.4** | not run | not run |

- The rounds have a swing of 0.20. On the alternating dial a memory of 200 starts to
  matter at 0.70, for ER and PDCL alike.
- Gradual drift is harder than alternation at equal swing: both methods already help at
  0.40, the smallest drift run. A gradual drift of 0.20 was not run, so the rounds are
  below the alternating threshold and of unknown position on the gradual one.
- **The swing does not place a stream by itself.** It orders the constructed `skew` and
  `drift` streams, where examples are dealt to tasks by label alone. It misplaces
  natural streams in both directions: `active` has a swing of 0.46 and forgets 2.2
  points (P2); `seed` has a swing of 0.115 and forgets 9.8 (A7).
- **A stronger encoder does not make the rounds forget** (A3, prediction held in all
  three parts). No candidate reached the registered target: on leave-one-round-out test
  accuracy a frozen ESM-2 650M with a mean-pooled head reaches 65.3 ± 0.2 and a
  fine-tuned ESM-2 8M 64.9 ± 0.3, against the SeqCNN's 66.5 and a target of 70; on
  whole-stream accuracy the best is 71.4 ± 0.5 against 70.1 and a target of 75. So this
  is "no stronger model found", and the continual runs use the best of them. With it,
  fine-tuning forgets **2.69 ± 0.46** points on `rounds` (SeqCNN 3.80 ± 0.67) and ends
  3.56 ± 0.59 below joint training, the same gap as the SeqCNN's at a higher level.
  Neither memory method beats fine-tuning there (ER −0.39 ± 0.41, PDCL +0.16 ± 0.12,
  both nulls). On `aglen` PDCL gains +0.82 ± 0.13 and ER is a null; on `target`
  fine-tuning forgets more than with the SeqCNN (7.6 against 3.4) and both memory
  methods gain about +2.1. PDCL's duals stay at 0.003 to 0.016, and ER again memorises
  its stored examples (loss 0.003 to 0.017) and ends with a higher validation loss than
  plain fine-tuning. A separate trainer was used, and the search ran three arms where
  the registration allows two candidates (two frozen heads and one fine-tuned model);
  the extra arm was neither chosen nor closest to the target, but "best of the
  candidates" is slightly optimistic because of it.
- **A conflict measure on the continuous label does not place streams either** (A4,
  prediction failed). Regression on the ΔΔG value (clipped at the 1% and 99% quantiles,
  standardised), conflict = between-task shift in mean ΔΔG for similar inputs as
  registered: `rounds` 0.53, `agrate` 0.39, `seed` 0.12, `target` 0.08, `aglen` 0.06;
  fine-tuning's forgetting in MSE: `agrate` 0.79, `target` 0.28, `seed` 0.22, `aglen`
  0.19, `rounds` 0.13. `agrate` forgets most as predicted, but the order does not match
  (`rounds` has the largest conflict and forgets least), also after correcting for
  small-group noise. Four streams were a weak test. With the continuous label PDCL has
  a lower error than fine-tuning on all five streams (−0.013 to −0.25 MSE, all real)
  and ER is worse than fine-tuning on `aglen` and `seed`; the gains are small outside
  `agrate`, mostly vanish in sign accuracy, and the regression model is weak (joint sign
  accuracy about 60%, against 70% for the classifier).
- **A longer stream makes the problem harder but changes none of the conclusions**
  (T1). `seed:random` cut into T = 2, 4, 8 and 16 tasks of equal size (same 10,606
  examples, no seed antibody split across tasks, binder-rate swing 0.004 to 0.085,
  which is sampling noise): fine-tuning forgets 10.9, 14.7, 16.8 and 17.8 points, and
  joint − fine-tuning grows from +2.20 ± 0.35 to +5.35 ± 0.99 (T1's "±" is two standard
  errors, the pass criterion itself). Replay with a small memory does not degrade on a
  long stream: ER − fine-tuning at memory 200 is +0.24 to +1.12 at every T and nowhere
  negative, so the prediction built on R1 and A5 failed. PDCL is never below
  fine-tuning (real and positive in 7 of 8 cells) but its deficit against ER *grows*
  with T (−0.97 ± 0.96 from T = 2 to T = 16 at memory 200, real), the opposite of what
  I predicted. The mechanism is measured, not inferred: smaller tasks are fitted
  better, so ε falls 0.55 → 0.07 and the loss on the stored examples 0.54 → 0.04 while
  the validation loss of those same tasks climbs 0.67 → 1.78. A longer stream
  multiplies constraints that memorisation already satisfies.
- With a small memory the benchmark is therefore at the easy end. It is not at the easy
  end for memory in general: replaying 1,000 stored examples gains +2.0 ± 0.5 on the
  rounds and replaying every earlier example +3.9 ± 0.5, which reaches joint training
  (70.4 against 70.1) (R1).

## 3. What PDCL is good for, and where it falls short

**Good for: not doing harm with a small memory, without tuning.**

- Default PDCL was compared with fine-tuning in 103 settings of E1 to F3 (streams,
  memory sizes, lengths, dual step, epsilon, alpha; an earlier count of 101 missed two
  long runs, both above fine-tuning). It is more than two standard errors below in 2,
  the worst by 0.57 ± 0.28 points (`skew:0.6`, long runs, five seeds), and above in 53.
  Over all 157 settings up to V2 it is below in 2 and above in 86; chance alone would
  give about 6 below (A1). No correction was applied. T1 and T2 add 20 settings by the
  same rule (stream lengths 2 to 16, memory 200 and 1,000, default alpha and alpha 0;
  the held-out and oracle variants do not count): none below fine-tuning, 16 above. The
  count is therefore 2 of 177.
- The reference trainer agrees (V4): on `aglen` PDCL − fine-tuning is +0.46 ± 0.15 with
  `train.py` and +0.24 ± 0.15 with the batched trainer over ten seeds, so "equal to
  fine-tuning" there should read "0 to 0.5 points above".
- With memory 200 it is 2.1 to 2.7 points above ER on the new-antigen streams `aglen` and
  `target` (E1, R1), because ER loses that much against fine-tuning and PDCL switches
  replay off (mean dual variable 0.003 on `aglen`).
- No fixed replay weight is that safe. Each of six weights from 0.01 to 3 is 2.3 to 5.6
  points below PDCL on some stream: small weights under strong skew, weights of 0.1 and
  more on `aglen` (E2).
- Its two settings hardly matter: dual step and epsilon move final accuracy by about
  half a point on four of five streams (E2).

**Falls short: it never beats replay that is tuned, larger or longer.**

- Replay with a tuned weight beats PDCL at memory 200 where forgetting is strongest and
  is level with it elsewhere. With the weight picked on one half of the seeds and scored
  on the other (V3), PDCL − best weight is −1.9 ± 0.4 on `skew:0.95` (real), −1.0 ± 0.5
  on `skew:0.8` (a null; −1.1 ± 0.4 with same-seed selection) and within 0.1 of zero on
  `rounds`, `aglen` and `skew:0.6`. In F1's cells at memory 200 it is −1.7 ± 0.5 on
  `skew:0.9` and −1.5 ± 0.3 on `skew:0.95`. On the curve of new-task against
  earlier-task accuracy traced by the fixed weights, PDCL is on the curve in 8 of 11
  panels, below in 2 and above in none (G1, exploratory).
- The shortfall is a small-memory effect (A5, P1). On `skew:0.9` PDCL − ER (w = 1) is
  −1.1 ± 0.5 at memory 200 and 400 and a null from 600 on (−0.9 ± 0.5, −0.4 ± 0.4,
  −0.6 ± 0.3, +0.3 ± 0.3 at 600, 800, 1,200, 2,000). At memory 1,000 and 3,000 default
  PDCL is within two standard errors of the split-seed best weight in three of four
  skew cells; on `agrate` it stays 3.4 to 3.8 points below.
- Where forgetting is large it gains less than ER: `skew:0.9` +4.1 against +5.4,
  `skew:0.95` +7.4 against +8.9, `agrate` +5.7 against +10.3. At `skew:0.8` fine-tuning
  forgets 22 points and PDCL gains nothing (0.0 ± 0.5).
- With a large memory its caution costs: at full memory PDCL is 1.1 ± 0.3 below ER on
  `aglen` and 1.9 ± 0.4 below on `rounds` (R1).
- At 5,000 steps per task PDCL equals ER w=1 on all four natural streams and is below
  the best replay weight on `target` (−0.7 ± 0.3); on `aglen` the gap of −0.9 ± 0.5 is
  −0.65 ± 0.40, a null, with split-seed selection (H1, V3). Longer
  training does not improve any method: fine-tuning loses 5 points on `aglen` and
  `target`, and memory only repairs that loss. A class-balanced loss does not repair it
  (A8, prediction held): balanced − fine-tuning is −0.06 ± 0.39 on `aglen` and
  −0.26 ± 0.48 on `target`, where ER gains +3.1 ± 0.4 and +3.2 ± 0.6; on `rounds` it is
  a real loss (−0.83 ± 0.34), which I had not predicted. So the long-training loss is
  not an output bias.
- Memory allocation by the dual variables is a null in 8 of 8 cells at the default
  setting, alpha 0.5 against uniform (E3, pre-registered). Giving the duals the whole
  partition (alpha 1) is real in 4 of 8 cells, in both directions: gains on the
  eight-task stream, losses on `agrate` (A1's recount of E3's table). The dual
  variables rank streams by retention cost (rank correlation 0.84 on stream means) but
  not tasks within a stream (0.23); these two correlations are the E3 thread's and were
  not recomputed by me.
- **Allocation is still a null at every stream length** (T1, prediction failed). On
  `seed:random` with 2, 4, 8 and 16 tasks, default alpha minus alpha 0 is within two
  standard errors in all sixteen cells (eight in final accuracy, −0.43 to +0.31, and
  eight in forgetting), at memory 200 and 1,000 — although the mechanism is alive and
  lopsided there: the largest dual takes 0.30 to 0.70 of the partition against a
  uniform 0.067 at T = 16. This was the prediction that would have given PDCL's third
  claim a working setting. In the same cells PDCL forgets 2.0 to 4.6 points *more* than
  ER, with a correspondingly higher accuracy on the task just learned.
- **Its deficit on a long stream has no explanation** (T2). Measuring the constraints
  off the memory, which T1's mechanism pointed to, does not close it: the deployable
  variant is a null at T = 16 (−0.09 ± 0.82 at memory 200) and a real loss at T = 4,
  and even the validation oracle is only a null against replay at weight 1
  (+0.62 ± 0.90, +0.15 ± 0.98). Nor is it the size of the duals (T3): on the same stream
  PDCL is below *every* fixed replay weight from 0.01 to 3 where the deficit is real,
  and at memory 200 it is the weakest of the seven memory arms (+0.82 ± 0.41 against
  +0.95 to +1.38 for the fixed weights). Nor is it the recency skew of the duals (T4):
  holding every dual at PDCL's mean cuts the early tasks' forgetting but not the
  deficit. Section 4 has the three diagnoses and what remains unexplained.
- **How large the long-stream deficit is, from three repeats** (T1, T3, T4 ran the same
  T = 16 configuration on seeds 0-9; pooling them was not registered). PDCL − ER(1) is
  −0.68, −0.45, −0.81 at memory 200 and −0.95, −0.73, −0.29 at memory 1,000; averaged per
  seed over the three repeats −0.65 ± 0.21 and −0.65 ± 0.27 (one standard error), real
  at both. So the deficit is real and about two-thirds of a point. Finer claims made from
  one repeat (it grows with T; PDCL is really below particular fixed weights) are within
  run-to-run noise.
- **Sample-level selection by the paper's rule is a null** (V2). With per-example levels
  10% above the task's, duals only for stored examples, and the dual-proportional draw
  when a task's share is cut, selection minus random is within two standard errors in 13
  of 16 cells; the three others are one gain (+0.45 ± 0.19, PDCL, `agrate`, memory 50)
  and two losses on `aglen` (−0.68 ± 0.31 and −2.17 ± 0.22, PDCL, memory 50 and 200).
  Fourteen of the sixteen differences are negative, and averaged over a method's eight
  cells the loss is small (PDCL −0.52 ± 0.14, ER −0.25 ± 0.10; not registered). The full
  PDCL-S, which also weights each stored example by its dual, is a null in 5 of 8 cells
  with one gain and two losses on `aglen`. My prediction held on its first clause (at
  least 12 nulls) and failed on its second (nowhere more than 1 point worse). One
  assumption remains: the paper does not say how a new task's examples are first chosen;
  they are drawn at random.
  *Note on the earlier variant (H4):* our first implementation gave every current-task
  example a dual during its own phase and used the task's level unscaled; it stored
  mostly misclassified examples and was 1.6 to 15.7 points below random in 16 of 16
  cells. That is a result about that variant only (`findings_h4.md`).
- **On the paper's own benchmark our PDCL works** (V1, sequential MNIST, memory 100,
  the paper's settings where stated). PDCL reaches 60.4 ± 1.9% (paper: 57.8), 46.6 ± 3.0
  points above fine-tuning, with dual variables of 4 to 10 and a memory partition that
  follows them; no PDCL logic was changed and no bug was found. Its margin over our
  replay is a null (+2.6 ± 2.3; −0.1 ± 2.4 at batch 64): our ER reaches 57.9, nine
  points above the paper's ER (48.8), probably because ours adds one replay term per
  earlier task (not tested). Verdict by the registered criteria: partly reproduced; two
  criteria missed (ER outside the 5-point band; fine-tuning at 13.9% instead of near
  20%, because it stops training in 6 of 10 seeds at this step size).
- On held-out tasks the paper's pattern does not carry over: ER is 0.8 and 1.2 points
  above PDCL on `aglen` and `skew:0.9` (E2, secondary).

## 4. Memorisation: what it explains, and where it stops

A memory of 200 examples (about 66 per earlier task) is fitted completely: its loss
goes to about 0.01 and its accuracy to 100%. After that, the loss on the memory says
nothing about the task it came from. This explains replay's harm on new-antigen streams
and PDCL's shortfall at small memory. It does **not** explain everything: at memory
1,000 and 3,000 on the skewed streams there is no shortfall left to explain, and
measuring constraints on held-out examples helps only where the shift is tied to the
inputs (`agrate`).

**Replay's harm.**
- On `aglen` with memory 200, ER's validation loss on earlier tasks is 1.13 against 0.60
  for fine-tuning, while the stored examples are at 0.012 (R1, F2).
- The harm shrinks as the memory grows and turns into a gain: ER − fine-tuning on
  `aglen` is −2.4 ± 0.5, −0.7 ± 0.5, +0.1 ± 0.5, +1.6 ± 0.4 at memory 200, 1,000, 3,000
  and full; on `target` −1.5, +0.2, +1.2, +1.8 (R1, prediction held). So the cause is a
  stored sample too small to stand for its task, not interference from old antigens.
- A smaller part is interference: on the last task ER stays about 2 points below
  fine-tuning on `target` at every memory size (R1).
- Revisiting stored examples less often does not help: replaying 2 instead of 32 per
  task leaves the loss on `aglen` unchanged (−2.7 against −2.8), and the stored examples
  are still fitted to 99–100% (F2, prediction failed). Weight decay does not help either.
- Masking the stored examples makes it worse (A6, both of the user's predictions failed
  in the wrong direction). With 15% or 30% of a stored example's residues replaced by
  padding at each replay, ER on `aglen` is 0.71 ± 0.19 and 1.21 ± 0.22 below plain ER,
  and PDCL's shortfall to the split-seed best weight on `skew:0.9` grows from
  −1.40 ± 0.44 to −2.65 ± 0.67 and −2.36 ± 0.52. The stored examples are still fitted
  on `aglen` (accuracy 99 to 100%); on `skew:0.9` the model fits the masked versions and
  fails on the unmasked ones. The one gain is PDCL with 15% masking on `aglen`
  (+0.36 ± 0.12), not repeated at 30%. Three regularisers have now failed (smaller
  replay batches, weight decay, masking); only a larger memory removes the harm.

**PDCL's timidity at small memory.**
- On `skew:0.95` the loss on task 0's stored examples ends below its constraint level
  while validation accuracy on that task is 29%; the dual variable decays towards zero
  (E2).
- An oracle that updates the dual variables from validation loss gains +1.3 ± 0.4 on
  `skew:0.9` and +2.4 ± 0.4 on `skew:0.95` over default PDCL at memory 200, is nowhere
  below the split-seed best fixed weight beyond two standard errors (above it in two
  cells), and stays at fine-tuning on `aglen` (+0.4 ± 0.3) (F1, V3; `skew:0.8`
  +1.0 ± 0.5 is a null).
- The duals grow smoothly with memory (A5, `skew:0.9`): their mean at the last step is
  0.03, 0.08, 0.13, 0.16, 0.22, 0.27 at memory 200, 400, 600, 800, 1,200, 2,000. The
  registered crossover (at least 0.1 in most seeds) is at 600, as predicted from the
  number of times a stored example is replayed, and PDCL's shortfall to ER turns into a
  null at the same size. There is no sharp transition, the prediction was not blind
  (F1 had shown both ends), and the final duals below the crossover are small but not
  zero, which my account had said they would be.
- No method satisfies PDCL's constraint on validation data more often than fine-tuning:
  the share of earlier tasks within 1.1 × their validation loss is 41% for fine-tuning,
  43% for PDCL and 20% for ER (G3, exploratory, F1 runs only).

**Where the account stops (P1, memory 1,000 and 3,000).**
- On `skew:0.9` and `skew:0.95` the oracle no longer helps: oracle − default PDCL is
  +0.8 ± 0.4, −1.2 ± 0.3, −0.4 ± 0.4, −0.6 ± 0.2, a real loss in two of four cells.
  Default PDCL is within two standard errors of the split-seed best replay weight in
  three of the four cells (−0.6 ± 0.3 in the fourth).
- Held-out constraints (half of the memory kept for the dual update) are a real loss
  against default PDCL in all four skew cells (−0.7 to −1.9). The held-back examples
  were trained on during their own phase, so their loss starts 0.07 to 0.19 below
  validation loss, the constraint level is set too low, and the duals overshoot to 1.3
  to 2.6 times the oracle's, at a cost on the current task.
- On `agrate`, where the label shift comes with new antigens, both the oracle and
  held-out constraints gain +2.3 to +3.5 over default PDCL and reach tuned replay,
  while default PDCL stays 3.4 to 3.8 below it. This is the one positive result for a
  deployable variant, and `agrate` is a stress test built with the labels.
- Safety on `aglen` holds for held-out constraints at these sizes (−0.1 ± 0.3,
  +0.5 ± 0.4 against fine-tuning); at memory 200 it did not (−2.0 ± 0.6, F1).
- The user's prediction (held-out constraints close at least half of the oracle's gain
  on all three streams with forgetting) fails as stated: held on `agrate` (100%, 74%),
  failed on `skew:0.9` at 1,000, and three skew cells had no oracle gain to close.
- Other fixes tried at memory 200 fail too: starting the duals at 1 closes −13% to 25%
  of the gap and is 1.4 ± 0.4 below fine-tuning on `aglen` (H3).

**Where the account stops again, on a long stream (T2, the account's own remedy).**
- T1 had shown why PDCL goes slack as a stream lengthens: its constraint levels are set
  on data it has memorised, and smaller tasks are memorised better. T2 measured the
  constraints off the memory on `seed:random` with 4 and 16 tasks, at memory 200 and
  1,000, ten seeds: `dual_source: split` (a part of the training data kept out of the
  gradient, the deployable variant) and `dual_source: val` (the oracle, which reads
  validation data and is not a method). T2's "±" is two standard errors.
- **The deployable variant does nothing.** Split − default PDCL is −0.09 ± 0.82 at
  T = 16, memory 200 (prediction (c) failed, the point estimate on the wrong side),
  +0.43 ± 0.67 at memory 1,000, and a real *loss* of −0.74 ± 0.62 at T = 4, memory 200.
  It closes −14% of PDCL's deficit against replay at T = 16, memory 200, where that
  deficit is real (+0.65 ± 0.64); at memory 1,000 there is no real deficit to close
  (prediction (d) failed at both sizes).
- The reason is diagnosable and is the same failure as F1's at memory 200: split
  measures the *change* in loss honestly but sets the *level* on examples it trained on,
  which at T = 16 with memory 200 means about seven held-back examples per task. Its ε
  ends at 0.056, *below* the default's 0.072, so its duals overshoot to 101 ± 12 against
  the default's 0.009 ± 0.002 (prediction (b) held, by four orders of magnitude). That
  buys replay-level retention — split − ER in forgetting is +0.40 ± 0.92 at memory
  1,000 against the default's +3.62 ± 1.16 — and no accuracy. Prediction (a) also
  failed: split's ε falls with stream length as fast as the default's (109% and 88% of
  the default's fall), because the data it measures on shrinks with the tasks. Only the
  oracle's ε rises with T (0.58 → 1.03).
- **The oracle helps but does not overturn replay.** Oracle − default PDCL is
  +1.26 ± 0.65 and +1.10 ± 0.89 at T = 16, both real, and the gain grows with stream
  length (+1.26 ± 1.12 from T = 4 to T = 16 at memory 200) — the one part of the
  memorised-constraints account that T2 supports. But oracle − ER at weight 1 is
  +0.62 ± 0.90 and +0.15 ± 0.98, nulls. Prediction (e) held: the oracle is nowhere below
  the split variant, and neither is below fine-tuning in any cell.
- **So the account does not explain PDCL's deficit against replay on a long stream, and
  the study has no account of it.** What the constraints are measured on is not the
  binding limitation there, even when measured with validation data no method may see.

**The arithmetic account fails too (T3, all five predictions failed).** PDCL's replay
term is its dual variable, which ends at 0.010 (memory 200) and 0.065 (memory 1,000) on
`seed:random:16` against ER's weight of 1, so the simplest remaining account was that
PDCL is replay at a weight two orders of magnitude too small. The ER weight dial
(0.01, 0.03, 0.1, 0.3, 1, 3) at 4 and 16 tasks says otherwise.
- **The dial is flat at sixteen tasks.** It spans 0.80 and 2.51 points at T = 4 and only
  0.43 and 0.76 at T = 16; no weight beats another beyond two standard errors there, and
  the best weight is 0.01 (memory 200) and 0.1 (memory 1,000), not 1 or 3. The weight
  still moves the parts monotonically — forgetting 14.2 → 9.3 and accuracy on the task
  just learned 78.2 → 73.0 at memory 1,000 — and they cancel in the final number.
- **PDCL is not weak replay; where the deficit is real it is worse than any replay.** At
  T = 16, memory 1,000 PDCL is below every grid weight, including the weakest
  (−0.46 ± 0.40 against ER at 0.01, real) and the matched one (−1.02 ± 0.55, real), which
  is the prediction that failed. The mechanism matches a weak-replay position — its
  forgetting 16.12, learned accuracy 78.03 and loss on stored examples 0.050 at memory
  200 sit between ER at 0.01 and 0.03 — but that position buys nothing, because no
  position does.
- **PDCL is also the weakest memory arm there, not the safest.** At T = 16, memory 200
  every one of the six fixed weights is really above fine-tuning (+0.95 to +1.38) and
  PDCL's +0.82 ± 0.41 is the smallest gain of the seven. The premise that weak replay
  is unsafe where PDCL is safe does not hold on this stream.
- The descriptive reason, found after the fact: the replay weight stops mattering
  because the memory is memorised at any weight. The loss on stored examples at T = 16
  is 0.030 at weight 0.01 and 0.000 from 0.3 up, against 0.706 to 0.041 at T = 4. On a
  long stream with a small memory, "how hard should I replay?" has no answer, for
  either method.
- **After T1, T2 and T3 the cause of PDCL's deficit on a long stream is unknown**, and
  the two accounts I could state have both been tested and failed.

**The skew account fails as well (T4; (c) and (d) held, (a), (b) and (e) failed).** T3's
runs showed PDCL's duals collapsing to about 0.001 on the first half of the tasks while
the last few get 0.12 to 0.24, so PDCL in effect replays only recent tasks. T4 laddered
from replay to PDCL at T = 16 ("±" two standard errors, as in T1 to T3):
- **The skew is real and has the predicted effect on the parts, not on the total.**
  Default PDCL's final duals at memory 1,000 are 0.0005 to 0.013 on tasks 0-7 and 0.14 to
  0.27 on tasks 10-13; warm-started duals decay to the same shape (0.0015 on tasks 0-7,
  (d) held). Holding every dual at the mean (R1) cuts forgetting on tasks 0-7 by
  1.34 ± 1.24 (real), but R1 − PDCL in final accuracy is +0.44 ± 0.56 at memory 1,000, a
  null, so (b) and the registered consequence fire: the skew is not the cause.
- The memory partition is again not the cause (alpha 0 against 0.5, (c) held, as in T1
  and E3).
- **The implementation check failed at memory 200**: frozen-dual PDCL (R1) and ER at the
  same fixed weight (R0) have the same objective, yet R1 − R0 is −0.66 ± 0.48. The arms
  are not bit-identical: PDCL's partition rounds, so some intermediate memories hold 199
  examples where ER holds 200, and two identical ER runs on these GPUs diverge in the
  fifth decimal of the loss within two tasks. Which of the two produced the difference
  was not established.
- **At memory 1,000 there was no deficit this time**: ER(1) − PDCL is +0.29 ± 0.54. Every
  arm is level with ER(1) in final accuracy, forgetting 2.0 to 2.8 points more and winning
  it back on the task just learned. At memory 200 the deficit reproduced (−0.81 ± 0.47),
  and weak uniform replay (ER at 0.0104) was the best arm there, +0.66 ± 0.60 over ER(1).
- **After four accounts the cause is still unknown.** What T4 adds is a measured size for
  the effect: over the three repeats of this configuration (T1, T3, T4) PDCL trails
  replay at weight 1 by 0.65 points at both memory sizes, real when the repeats are
  averaged per seed, while single repeats range from −0.29 to −0.95.

**PDCL's safety claim, restated:** PDCL is safe when the memory is too small to trust.
With 200 examples its refusal to replay is right. With a memory large enough to stand
for the earlier tasks it is level with tuned replay where only the label balance shifts,
and its remaining caution costs up to 2 points on `aglen` and `rounds` at full memory
(R1) and 3 to 4 points on `agrate` (P1).

## 5. What rests on what

| Claim | Evidence | Status |
|---|---|---|
| Forgetting needs conflicting labels, not new antigens | E1 two-by-two | pre-registered streams; the two-by-two reading was made after |
| On pure label shift the forgetting is an output bias | H2 | pre-registered, 8 of 9 testable predictions held |
| Memory of 200 matters from swing 0.70 (alternating) | F3 | pre-registered; my predicted threshold of 0.60 for ER failed |
| Gradual drift is harder than alternating | F3 | pre-registered; I predicted the opposite |
| PDCL is never meaningfully below fine-tuning | E1 to V2, A1; T1, T2 | counted over all runs after the fact: 2 of 177 below, fewer than chance gives |
| No fixed weight is safe everywhere | E2 | pre-registered |
| Tuned replay beats PDCL at memory 200 under strong skew; level elsewhere and at larger memory | E2, F1, H1, V3, A5, P1 | pre-registered comparisons; weights now picked on split seeds; three smaller gaps became nulls |
| Allocation at the default setting is a null | E3, A1 | pre-registered for alpha 0.5; alpha 1 is real in 4 of 8 cells, both directions |
| Replay's harm is a too-small memory | R1 | pre-registered, held |
| PDCL under-reacts because of memorised constraints, at small memory | F1 (oracle), A5 | pre-registered, held in part; A5's prediction held but was not blind |
| The memorisation account does not extend to memory 1,000 and 3,000 on skewed streams | P1 | pre-registered; the prediction that held-out constraints would work there failed |
| Held-out constraints help only where shift is tied to inputs (`agrate`) | P1 | pre-registered design; this reading was made after |
| Sample-level selection by the paper's rule is a null, slightly negative on average | V2 | pre-registered; held on the count of nulls, failed on "nowhere more than 1 point worse"; one assumption about first storage |
| Our PDCL is not broken | V1 (MNIST) | pre-registered criteria: partly reproduced; PDCL − ER a null with our replay baseline |
| The batched trainer's headline results are not an artifact | V4 | pre-registered; six of six cells agree, one headline difference changes class |
| A model-chosen stream stays at the easy end; swing alone does not place a stream | P2 | pre-registered; 6 of 11 testable predictions failed |
| A natural grouping (seed antibody) forgets 9.8 points at swing 0.115, and memory 200 does not repair it | A7 | pre-registered streams; the swing rule and six predictions for `seed` failed; the explanation is post hoc |
| The long-training loss is not an output bias | A8 | pre-registered, held |
| The seed-antibody forgetting comes from the grouping, not the order | S3 | pre-registered, held (one part failed narrowly) |
| "Antigens recur with opposite labels" explains it | S1 | pre-registered test; **refuted** |
| "Loss of memorised antibodies" explains it | M1, M3 | pre-registered bar; **not supported**: refuted narrowly on `seed`, half-met on `seed:random`; does not explain `aglen`, `family` |
| Forgetting falls as an antibody's designs are spread over tasks | M2 | pre-registered, held |
| Validation is 8 points higher on seen than on unseen antibodies | M1 | observed in a pre-registered design; not itself predicted |
| Unseen antibodies explain the paper's over-training finding | M4 | pre-registered; **refuted** |
| Regularising the memory removes replay's harm | F2, A6 | pre-registered; failed three times |
| Forgetting tracks label conflict for similar inputs (continuous label) | A4 | pre-registered; failed |
| The retention results carry over to held-out accuracy (the paper's metric) | A2 | pre-registered; **all four predictions failed**. Survives: PDCL never above tuned replay, no weight fits all streams, the oracle on strong skew, PDCL = fine-tuning on easy streams. Does not: replay's harm and PDCL's safety on new antigens, gains from larger memory |
| On the real rounds, replay is below fine-tuning and PDCL at fine-tuning on a held-out round | A2 | agrees with the paper's finding 3 |
| On `seed`, memory size decides; PDCL is never above tuned replay but loses nothing on the newest task | S2 | pre-registered; 3 of 5 predictions held |
| A longer stream makes the problem harder but changes no conclusion; allocation is a null to sixteen tasks | T1 | pre-registered; (a) and (b) held, (c), (d) and (e) failed, two of them reversed |
| PDCL's deficit against replay on a long stream has no account | T1, T2, T3, T4 | three pre-registered accounts (constraints measured off the memory; the duals' size; their recency skew) tested and all failed; the cause is unknown |
| The long-stream deficit is about 0.65 points | T1, T3, T4 | three repeats of one configuration averaged per seed (not registered); single repeats range from −0.29 to −0.95 |
| At sixteen tasks the replay weight stops mattering | T3 | pre-registered dial; no two weights differ beyond two standard errors, found against prediction (a) |
| Trade-off curve, next-round accuracy, validation constraints | G1–G3 | exploratory |

## 6. Every pre-registered prediction and its outcome

| Exp. | Prediction | Outcome |
|---|---|---|
| E1 | PDCL − fine-tuning is zero on `skew:0.5` and `rounds` | `rounds` held (+0.08 ± 0.24); `skew:0.5` failed by the rule (−0.17 ± 0.08) |
| E1 | PDCL's gain grows with fine-tuning's forgetting | Held as a rank trend (Spearman 0.72), but a threshold, not a dial |
| E1 | PDCL never more than 0.5 below the better of fine-tuning and ER | **Failed** on 4 of 11 streams (−0.9 to −4.7) |
| E2 | No fixed weight is best at both ends of the dial | Held |
| E2 | A middle weight may still be close to PDCL everywhere | **Failed** (`aglen`, −2.3 ± 0.4) |
| E2 | Replay hurts on held-out tasks and PDCL avoids it | **Not found**; ER above PDCL on both streams |
| E3 | Allocation weak or null at memory 200 | Held |
| E3 | Allocation possibly positive at memory 40 | **Null** (−0.10 ± 0.14, +0.06 ± 0.23) |
| E3 | Dual variables correlate with fine-tuning's forgetting | Held pooled (+0.48); weak within a stream |
| F1 | Oracle beats default PDCL on `skew:0.8`–`0.95` and closes half the gap | Held on `0.9`, `0.95`; null on `0.8` at memory 200 |
| F1 | Split variant positive but smaller | **Failed**: 1 of 12 cells, worse at memory 1,000 |
| F1 | Neither variant below fine-tuning on `aglen`, `rounds` | Oracle held; split **failed** on `aglen` |
| F1 | Shortfall smaller at memory 1,000 | Held |
| F2 | Replaying 2 per task removes half of ER's loss on `aglen` | **Failed** (loss unchanged) |
| F2 | ...while keeping half of the gain on `skew:0.9` | Held (nothing changes) |
| F3 | ER's alternating threshold is swing 0.60 | **Failed** (0.70) |
| F3 | PDCL's alternating threshold is 0.70 or 0.80 | Held (0.70) |
| F3 | Gradual drift costs fine-tuning less than alternation | **Failed** (2 to 4 points more at swing 0.40, 0.60) |
| F3 | Thresholds are higher under gradual drift | **Failed, reversed** (at most 0.40) |
| F3 | The rounds' swing is below every threshold | Held for alternating; open for gradual |
| H1 | ER w=1 beats fine-tuning on `aglen`, `target` at 5,000 steps | Held (+2.8 ± 0.5, +3.2 ± 0.5) |
| H1 | PDCL gains on at least one stream, less than ER | Held; smaller than ER w=1 in sign only |
| H1 | PDCL does not beat the best replay weight | Held |
| H2 | Balancing recovers at least half of ER's gain on `skew`, `drift` | Held on all six testable streams |
| H2 | Less than half on `agrate` | Held (6%) |
| H2 | No effect on `rounds`, `aglen` | `rounds` held; `aglen` **failed** (−1.0 ± 0.4) |
| H3 | Init 1 within two SE of fine-tuning on `aglen`, `rounds` | **Failed** on `aglen` at memory 200 (−1.4 ± 0.4) |
| H3 | Init 1 closes less than half the gap to ER | Held (−13% to 34%) |
| H4 (our variant) | Null in at least 12 of 16 cells | **Failed**: worse than random in 16 of 16 |
| R1 | ER's cost gone by memory 1,000, ER above fine-tuning at full memory | Held on `aglen` and `target` |
| V1 | Reproduced or partly; PDCL far above fine-tuning; no claim that PDCL beats ER | Held: **partly reproduced**. PDCL 60.4 ± 1.9 (paper 57.8), +46.6 ± 3.0 over fine-tuning; PDCL − ER +2.6 ± 2.3, a **null** |
| V1 | Criterion: ER within 5 points of the paper's 48.8 | **Failed** (57.9, nine points above) |
| V1 | Criterion: fine-tuning near 20% (15 to 25) | **Failed** by 1.1 points (13.9 ± 1.5; training stalls in 6 of 10 seeds) |
| V2 | Paper's selection rule: null in at least 12 of 16 cells | Held (13 nulls, 1 gain, 2 losses) |
| V2 | ...and nowhere more than 1 point worse than random | **Failed** (PDCL, `aglen`, memory 200: −2.17 ± 0.22) |
| V3 | No comparison with the best fixed weight changes sign under split-seed selection | **Failed**: 3 of 45 change sign, all on `rounds`, none real in the new direction |
| V3 | E2's gaps on `skew:0.8`, `skew:0.95` shrink by less than 0.5; `skew:0.95` stays real | Held (−1.00 ± 0.53, now a null; −1.93 ± 0.42) |
| V3 | At least one of H1's gaps on `aglen`, `target` becomes a null | Held (`aglen` −0.65 ± 0.40; `target` unchanged, real) |
| V3 | F1's oracle within two standard errors of the split-seed best weight everywhere | **Failed as worded**: outside in 2 of 12 cells, both above replay |
| V4 | Reference and batched trainer agree in every cell | Held (6 of 6 within two standard errors) |
| V4 | The four headline differences keep sign and class | **Failed on one**: PDCL − fine-tuning on `aglen` is a null batched (+0.22 ± 0.23) and positive with the reference trainer (+0.46 ± 0.20); the two do not differ (+0.24 ± 0.41) |
| A1 | E1, F3, H2, H4, R1 far above chance; E3 and "PDCL below fine-tuning" at chance | Held, except E3 as a whole (14 of 32 real); only its pre-registered allocation family is at chance (0 of 8) |
| A5 | Dual crossover on `skew:0.9` at a memory of about 600 (not below 400, not above 1,200) | Held (600); not a blind prediction, and no sharp transition |
| A5 | Final duals increase with memory | Held (0.03 to 0.27) |
| A5 | Below the crossover the final duals are zero | **Not as stated** (0.03 and 0.08, positive in every seed) |
| A7 | Streams with swing below 0.40 behave like `aglen` (ER below fine-tuning, PDCL at fine-tuning) | `family` held (ER −1.95 ± 0.45, PDCL −0.08 ± 0.16); `seed` **failed** (ER +0.75 ± 0.48, a null; PDCL +0.59 ± 0.21; fine-tuning forgets 9.8) |
| A7 | Registered after measuring the streams: fine-tuning forgets 2 to 5 points on `seed`; ER really below it; PDCL a null; joint +1.5 to +3.5 | All four **failed** on `seed` (forgets 9.8; joint +4.7); the matching four held on `family` |
| A7 | Balanced loss gives no real gain; PDCL's duals below 0.1; no natural grouping produces forgetting that a memory method repairs | Held on both streams; the last only as worded: `seed` forgets, and no method gains 1 point |
| A8 | Balanced fine-tuning does not repair the over-training loss on `aglen`, `target` | Held (−0.06 ± 0.39, −0.26 ± 0.48; ER +3.1, +3.2); unpredicted real loss on `rounds` (−0.83 ± 0.34) |
| S1 | `seed` has the highest share of close later-task neighbours with the opposite label among the natural streams | **Failed**: third (0.14), behind `rounds` (0.29) and `active` (0.23); the explanation is refuted by two of three registered criteria |
| S1 | ...at least twice that of `aglen` and `family`; agreement exceeds conflict by more on `rounds` than on `seed` | Held |
| S2 (a) | At memory 200 no method closes more than a quarter of the gap on `seed` | **Failed** narrowly (ER w = 0.03: 0.30 [0.20, 0.43]) |
| S2 (b) | ER at its best weight closes more with memory, over half at full | Held (0.30, 0.51, 0.63, 1.12) |
| S2 (c) | Default PDCL below ER at the best weight from 1,000 on, real at full | Held (nulls at 1,000 and 3,000; −1.25 ± 0.33 at full) |
| S2 (d) | Oracle above default PDCL at memory 200; split not | **Failed**: oracle −0.55 ± 0.51, split −1.15 ± 0.62 |
| S2 (e) | ER's loss on the newest task persists at 1,000 and is smaller at full | Held with caveats: it grows to 3,000 (−3.4, −4.7), and "smaller at full" (−2.8) holds at the point estimate only |
| S3 | Reversed and random variants: fine-tuning forgets at least 6 points and ends 3 below joint; ER and PDCL gain less than 1 | Held on reversed; on random ER **failed** narrowly (+1.05 ± 0.37) |
| A3 | A stronger encoder: fine-tuning still forgets less than 6 points on `rounds`, and ER and PDCL stay within two standard errors of it there | Held in all three parts (2.69 ± 0.46; ER −0.39 ± 0.41; PDCL +0.16 ± 0.12). The accuracy target itself was **not reached** by any candidate |
| A4 | Regression: `agrate` has by far the largest conflict and the largest forgetting; rank order of the four streams by forgetting equals that by conflict | Forgetting part held (0.79 MSE against at most 0.28); conflict part **failed** (`rounds` 0.53 above `agrate` 0.39); rank order **failed** |
| A6 | Masked ER above plain ER on `aglen` (the user's) | **Failed, reversed** (−0.71 ± 0.19, −1.21 ± 0.22) |
| A6 | Masked PDCL's shortfall to the best weight on `skew:0.9` smaller than plain's (the user's) | **Failed, reversed** (−1.40 to −2.65 and −2.36) |
| A6 | My expectation: less than half of the harm and shortfall removed | Held in the letter only; I expected a small help and masking hurt |
| M1 | Memorised antibodies (the user's): forgetting on unseen at most 0.40 of seen, and joint − fine-tuning on unseen at most half of seen, on `seed` and `seed:random` | **Not supported**: `seed` refuted narrowly (0.72 [0.49, 1.05]); `seed:random` 0.28 on forgetting but 0.70 on the gap. My expectation that it would hold **failed** |
| M2 | Forgetting falls monotonically with R (the user's) | Held (14.7, 8.6, 3.6, 1.1, 0.5) |
| M3 | The hypothesis explains `aglen`, `family`, `target` only if they memorise less or forget as much on seen | **Not explained** for `aglen` and `family` (same memorisation, 0.47 and 0.39 of the forgetting); neither clause met for `target` |
| M4 | Validation-seen flat or rising while validation-unseen falls with test accuracy (the user's) | **Refuted**: seen −1.15 ± 0.43, unseen +0.60 ± 0.51, test −2.95 ± 0.20 |
| A2 (a) | Paper's metric: ER below fine-tuning and PDCL on `aglen`, `target` at memory 200; cost shrinks with memory | **Failed**: ER above both on `aglen` (+0.66 ± 0.15), nulls on `target`; no cost to shrink |
| A2 (b) | Gains of ER and PDCL on the skew dial smaller than in final accuracy, real only from swing 0.80 | **Failed**: about twice as large, real from 0.60 (ER) and 0.40 (PDCL); a label-prior effect |
| A2 (c) | ER above PDCL on held-out tasks where forgetting is real | **Failed**: 1 of 3 streams (`skew:0.9` +1.22 ± 0.47; `skew:0.95` a null; `agrate` −1.52 ± 0.70) |
| A2 (d) | Oracle's gain over default PDCL smaller than in final accuracy, maybe a null | **Failed**: +1.9 ± 0.5 and +2.7 ± 0.5 on `skew:0.9`, `0.95`; newly real on `skew:0.8` |
| U1 (a) | On unseen antibodies, tuned replay has no real gain at memory 200 on either seed-antibody stream | **Failed** on `seed:random` (+1.45 ± 0.54); held on `seed` (+0.00 ± 0.36) |
| U1 (b) | Its gain on unseen antibodies grows with memory and closes at least half of the gap on `seed:random` at full memory | Held (+1.45, +2.07, +3.15, +3.90; share 1.00 [0.88, 1.10]) |
| U1 (c) | The share of the gap closed is smaller on unseen than on seen antibodies at every size | **Failed**: smaller in 7 of 8 cells but the shares are about equal; one difference excludes zero |
| U1 (d) | PDCL level with tuned replay on unseen antibodies up to memory 3,000, behind at full on `seed:random` | **Failed**: behind at every size on `seed:random` (−1.1 to −1.5); level at every size on `seed` |
| U1 (e) | PDCL never loses on the newest task; ER at weight 1 does from memory 1,000 | **Failed**: PDCL loses in 3 of 16 cells (`seed:random`, seen); ER loses in all 8 seen cells and 1 of 8 unseen |
| U2 (a) | Paper's metric: at memory 200 no method gains a real point on `seed`, `seed:random`, `family` | **Failed**: 3 of 12 cells real (`family` ER w=1 +1.74 ± 0.32 and w=0.3 +1.85 ± 0.46; `seed:random` ER w=0.03 +0.45 ± 0.16) |
| U2 (b) | Held-out accuracy on the seed streams is at M1's unseen level (58–63%) | **Failed** on `seed` (51–52%, 9–10 points below); held on `seed:random` |
| U2 (c) | Larger memory gains for PDCL on no stream; for full-memory ER only on `seed:random` | **Failed**: PDCL gains on `seed:random` and `active`; ER also gains on `active` |
| U2 (d) | PDCL nowhere really below fine-tuning | Held (0 of 60 cells) |
| U2 (e) | On `active` the differences sit on held-out tasks whose binder rate differs from the last trained task's | **Failed as worded**: 7 of 12 by-task differences real, two with the wrong sign, and the largest on held-out task 0, not the furthest-rate task |
| P1 | Held-out constraints close at least half of the oracle's gain on `skew:0.9`, `skew:0.95`, `agrate` | **Failed as stated**: held on `agrate` (100%, 74%); failed on `skew:0.9` at 1,000 (−90%); three skew cells had no oracle gain to close |
| P1 | Held-out constraints keep safety on `aglen` | Held (−0.1 ± 0.3, +0.5 ± 0.4) |
| P2 | The model-chosen stream's binder rate falls from round 1 to 3, swing at least 0.40 | Held (0.75, 0.52, 0.29; swing 0.46) |
| P2 | ER and PDCL gain over fine-tuning | ER **failed** (−0.1 ± 0.4, a null); PDCL held (+0.5 ± 0.2) |
| P2 | Balanced fine-tuning recovers at least half of ER's gain | **Not testable** (no ER gain); balanced is −1.4 ± 0.4 below fine-tuning |
| T1 (a) | Fine-tuning's forgetting grows with T | Held (10.9, 14.7, 16.8, 17.8; T = 16 minus T = 2 is +6.94 ± 1.56) |
| T1 (b) | joint − fine-tuning grows with T | Held (+2.20 ± 0.35 to +5.35 ± 0.99; the difference +3.15 ± 0.89, nearly all of it between T = 2 and 4) |
| T1 (c) | ER − fine-tuning at memory 200 falls with T and is negative at T = 16 | **Failed, reversed**: slope +0.79 ± 1.26, and +1.03 ± 1.00 at T = 16, real and positive |
| T1 (d) | PDCL − fine-tuning at or above zero at every T; PDCL − ER rises with T | First half held (positive and real in 7 of 8 cells, negative in none); second half **failed, reversed** (−0.97 ± 0.96 at memory 200, real; −0.33 ± 1.21 at 1,000) |
| T1 (e) | Allocation real at T = 8 or 16 at memory 200 | **Null** in all 16 cells (−0.43 to +0.31 in final accuracy); PDCL's third claim is a null at every stream length tried |
| P2 | Registered after measuring the stream: fine-tuning forgets 8 to 18 points; ER +1.5 to +4; PDCL below ER; balanced +1 to +3.5 | All four **failed** (forgets 2.2; ER null; PDCL − ER +0.6 ± 0.4; balanced −1.4) |
| T2 (a) | Default's ε and memory loss fall from T = 4 to 16; split's ε falls by less than half as much | **Failed**: split's ε falls 109% (memory 200) and 88% (1,000) of the default's fall; only the oracle's ε rises with T |
| T2 (b) | Split's final duals at least 3× the default's at T = 16 | Held by four orders of magnitude (101.3 ± 11.6 against 0.009 ± 0.002 at memory 200) |
| T2 (c) | Split beats default PDCL at T = 16, memory 200 | **Failed**: −0.09 ± 0.82, a null with the point estimate on the wrong side |
| T2 (d) | Split closes at least half of PDCL's deficit against ER at T = 16 at both memory sizes | **Failed**: −14% at memory 200; at 1,000 the deficit itself is not real (+0.95 ± 1.07), so nothing to close |
| T2 (e) | Oracle at or above split everywhere; neither below fine-tuning anywhere | Held (oracle − split +0.67 to +1.36; 0 of 8 cells below fine-tuning) |
| T2 | Registered consequence: if (c) and (d) fail, the memorised-constraints account does not explain PDCL's deficit on a long stream | Both failed, so it does not, and no other account has been tested |
| T3 (a) | At T = 16 accuracy rises with the replay weight up to 1; the best weight is 1 or 3 at both memory sizes | **Failed** on both clauses: not monotone, and the best weight is 0.01 (memory 200) and 0.1 (1,000); ER(1) − ER(0.01) is −0.12 ± 0.70 and +0.27 ± 0.60 |
| T3 (b) | PDCL is within two standard errors of the ER arm at its own mean dual in all four cells | **Failed** in 1 of 4: T = 16, memory 1,000, PDCL − ER(0.1) = −1.02 ± 0.55, real against the prediction |
| T3 (c) | The matched-weight arm reproduces PDCL's deficit against ER(1) at T = 16 | **Failed** at both sizes: at memory 200 there is no real deficit to reproduce (+0.45 ± 0.75); at 1,000 the matched arm is 0.29 above ER(1) |
| T3 (d) | PDCL − fine-tuning stays positive and real at T = 16, memory 200, where ER(0.01) is a null | First half held (+0.82 ± 0.41); second half **failed**: ER(0.01) is +1.38 ± 0.82, real and larger, and all six weights beat fine-tuning there |
| T3 (e) | The split-seed best fixed weight beats PDCL at T = 16 at both memory sizes | **Failed** in 1 of 2: held at memory 1,000 (+1.02 ± 0.55), a null at 200 (+0.44 ± 0.77) |
| T3 | Registered consequence: if (b) and (c) fail, the duals' size is not the cause | Both failed, so it is not; after T1, T2 and T3 the cause is unknown |
| T4 (a) | Frozen-dual PDCL is within two standard errors of ER at the same weight at both memories | **Failed** at memory 200 (−0.66 ± 0.48); held at 1,000 (+0.18 ± 0.46) |
| T4 (b) | Frozen duals beat default PDCL at memory 1,000, and forget less on tasks 0-7 | **Failed**: +0.44 ± 0.56 in final accuracy (null); the forgetting half held (−1.34 ± 1.24) |
| T4 (c) | Uniform partition (alpha 0) is within two standard errors of the default at both memories | Held (+0.47 ± 0.70, −0.31 ± 0.44) |
| T4 (d) | Warm-started duals are within two standard errors of the default, and decay below 0.01 on tasks 0-7 | Held (+0.53 ± 0.78, −0.46 ± 0.92; dual 0.0015) |
| T4 (e) | Frozen duals close at least half of PDCL's deficit against ER(1) at memory 1,000 | **Failed**: there was no deficit in this repeat (ER(1) − PDCL +0.29 ± 0.54) |
| T4 | Registered consequence: if (b) fails, the recency skew is not the cause | It failed, so it is not; after four accounts the cause is unknown |
| T7 (e) | Frozen ESM-2 650M on the rounds: held-out accuracy peaks and falls by at least 1 point | **Failed**: falls 0.07 (peak 65.79 at step 9,000), although validation loss climbs 0.56 → 1.29 |
| T7 (e) | SeqCNN on `target` as environments: held-out accuracy peaks and falls by at least 1 point | **Failed**: held-out accuracy is near chance throughout (48-51%, majority class 53.9%) and rises after step 500 |
| T7 (f) | Validation-loss selection beats validation-accuracy selection, ESM-2 | **Failed, reversed**: −0.76 ± 0.47 (two SE) |
| T7 (f) | Validation-loss selection beats validation-accuracy selection, `target` | **Failed, reversed**: −2.10 ± 0.93 (two SE) |
| T7 | Registered consequence: the paper must narrow its recommendation to the SeqCNN on the rounds | It does |
| T6 (a) | PDCL − FT within two SE in held-out AUROC at 3,000 and 15,000 steps | **Failed** at 3,000 (−0.0017 ± 0.0014, real, two SE; 9 of 10 seeds negative); held at 15,000 (−0.0006 ± 0.0056). Balanced accuracy, MCC and accuracy are nulls at both |
| T6 (b) | ER below FT in AUROC at 3,000 | Held (−0.0257 ± 0.0043) |
| T6 (c) | Joint ERM above every sequential method in AUROC at 15,000 | Held (+0.058 to +0.062) |
| T6 (d) | Rerun accuracy differences agree in sign with the paper | Held (8 of 8 real differences) |
| T5 (a) | Leave-one-round-out PDCL − FT within two SE in at least 5 of 6 training orders, and at most 0.5 in all | **Failed** on the first clause (4 of 6; the two real cells favour PDCL, +0.30 ± 0.23 and +0.27 ± 0.21, two SE); held on the second (all within ±0.30) |
| T5 (b) | ER below FT in at least 5 of 6 orders | Held: 6 of 6, real in all (−1.16 to −1.89) |
| T5 (c) | Whole stream: PDCL − FT never really negative over 24 orders; FT forgets under 6 points in at least 20 | Held: 0 of 24 negative; forgetting 2.45 to 4.10 in all 24 |
| T5 (d) | Budget-matched ER still below FT at 3,000 steps, recovering under half of ER's loss | Held: −2.82 ± 0.96, recovery −0.43 |
| T5 (e) | Budget-matched ER's stored examples stay memorised (loss under 0.1) | Held: 0.073 at 3,000 steps, 0.0025 at 15,000 |

## 7. Proposed story and figures for the paper

Keep the paper's three findings and add one section, "How far does the idea go?".
The honest arc is: the benchmark sits at the easy end of a retention dial; PDCL's merit
there is restraint, not repair; its own two further claims (allocation, sample-level
selection) are nulls on this data; and where forgetting is real and the stream is long,
it is replay, not PDCL, that repairs it — for a reason we could not find.

1. **Figure A, the dial** (`fig_f3_dial`): gain of ER and PDCL over fine-tuning against
   binder-rate swing, alternating and gradual, with the real rounds marked at 0.20.
2. **Figure B, safety against tuning** (`fig_e2_weight`): final accuracy against the
   fixed replay weight on five streams, with PDCL and fine-tuning as bands.
3. **Figure C, memory size** (`fig_r1_memory`): ER and PDCL minus fine-tuning against
   memory size on `aglen`, `target`, `rounds`.
4. **Figure D, honest constraints** (`fig_f1_differences`, `fig_f1_duals`): default PDCL,
   oracle and split against the best fixed weight.
5. **Figure E, stream length** (`fig_t1_tasks`, drawn): fine-tuning's forgetting and the
   joint gap against the number of tasks, then replay's and PDCL's gains at memory 200
   and 1,000. It carries the negative result that matters most for the idea: the gains
   do not grow with stream length, and PDCL's deficit against replay does.
6. **Figure F, the account that failed** (`fig_t2_constraints`, drawn): replay, default
   PDCL, held-out constraints and the oracle against fine-tuning at 4 and 16 tasks. The
   deployable variant sits at the default; even the oracle only reaches replay.
7. **Figure G, the dial that flattens** (`fig_t3_dial`, drawn): replay's gain over
   fine-tuning against the fixed replay weight at 4 and 16 tasks, with PDCL as a band.
   At four tasks tuning the weight is worth 2.5 points; at sixteen no two weights
   differ, and PDCL sits at or below the band.
8. **Table, bias against memory** (H2): ER, PDCL and balanced fine-tuning on the dial
   and on `agrate`.

Two things any draft must state rather than bury. First, the metric: everything above
is retention on tasks trained on, and on the paper's own held-out metric much of it
reverses or vanishes (A2, U2, section 10). Second, the one natural stream that forgets
(whole seed antibodies, 9.8 points) has no explanation: conflicting neighbours and loss
of memorised antibodies were both tested and neither is supported (S1, M1, M3), while
spreading an antibody's designs over tasks removes the forgetting (M2, `fig_m2_rehearse`).

Supporting: `fig_e1_gain`, `fig_e3_allocation`, `fig_h1_long`, `fig_h3_init`,
`fig_h4_selection` (H4, our variant), `fig_g1_tradeoff`, `fig_m4_seen_unseen`.

## 8. Limits

- The labels are the sign of a computed binding estimate, one dataset, one network.
- The `skew`, `drift` and `hetero` streams are constructed; `agrate` uses the labels to
  group antigens. Only `rounds`, `aglen` and `target` are natural.
- "Best fixed weight" was picked on the seeds it was scored on in E2, F1 and H1; V3 redoes those comparisons with split seeds and the text above uses the split-seed numbers where they differ.
- Two repeats of the same run on these shared GPUs differ slightly, so comparisons across
  experiments are within seed noise, not exact. Within an experiment all methods were
  rerun together. T4 measured how much: rerunning the T = 16 configuration moves a
  seed's final accuracy by 0.6 to 1.2 points (standard deviation of the per-seed change
  between repeats), the size of the effects under study. The standard errors already
  contain this noise, so the two-standard-error rule stays valid, but a single difference
  just beyond it can come and go between repeats: PDCL − ER(1) at T = 16, memory 1,000
  was real in T1 and T3 and a null in T4. Claims that rest on one such difference are
  marked in sections 3 and 4.
- The long E1 sweep has five seeds; H1 repeats its natural streams with ten.
- G3 could be computed only where per-task validation loss was logged (F1, F2).
- V1 is one benchmark (sequential MNIST) with settings the paper leaves open taken from
  Mammoth; the paper gives its numbers only as bars without error bars. It shows our
  PDCL works, not that the paper's margin over replay reproduces: with our replay
  baseline that margin is a null.
- V2 rests on one assumption the paper does not settle (a new task's examples are first
  stored at random) and on three smaller choices listed in `findings_v2.md`.
- V4 covers fine-tuning, ER and PDCL at default settings on two streams with five
  seeds. The options that exist only in the batched trainer (oracle and held-out
  constraints, fixed weights, full memory, selection rules) have no reference
  implementation. A trainer effect below about one point per replay cell could not be
  detected.
- The same seed trained in a different batch composition differs by up to 2.9 points per
  run (P1); 4 of 21 cells rerun from F1 moved beyond two standard errors, without
  changing sign.
- A1's chance counts treat cells as independent; cells sharing a baseline are not.
- A5's crossover depends on where the line is drawn (0.1) and on reading the duals at
  the last step; averaged over the last phase 8 of 10 seeds are already above 0.1 at
  memory 200.
- P1's memory-3,000 arms use a staging pool of 3,000 (as R1 did); memory 1,000 keeps the
  default pool.
- P2 is one simulated stream, with one scoring model and seed, and a random first round
  that contains nearly every antigen; a campaign that starts narrow could behave
  differently.
- A7's "family" is our own clustering of antigen sequences (shared 4-mers), because the
  data's target label has only two values; its `seed` result is at memory 200 and replay
  weight 1 only, and its explanation was read off after the results. The A7 sweep was
  started a few seconds before its registration was committed, killed inside its first
  batch, deleted unread and rerun from nothing.
- A8's rerun of ER is 0.39 ± 0.18 above H1's on `aglen` (replay draws depend on which
  runs train together); fine-tuning reproduces H1 exactly.
- The seed-antibody stream is one grouping of one dataset. Why it forgets is open after
  S1. On it the same seeds give PDCL − fine-tuning of +0.59 (A7), +1.03 (S2) and +0.86
  (a repeat), depending on which runs share a batch; S2's memory-200 numbers are the
  most favourable of the three. S2 ran on GPU 0, not GPU 6 as its registration says.
- Every final accuracy in this study is measured on a validation split that shares seed
  antibodies with training and is about 8 points above accuracy on unseen antibodies
  (M1). Differences between methods on unseen antibodies were measured only in M1, with
  full-memory ER and PDCL at memory 200.
- M1's split trains on about 64% of a task, so its absolute numbers differ from other
  experiments; its verdict on `seed` is at the edge of the bar. M2 has one stream
  assignment per R.
- A4 clips ΔΔG at the 1% and 99% quantiles (decided before any run), tunes nothing for
  regression, and tests its rank prediction on four streams.
- A6 masks residues independently (the fraction varies per example) and PDCL's dual
  update sees the masked loss while its constraint level comes from the unmasked loss.
- The two metrics answer different questions. Final accuracy is retention on tasks the
  model trained on (and on a validation split that shares seed antibodies with
  training); held-out accuracy is transfer to a task never trained on. On streams whose
  tasks differ in binder rate the held-out number is dominated by the label prior of the
  last task trained, and on new-antigen streams it is below 50% for every method, so
  neither says much there. A2's oracle reads validation splits that also select the
  checkpoint.
- U2's `active` gains and A2's skew gains are label-prior effects; `seed`'s held-out
  accuracy is near chance-plus, so that stream says nothing under this metric. One
  in-flight batch of 96 U2 runs was retrained after a GPU resplit.
- A3 found no model that clears the registered target, so "the rounds are easy for a
  stronger model too" is shown only up to about one point of extra accuracy, with
  frozen or small protein language models and a separate trainer. Its search ran one
  arm more than the registration allows, and its trainer was edited during the
  campaign (the continual runs are single-hash; the search arms mix hashes, with
  per-hash means within seed noise).
- T1 varies the number of tasks on one stream only (`seed:random`), keeping the total
  data fixed, so a longer stream also means smaller tasks and more total training
  (16,000 steps at T = 16 against 2,000 at T = 2); it does not separate stream length
  from task size. Its "±" is two standard errors throughout, unlike the rest of this
  file, as is T2's.
- T2's deployable variant keeps half of the memory out of the gradient, so at memory
  200 and T = 16 its constraint level rests on about seven examples per task; a larger
  held-back share, or holding back whole tasks, was not tried. Its oracle reads
  validation data during training and is not a method. Both run on one stream
  (`seed:random`), at two stream lengths.
- T3's weight dial is six points a factor of three apart, so "the matched weight" is
  resolved to a grid point: PDCL's dual of 0.0645 sits just above the 0.0548 midpoint
  and is matched to 0.1, where the prediction fails, while the neighbouring 0.03 would
  have held it (−0.26 ± 0.58). The pre-committed rule decides it, and PDCL is below
  every grid weight in that cell either way. T3 also finds no real difference between
  any two weights at T = 16, so its dial cannot rank them.
- The oracle in F1 uses validation data during training. It shows what honest
  measurement would buy; it is not a method.

## 10. The same results on the paper's metric (A2)

Leave one task out, train on the other three in order (1,000 steps each), report test
accuracy on the held-out task at the checkpoint of lowest validation loss in the final
phase, average over the four choices; ten seeds. "Old" is whole-stream final accuracy.
All four of my registered predictions failed: held-out accuracy is not a weaker copy of
final accuracy.

| Stream | ER − fine-tuning, old | new | PDCL − fine-tuning, old | new | PDCL − ER, old | new |
|---|---|---|---|---|---|---|
| `rounds` | +0.30 ± 0.35 | **−1.76 ± 0.40** | +0.08 ± 0.24 | −0.05 ± 0.13 | −0.22 ± 0.24 | **+1.71 ± 0.37** |
| `aglen` | **−2.48 ± 0.49** | **+0.66 ± 0.15** | +0.24 ± 0.15 | −0.15 ± 0.13 | **+2.72 ± 0.45** | **−0.81 ± 0.16** |
| `target` | **−1.62 ± 0.60** | +0.01 ± 0.58 | **+0.84 ± 0.37** | +0.03 ± 0.30 | **+2.46 ± 0.36** | +0.02 ± 0.58 |
| `agrate` | **+10.31 ± 0.50** | **−5.33 ± 0.86** | **+5.65 ± 0.33** | **−3.81 ± 0.58** | **−4.66 ± 0.48** | **+1.52 ± 0.70** |
| `skew:0.6` | −0.79 ± 0.46 | **−0.98 ± 0.17** | −0.01 ± 0.15 | −0.18 ± 0.13 | +0.78 ± 0.52 | **+0.80 ± 0.23** |
| `skew:0.8` | +0.95 ± 0.55 | **+4.87 ± 0.60** | +0.02 ± 0.45 | **+3.90 ± 0.52** | −0.93 ± 0.47 | **−0.97 ± 0.42** |
| `skew:0.9` | **+5.44 ± 0.42** | **+12.74 ± 0.94** | **+4.07 ± 0.34** | **+11.52 ± 0.82** | **−1.37 ± 0.39** | **−1.22 ± 0.47** |
| `skew:0.95` | **+8.89 ± 0.47** | **+17.78 ± 0.61** | **+7.43 ± 0.43** | **+17.85 ± 0.71** | **−1.46 ± 0.31** | +0.07 ± 0.41 |

- **On the real rounds the paper's finding reappears.** Held-out accuracy: joint 66.6,
  fine-tuning 65.9, ER 64.1, PDCL 65.8. Replay at memory 200 is 1.76 ± 0.40 below
  fine-tuning and PDCL sits at fine-tuning; final accuracy showed no difference.
  Replay's cost shrinks with memory (−1.05 ± 0.42 at 1,000, −0.66 ± 0.26 at 3,000,
  +0.10 ± 0.28 at full) but never becomes a gain, where final accuracy showed +2.0 to
  +3.9. Fixed weights of 0.01 to 0.3 equal fine-tuning; weights 1 and 3 are below it.
  No continual method beats fine-tuning on a held-out round.
- **New antigens:** on `aglen` and `target` every method is at 47 to 49% on the held-out
  task. "Replay hurts and PDCL avoids it" reverses by under a point on `aglen`
  (ER +0.66 ± 0.15 above fine-tuning, PDCL 0.81 ± 0.16 below ER) and is a null on
  `target`; memory size does nothing. At this accuracy the differences say little.
- **Skewed streams and `agrate` measure the label prior.** On `skew:0.95` fine-tuning
  scores 5.9, 94.6, 10.8 and 6.5% on the four held-out tasks, and ER − fine-tuning is
  +33.1 ± 1.1 on held-out tasks with a high binder rate and +2.5 ± 1.1 on those with a
  low one. On `agrate` every sign reverses, joint training included, and the reversal
  is carried by one held-out task (the one with binder rate 0.86: fine-tuning 66.9,
  ER 36.0, joint 29.8). These numbers are not evidence about generalisation; the caveat
  was registered in advance. Predicted positive rates were not logged, so the reading
  rests on accuracies.
- **What survives the change of metric:** PDCL is never above replay at the split-seed
  best of six weights (`rounds` −0.13 ± 0.16, `skew:0.6` −0.18 ± 0.13, `skew:0.8`
  −1.39 ± 0.43, `skew:0.95` +0.36 ± 0.51, `aglen` −0.75 ± 0.14); no single weight stays
  within 0.5 of PDCL on every stream; the oracle is above default PDCL on `skew:0.9`
  and `0.95` (+1.9 ± 0.5, +2.7 ± 0.5) and at fine-tuning on `aglen`; PDCL equals
  fine-tuning on the easy streams (PDCL − fine-tuning is a null in 11 of 12 memory-size
  cells).
- **What does not:** replay's harm on new-antigen streams and PDCL's avoidance of it
  (reversed or null); gains from a larger memory (nulls on `aglen` and `target` at every
  size, and for PDCL on `rounds`); PDCL below ER on `skew:0.95` (a null); the held-out
  constraint variant (split − default is −0.9 ± 0.4 and −3.3 ± 0.5 on `skew:0.9` and
  `0.95`).
- Predictions: (a) ER below fine-tuning and PDCL on `aglen`, `target` at memory 200,
  shrinking with memory: **failed**. (b) Gains on the dial smaller than in final
  accuracy and real only from swing 0.80: **failed** (about twice as large; real from
  0.60 for ER and 0.40 for PDCL). (c) ER above PDCL where forgetting is real:
  **failed** (1 of 3 streams). (d) Oracle's gain smaller, possibly a null: **failed**
  (not smaller; newly real on `skew:0.8`).
- About 200 differences are tested here; roughly 8% would cross two standard errors by
  chance.

**The later natural streams on the same metric** (U2; four of my five predictions
failed). Held-out accuracy, and the method minus fine-tuning under both metrics:

| Stream | Fine-tuning, held-out | ER w=1, memory 200 | PDCL, memory 200 | ER w=1, full | PDCL, full | (old: ER w=1, 200) |
|---|---|---|---|---|---|---|
| `seed` | 51.3 | −0.34 ± 0.46 | +0.30 ± 0.27 | +0.35 ± 0.31 | +0.33 ± 0.21 | +0.75 ± 0.48 |
| `seed:random` | 59.0 | **−0.61 ± 0.20** | +0.30 ± 0.18 | **+1.52 ± 0.21** | **+1.41 ± 0.25** | **+1.05 ± 0.37** |
| `family` | 48.1 | **+1.74 ± 0.32** | +0.17 ± 0.37 | +0.81 ± 0.48 | +0.08 ± 0.39 | **−1.95 ± 0.45** |
| `active` | 64.8 | +0.14 ± 0.34 | **+1.27 ± 0.19** | **+3.27 ± 0.20** | **+2.01 ± 0.13** | −0.08 ± 0.41 |

- **A memory method does beat fine-tuning on natural streams under this metric**, which
  A2's four streams had not shown: on `active` every memory arm gains (+0.9 to +3.3), on
  `family` replay at memory 200 gains +1.7 ± 0.3 (where it *lost* 2.0 in final
  accuracy), and on `seed:random` from memory 1,000 on (+0.8 to +1.5).
- **The `active` gains are a label prior again**, not retention: they sit on the
  held-out task whose binder rate (0.54) the last trained task (0.29) mispredicts, where
  fine-tuning drops to 60.2% and joint training gains +9.8.
- **On `seed`, the stream that forgets most in retention, held-out accuracy is flat**
  (51 to 52% for all ten arms, joint only +1.06 ± 0.42 above fine-tuning) and 9 to 10
  points below M1's unseen-antibody accuracy: its tasks are ordered by first design
  round, so a held-out task is systematically unlike the trained ones. `seed:random`
  matches M1's unseen accuracy within a point.
- **PDCL is below fine-tuning in none of the 60 cells**, and beats replay where replay
  overshoots (`active` and `seed:random` at memory 200, +0.9 to +1.1); it is 1.6 below
  replay on `family` and 1.3 below full-memory replay on `active`. Restraint again, not
  retention.

## 9. What the fifth round changed in earlier claims

- The rounds results do not hinge on the order of the environments (T5). Over the six
  training orders of the paper's metric, PDCL − fine-tuning runs from −0.13 to +0.30 and
  is never really negative (pooled +0.14 ± 0.08, two SE, not registered); ER is really
  below fine-tuning in every order. Over all 24 whole-stream orders fine-tuning forgets
  2.5 to 4.1 points and PDCL is never really below it. ER's loss at 3,000 steps is not a
  replay-budget artefact: with the same examples per step as fine-tuning it is still
  2.8 points below, its stored examples still memorised; at 15,000 steps the smaller
  loss does disappear under the matched budget.

- "PDCL equals fine-tuning" holds on accuracy, balanced accuracy and MCC at both lengths
  (T6), but on ranking metrics at 3,000 steps PDCL is really lower by a fifth of an AUROC
  point (−0.0017 ± 0.0014, two SE; AUPRC −0.0035 ± 0.0024). PDCL beats fine-tuning on no
  metric at either length. ER's loss against fine-tuning shows in every metric
  (AUROC −0.026 at 3,000 steps).

- **"Select by validation loss" is narrowed to the setting it was found in** (T7, both
  registered predictions failed in both settings, (f) reversed). With a frozen ESM-2 650M
  on the rounds, held-out accuracy does not decay (it falls 0.07 points after its peak)
  although validation loss climbs from 0.56 to 1.29, so following the loss stops early
  and costs 0.76 ± 0.47 points (two SE) against validation-accuracy selection. With the
  SeqCNN on the `target` grouping as environments, held-out accuracy is near chance
  throughout and validation loss stops at its worst point (−2.10 ± 0.93). The paper's
  first finding stands for the benchmark's SeqCNN on the four rounds; as a general
  recommendation it is withdrawn. What generalises is weaker: no validation rule on the
  training rounds reliably tracks held-out accuracy, so a result should be reported with
  its training length.

- "Sample-level selection is harmful / worse than random" is withdrawn as a claim about
  the idea. By the paper's rule it is a null in 13 of 16 cells, slightly negative on
  average (V2). The old result stands only for our first variant.
- "One mechanism explains both" is narrowed. Memorisation explains replay's harm on
  new-antigen streams and PDCL's shortfall at memory 200 to 400. At memory 1,000 and
  3,000 on the skewed streams there is no shortfall, the oracle does not help, and
  held-out constraints hurt; they help only on `agrate` (P1, A5).
- "Tuned replay is at or above PDCL everywhere" becomes "ahead at memory 200 under
  strong skew and on `target` at long training; a null on `rounds`, `aglen`,
  `skew:0.6`, `skew:0.8` and at larger memory" (V3, A5, P1).
- "PDCL equals fine-tuning on `aglen`" becomes "0 to 0.5 points above" (V4).
- "Forgetting needs a shifting binder rate" becomes "a shifting binder rate for inputs
  the model cannot tell apart"; swing alone does not place a stream on the dial (P2).
- "The natural streams have nothing to forget" no longer holds: grouping by seed
  antibody forgets 9.8 points (A7). What holds is that the design rounds, the antigen
  groupings and the model-chosen stream do not, and that at memory 200 no method
  closes a third of the gap on the one that does. With a large memory it is repaired
  (S2), which also qualifies "no setting where memory methods help on natural streams".
- "PDCL's shortfall at small memory is memorised constraints" holds on the skew streams
  only: on `seed` at memory 200 the oracle does not beat default PDCL (S2). On a long
  stream it does not hold either: measuring the constraints off the memory is a null
  (deployable variant) and only a null against replay (oracle), so PDCL's deficit there
  is an effect with no account (T2). The second account, that PDCL is simply replay at
  a very small weight, also failed: it is below every fixed weight where the deficit is
  real, and the weight itself stops mattering at sixteen tasks (T3).
- "PDCL's deficit against replay grows with the number of tasks" and "PDCL is really
  below the weakest and the matched fixed weight at sixteen tasks" are withdrawn as
  stated: each rests on one ten-seed repeat, and a third repeat of the same configuration
  (T4) moved the memory-1,000 deficit from −0.73 to −0.29. What stands is a deficit of
  about 0.65 points at sixteen tasks and both memory sizes over three repeats, with no
  account after four tested ones (T2, T3, T4).
- "PDCL is safe where a fixed replay weight is not" does not hold on a long stream: at
  sixteen tasks and memory 200 all six fixed weights beat fine-tuning really, and
  PDCL's gain is the smallest of the seven memory arms (T3).
- Why the seed-antibody streams forget is reported as an effect with cause unknown:
  neither conflicting neighbours (S1) nor memorised antibodies (M1, M3) is supported,
  although spreading an antibody's designs over tasks removes it (M2).
- New and affecting everything above: validation accuracy is about 8 points higher on
  seen than on unseen seed antibodies (M1), so absolute accuracies here are optimistic
  about new antibodies; this does not account for the paper's over-training finding
  (M4).
- "Allocation is a null" is limited to the default setting (A1). It now also covers stream
  lengths of 2, 4, 8 and 16 tasks at two memory sizes, sixteen cells with nothing real
  in either direction (T1).
- "Replay with a small memory degrades as the stream lengthens" is refuted before it
  was ever claimed: at sixteen tasks ER at memory 200 still keeps about a point of
  final accuracy and three points of retention over fine-tuning (T1, prediction (c)
  failed, reversed). What does grow with stream length is PDCL's deficit against
  replay.
- The safety count is 2 below fine-tuning of 103 (177 with later experiments, T1 and
  T2 included), not of 101 (A1).
- "Replay with a small memory hurts on new-antigen streams and PDCL avoids it" and
  "a large memory repairs it" are statements about retention only. On a held-out task
  they reverse slightly (`aglen`) or vanish (`target`), and on a held-out round a larger
  memory only removes replay's cost (A2). PDCL's "safety" on the paper's metric is
  shown on the real rounds (+1.7 ± 0.4 over replay, equal to fine-tuning), not on new
  antigens.
- Unchanged in retention terms: why the rounds are easy, PDCL's safety with a small memory, replay's harm
  at memory 200 and its disappearance with memory size, the output-bias result (H2),
  and the long-training result (H1). None of the earlier experiments is affected by a
  bug (V1) or by the trainer (V4).

---

# Designs as pre-registered (unchanged)

## 0. Designs, fixed before any PDCL number was seen

Written on 2026-11-21 before any run of this study. What I had seen by then: the paper,
and one sentence from a pilot of another session ("PDCL forgets 2 points less than
fine-tuning on the antigen grouping"). I had seen no other number on any stream below.

**Why the rounds are easy** (data profile, no training): 97–100% of a later round's
examples have an antigen that also occurs in round 1 or 3, and 68–97% share a seed
antibody with another round, while the designed chains themselves are disjoint. The
binder rate of an antigen ranges from 0 to 1. The input-to-label structure is carried by
antigen and seed, and every round has the same ones. So fine-tuning has little to forget.

**PDCL's idea, as three claims that can each fail:**

1. *Replay weight set by need.* The dual variable of an earlier task is zero while its
   constraint holds and grows when it is violated, so PDCL should act like fine-tuning
   when retention is cheap and like replay when it is expensive.
2. *The dual variable is a readout* of how costly a task is to retain.
3. *Memory follows the dual variables*, which should matter when tasks differ in cost and
   the memory is small.

**Streams** (`domainbed/streams.py`). Same 10,606 examples, regrouped into tasks:

| Stream | What changes between tasks | Natural? |
|---|---|---|
| `rounds`, `rounds:3210` | little (the paper's stream, and reversed) | yes |
| `aglen` | antigens (none shared), binder rate flat | yes: a campaign that moves to new antigens |
| `target` | HIV-1, then three groups of SARS-CoV-2 antigens (none shared) | yes |
| `skew:Q`, Q in 0.5, 0.6, 0.7, 0.8, 0.9, 0.95 | binder rate only, alternating; Q=0.5 is a random split | controlled dial |
| `agrate` | antigens (none shared) and binder rate rising 0.22 to 0.86 | stress test, uses labels |
| `hetero` | binder rates 0.72, 0.52, 0.72, 0.11 | controlled, tasks of unequal cost |
| `skew:0.9:8` | eight tasks, binder rate alternating | controlled, longer stream |

**Common protocol.** Whole stream (`--envs -1`), default hyperparameters of the paper
(learning rate 5e-5, dual step 0.01, memory 200, epsilon 1.1 x training loss), 1,000
steps per task as the main length (the paper's non-overfit regime), ten seeds (0–9),
methods compared seed by seed. Outcome: **final accuracy** = validation accuracy at the
last step averaged over the tasks; also forgetting as defined in the paper. PDCL is
`PDCL_RS`, the published method. Joint ERM is the reference. A difference counts as real
when it exceeds two standard errors; everything else is reported as a null.

**E1. Retention dial.** Joint ERM, fine-tuning, ER, PDCL on `rounds`, `rounds:3210`,
`aglen`, `target`, `agrate` and the six `skew:Q`. Second length: 5,000 steps per task,
five seeds. Predictions: (a) at `skew:0.5` and `rounds` PDCL − fine-tuning is zero;
(b) the gain of PDCL over fine-tuning grows with how much fine-tuning forgets on the
stream; (c) PDCL is never more than 0.5 points below the better of fine-tuning and ER.
Open, no prediction: whether the antigen-disjoint natural streams (`aglen`, `target`)
forget enough to matter, and whether PDCL beats ER anywhere.

**E2. Is the adaptivity needed?** ER with a fixed replay weight w in 0.01, 0.03, 0.1,
0.3, 1, 3 (`replay_weight`) against PDCL on `rounds`, `aglen`, `skew:0.6`, `skew:0.8`,
`skew:0.95`. Question: is there one fixed w that is within 0.5 points of PDCL on every
stream? If yes, PDCL's adaptivity saves a search and nothing else. Also PDCL with dual
step 0.001 and 0.1 and epsilon scale 1.0, 1.5, 2.0 on the same streams, and memory 50
and 1,000 for ER and PDCL. Secondary, on held-out tasks (leave one task out, 3,000 steps,
checkpoint by validation loss as in the paper) for `aglen` and `skew:0.9`: fine-tuning,
ER, PDCL, joint ERM. Prediction: no fixed w is best at both ends of the dial; a middle w
may still be close everywhere.

**E3. Allocation and the dual readout.** PDCL with alpha in 0 (uniform memory), 0.5
(default), 1 on `hetero`, `skew:0.9:8`, `agrate`, `rounds`, with memory 40 and 200.
Outcome: final accuracy of alpha 0.5 minus alpha 0. Prediction: weak or null at memory
200, possibly positive at 40 on `hetero` and the eight-task stream. Readout: across
tasks and streams (all E1 and E3 streams), rank correlation between PDCL's dual variable
for a task (mean after the task's phase) and fine-tuning's forgetting of that task in
the same seed. Prediction: positive.

Anything run beyond these designs is marked *exploratory* below.

## 0b. Second round: designs F1–F3, fixed before any of their PDCL numbers were seen

Written on 2026-11-21 after the E1 main sweep and E2 were finished and read (E3 and the
long E1 sweep still training). What I had seen: PDCL equals fine-tuning up to `skew:0.8`
and gains 4 to 7 points at `skew:0.9` and `0.95`; ER w=1 is 1 to 2 points above PDCL
there and 2.4 below it on `aglen`; PDCL's dual variables decay while the loss on the
stored examples sits under the constraint level. No run of F1–F3 existed.

Protocol as in section 0 (whole stream, 1,000 steps per task, seeds 0–9, final accuracy,
paired by seed, two standard errors). Binder-rate swing = highest minus lowest binder
rate among the tasks of a stream.

**F1. Honest constraints.** Hypothesis: PDCL under-reacts because its constraints are
measured on stored examples that the model also trains on. Two variants behind a trainer
option that is off by default:

- *oracle*: the dual variable of an earlier task is updated from that task's validation
  loss; its constraint level is 1.1 x the task's validation loss at the end of its phase.
  Uses data a deployed method would not have; an upper bound on what honest measurement
  can do.
- *split*: half of each task's stored examples is replayed, the other half is never
  trained on after the task's phase and is used only for the dual update; the constraint
  level is 1.1 x the loss on that half at the end of the task's phase.

Streams `skew:0.7`, `0.8`, `0.9`, `0.95`, `aglen`, `rounds`; memory 200 and 1,000.
Methods: fine-tuning, ER with fixed weight 0.03, 0.3, 1, 3, default PDCL, the two
variants. "Best fixed weight" = the best of the four weights on that stream and memory,
picked on the same seeds (biased upward; disclosed). Logged: loss on the stored examples
and validation loss of every earlier task.
Questions and predictions: (a) variant − default PDCL on the four skewed streams.
Prediction: oracle positive on `skew:0.8`, `0.9`, `0.95` and closing at least half of
the gap between default PDCL and the best fixed weight; split positive but smaller.
(b) Safety: variant − fine-tuning on `aglen` and `rounds`. Prediction: neither variant
is more than two standard errors below fine-tuning. (c) The gap between memory loss and
validation loss is larger at memory 200 than at 1,000, and default PDCL's shortfall
against the best fixed weight is smaller at 1,000. The hypothesis fails if the oracle
does not beat default PDCL on the skewed streams.

**F2. Is replay's harm memorization?** `aglen`, `rounds`, `skew:0.9`; memory 50 and 200.
Fine-tuning; ER (w=1) with 32 (default), 8 and 2 replayed examples per earlier task per
step, the replay loss still a mean so that the weight of replay is unchanged and only
the rate of revisiting changes; ER (32) with weight decay 0.01 and 0.1; fine-tuning with
the same weight decay as a control. Logged: loss on the stored examples and validation
loss of earlier tasks. Prediction: on `aglen`, replaying 2 per task removes at least
half of ER's loss against fine-tuning at both memory sizes, while on `skew:0.9` it keeps
at least half of ER's gain. Weight decay: no prediction. The claim fails if ER's loss
on `aglen` does not shrink as the replay batch shrinks.

**F3. Tolerable drift.** Fine-tuning, ER, PDCL, joint ERM on `skew:0.75`, `skew:0.85`
(added to the E1 dial: swings 0, 0.20, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90) and on
`drift:0.4`, `drift:0.6`, `drift:0.8` (binder rate rising in equal steps over the four
tasks; total swing 0.4, 0.6, 0.8, equal to the swings of `skew:0.7`, `0.8`, `0.9`).
Threshold of a method = the smallest swing at which it is more than two standard errors
above fine-tuning in final accuracy, and stays so at all larger swings. Predictions: on
the alternating dial ER's threshold is at swing 0.6 and PDCL's at 0.7 or 0.8; at equal
swing gradual drift costs fine-tuning less final accuracy than alternation and the
thresholds are higher. The real rounds have a swing of 0.20 (rates 0.49, 0.59, 0.39,
0.53), which I expect to be below every threshold.

**Free analyses** (existing runs only): A, a two-by-two of antigens shared or new
against binder rate stable or shifting; B, the place of the real rounds on the dial;
C, whether PDCL is anywhere more than two standard errors below fine-tuning.

## 0c. Third round: designs H1–H4, fixed before any of their numbers were seen

Written on 2026-11-21 after E1 (main), E2, E3, F2 and F3 were finished and read; F1 and
the long E1 sweep were still training and I had not read F1's numbers. What I had seen
that bears on these designs: PDCL is never below fine-tuning by more than 0.2 points and
never above replay tuned per stream; replay's cost on `aglen` does not depend on the
replay batch; and, second-hand from the user, that the long E1 runs (five seeds) hint
that at 5,000 steps per task replay's harm on `aglen` disappears and both memory methods
beat fine-tuning by 1 to 2 points. No run of H1–H4 existed. Protocol as in section 0
unless stated; every new trainer option is off by default.

**H1. Long training.** 5,000 steps per task, seeds 0–9, `rounds`, `rounds:3210`,
`aglen`, `target`: joint ERM, fine-tuning, PDCL, ER with weight 0.03, 0.3, 1. Outcome:
final accuracy (last step). Predictions, made knowing the hint above: ER w=1 −
fine-tuning is positive beyond two standard errors on `aglen` and `target`; PDCL −
fine-tuning is positive on at least one of the four streams but smaller than ER's gain;
PDCL does not beat the best of the three replay weights on any stream. Secondary,
no prediction: each method at 5,000 against the same method at 1,000 steps per task
(first-round runs), since the paper found that long training lowers held-out accuracy.

**H2. Is the forgetting a shifted output bias?** A class-balanced loss for fine-tuning
(each class gets half of the loss weight in every batch; no memory), on `skew:0.7`,
`0.8`, `0.9`, `0.95`, `drift:0.4`, `0.6`, `0.8`, `agrate`, `rounds`, `aglen`, against
fine-tuning, ER and PDCL. Outcome: share of ER's gain recovered = (balanced − plain
fine-tuning) / (ER − fine-tuning), on the streams where ER's gain exceeds two standard
errors. Predictions: at least half is recovered on every `skew` and `drift` stream with
a real ER gain; less than half on `agrate`, where the shift comes with new antigens; on
`rounds` and `aglen` balanced fine-tuning is within two standard errors of plain
fine-tuning.

**H3. Dual variables that start at 1.** PDCL with every new dual variable initialised at
1 instead of 0, on `skew:0.7`, `0.8`, `0.9`, `0.95`, `aglen`, `rounds`, memory 200 and
1,000, with default PDCL, fine-tuning and ER w=1 rerun alongside. Run only if F1's
oracle variant beat default PDCL. Predictions: on `aglen` and `rounds` it is within two
standard errors of fine-tuning (the dual variables fall quickly when the constraint
holds); on `skew:0.9` and `0.95` it closes less than half of the gap between default
PDCL and ER, because the constraint is still measured on memorised examples and the
dual variables decay.

**H4. Sample-level dual variables.** The per-sample dual variables of Elenter et al.
used to choose which examples to store, checked against the paper before any run.
Against random selection, for PDCL and for ER, on `skew:0.9`, `agrate`, `aglen`,
`rounds`, memory 50 and 200. Outcome: final accuracy, selection by dual variables minus
random. Prediction: a null (within two standard errors) in at least 12 of the 16 cells;
no prediction of sign for the rest. A long shot; a null is an acceptable outcome.

**Free analyses G1–G3** are *exploratory*: they use existing runs and metrics chosen
after the results were seen. G1, accuracy on the last task against mean accuracy on the
earlier tasks at the end of training, with fixed-weight replay tracing a curve. G2,
accuracy on the next, unseen round at the end of each round's phase. G3, share of
earlier tasks whose final validation loss is within 1.1 x its value at the end of the
task's phase.

## 0d. R1: why does replay hurt on the new-antigen stream? Fixed before any R1 run

Written on 2026-11-21 while H1–H4 were training (none of their numbers read). F2 ruled
out the revisiting rate. Two candidate causes: (a) the stored sample is too small to
represent the earlier task; (b) replaying earlier antigens interferes with learning new
ones however much is stored.

**What the existing runs already show** (ER w=1 minus fine-tuning, final accuracy):

| Stream | Memory 50 | Memory 200 | Memory 1,000 | Source |
|---|---|---|---|---|
| `aglen` | −3.96 ± 0.69 | −2.10 ± 0.52 | −0.64 ± 0.42 | E2 |
| `aglen` | −4.03 ± 0.59 | −2.69 ± 0.46 | | F2 |
| `aglen` | | −2.47 ± 0.47 | −0.65 ± 0.46 | F1 |
| `target` | | −1.62 ± 0.60 | | E1 |

On `aglen` the cost shrinks with memory and is a null at 1,000 in two independent
sweeps, which already points to (a). What they do not show: whether the cost keeps
falling past zero (both estimates at 1,000 are still negative), whether ER ever rises
above fine-tuning, and anything about `target` beyond memory 200.

**Design.** `aglen`, `target`, `rounds`; whole stream, 1,000 steps per task, seeds 0–9:
fine-tuning; ER w=1 with memory 200, 1,000, 3,000 and *full* (replay batches drawn from
the whole training split of each earlier task; a trainer option, off by default); PDCL
at the same four sizes. Per-task validation loss is logged. Outcome: final accuracy,
method minus fine-tuning, paired by seed.

**Prediction** (the user's, adopted): the cost is gone by 1,000 and ER is above
fine-tuning at full memory, on `aglen` and `target` (cause a). Cause (b) is supported if
ER is still more than two standard errors below fine-tuning at full memory. Open, no
prediction: whether PDCL stays at fine-tuning or follows ER upward.

## 0e. Fifth round: designs V1–V4, P1, P2, G1, fixed before any of their runs existed

Written on 2026-11-22. No run of this round existed. What I had seen: everything above,
and the paper's Section 4 and Appendices A.1 to A.11 (read today for H4). Rules as
before: ten seeds unless stated (never fewer than five), differences paired by seed, real
= beyond two standard errors, everything else a null. GPUs 5 and 6 only. V1–V4 decide
whether the earlier results stand; **if V1 fails, P1, P2 and G1 are not started** until
the user has seen the report.

**V1. Positive control (not this data).** Benchmark: sequential MNIST, the smallest in
Elenter et al. 2023 (five tasks of two classes, class-incremental, online = one pass,
three-layer MLP, memory 100). Their stated settings: primal step 0.01, dual step 0.1,
ε = 0.005, α = 0.5, Adam, tasks in class order (0,1), (2,3), ..., model carried over
between tasks. Whatever the paper leaves open (batch size, hidden width, replay batch)
is taken from the Mammoth defaults it cites and listed in the report. Methods: our
`Finetune`, `ER`, `PDCL_RS` with the dual update, constraint and memory code of this
repo unchanged (only dataset and network are added); ten seeds. Before any run the
thread reads the paper's reported accuracy and forgetting for ER and PDCL on this
benchmark off its figure and writes them into its report.
*Criteria.* **Reproduced** if (i) fine-tuning ends near 20% (class-incremental collapse),
(ii) ER is more than 20 points above fine-tuning, (iii) PDCL_RS is not more than two
standard errors below ER, and (iv) ER and PDCL_RS are each within 5 points of the
paper's values. **Partly** if (i)–(ii) hold and PDCL_RS is well above fine-tuning but
(iii) or (iv) fails. **Not reproduced** if PDCL_RS is within 5 points of fine-tuning or
its dual variables stay near zero while the constraints are violated. If not
reproduced: look for a bug in our PDCL (dual update, constraint level, replay weighting,
memory) and list every earlier result it touches.
*Prediction:* reproduced or partly; PDCL_RS is far above fine-tuning. I do not predict
that PDCL_RS beats ER.

**V2. H4 with the paper's rule.** The check against the appendices is done (section 3):
our H4 rule differs in three ways. Fixed rule: (a) ε(x, y) = 1.1 ε_k; (b) only stored
examples have a constraint and a dual, starting at 0 when stored and updated when
replayed; (c) the dual-proportional draw without replacement is used when an earlier
task's share is cut down. The paper does not say how a new task's examples are first
chosen; they are drawn uniformly at random (the paper's unbiased default), and this
remaining assumption is stated wherever V2 is reported. Two arms: *selection only*
(replay loss weighted as before) and *PDCL-S* (each stored example's loss weighted by
its own dual; PDCL only). Same 16 cells as H4 (`skew:0.9`, `agrate`, `aglen`, `rounds`
× memory 50, 200 × PDCL, ER), ten seeds, against random selection rerun alongside.
Outcome: final accuracy, fixed rule minus random.
*Prediction:* selection only is a null in at least 12 of 16 cells and nowhere worse than
random by more than 1 point. PDCL-S: no prediction. Until V2 is in, H4 is "our variant".

**V3. Split-seed weight selection (re-analysis, no runs).** For every comparison of
PDCL (or a PDCL variant) with the "best fixed weight" in E2, F1 and H1: pick the weight
with the highest mean final accuracy on seeds 0–4 and score PDCL minus that weight on
seeds 5–9, and the reverse; report the mean and standard error over the ten paired
differences so obtained, next to the old same-seed number.
*Prediction:* no comparison changes sign. The two real gaps of E2 (`skew:0.8` +1.1,
`skew:0.95` +2.2 for replay) shrink by less than 0.5 and `skew:0.95` stays real. The H1
gaps on `aglen` (−0.9 ± 0.5) and `target` (−0.7 ± 0.3) are borderline and at least one
becomes a null. F1: the oracle stays within two standard errors of the split-seed best
weight everywhere.

**V4. Reference-trainer cross-check.** `domainbed/scripts/train.py`, one run per
process: `aglen` and `skew:0.9`, fine-tuning, ER and PDCL_RS, memory 200, 1,000 steps
per task, seeds 0–4 (six cells, 30 runs), against the batched runs of the same seeds.
*Criteria.* Agreement if, in every cell, the paired difference reference − batched in
final accuracy is within two standard errors of zero or below 0.5 points, and the four
headline differences keep sign and significance class: ER − fine-tuning on `aglen`
(negative), PDCL − fine-tuning on `aglen` (null), ER and PDCL − fine-tuning on
`skew:0.9` (positive, ER above PDCL).
*Prediction:* agreement.

**P1. Held-out constraints at larger memory.** Default PDCL, split (`dual_source:
split`) and oracle (`dual_source: val`) at memory 1,000 and 3,000 on `skew:0.9`,
`skew:0.95`, `agrate`, `aglen`; ER with weights 0.01 to 3 as in E2, compared at the
split-seed best weight (V3's procedure); fine-tuning; ten seeds.
*Prediction (the user's, adopted):* on each of the three streams with forgetting, split
closes at least half of the oracle's gain over default PDCL, and on `aglen` split is not
more than two standard errors below fine-tuning. *Caveat written now:* F1 found that at
memory 1,000 the oracle adds nothing over default PDCL on the skew streams. Where the
oracle's gain is not beyond two standard errors the "half" criterion is undefined and
the cell is reported as "no gain to close", not as a pass.

**P2. Simulated active-learning stream** (`active`). Round 0 is a random quarter of the
10,606 examples. For each later round, joint ERM is trained on the rounds chosen so far
(1,000 steps per round, default settings, fixed seed 0), the remaining pool is scored by
predicted binder probability and the top-scored quarter becomes the next round; the last
round is the remainder. Labels are used to train the scoring model but never to group.
Step 1, before any method is run: measure each round's binder rate, the swing, and the
share of antigens and seed antibodies shared between rounds, and register in the
thread's report where the stream sits on the dial and what each method should do.
Step 2: joint ERM, fine-tuning, ER, PDCL_RS, balanced fine-tuning; memory 200; ten seeds.
*Prediction registered now, before the stream exists:* the binder rate falls from round
1 to round 3 (top-scored first, leftovers last), a gradual drift with swing of at least
0.40; so ER and PDCL gain over fine-tuning and balanced fine-tuning recovers at least
half of ER's gain.

**G1. Second backbone (only if time remains; may use another trainer, stated in the
write-up).** Frozen protein-language-model embeddings with a small head; three results:
ER − fine-tuning on `aglen` at memory 200, PDCL − fine-tuning there, and the F1 oracle
against default PDCL on `skew:0.9`; ten seeds. *Prediction:* same signs as with the
SeqCNN; replay's harm on `aglen` is smaller because a small head memorises less.

## 0f. Additional items A1–A8, fixed before any of their runs existed

Written on 2026-11-22, after section 0e and before any result of V1–V4 was read. To be
run after V1–V4 (and not at all before the user has seen the report if V1 fails). Rules
as in 0e. Where an item needs a measurement before its prediction can be made (A7), the
thread registers the second half in its own report, committed before any method is run.

**A1. Chance count (re-analysis).** For every experiment, count the paired differences
that findings.md and the per-experiment tables test against two standard errors, and
how many crossed. Expected by chance under no effect: the two-sided rate of |t| > 2 with
n − 1 degrees of freedom (7.7% at ten seeds, 11.6% at five), times the number of cells.
*Expectation:* E1, F3, H2, H4 and R1 are far above chance; E3 and the count of "PDCL
below fine-tuning" are at chance.

**A2. The paper's metric.** Leave-one-task-out test accuracy, checkpoint of lowest
validation loss inside the final phase, three training tasks of 1,000 steps, averaged
over the four held-out tasks, ten seeds. Headline results redone: E1 dial (joint,
fine-tuning, ER, PDCL on `rounds`, `aglen`, `target`, `agrate`, `skew:0.6` to `0.95`),
E2 weights (0.01 to 3 on E2's five streams), R1 memory sizes (200, 1,000, 3,000, full on
`aglen`, `target`, `rounds`), F1 oracle (default, oracle, split on F1's six streams,
memory 200). Existing runs are reused where they exist (E2 secondary); the rest are new.
*Predictions:* (a) `aglen`, `target`: ER below fine-tuning and PDCL at memory 200, as
in final accuracy, and the cost shrinks with memory size; (b) on the skew dial the gains
of ER and PDCL over fine-tuning are smaller than in final accuracy and real only from
swing 0.80; (c) ER is above PDCL on held-out tasks where forgetting is real, as E2's
secondary result found; (d) the oracle's gain over default PDCL is smaller than in final
accuracy and may be a null. The held-out task of a skew stream shares its binder rate
with one training task, so this metric mixes retention with label-shift transfer; that
is stated wherever A2 is reported.

**A3. Stronger model, same data** (also serves G1). Target, registered now: joint ERM
reaches at least 70% leave-one-round-out test accuracy (now 66.5%), or, failing that,
at least 75% whole-stream final accuracy on `rounds` (now 70.1%). Candidates, in order:
a small head on frozen ESM-2 embeddings, then a fine-tuned small ESM-2; at most these
two, each with a short search over learning rate and length on seeds 0–4. If neither
reaches the target, A3 is reported as "no stronger model found" and the continual runs
are still made with the better one, labelled as such. Then fine-tuning, ER, PDCL_RS and
joint on `rounds`, `aglen`, `target`, memory 200, ten seeds, at the length where joint
accuracy peaks. May use a trainer other than `train_batched.py`; said in the write-up.
*Prediction:* the real rounds still show little forgetting (fine-tuning forgets less
than 6 points, against 3.8 now), because forgetting here follows label conflict and not
model strength; ER and PDCL stay within two standard errors of fine-tuning on `rounds`.

**A4. Continuous labels.** Regression on the ΔΔG value (standardised over the whole
dataset; mean squared error; the thread first confirms the column exists and reports
its distribution) with fine-tuning, ER, PDCL_RS and joint on `rounds`, `aglen`,
`target`, `agrate`; memory 200; ten seeds; ε = 1.1 × training loss as before.
Forgetting = rise of a task's validation error from its best value at the end of a
phase to the end of training, averaged over earlier tasks. *Conflict, defined now:* for
each earlier task k and later task l, the absolute difference in mean ΔΔG, in units of
the overall standard deviation, computed within groups of similar inputs (same antigen
and same seed antibody) where the two tasks share groups and over the whole tasks where
they share none; a stream's conflict is the mean over its pairs k < l. Measured before
any run. *Prediction:* forgetting tracks conflict: `agrate` has by far the largest
conflict and the largest forgetting, the other three are small and close, and the rank
order of the four streams by forgetting equals that by conflict (four points only, so
this is a weak test and will be reported as such).

**A5. Predicted crossover.** Account: a stored example is memorised when it is replayed
far more often than a current-task example is seen (about 15 times per phase). With 32
replayed examples per earlier task and step, a memory of M over three earlier tasks
gives each stored example about 96,000 / M views in the last phase: 480 at M = 200, 96
at M = 1,000. *Already seen (so not blind):* at 200 PDCL's dual variables decay to zero
by the end of training on `skew:0.9`; at 1,000 they end slightly positive and PDCL
matches the best fixed weight (F1). *Prediction:* the crossover, defined as the smallest
memory at which the mean dual variable of the earlier tasks at the last step is at least
0.1 in a majority of seeds, is at about M = 600 (160 views); below it the final duals
are zero, above it they grow with M. Grid: 200, 400, 600, 800, 1,200, 2,000 on
`skew:0.9`, PDCL_RS, ER and fine-tuning, ten seeds. The prediction fails if the
crossover is below 400 or above 1,200, or if the final duals do not increase with M.

**A6. Regularised memory.** Token masking on stored examples only: each time a stored
example is replayed, a fraction of its residues (0.15 and 0.30, two arms) is replaced by
the padding token; current-task examples and evaluation are untouched. Dropout is not
run unless masking cannot be implemented cleanly. ER and PDCL_RS with and without
masking, fine-tuning, and ER with weights 0.01 to 3 (unmasked) on `aglen` and
`skew:0.9`; memory 200; ten seeds. *Predictions (the user's, as the test):* on `aglen`
masked ER is above plain ER beyond two standard errors (replay's harm shrinks); on
`skew:0.9` masked PDCL's shortfall to the split-seed best fixed weight is smaller than
plain PDCL's beyond two standard errors. *My expectation:* a partial effect at best,
less than half of the harm and of the shortfall, because F2's weight decay and smaller
replay batches changed nothing.

**A7. More natural streams.** Group whole seed antibodies (`seed`) and whole antigen
families (`family`) into four tasks of equal size with no group shared, ordered by a
property that does not use the labels (first appearance in the design rounds; ties by
name); and by design method (`method`) if the metadata has it. Step 1, before any
method is run: for each stream the binder rate of each task, the swing, the share of
antigens and seeds shared between tasks, and the registered position on the dial with
a prediction for each method. Step 2: joint, fine-tuning, ER, PDCL_RS (and balanced
fine-tuning), memory 200, ten seeds. *Prediction registered now:* streams with swing
below 0.40 behave like `aglen` (ER below fine-tuning, PDCL at fine-tuning); streams with
swing of 0.40 or more behave like the gradual dial at that swing.

**A8. Balanced loss at long training.** Class-balanced fine-tuning (no memory) at 5,000
steps per task on `rounds`, `rounds:3210`, `aglen`, `target`, ten seeds, paired with
H1's fine-tuning and ER (rerun alongside if seeds or code differ). *Prediction:* it does
not repair the over-training loss: balanced minus plain fine-tuning is within two
standard errors of zero or below 1 point on `aglen` and `target`, where ER gains about
3, because that loss is over-fitting of the last task and not an output bias.

## 0g. Follow-up on the seed-antibody stream: designs S1–S3, fixed before any of their runs

Written on 2026-11-22 after A7 was read (fine-tuning forgets 9.8 points on `seed`, ER and
PDCL at memory 200 gain less than 1) and after `findings_a7.md` section 7 offered an
explanation post hoc. No run or measurement of S1–S3 existed. Ten seeds, GPU 6, rules as
in 0e.

**S1. Why it forgets (no GPU).** Explanation under test: on `seed`, earlier-task
examples have *close* later-task neighbours with the *opposite* label (the same antigen
under another seed antibody), so learning a later task overwrites them; on `aglen` and
`family` later-task examples are far away, and on `rounds` they are close but agree.
*Measurement, defined now.* Distance between two examples = mean of (i) the fraction of
differing positions of the aligned heavy chains, (ii) the same for the light chains,
(iii) one minus the Jaccard overlap of the antigens' 4-mers; no labels, no model. "Close"
= within the distance below which 90% of within-task nearest-neighbour distances lie on
that stream. For every example of tasks 0 to 2, find its nearest neighbour among the
examples of later tasks. *Conflict share* of a stream = share of those examples whose
nearest later neighbour is close and has the opposite label; *agreement share* = close
and same label. Streams: `seed`, `aglen`, `family`, `target`, `rounds`, `active`, and as
controls `skew:0.9` and `agrate`. Uncertainty by bootstrap over seed antibodies.
Secondary (same definitions, distances in the penultimate features of a joint ERM model,
seed 0), reported next to it.
*Prediction.* `seed` has the highest conflict share of the six natural streams, at least
twice that of `aglen` and of `family`, and above that of `rounds` and `active`; on
`rounds` the agreement share exceeds the conflict share by more than on `seed`.
*What refutes the explanation:* `seed`'s conflict share is not above `aglen`'s and
`family`'s beyond the bootstrap interval; or `rounds` or `active` (which forget 2 to 4
points) have a conflict share as high as `seed`'s; or across the six natural streams the
rank order by conflict share does not put the stream with the most forgetting first. If
the model-free and the model-based versions disagree, both are reported and the
explanation counts as unsupported.

**S2. Can memory repair it?** Stream `seed`, 1,000 steps per task: joint ERM,
fine-tuning, ER with weights 0.01, 0.03, 0.1, 0.3, 1, 3, default PDCL_RS, PDCL oracle
(`dual_source: val`) and PDCL split, at memory 200, 1,000, 3,000 and full (`full_memory`
for ER and default PDCL; oracle and split at the three finite sizes; staging pool as in
R1 and P1). ER is scored at the split-seed best weight (V3's procedure). Outcomes: final
accuracy; share of the joint − fine-tuning gap closed = (method − fine-tuning) / (joint
− fine-tuning), with a bootstrap interval over seeds; and for ER the accuracy on the
newest task and learned accuracy against fine-tuning at every memory size.
*Predictions.* (a) At memory 200 no method closes more than a quarter of the gap. (b)
The share closed by ER at its best weight grows with memory and exceeds one half at full
memory. (c) Default PDCL is below ER at the best weight from memory 1,000 on, beyond two
standard errors at full memory. (d) The oracle is above default PDCL at memory 200
beyond two standard errors (the memorised-constraint pattern); split is not. (e) ER's
loss on the newest task against fine-tuning persists at memory 1,000 and is smaller at
full memory. Any of these can fail and will be reported as such.

**S3. Robustness of the stream.** Fine-tuning, ER and PDCL_RS (and joint ERM for
reference) at memory 200 on (i) `seed` with the task order reversed and (ii) seed
antibodies assigned to four tasks at random with the same task sizes (fixed assignment
seed 0; whole seed antibodies still kept together). Before any run: binder rate per
task, swing and the shares of antigens shared between tasks for both.
*Prediction.* The forgetting comes from the grouping: fine-tuning forgets at least 6
points in both variants and ends at least 3 points below joint training; ER and PDCL
gain less than 1 point over fine-tuning in both. Refuted for a variant if fine-tuning
forgets less than 4 points there.

## 0h. Why the seed-antibody streams forget: designs M1–M4, fixed before any of their runs

Written on 2026-11-22 after S1 (the neighbour-conflict explanation refuted), S2 and S3
were read. No run of M1–M4 existed. Ten seeds, GPUs 5 and 6, rules as in 0e.

**Hypothesis under test (the user's, untested):** the forgetting on `seed` and
`seed:random` is loss of memorised antibodies. A seed antibody has about nine designs;
the usual validation split shares seed antibodies with training; so validation accuracy
on an old task partly measures remembered antibodies, and that fades once they stop
appearing. What I had seen that bears on it: on `seed:random` fine-tuning reaches 75.7%
on a task at the end of its phase, above joint training's 69.5% (S3).

**M1. Seen versus unseen seed antibodies.** New option of the trainer, off by default:
per run seed, 20% of all seed antibodies are held out entirely (never in any task's
training split); of the rest, 20% of each task's designs are held out at random. Each
task then has train, *validation-seen* (held-out designs of antibodies that are in
training) and *validation-unseen* (all its designs of held-out antibodies), both logged
in the same run. The training split is about 64% of a task instead of 80%, so absolute
numbers differ from earlier experiments. Streams `seed`, `seed:random`, `rounds`,
`aglen`, `family`, and `target` (added for M3); joint ERM, fine-tuning, ER at weight 1
with full memory, PDCL_RS at memory 200; 1,000 steps per task. Outcomes, separately on
the two validation sets: forgetting, final accuracy, joint − fine-tuning, ER −
fine-tuning, PDCL − fine-tuning.
*Numeric bar, stated now.* The hypothesis **holds** on a stream if fine-tuning's
forgetting on validation-unseen is at most 40% of its forgetting on validation-seen and
joint − fine-tuning on validation-unseen is at most half of that on validation-seen. It
is **refuted** on a stream if forgetting on validation-unseen is at least 70% of that on
validation-seen (paired by seed, ratio of means with a bootstrap interval; if the
interval spans both bars the outcome is "undecided"). It must hold on both `seed` and
`seed:random` to count as supported. Also reported: whether full-memory replay's gain
over fine-tuning survives on validation-unseen (real, beyond two standard errors) or is
confined to validation-seen.
*My expectation:* it holds on both streams, and replay's gain on validation-unseen is
less than half of its gain on validation-seen.

**M2. Rehearsal dose-response.** Streams `rehearse:R`, R in 0, 0.25, 0.5, 0.75, 1: seed
antibodies assigned to four tasks at random as in `seed:random`; then for each antibody
a fraction R of its designs (rounded at random, fixed seed 0) is moved to uniformly
random tasks. R = 0 is `seed:random`; R = 1 is a random split by example. Before any
run: task sizes, binder rates, swing, and the share of a task's examples whose seed
antibody also occurs in a later task. Fine-tuning, joint, ER at weight 1 and PDCL_RS at
memory 200, standard 80/20 split, 1,000 steps per task.
*Prediction (the user's):* fine-tuning's forgetting falls monotonically with R.
*Criteria:* held if each step up in R lowers forgetting or leaves it within two standard
errors, R = 0.5 is below R = 0 beyond two standard errors, and R = 1 forgets less than 2
points. Refuted if forgetting at R = 0.5 is not below R = 0 beyond two standard errors,
or if any step up in R raises forgetting beyond two standard errors.

**M3. The streams the hypothesis must also cover.** `aglen`, `family` and `target` share
no seed antibodies between tasks either, yet forget about 3 points. From M1's runs: the
validation-seen minus validation-unseen accuracy of fine-tuning at the end of each
task's own phase, on every stream (how much is memorised), next to forgetting on each
validation set.
*What the hypothesis needs, stated now:* it explains the difference only if these three
streams memorise less (own-phase seen − unseen gap less than half of `seed`'s) or their
forgetting on validation-seen is as large as `seed`'s and was hidden before. If their
gap is at least half of `seed`'s and they still forget less than half as much on
validation-seen, the hypothesis does **not** explain why they forget less, and that is
what will be written; it will not be patched.

**M4. Link to the paper's first finding.** `rounds` with M1's split, leave one round
out (all four), joint ERM for 15,000 steps, ten seeds, checkpoints as in the paper:
validation-seen, validation-unseen and held-out-round test accuracy over training.
*Prediction (the user's):* validation-seen stays flat or rises while validation-unseen
falls with the test accuracy. *Criteria, from the step of best test accuracy to step
15,000:* held if validation-seen changes by at least −0.5 points (flat or up) and
validation-unseen falls by at least 1 point and by at least half of the fall in test
accuracy. Refuted if validation-unseen falls by less than a third of the fall in test
accuracy, or if validation-seen falls as much as validation-unseen (within two standard
errors).

## 0i. Memory methods scored on unseen antibodies: design U1, fixed before any of its runs

Written on 2026-11-22 after M1–M4 were read. Started on my own initiative to keep the
GPUs busy, as the user asked; no run of U1 existed. Ten seeds, rules as in 0e.
What I had seen: with M1's split, validation accuracy is about 8 points higher on seen
than on unseen seed antibodies; full-memory ER's gain over fine-tuning survives on
unseen antibodies on `seed:random` (+4.4 ± 0.7) and is not real on `seed`
(+1.5 ± 0.8); PDCL at memory 200 has no real gain on unseen antibodies. M1 had only
those two memory settings, and S2's comparison of PDCL with tuned replay was scored on
the usual validation split.

**U1.** Streams `seed` and `seed:random`, M1's split (`unseen_split`), 1,000 steps per
task: joint ERM, fine-tuning, ER with weights 0.03, 0.3 and 1, and default PDCL_RS, at
memory 200, 1,000, 3,000 and full. ER is scored at the split-seed best weight, chosen
on validation-seen (what a practitioner could do) and, separately, on
validation-unseen. Outcomes on validation-unseen and validation-seen: each method minus
fine-tuning; the share of the joint − fine-tuning gap closed; PDCL minus ER at the best
weight; and each method's accuracy on the newest task.
*Predictions.* (a) On validation-unseen, ER at the best weight has no real gain over
fine-tuning at memory 200 on either stream. (b) Its gain on validation-unseen grows
with memory and at full memory closes at least half of the joint − fine-tuning gap on
`seed:random`; on `seed` I make no prediction (M1's estimate was not real). (c) At every
memory size the share of the gap closed is smaller on validation-unseen than on
validation-seen. (d) PDCL minus ER at the best weight on validation-unseen is within
two standard errors of zero at memory 200 to 3,000 and negative beyond two standard
errors at full memory on `seed:random`, as S2 found on the usual split. (e) PDCL does
not lose accuracy on the newest task on either validation set at any memory size, and
ER at weight 1 does from memory 1,000 on. Each can fail and will be reported as such.

## 0j. The paper's metric on the other natural streams: design U2, fixed before any of its runs

Written on 2026-11-22 after A2 was read (on `rounds`, `aglen`, `target` and the skew
dial, held-out accuracy did not follow final accuracy). Started on my own initiative to
keep the GPUs busy, as the user asked; no run of U2 existed. Ten seeds, rules as in 0e.
A2 did not cover the natural streams added later: `seed`, `seed:random`, `family`,
`active`.

**U2.** A2's protocol (leave one task out, all four choices; three training tasks of
1,000 steps in stream order; test accuracy on the held-out task at the checkpoint of
lowest validation loss in the final phase) on `seed`, `seed:random`, `family` and
`active`: joint ERM, fine-tuning, ER (weight 1) and PDCL_RS at memory 200; ER at weights
0.03 and 0.3 at memory 200; ER (weight 1) and PDCL_RS at memory 1,000 and full. On
`seed` and `seed:random` the held-out task consists of seed antibodies never trained
on, so its accuracy should be compared with M1's validation-unseen. Binder rates of the
held-out tasks are reported next to every result, and results on `active` (swing 0.46)
are split by held-out task, because of the label-prior effect A2 found.
*Predictions.* (a) On `seed`, `seed:random` and `family` at memory 200, ER and PDCL are
within two standard errors of fine-tuning, or ER is below it; no method gains a real
point. (b) Held-out accuracy on `seed` and `seed:random` is at the level of M1's
validation-unseen (58 to 63%), well below final accuracy on the usual split. (c) A
larger memory brings no real gain over fine-tuning for PDCL on any of the four streams;
for full-memory ER it brings a real gain on `seed:random` only (M1: +4.4 on unseen
antibodies). (d) PDCL is not below fine-tuning beyond two standard errors in any cell.
(e) On `active` the differences between methods are carried by held-out tasks whose
binder rate differs from the last trained task's. Each can fail and will be reported as
such.

## 0k. How many tasks? Design T1, fixed before any of its runs

Written on 2026-11-22 after U1 and U2 were read. Started on my own initiative to keep
the GPUs busy, as the user asked; no run of T1 existed. Ten seeds, rules as in 0e.

Every stream in this study has four tasks, because the benchmark has four design rounds.
The paper's own benchmarks have five (MNIST) to ten (Tiny-ImageNet) tasks, and two of
PDCL's three claims are about *allocating* a memory between earlier tasks, which with
four tasks makes at most three decisions (E3 found a null at the default setting; A1's
recount found the alpha-1 variant real in 4 of 8 cells, in both directions). A longer
stream is the setting where PDCL's idea has the most room, and we have not tested it on
data that actually forgets.

**T1.** Stream `seed:random` (whole seed antibodies dealt to tasks at random; the
natural grouping that forgets most, 14.7 points) cut into T = 2, 4, 8 and 16 tasks of
equal size, same 10,606 examples, assignment fixed by seed 0 as in `seed:random`;
1,000 steps per task, so a longer stream trains longer in total. Arms: joint ERM,
`Finetune`, `ER` (weight 1), `PDCL_RS`, and `PDCL_RS` with alpha 0 (uniform memory
partition) to isolate allocation, at memory 200 and 1,000; ten seeds. Before any run:
task sizes and binder rates for each T.
*Predictions.* (a) Fine-tuning's forgetting grows with T. (b) The gap joint −
fine-tuning grows with T. (c) ER − fine-tuning at memory 200 falls as T grows and is
negative at T = 16 (the memory is split over more tasks, so each stored sample stands
for its task less well, as R1 and A5 found). (d) PDCL − fine-tuning stays at or above
zero at every T, and PDCL − ER rises with T (PDCL's restraint is worth more when replay
is spread thin). (e) Allocation becomes real: PDCL with the default alpha beats PDCL
with alpha 0 beyond two standard errors at T = 8 or T = 16 at memory 200. Prediction
(e) is the one that would give PDCL's third claim a setting where it works; if it fails
at both T, the claim is a null on this data at every stream length we tried.

## 0l. Constraints measured off the memory on a long stream: design T2, fixed before any of its runs

Written on 2026-11-22 after T1 was read; no run of T2 existed. Ten seeds, rules as in
0e. Started on my own initiative to keep the GPUs busy.

T1 says why PDCL goes slack as a stream lengthens: smaller tasks are fitted better, so
the constraint level ε falls to 0.07 and the loss on the stored examples to 0.04 while
those tasks' validation loss climbs to 1.78. The constraints are measured on data the
model has memorised, and a longer stream only multiplies such constraints. F1 and P1
tested the remedy (measure the constraints on data held out of training) on the
constructed skew streams and `agrate`, where it helped only on `agrate`. It has never
been tested where the slackness is most extreme and the forgetting is natural.

**T2.** Streams `seed:random:4` and `seed:random:16`; memory 200 and 1,000; 1,000 steps
per task; ten seeds. Arms: `Finetune`, `ER` (weight 1), `PDCL_RS` at the default
(`dual_source: memory`), `PDCL_RS` with `dual_source: split` (a part of the training
data held out of the gradient, the honest variant of F1), and `PDCL_RS` with
`dual_source: val` (the oracle, which reads validation data and is not a method).
*Predictions.* (a) The default's ε and loss on stored examples fall from T = 4 to
T = 16 as T1 found, while the split variant's ε falls by less than half as much.
(b) The split variant's final duals are at least three times the default's at T = 16.
(c) The split variant beats default PDCL at T = 16 and memory 200 beyond two standard
errors. (d) It closes at least half of PDCL's deficit against ER at T = 16 at both
memory sizes. (e) The oracle is at or above the split variant in every cell, and
neither is below fine-tuning in any cell. If (c) and (d) both fail, then PDCL's failure
to beat replay on a long stream is not caused by its constraints being measured on
memorised data, and I have no account of it.

## 0m. Is PDCL just weak replay on a long stream? Design T3, fixed before any of its runs

Written on 2026-11-22 after T2 was read; no run of T3 existed. Ten seeds, rules as in
0e. Started on my own initiative to keep the GPUs busy.

T2 leaves PDCL's deficit against replay on a long stream with no account: the
constraints being measured on memorised data is not the binding limitation. The
simplest remaining account is arithmetic rather than conceptual. PDCL's replay term is
its dual variable, and on `seed:random:16` the duals end at 0.009 (memory 200) and 0.066
(memory 1,000), while ER replays at weight 1. If PDCL is simply replay at a weight two
orders of magnitude too small, then an ER run at that same fixed weight should behave
like it, and nothing about the primal-dual machinery is needed to explain the deficit.
This is a test of an account, not a method: a pass gives the deficit a cause, a failure
says the duals' size is not what matters.

**T3.** Streams `seed:random:16` and `seed:random:4` (control); memory 200 and 1,000;
1,000 steps per task; ten seeds. Arms: `Finetune`; `ER` at fixed weights 0.01, 0.03,
0.1, 0.3, 1 and 3; `PDCL_RS` at the default. Best fixed weight picked on five seeds and
scored on the other five, as V3 requires.
*Predictions.* (a) On the ER dial at T = 16 final accuracy rises with the weight up to
1 and the best weight is 1 or 3 at both memory sizes. (b) PDCL's final accuracy is
within two standard errors of the ER arm whose fixed weight is nearest its own mean
final dual (0.01 at memory 200, 0.03 or 0.1 at 1,000) in all four stream-by-memory
cells. (c) The matched-weight ER arm reproduces PDCL's deficit against ER at weight 1
to within two standard errors at T = 16. (d) PDCL still beats fine-tuning at every
small weight where ER does not, i.e. PDCL is not merely weak replay in the safety
direction: PDCL − fine-tuning stays positive and real at T = 16, memory 200, while ER
at weight 0.01 is a null there. (e) The split-seed best fixed weight beats default PDCL
at T = 16 at both memory sizes. If (b) and (c) hold, the long-stream deficit is
explained as weak replay; if they fail, the duals' size is not the cause and I will say
so with the cause still unknown.

## 0n. Is it how PDCL spreads its weight across tasks? Design T4, fixed before any of its runs

Written on 2026-11-23 after T3 was read; no run of T4 existed. Ten seeds, rules as in
0e. Started at the user's go-ahead ("take GPU 0 + 1").

T3 rules out the size of PDCL's replay weight. What T3's runs also show, read after the
fact and not registered, is how that weight is spread. At T = 16, memory 1,000, PDCL's
final duals are about 0.001 on tasks 0-7 and 0.12-0.24 on tasks 10-14 (memory 200: at
most 0.002 on tasks 0-7). Those early tasks forget more than under ER at the matched
weight 0.1 (task 0: 24.3 against 20.2). The account to test: once a task's stored
examples are memorised its constraint is satisfied, its dual decays to zero, and that
task is no longer replayed at all. So PDCL replays only the recent tasks, and its deficit
on a long stream comes from this recency skew, not from the total weight or from the
memory partition. In the trainer both methods minimise current loss + sum_k w_k
(replay loss_k - eps_k); the eps_k offset carries no gradient, so ER at a fixed weight c
and PDCL with every dual held at c are the same objective. The ladder below changes one
thing at a time, using only existing hparams (`replay_weight`, `dual_lr`, `dual_init`,
`alpha`).

**T4.** Stream `seed:random:16`; memory 200 and 1,000; 1,000 steps per task; ten seeds
(0-9); `envs: [-1]`. Let c_M be default PDCL's mean final dual in T3 (c_200 = 0.0104,
c_1000 = 0.0645). Arms per memory M:
`Finetune` (shared); `ER` at weight 1 (reference); R0 `ER` at weight c_M; R1 `PDCL_RS`
with `dual_lr` 0 and `dual_init` c_M (duals frozen, equal across tasks); R2 `PDCL_RS`
with `dual_init` c_M and the default `dual_lr` (warm start, duals free); R3 `PDCL_RS`
at the default; R3a `PDCL_RS` with `alpha` 0 (uniform memory partition, duals free).
*Predictions.* (a) Implementation check: R1 - R0 is within two standard errors at both
memory sizes (same objective; the partition is uniform when the duals are equal). (b)
The skew is the cause: R1 - R3 is positive and real at memory 1,000, and R1's mean
forgetting on tasks 0-7 is below R3's by more than two standard errors. (c) The
partition is not the cause: R3a - R3 is within two standard errors at both memory sizes,
as T1 (e) found. (d) The starting value does not matter: R2 - R3 is within two standard
errors at both memory sizes, and R2's mean final dual on tasks 0-7 is below 0.01 at
memory 1,000 (the warm duals decay as the default ones do). (e) R1 closes at least half
of PDCL's deficit against ER at weight 1 at memory 1,000: (R1 - R3) / (ER(1) - R3)
>= 0.5. If (b) fails, the recency skew is not the cause either and I will say so, with
the deficit still unexplained after four accounts.

## 0o. Task order and a fixed replay budget on the real rounds: design T5, fixed before any of its runs

Written on 2026-11-23 after an outside review of the paper, which asked (a) whether the
rounds results depend on the order of the four environments and (b) whether ER loses to
fine-tuning only because it replays 32 examples per earlier round on top of 32 current
ones. No run of T5 existed. Ten seeds (0-9), rules as in 0e; GPUs 0 and 1.

**T5a, order.** Every one of the 24 orders of the four environments, as whole streams
(`rounds:<perm>`, `envs: [-1]`, 1,000 steps per task, memory 200): `Finetune`, `ER`,
`PDCL_RS`. And the paper's own metric: leave-one-round-out at 3,000 total steps, for each
held-out environment every one of the 6 orders of the other three, same three methods,
selected by validation loss within the final phase as in the paper.
*Predictions.* (a) Leave-one-round-out: PDCL − fine-tuning (averaged over the four
held-out rounds, per order) is within two standard errors of zero in at least 5 of the
6 order-sets, and its absolute mean is at most 0.5 in all of them. (b) ER is below
fine-tuning (point estimate) in at least 5 of the 6 order-sets on that metric. (c) Whole
stream: PDCL − fine-tuning is never really negative in any of the 24 orders, and
fine-tuning's forgetting is below 6 points in at least 20 of them. If (a) fails, the
paper's central rounds claim depends on the order and must say so.

**T5b, fixed replay budget.** Leave-one-round-out at 3,000 and 15,000 total steps: `ER`
with `batch_size` 16 for the current round and `replay_batch` 8 per earlier round, so
the final phase sees 32 examples per step in total, the same as fine-tuning; compared
with fine-tuning and default ER.
*Predictions.* (d) At 3,000 steps budget-matched ER is still below fine-tuning (point
estimate), and less than half of default ER's loss against fine-tuning is recovered:
(ER_budget − ER) / (FT − ER) < 0.5. (e) Its loss on stored examples at the end of
training stays below 0.1 (memorised). If (d) fails, ER's harm on the rounds is a
budget artefact and the paper must say so.

## 0p. Ranking metrics and the selection rule elsewhere: designs T6 and T7, fixed before any of their runs

Written on 2026-11-23 after the outside review, which asked for metrics beyond accuracy
and for the validation-loss finding to be checked beyond the SeqCNN on the four rounds.
No run of T6 or T7 existed. Ten seeds (0-9) unless stated, rules as in 0e; GPUs 0 and 1
only, shared with T5.

**T6, ranking metrics.** The paper's leave-one-round-out comparison rerun with the
held-out predictions saved at every checkpoint: joint ERM, fine-tuning, ER and PDCL at
3,000 and 15,000 total steps, the checkpoint picked by validation loss within the final
phase as in the paper. Metrics on the held-out round: AUROC, AUPRC (binders positive),
balanced accuracy and MCC, averaged over the four held-out rounds.
*Predictions.* (a) PDCL − fine-tuning is within two standard errors of zero in AUROC at
both lengths. (b) ER is below fine-tuning in AUROC at 3,000 steps (point estimate). (c)
Joint ERM is above every sequential method in AUROC at 15,000 steps. (d) The accuracy
differences of these reruns agree in sign with the paper's tables (a check of the
reruns, not a claim). If (a) fails, the paper's central claim depends on the metric.

**T7, the selection rule elsewhere.** Joint ERM for 15,000 steps, held-out accuracy and
validation accuracy and loss logged at every checkpoint, selected three ways (best
validation accuracy, lowest validation loss, last), in two settings: (i) the frozen
ESM-2 650M with an MLP head of A3 on the four rounds, leave-one-round-out; (ii) the
SeqCNN on the `target` grouping (four tasks, no antigen shared) used as environments,
leave-one-task-out.
*Predictions.* In each setting: (e) held-out accuracy peaks and then falls by at least
1 point by the end, while validation accuracy moves by less than that fall; (f)
validation-loss selection beats validation-accuracy selection by more than two
standard errors at 15,000 steps. If (e) fails in a setting, the overfitting the paper
describes is specific to the SeqCNN on the rounds there; if (f) fails, the paper must
narrow its recommendation to that setting.

## Five-line summary

1. The design rounds are easy because similar inputs keep their labels from round to round; the binder-rate swing orders the constructed streams but misplaces natural ones both ways (a model-chosen stream: swing 0.46, 2 points forgotten; grouping by seed antibody: swing 0.12, 9.8 points forgotten and 4.7 below joint, whatever the task order). That forgetting disappears as an antibody's designs are spread over tasks, but its cause is unknown: neither conflicting neighbours nor loss of memorised antibodies passed its registered test.
2. PDCL's merit is restraint, in retention: across 177 settings it is below fine-tuning in 2, fewer than chance gives, while replay with a small memory loses 2 to 2.5 points of final accuracy on new-antigen streams and no fixed replay weight is safe everywhere; on the paper's metric (a held-out task) this shows on the real rounds, where replay is 1.8 below fine-tuning and PDCL equals it, but reverses or vanishes on new-antigen streams, where every method is below 50%; on the paper's own MNIST benchmark our PDCL works, so none of this is a broken implementation.
3. PDCL's limit: it does not beat replay that is tuned, given a larger memory or trained longer, and at memory 200 it ends 1 to 2 points below tuned replay where forgetting is strongest; on the seed-antibody stream memory size decides (tuned replay closes 30% of the gap at memory 200 and all of it with full memory, PDCL 22% and 85%), and PDCL's one advantage there is that it never costs accuracy on the newest task; allocation at the default setting is a null at every stream length from two to sixteen tasks, where at sixteen tasks it trails replay by about 0.65 points over three repeats (single ten-seed repeats range from 0.3 to 0.95, because reruns on these GPUs are not bit-identical) and that deficit has no account (neither held-out constraints, nor the small size of its duals, nor their skew towards recent tasks explains it); and sample-level selection by the paper's own rule is a null in 13 of 16 cells, slightly negative on average.
4. Memorisation explains the small-memory retention picture and input-tied shift, not everything: a 200-example memory is memorised, so replaying it hurts and PDCL's constraints look satisfied, and an oracle on unseen data closes the gap (also on the paper's metric); but from a memory of about 600 on the skewed streams PDCL is level with tuned replay, the oracle stops helping, held-out constraints help only on `agrate`, on the paper's metric a larger memory brings no gain over fine-tuning on any natural stream; and on a sixteen-task stream measuring the constraints off the memory closes none of PDCL's deficit against replay, so that deficit has no account.
5. Where only the label balance shifts, a class-balanced loss with no memory beats both methods, so memory is needed only when the shift is tied to the inputs or the memory is large enough to stand for the past; regularising a small memory does not help (smaller replay batches, weight decay and masking all failed); and all accuracies here are measured on a validation split that shares seed antibodies with training, about 8 points above accuracy on unseen antibodies.
