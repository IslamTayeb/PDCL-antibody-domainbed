# A3. Stronger model, same data

Branch `worktree-agent-a6b10bafdf96f1ec4`, cut from `pdcl-scope`. Design: `findings.md`
section 0f, item A3, followed as written except for one departure in the model search,
stated in full in "Candidates: three arms, not two" below. All accuracies are percentages;
"accuracy" without qualification is validation accuracy (the 20% held-out split of every
round), mean over the four rounds; mean ± standard error over seeds; differences are paired
by seed; **bold** marks a difference beyond two standard errors, the pre-registered rule for
"real". Everything else is a null.

**A separate trainer was used.** `train_batched.py` stacks many copies of the benchmark's
SeqCNN into one batched model and cannot train anything else, so these runs use a new
trainer, `domainbed/scripts/train_a3.py`, which runs one model at a time and takes the model
as a field of the sweep spec. The design permits this and asks that it be said. The method
semantics (splits, minibatch stream, memory, dual ascent, constraint levels) follow
`algorithms.py` and `train_batched.py`; section 6 of `results/a3_tables.md` is the
back-to-back check of the two trainers on the same SeqCNN cell, and it is a null on every
number (differences of -0.34 to +0.47 points, all within two standard errors).

- Runs: `results/a3_sweeps.json`, 335 runs under `outputs/a3`, archived as
  `results/runs_a3.tar.xz`: model search 65, target check (leave-one-round-out) 80,
  joint runs at the selected length 30, continual runs 120, trainer cross-check 40.
  Frozen ESM-2 embeddings are a 9 GB cache under `outputs/a3_cache` written by
  `domainbed/scripts/a3_embed.py`; it is not committed and no model weights are kept.
- `python -m domainbed.scripts.a3_analysis` recomputes every number below from the raw
  runs and rewrites `results/a3_tables.md`, `results/a3_runs.csv`,
  `results/a3_search_runs.csv`, `results/a3_search_curves.csv`, `results/a3_check_runs.csv`.
  Current code hash `8d424657e64d`.

## The three answers

**(a) The accuracy target was not reached by any candidate.** The target was joint ERM at
at least 70% leave-one-round-out test accuracy, or failing that at least 75% whole-stream
final accuracy on `rounds`. No candidate reached either, and none beat the SeqCNN on the
leave-one-round-out metric at all:

| Model | Leave-one-round-out test accuracy | Whole-stream final accuracy, `rounds` |
|---|---|---|
| SeqCNN (benchmark, reference) | 66.5 | 70.10 ± 0.28 |
| Frozen ESM-2 650M, mean-pooled, MLP head | 65.27 ± 0.15 (10 seeds) | 71.43 ± 0.45 |
| Frozen ESM-2 650M, per residue, SeqCNN head | 65.78 ± 0.38 (5 seeds) | 70.11 ± 0.25 |
| Fine-tuned ESM-2 8M | 64.85 ± 0.29 (5 seeds) | 69.70 ± 0.47 |

A3 is therefore reported, as registered, as **"no stronger model found"**, and the continual
runs were made with the better one, the frozen ESM-2 650M mean-pooled MLP head, labelled as
such. On the whole stream it is worth +1.3 points over the SeqCNN (71.43 against 70.10); on
the held-out round it is 1.2 points *worse*. The ceiling on this data is not a property of
the benchmark's small model: a 650M-parameter protein language model, used frozen or
fine-tuned, lands in the same two-point band.

**(b) Fine-tuning forgets no more on the real rounds with the stronger model; slightly
less.** Forgetting on `rounds` is 2.69 ± 0.46 points, against the SeqCNN's 3.80 ± 0.67.
Final accuracy 67.87 ± 0.34 against joint 71.43 ± 0.45, a gap of **+3.56 ± 0.59** points —
the same gap the SeqCNN has (**+3.56 ± 0.50**), at a higher absolute level. The design
rounds stay easy to retain.

**(c) On `rounds`, neither ER nor PDCL beats fine-tuning; on `target` both now do.** Paired
differences in final accuracy: `rounds` ER −0.39 ± 0.41 (null), PDCL +0.16 ± 0.12 (null);
`aglen` ER −0.22 ± 0.43 (null), PDCL **+0.82 ± 0.13**; `target` ER **+2.11 ± 0.43**, PDCL
**+2.12 ± 0.36**, with PDCL − ER a null there (+0.01 ± 0.34).

## Main table

Chosen model: frozen ESM-2 650M, mean-pooled per chain, MLP head, learning rate 1e-05,
1,100 steps per task (4,400 joint steps, the length at which joint accuracy peaks in the
search), memory 200, ten seeds. SeqCNN columns are E1 at 1,000 steps per task.

| Stream | Method | Final accuracy | Forgetting | SeqCNN final accuracy | SeqCNN forgetting |
|---|---|---|---|---|---|
| rounds | Joint | 71.43 ± 0.45 |  | 70.10 ± 0.28 |  |
| rounds | Fine-tuning | 67.87 ± 0.34 | 2.69 ± 0.46 | 66.54 ± 0.56 | 3.80 ± 0.67 |
| rounds | Replay (ER) | 67.49 ± 0.42 | 2.29 ± 0.61 | 66.85 ± 0.44 | 2.31 ± 0.38 |
| rounds | PDCL | 68.04 ± 0.29 | 2.44 ± 0.50 | 66.62 ± 0.47 | 3.55 ± 0.50 |
| aglen | Joint | 70.93 ± 0.24 |  | 69.83 ± 0.25 |  |
| aglen | Fine-tuning | 67.41 ± 0.31 | 4.11 ± 0.29 | 68.00 ± 0.44 | 3.18 ± 0.55 |
| aglen | Replay (ER) | 67.19 ± 0.31 | 3.79 ± 0.54 | 65.52 ± 0.33 | 4.66 ± 0.29 |
| aglen | PDCL | 68.23 ± 0.35 | 3.15 ± 0.25 | 68.24 ± 0.41 | 2.90 ± 0.47 |
| target | Joint | 71.03 ± 0.36 |  | 69.51 ± 0.32 |  |
| target | Fine-tuning | 64.37 ± 0.65 | 7.58 ± 0.58 | 67.48 ± 0.60 | 3.44 ± 0.60 |
| target | Replay (ER) | 66.48 ± 0.46 | 4.20 ± 0.59 | 65.85 ± 0.37 | 4.39 ± 0.45 |
| target | PDCL | 66.49 ± 0.57 | 4.71 ± 0.48 | 68.32 ± 0.45 | 2.23 ± 0.31 |

Paired differences in final accuracy (**bold** = beyond two standard errors):

| Stream | ER − Fine-tuning | PDCL − Fine-tuning | PDCL − ER | Joint − Fine-tuning |
|---|---|---|---|---|
| rounds | -0.39 ± 0.41 | +0.16 ± 0.12 | +0.55 ± 0.37 | **+3.56 ± 0.59** |
| rounds (SeqCNN, E1) | +0.30 ± 0.35 | +0.08 ± 0.24 | -0.22 ± 0.24 | **+3.56 ± 0.50** |
| aglen | -0.22 ± 0.43 | **+0.82 ± 0.13** | **+1.04 ± 0.41** | **+3.52 ± 0.26** |
| aglen (SeqCNN, E1) | **-2.48 ± 0.49** | +0.24 ± 0.15 | **+2.72 ± 0.45** | **+1.83 ± 0.49** |
| target | **+2.11 ± 0.43** | **+2.12 ± 0.36** | +0.01 ± 0.34 | **+6.66 ± 0.38** |
| target (SeqCNN, E1) | **-1.62 ± 0.60** | **+0.84 ± 0.37** | **+2.46 ± 0.36** | **+2.03 ± 0.39** |

The one stream the stronger model changes qualitatively is `target`. There fine-tuning
forgets 7.58 points instead of the SeqCNN's 3.44, the gap to joint doubles (+6.66 against
+2.03), and replay stops being a cost and becomes a gain: ER goes from −1.62 below
fine-tuning to +2.11 above it. The change is in how much the model forgets, not in what the
data is: the same four tasks, the same splits, the same memory size. `rounds` and `aglen`
are unchanged in character. Per-task numbers, including the first task of `target` falling
from 73.4 (joint) to 63.4 (fine-tuning), are in `results/a3_tables.md` section 3.

## PDCL's dual variables

Mean dual variables with the stronger model are 0.009 to 0.016 on `rounds`, 0.003 to 0.006
on `aglen` and 0.003 to 0.004 on `target`, against ER's fixed weight of 1; the SeqCNN's are
0.001 to 0.021 on the same streams. The largest value at any checkpoint is 0.042. So PDCL is
again, numerically, fine-tuning with a vanishing replay term — including on `target`, where
it now gains 2.1 points over fine-tuning. That gain does not come from the dual variables
rising: it comes from the small but non-zero replay term plus the memory partition, and ER
with weight 1 buys the same 2.1 points. The readout claim fails again in the same way E1
found on `agrate`: on `target` the first task loses 8.8 points to forgetting while the dual
variable sits at 0.004, because the constraint it watches is met throughout.

## Stored-example loss against validation loss

At the last step, per earlier task (`results/a3_tables.md` section 5):

- ER drives the loss on its ~66 stored examples to 0.003–0.017 with 99.9–100% accuracy on
  them, while the validation loss of the same task is 0.65–1.30. It memorizes the memory.
- PDCL sits at 0.26–0.49, right at its constraint level ε (0.22–0.50), with 74–92% accuracy
  on the stored examples, and the validation loss of the same task is 0.54–0.78.
- On every task of every stream PDCL's validation loss is *below* ER's, and ER's is above
  plain fine-tuning's (for example `rounds` task 0: PDCL 0.694, fine-tuning 0.721, ER
  1.111). Weight-1 replay on 66 examples overfits them and costs calibration; the
  constraint that PDCL enforces is loose enough to avoid that.

This is the same picture as the SeqCNN gave, at a different model scale.

## The registered prediction

| Prediction | Measured | Outcome |
|---|---|---|
| Fine-tuning forgets less than 6 points on `rounds` (3.8 now) | 2.69 ± 0.46 | **held** |
| ER within two standard errors of fine-tuning on `rounds` | -0.39 ± 0.41 | **held** |
| PDCL within two standard errors of fine-tuning on `rounds` | +0.16 ± 0.12 | **held** |

All three parts held. The reasoning registered with the prediction — that forgetting here
follows label conflict and not model strength — survives on `rounds` and `aglen` but is
dented by `target`, where the same data forgets 7.6 points under the stronger model and 3.4
under the SeqCNN. Model strength is not irrelevant to forgetting; it is irrelevant on the
design rounds.

## Candidates: three arms, not two

**The model search went beyond the two registered candidates.** The design registered at most
two, in order: a small head on frozen ESM-2 embeddings, then a fine-tuned small ESM-2. Three
were run:

1. `esm_mlp` — frozen ESM-2 650M, mean-pooled per chain, standardized
   [heavy, light, antigen] (3 × 1280) → 512 → 512 → 2. Registered candidate 1.
2. `esm_conv` — frozen ESM-2 650M per residue in the AHo layout, fed to the benchmark's
   SeqCNN with its token embeddings replaced by a linear map 1280 → 64. **A second variant
   of candidate 1, not separately registered.**
3. `esm_ft` — ESM-2 8M (`esm2_t6_8M_UR50D`), all weights trained, antigen entering as its
   frozen 650M mean embedding. Registered candidate 2.

All three were run as the registered short search over learning rate and length on seeds 0–4
(65 runs: five learning rates for `esm_mlp`, four each for the other two), then at ten seeds
at the selected length. The extra arm was added by the previous agent and I did not find a
reason recorded for it; the obvious one is that candidate 1 is ambiguous between pooled and
per-residue embeddings, and the per-residue form is the one that keeps the benchmark's
architecture. It does not change any conclusion: `esm_conv` was the *worst* of the three on
the whole stream (70.11, against 71.43 for `esm_mlp`) and the middle one on leave-one-round-out
(65.78), so it neither became the chosen model nor reached the target. But the search is one
arm wider than registered, which makes the "best of the candidates" figure slightly
optimistic, and it should be read that way.

## SeqCNN cross-check of the new trainer

The benchmark's SeqCNN run through `train_a3.py` on E1's `rounds` cell (1,000 steps per
task, memory 200, seeds 0–9) against `train_batched.py` on the same cell. Same splits,
initial weights and minibatch stream; the replay draws and the floating-point arithmetic
differ. Every paired difference is a null:

| Method | Final accuracy: a3 | train_batched | Difference | Forgetting: a3 | train_batched | Difference |
|---|---|---|---|---|---|---|
| Joint | 70.39 ± 0.34 | 70.10 ± 0.28 | +0.29 ± 0.16 |  |  |  |
| Fine-tuning | 66.69 ± 0.48 | 66.54 ± 0.56 | +0.15 ± 0.18 | 3.45 ± 0.62 | 3.80 ± 0.67 | -0.34 ± 0.23 |
| Replay (ER) | 66.62 ± 0.48 | 66.85 ± 0.44 | -0.22 ± 0.17 | 2.78 ± 0.55 | 2.31 ± 0.38 | +0.47 ± 0.39 |
| PDCL | 66.74 ± 0.45 | 66.62 ± 0.47 | +0.12 ± 0.14 | 3.41 ± 0.48 | 3.55 ± 0.50 | -0.15 ± 0.24 |

Constraint levels, memory sizes and dual variables agree to three decimals
(`results/a3_tables.md` section 6). The new trainer reproduces the old one.

## Limits

- **No stronger model was found, so the headline question of A3 is answered only in the
  negative.** "The design rounds are easy to forget-proof" is not shown to be a property of
  the data in general; it is shown to survive the best of three alternative models that
  reach 65–66% on a held-out round, the same band as the SeqCNN. A model that genuinely
  cleared 70% might behave differently.
- **The fine-tuned arm is small.** ESM-2 8M, not 650M, chosen so that ten seeds × four
  methods × three streams stay affordable; a fine-tuned 650M model was not tried.
- **The search is one arm wider than registered** (above), and the peak step S is read off
  the same five seeds that measure the accuracy at S, so section 1's "accuracy at S" is
  optimistic. Section 2 re-measures at ten fresh-seeded runs and is the number to use.
- **Leave-one-round-out depth differs by model.** `esm_mlp` has ten seeds × four rounds,
  `esm_conv` and `esm_ft` five each, as registered in the sweep spec; the comparison between
  candidates on that metric is therefore uneven in precision (± 0.15 against ± 0.3–0.4).
- **The trainer was edited during the campaign.** The 335 runs carry five code hashes: the
  120 continual runs are all `d5b239fbca09` and the 40 cross-check runs all `f6cb5c87fe42`,
  so no comparison that matters mixes code, but the `final`, `loo` and `esm_mlp` search arms
  each mix two or three. Per-hash means within an arm differ by at most one point with no
  consistent sign across the three models, i.e. within seed noise, but this was not planned
  and is a weakness of the campaign's bookkeeping.
- **One memory size (200), one dual step, one constraint rule**, as registered; everything
  here is at PDCL's defaults.
- Streams `rounds`, `aglen` and `target` only, as registered; the label-built streams
  (`agrate`, `skew`) where E1 found large forgetting were not re-run on the new model, so
  whether the stronger model changes the picture *there* is open.
