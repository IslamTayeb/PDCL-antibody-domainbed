# A6. Regularised memory (token masking of stored examples)

Design: `findings.md` section 0f, item A6, followed without change. Streams `aglen` and
`skew:0.9`, whole stream, 1,000 steps per task, memory 200, seeds 0–9. Twelve arms per
stream: fine-tuning; ER and PDCL (`PDCL_RS`) plain, masked 0.15 and masked 0.30; ER with
replay weight 0.01, 0.03, 0.1, 0.3 and 3 unmasked (plain ER is weight 1). Differences are
paired by seed; real = beyond two standard errors.

Data: 240 new runs, all finished (spec `results/a6_sweeps.json`, per-run table
`results/a6_runs.csv`, mean curves `results/a6_curves.csv`, raw logs
`results/runs_a6.tar.xz`). Every number below is recomputed by
`python -m domainbed.scripts.a6_analysis` (`results/a6_tables.md`). One process on GPU 6.

**Result in one sentence: both registered predictions failed, and in the wrong direction.
Masking stored examples made replay's harm on `aglen` larger and PDCL's shortfall on
`skew:0.9` larger; it did not stop the memorisation on `aglen`, and on `skew:0.9` it
lowered the fit to the stored examples only by breaking it for the full input.**

## What was implemented

Hparam `replay_mask` in `domainbed/scripts/train_batched.py` (absent or 0 = off). Each
time a stored example is replayed, each of its residues is replaced by the padding token 0
with probability `replay_mask`, drawn afresh from a generator of its own. Details that the
registration left open, or that a reader should know:

- **Per-residue draw.** Each residue is masked independently, so the fraction masked in
  one example varies around 0.15 or 0.30. Measured on a test batch: 0.147 and 0.298 of the
  antibody residues, 0.149 and 0.304 of the antigen residues.
- **What counts as a residue.** Tokens 1–19, in heavy chain, light chain and antigen
  alike. Alignment gaps of the antibody (token 20) are not masked. Token 0 is both padding
  and methionine in this encoding (the network cannot tell them apart), so methionine has
  nothing to mask.
- **Untouched:** current-task examples, every checkpoint evaluation, and the logged loss
  and accuracy on stored examples (`mem_loss_k`, `mem_acc_k`), which use the full input.
- **Computed on the masked input:** the replay loss that is trained on, the logged
  `replay_loss_k`, and therefore PDCL's dual update, which reads the loss of the replayed
  batch. PDCL's constraint level ε is still set from the unmasked loss of the task at the
  end of its phase. Under masking PDCL thus compares a masked loss with an unmasked level.
  This follows the registration (the stored example is masked "each time it is replayed"),
  but it means masking raises PDCL's duals by construction, not only by regularising.

Checks before the sweep:

- **Default runs are unchanged.** `results/a6_check_sweeps.json` (18 runs: ERM,
  fine-tuning, ER, PDCL on both streams and ER with weight 0.1 on `aglen`, seeds 0–1, 400
  steps, checkpoints every 50) was run with the trainer before and after the change. All
  7,038 logged values in 162 checkpoint records are identical, value for value (everything
  except the step time, the peak memory and the code hash). Both sets of runs are in the
  archive under `outputs/a6_check`.
- **The masked path does what it says.** On a test batch: the forward pass with full
  tokens passed explicitly is bit-identical to the default one; current-task tokens and
  logits are unchanged when the stored ones are masked; a run with mask 0 in a batch with
  masked runs is unchanged; only tokens 1–19 change, all to 0; the fast forward pass on
  masked tokens agrees with the reference network to 4e-7.

The drafts of the previous agent (patch, spec, analysis script) were reviewed and used. I
changed the comment in the trainer (methionine, and what is computed on the masked input)
and added to the analysis a table by earlier task and a clearer wording of the outcome of
my expectation.

## Registered predictions

| Whose | Prediction | Observed | Outcome |
|---|---|---|---|
| User | `aglen`: masked ER is above plain ER beyond two standard errors | masked 0.15 − plain: **−0.71 ± 0.19**; masked 0.30 − plain: **−1.21 ± 0.22** | **Failed** in both arms: masked ER is below plain ER, beyond two standard errors |
| User | `skew:0.9`: masked PDCL's shortfall to the split-seed best fixed weight is smaller than plain PDCL's beyond two standard errors | plain −1.40 ± 0.44; masked 0.15 −2.65 ± 0.67; masked 0.30 −2.36 ± 0.52; paired difference **−1.25 ± 0.40** and **−0.95 ± 0.35** | **Failed** in both arms: the shortfall grew, beyond two standard errors |
| Mine | A partial effect at best: less than half of the harm and of the shortfall removed | Share of the harm removed on `aglen`: −0.34 [−0.71, −0.16] and −0.57 [−1.17, −0.34]. Share of the shortfall removed on `skew:0.9`: −0.89 [−2.16, −0.39] and −0.68 [−1.98, −0.18] | **Held in the letter, wrong in spirit.** Less than half was removed, but I expected a small gain or nothing. Masking made both worse, which I did not predict |

Shares are ratios of means with a 95% paired bootstrap over seeds.

## Main table: final accuracy of every arm

Final accuracy in percent, mean ± standard error; differences in points, paired; bold =
beyond two standard errors.

| Arm | `aglen` | `aglen`, arm − fine-tuning | `skew:0.9` | `skew:0.9`, arm − fine-tuning |
|---|---|---|---|---|
| Fine-tuning | 68.00 ± 0.44 | | 57.42 ± 0.51 | |
| ER, plain (weight 1) | 65.89 ± 0.49 | **−2.11 ± 0.50** | 62.98 ± 0.45 | **+5.56 ± 0.56** |
| ER, masked 0.15 | 65.19 ± 0.47 | **−2.81 ± 0.55** | 62.55 ± 0.51 | **+5.13 ± 0.53** |
| ER, masked 0.30 | 64.69 ± 0.48 | **−3.31 ± 0.55** | 61.38 ± 0.54 | **+3.96 ± 0.46** |
| PDCL, plain | 68.13 ± 0.36 | +0.13 ± 0.22 | 61.84 ± 0.59 | **+4.42 ± 0.33** |
| PDCL, masked 0.15 | 68.49 ± 0.39 | +0.49 ± 0.29 | 60.60 ± 0.78 | **+3.18 ± 0.41** |
| PDCL, masked 0.30 | 68.34 ± 0.37 | +0.34 ± 0.42 | 60.89 ± 0.64 | **+3.47 ± 0.21** |
| ER, weight 0.01 | 68.38 ± 0.33 | +0.38 ± 0.37 | 58.94 ± 0.58 | **+1.52 ± 0.17** |
| ER, weight 0.03 | 67.21 ± 0.35 | −0.79 ± 0.40 | 61.12 ± 0.50 | **+3.70 ± 0.23** |
| ER, weight 0.1 | 66.12 ± 0.45 | **−1.88 ± 0.56** | 62.76 ± 0.58 | **+5.34 ± 0.35** |
| ER, weight 0.3 | 65.76 ± 0.38 | **−2.23 ± 0.45** | 62.94 ± 0.47 | **+5.52 ± 0.45** |
| ER, weight 3 | 65.21 ± 0.39 | **−2.79 ± 0.48** | 63.25 ± 0.28 | **+5.83 ± 0.40** |

The plain arms repeat the earlier findings: on `aglen` replay costs 2.1 points and PDCL
equals fine-tuning; on `skew:0.9` both gain and PDCL is below replay.

## Masked minus plain

| Difference | `aglen` | `skew:0.9` |
|---|---|---|
| ER, masked 0.15 − plain | **−0.71 ± 0.19** | −0.43 ± 0.39 |
| ER, masked 0.30 − plain | **−1.21 ± 0.22** | **−1.60 ± 0.38** |
| PDCL, masked 0.15 − plain | **+0.36 ± 0.12** | **−1.25 ± 0.40** |
| PDCL, masked 0.30 − plain | +0.21 ± 0.29 | **−0.95 ± 0.35** |

Five of the eight differences are negative and real, two are nulls, one is a gain. The
gain, PDCL with mask 0.15 on `aglen`, is small (0.36 points), is not repeated at mask 0.30,
and is one of eight comparisons; masked PDCL is still within two standard errors of
fine-tuning there (+0.49 ± 0.29). I would not build on it. The stronger mask is worse for
ER on both streams (0.30 − 0.15: **−0.50 ± 0.16** on `aglen`, **−1.17 ± 0.18** on
`skew:0.9`).

On `skew:0.9` masking raises forgetting (ER +5.5 and +9.1 points, PDCL +4.0 and +4.2, all
real) and raises the accuracy learned on each task (ER +3.7 and +5.2, PDCL +1.7 and +2.2):
masked replay acts like a weaker replay.

## PDCL against ER at the split-seed best weight

Weight picked on seeds 0–4 and scored on seeds 5–9, and the reverse (V3's procedure). Both
halves pick the same weight on both streams (0.01 on `aglen`, 3 on `skew:0.9`), so the
split-seed number equals the same-seed one.

| Stream | Best weight | Plain PDCL − ER(best w) | Masked 0.15 − ER(best w) | Masked 0.30 − ER(best w) | Paired difference of the shortfalls, 0.15 | Paired difference, 0.30 |
|---|---|---|---|---|---|---|
| `aglen` | 0.01 / 0.01 | −0.25 ± 0.23 | +0.10 ± 0.28 | −0.04 ± 0.35 | **+0.36 ± 0.12** | +0.21 ± 0.29 |
| `skew:0.9` | 3 / 3 | **−1.40 ± 0.44** | **−2.65 ± 0.67** | **−2.36 ± 0.52** | **−1.25 ± 0.40** | **−0.95 ± 0.35** |

All shortfalls are taken against the same ER run of the same seed, so the paired difference
of two shortfalls equals masked PDCL − plain PDCL. On `aglen` there is no shortfall to
remove (plain PDCL is within two standard errors of the best weight). On `skew:0.9` the
shortfall is real and masking nearly doubles it. Masked ER is also below the best weight
there: −0.70 ± 0.37 (null) at 0.15 and **−1.87 ± 0.37** at 0.30.

## Did masking stop the memorisation?

Earlier tasks 0–2 at the last step. Stored examples are evaluated unmasked.

| Stream | Arm | Stored loss | Stored accuracy (%) | Validation loss | Validation accuracy (%) | Replay loss in training (masked), last 250 steps |
|---|---|---|---|---|---|---|
| `aglen` | ER, plain | 0.012 ± 0.001 | 100.0 ± 0.0 | 1.125 ± 0.023 | 65.5 ± 0.5 | 0.014 ± 0.001 |
| `aglen` | ER, masked 0.15 | 0.012 ± 0.001 | 100.0 ± 0.0 | 1.432 ± 0.043 | 64.6 ± 0.6 | 0.048 ± 0.002 |
| `aglen` | ER, masked 0.30 | 0.037 ± 0.003 | 98.7 ± 0.3 | 1.603 ± 0.049 | 64.2 ± 0.6 | 0.105 ± 0.004 |
| `aglen` | PDCL, plain | 0.505 ± 0.007 | 74.6 ± 0.8 | 0.596 ± 0.004 | 68.0 ± 0.4 | 0.502 ± 0.007 |
| `aglen` | PDCL, masked 0.15 | 0.473 ± 0.005 | 76.2 ± 0.4 | 0.597 ± 0.004 | 68.5 ± 0.5 | 0.514 ± 0.005 |
| `aglen` | PDCL, masked 0.30 | 0.435 ± 0.005 | 78.8 ± 0.9 | 0.620 ± 0.007 | 68.3 ± 0.4 | 0.511 ± 0.005 |
| `skew:0.9` | ER, plain | 0.013 ± 0.001 | 100.0 ± 0.0 | 1.450 ± 0.041 | 56.4 ± 0.7 | 0.015 ± 0.001 |
| `skew:0.9` | ER, masked 0.15 | 0.198 ± 0.033 | 91.4 ± 2.2 | 1.566 ± 0.057 | 55.2 ± 0.8 | 0.049 ± 0.002 |
| `skew:0.9` | ER, masked 0.30 | 0.480 ± 0.044 | 76.4 ± 1.8 | 1.722 ± 0.046 | 53.1 ± 0.8 | 0.106 ± 0.005 |
| `skew:0.9` | PDCL, plain | 0.189 ± 0.013 | 93.8 ± 1.0 | 1.327 ± 0.037 | 53.4 ± 0.8 | 0.192 ± 0.006 |
| `skew:0.9` | PDCL, masked 0.15 | 0.614 ± 0.055 | 68.4 ± 2.4 | 1.421 ± 0.062 | 51.5 ± 1.1 | 0.205 ± 0.004 |
| `skew:0.9` | PDCL, masked 0.30 | 0.656 ± 0.068 | 68.5 ± 3.0 | 1.593 ± 0.069 | 52.2 ± 1.0 | 0.164 ± 0.003 |

**`aglen`: no.** Masked ER still fits its stored examples completely (loss 0.012 at mask
0.15, the same as plain; 0.037 and 98.7% at mask 0.30), and it also fits their masked
versions (training replay loss 0.05 and 0.11). Validation loss on the same tasks is higher
with masking, not lower (+0.31 ± 0.02 and +0.48 ± 0.03). The network memorises 200 examples
through a 15% or 30% mask without difficulty, and the over-fitting it causes is worse.
For PDCL nothing was memorised to begin with on this stream (stored loss 0.5 against a
validation loss of 0.6), and masking moves both by a few hundredths.

**`skew:0.9`: the stored loss went up, but not because the model generalises better.**
With masking the loss on the unmasked stored examples is much higher than the loss on
their masked versions that the model is trained on (ER, mask 0.30: 0.48 against 0.11;
PDCL, mask 0.15: 0.61 against 0.21). The model fits what it is shown and fails on the
same examples shown in full. Validation loss rose in every masked arm (+0.09 to +0.27,
all real) and validation accuracy on the earlier tasks fell. The split by task shows where:

| Arm (`skew:0.9`) | Stored accuracy, task 0 (binder rate 0.91) | Task 1 (0.11) | Task 2 (0.91) | Validation accuracy, task 0 | Task 1 | Task 2 | Task 3 (0.11, current) |
|---|---|---|---|---|---|---|---|
| ER, plain | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 42.8 ± 1.3 | 83.1 ± 0.7 | 43.2 ± 1.3 | 82.8 ± 0.5 |
| ER, masked 0.15 | 90.2 ± 2.2 | 98.8 ± 0.8 | 85.3 ± 3.7 | 40.6 ± 1.4 | 84.8 ± 0.8 | 40.2 ± 1.5 | 84.6 ± 0.8 |
| ER, masked 0.30 | 68.0 ± 2.5 | 96.8 ± 0.9 | 64.3 ± 3.5 | 37.2 ± 1.4 | 86.1 ± 0.6 | 36.0 ± 1.1 | 86.2 ± 0.5 |
| PDCL, plain | 91.5 ± 2.3 | 92.1 ± 0.9 | 97.9 ± 0.6 | 36.7 ± 1.3 | 87.5 ± 0.4 | 36.0 ± 1.5 | 87.1 ± 0.4 |
| PDCL, masked 0.15 | 49.8 ± 4.1 | 93.8 ± 0.9 | 61.6 ± 4.0 | 33.5 ± 1.8 | 88.0 ± 0.4 | 32.8 ± 1.9 | 88.0 ± 0.4 |
| PDCL, masked 0.30 | 53.5 ± 4.4 | 96.5 ± 1.0 | 55.3 ± 4.5 | 35.1 ± 1.5 | 87.2 ± 0.5 | 34.3 ± 1.7 | 87.0 ± 0.5 |

The stored examples that the model stops fitting are those of tasks 0 and 2, whose binder
rate (0.91) is opposite to the current task's (0.11). Those of task 1, which has the
current task's binder rate, stay fitted. My reading, which fits this pattern but was
**not tested by an intervention**: because only stored examples are masked, the mask itself
tells the model that an input comes from memory. The model can then answer masked inputs
with the earlier tasks' labels and full inputs with the current task's labels, which
satisfies the replay loss without retaining anything about the earlier tasks on real,
unmasked inputs. On `aglen` the tasks have nearly the same binder rate (0.50 to 0.58), so
this shortcut has little to offer there, and masking only adds noise to an already harmful
replay. A direct test would be to mask current-task examples at the same rate, or to
evaluate stored examples masked; neither is in the registration and neither was run.

## PDCL's dual variables with and without masking

Mean dual variable over the three earlier tasks.

| Stream | Arm | Last step | Mean over the last phase's checkpoints | Largest at any checkpoint (mean over seeds) | Seeds with last-step mean ≥ 0.1 |
|---|---|---|---|---|---|
| `aglen` | PDCL, plain | 0.0017 ± 0.0006 | 0.0021 ± 0.0007 | 0.020 | 0 of 10 |
| `aglen` | PDCL, masked 0.15 | 0.0016 ± 0.0005 | 0.0078 ± 0.0013 | 0.060 | 0 of 10 |
| `aglen` | PDCL, masked 0.30 | 0.0017 ± 0.0004 | 0.0262 ± 0.0037 | 0.153 | 0 of 10 |
| `skew:0.9` | PDCL, plain | 0.0259 ± 0.0041 | 0.0971 ± 0.0053 | 1.193 | 0 of 10 |
| `skew:0.9` | PDCL, masked 0.15 | 0.0015 ± 0.0007 | 0.1527 ± 0.0090 | 1.281 | 0 of 10 |
| `skew:0.9` | PDCL, masked 0.30 | 0.1423 ± 0.0295 | 0.4975 ± 0.0421 | 1.568 | 6 of 10 |

Masked minus plain, paired, last phase: `aglen` **+0.006 ± 0.001** and **+0.024 ± 0.003**;
`skew:0.9` **+0.056 ± 0.008** and **+0.400 ± 0.043**. Last step: `aglen` null in both arms;
`skew:0.9` **−0.024 ± 0.004** at mask 0.15 and **+0.116 ± 0.029** at mask 0.30.

- On `aglen` the duals stay near zero with or without masking. The masked replay loss sits
  at or just below the constraint level, so PDCL keeps replay switched off, which is why
  masked PDCL, like plain PDCL, equals fine-tuning.
- On `skew:0.9` masking keeps the duals higher during the last phase (five times higher at
  mask 0.30), so the constraints no longer look satisfied as early. This did not help:
  accuracy fell. At mask 0.15 the duals still decay to zero by the last step (0.0015); at
  mask 0.30 they end at 0.14.
- The higher duals are partly built in: the dual update compares the loss on masked inputs
  with a level set on unmasked ones (see "What was implemented"). They are therefore not
  evidence that the constraints became more honest. The quantity the constraints stand for,
  loss on the earlier tasks' real inputs, got worse (validation loss up in every masked arm).

## What this says about the memorisation account

The account in `findings.md` section 4 is that 200 stored examples are memorised, so replay
over-fits them and PDCL's constraints look satisfied. A6 tested one remedy, noise on the
stored inputs only. It does not work, for two different reasons on the two streams: on
`aglen` the model memorises through the mask, and on `skew:0.9` the mask appears to give
the model a way to tell stored from current inputs. This agrees with F2 (weight decay and
smaller replay batches changed nothing) and extends it: a regulariser applied to the
memory alone does not turn 200 examples into a faithful sample of the earlier tasks. A6
does not test regularisers applied to all inputs alike, and it does not contradict the
account itself; the plain arms reproduce it (stored loss 0.012, validation loss above 1).

## Limits

- Two mask rates, one masking scheme (independent per residue, replaced by padding), one
  memory size, two streams.
- The explanation for `skew:0.9` rests on the per-task pattern of stored accuracy and on
  the gap between masked and unmasked loss; it was not tested directly.
- PDCL under masking measures its constraints on masked inputs against unmasked levels.
  A variant that measures them unmasked would need an extra forward pass and was not
  registered.
- Checkpoints are every 250 steps, so "last phase" means four checkpoints (steps 3,250 to
  3,999).

## Five-line summary

1. Both registered predictions failed: masked ER is below plain ER on `aglen` (−0.71 ± 0.19 at 0.15, −1.21 ± 0.22 at 0.30), and masked PDCL's shortfall to the best fixed weight on `skew:0.9` grew from −1.40 to −2.65 and −2.36 (paired −1.25 ± 0.40, −0.95 ± 0.35).
2. My expectation (less than half removed) held only in the letter: nothing was removed, masking made both worse, which I had not predicted.
3. On `aglen` masking did not stop the memorisation: masked ER still fits its stored examples (loss 0.012 and 0.037, accuracy 100% and 98.7%) and validation loss rose from 1.13 to 1.43 and 1.60.
4. On `skew:0.9` the stored loss rose (ER 0.013 to 0.20 and 0.48; PDCL 0.19 to 0.61 and 0.66) only because the model fits the masked versions and fails on the full ones, mainly for tasks whose binder rate is opposite to the current task's; validation loss rose too. That the mask acts as a cue for "from memory" is my untested reading.
5. PDCL's duals stay higher under masking during the last phase (`skew:0.9`: 0.10 to 0.15 and 0.50) but that is partly built in (masked loss against an unmasked level) and bought no accuracy; the one small gain, PDCL mask 0.15 on `aglen` (+0.36 ± 0.12), is not repeated at 0.30.
