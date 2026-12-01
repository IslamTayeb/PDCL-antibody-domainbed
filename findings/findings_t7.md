# T7. The selection rule elsewhere

Branch `pdcl-t7-selection`, cut from `pdcl-scope` at d241379. Design: `findings.md` section 0p
(T7), registered before any T7 run; followed as written, with the departures listed at the end.
Joint ERM for 15,000 steps, 31 checkpoints (every 500 steps and the last), seeds 0-9, every task
held out once: 40 runs per setting, 80 in all.

**Every ± here and in `results/t7_tables.md` is TWO standard errors over seeds** (SE = sd /
sqrt(10), ddof 1), not one. Differences are paired by seed. Held-out accuracy is accuracy on
every example of the held-out task; a seed's value is the mean over its four held-out tasks.

- Settings. (i) `esm`: frozen ESM-2 650M, mean-pooled per chain, MLP head, A3's chosen
  configuration (lr 1e-05, batch 32 per training task), stream `rounds`, leave-one-round-out,
  trainer `train_a3.py` (spec `results/t7_spec_esm.json`, code hash 7366cbc1544a).
  (ii) `seqcnn`: the benchmark's SeqCNN at default hyperparameters (lr 5e-05), stream `target`
  (task 0 HIV-1, tasks 1-3 the SARS-CoV-2 antigens in three groups by length; no antigen shared
  between tasks), leave-one-task-out, trainer `train_batched.py` (spec
  `results/t7_spec_seqcnn.json`, code hash 538180990353).
- Rules, per run, over all 31 checkpoints: `vacc` highest validation accuracy (the benchmark's
  rule), `vloss` lowest validation loss (the paper's), `last` step 14,999, and `oracle` the best
  held-out checkpoint (reported, never used for a verdict).
- `python -m domainbed.scripts.t7_analysis` recomputes everything from the raw runs and rewrites
  `results/t7_tables.md`, `results/t7_runs.csv`, `results/t7_curves.csv`. Its docstring fixes how
  (e) and (f) are read; it was committed (e464a4a) before any run finished. Raw runs:
  `results/runs_t7.tar.xz` (80 runs under `outputs/t7`); no model weights are kept. The frozen
  ESM-2 embedding cache of A3 was reused, not recomputed.

## Verdicts

| Setting | Peak (step) | End | Fall | Val-acc range after peak | (e) | vloss − vacc | (f) |
|---|---|---|---|---|---|---|---|
| (i) ESM-2 + MLP, rounds | 65.79 (9,000) | 65.72 | 0.07 | 0.34 | **failed** | **−0.76 ± 0.47** | **failed (reversal)** |
| (ii) SeqCNN, `target` | 51.12 (0) | 50.57 | 0.55 | 18.42 | **failed** | **−2.10 ± 0.93** | **failed (reversal)** |

Both predictions failed in both settings, and (f) failed in the direction opposite to the one
registered: in each setting validation-*accuracy* selection beats validation-*loss* selection by
more than two standard errors. By the design's own words: the overfitting the paper describes is
specific to the SeqCNN on the rounds, and the paper must narrow its recommendation of
validation-loss selection to that setting.

## (i) Frozen ESM-2 650M + MLP head, leave-one-round-out

| Rule | Held-out accuracy | Mean step picked | Validation accuracy there | Validation loss there |
|---|---|---|---|---|
| Highest validation accuracy | 65.79 ± 0.27 | 9,825 ± 1,463 | 72.35 ± 0.49 | 0.971 ± 0.093 |
| Lowest validation loss | 65.03 ± 0.35 | 1,662 ± 230 | 70.35 ± 0.52 | 0.559 ± 0.007 |
| Last checkpoint | 65.72 ± 0.25 | 14,999 | 71.27 ± 0.64 | 1.287 ± 0.054 |
| Oracle (not a rule) | 66.80 ± 0.20 | 6,962 ± 1,592 | 70.69 ± 0.62 | 0.814 ± 0.085 |

Paired: vloss − vacc **−0.76 ± 0.47**, vloss − last **−0.69 ± 0.48**, vacc − last +0.07 ± 0.23
(null), oracle − vacc **+1.01 ± 0.20**.

**(e) failed: there is no fall.** The mean held-out curve rises from 63.13 at step 500 to
65.4-65.8 by step 2,500 and then stays there: 65.79 at its maximum (step 9,000) and 65.72 at step
14,999, a fall of 0.07 points (0.07 ± 0.24 by seed), far below the 1 point the prediction needs.
The validation-accuracy range after the peak is 0.34, so the second half of the prediction
("validation accuracy moves by less than that fall") is false too, but only because the fall is
nil. The model does overfit in the usual sense: training accuracy reaches 99.3% and validation
loss rises monotonically from 0.563 (step 1,500) to 1.287. On this model that rising validation
loss carries no information about held-out accuracy, and acting on it costs 0.76 points by
stopping at step ~1,700 instead of ~9,800.

Per held-out round the picture is the same (falls of 0.24 to 0.50 points); round 0 is the hardest
(60.8 under `vacc`) and round 2 the easiest (69.1), as in A3. The absolute level, 65.8, matches
A3's leave-one-round-out figure for this model (65.27 ± 0.15, one SE, at 8,000 steps).

## (ii) SeqCNN on the `target` grouping, leave-one-task-out

| Rule | Held-out accuracy | Mean step picked | Validation accuracy there | Validation loss there |
|---|---|---|---|---|
| Highest validation accuracy | 50.09 ± 1.46 | 4,188 ± 913 | 70.70 ± 0.67 | 0.645 ± 0.051 |
| Lowest validation loss | 47.98 ± 1.51 | 1,688 ± 224 | 69.58 ± 0.92 | 0.562 ± 0.008 |
| Last checkpoint | 50.57 ± 1.02 | 14,999 | 68.57 ± 0.55 | 1.495 ± 0.052 |
| Oracle (not a rule) | 53.64 ± 1.11 | 4,238 ± 1,481 | 63.67 ± 2.00 | 0.796 ± 0.097 |

Paired: vloss − vacc **−2.10 ± 0.93**, vloss − last **−2.59 ± 1.26**, vacc − last −0.49 ± 0.77
(null), oracle − vacc **+3.55 ± 1.09**.

**Generalisation across antigen groups is at chance, which is the first thing to say about this
setting.** Held-out accuracy is 48-51% under every rule, against a majority-class baseline of
53.9% on these four tasks (61.9, 50.4, 52.1, 51.1 per task) and against the 66-70% the same model
reaches on a held-out *round*. Training accuracy ends at 99.2% and validation accuracy on the
three training tasks is 68-70%, so the model learns its training antigens and transfers nothing to
an unseen antigen group. The `target` grouping is a genuine distribution shift; `rounds` is not.

**(e) failed.** The maximum of the mean held-out curve is at step 0, i.e. at initialisation
(51.12), before any training; the end is 50.57, a fall of 0.55 points (0.55 ± 1.85 by seed), and
the validation-accuracy range after step 0 is 18.42 points, because validation accuracy climbs
from chance to 68-70% in the first 500 steps. Both halves of the prediction fail. Excluding the
untrained checkpoint, the curve *rises* with training instead of falling: 47.79 at step 500 to a
maximum of 50.82 at step 14,000, a fall to the end of 0.24 points and a validation-accuracy range
after that maximum of 0.14. On this grouping longer training does not hurt the held-out task;
there is nothing there to hurt.

**(f) failed, reversed.** Validation loss bottoms out at step ~1,700, when the model is still
early and, on this shift, at its worst on the held-out task, so selecting by it costs 2.10 points
against validation accuracy and 2.59 against simply taking the last checkpoint. The reversal is
largest on held-out task 0 (HIV-1, −6.40 ± 4.38, the one task with a strong class imbalance) but
has the same sign in all four tasks.

## What this means for the paper

- The paper's "validation accuracy misses overfitting" is a statement about one model on one
  grouping. Neither half survives a change of model (ESM-2 + MLP on the same four rounds: no fall
  in held-out accuracy, and validation-loss selection is worse) or a change of grouping (SeqCNN on
  `target`: no fall, and validation-loss selection is worse).
- The common mechanism is that validation loss on the training tasks rises in all three settings
  (0.56 → 1.3-1.5) as the network grows confident; whether that rise tracks held-out accuracy is a
  property of the setting, not of the loss. It tracks it for the SeqCNN on the rounds and nowhere
  here, so "select by validation loss" is not a general recommendation: the paper should present
  it as what made its own comparison fair and say that on another model or grouping it costs
  accuracy.
- A null worth stating as plainly as a win: in both settings `vacc` and `last` are within two
  standard errors of each other (+0.07 ± 0.23 and −0.49 ± 0.77). Where the held-out curve is flat
  the choice between those two does not matter; only `vloss`, which stops early, does.
- The oracle is 1.0 (esm) and 3.6 (seqcnn) points above the best real rule, so no rule tested here
  is near the best available checkpoint; on `target` most of that gap is seed noise on a
  chance-level curve.

## Departures and limits

- The design asks for "~30 evenly spaced" checkpoints: 31 were used, every 500 steps plus step
  14,999, step 0 (the untrained model) included. Including step 0 is what makes setting (ii)'s
  registered peak land at initialisation; both readings are given above and neither changes a
  verdict.
- The two settings use different trainers (`train_a3.py` for the ESM model, which cannot be
  batched, and `train_batched.py` for the SeqCNN), as in A3, whose back-to-back check of the two
  trainers on the same SeqCNN cell was a null on every number.
- The held-out task is excluded from training in both trainers, verified by
  `domainbed/scripts/t7_check_holdout.py`, which wraps the forward pass and counts the task of
  every training row: in all 12 checked runs the rows come from exactly the three training tasks.
- Joint ERM only, one learning rate per setting (A3's 1e-05; the benchmark's default 5e-05), one
  length, as registered. Prediction (e)'s criterion is a point estimate on the mean curve, as
  registered; the seed spread of the fall is reported next to it.
- Setting (ii)'s held-out accuracy is at or below the majority-class baseline, so its selection
  comparison is between near-chance numbers. The reversal in (f) is real by the registered test
  but should be read as "validation loss stops the model at its worst point on a task it never
  learns", not as a claim that validation accuracy generalises well there.

## The registered predictions

| Prediction | Setting | Measured | Outcome |
|---|---|---|---|
| (e) held-out accuracy peaks then falls ≥ 1 point, validation accuracy moves less | (i) ESM-2 | fall 0.07, val range 0.34 | **failed** |
| (e) same | (ii) SeqCNN `target` | fall 0.55 (peak at step 0), val range 18.42 | **failed** |
| (f) vloss beats vacc by > 2 SE at 15,000 steps | (i) ESM-2 | −0.76 ± 0.47 | **failed, reversed** |
| (f) same | (ii) SeqCNN `target` | −2.10 ± 0.93 | **failed, reversed** |
