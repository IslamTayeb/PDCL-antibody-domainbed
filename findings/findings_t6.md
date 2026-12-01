# T6: ranking metrics on the paper's leave-one-round-out comparison

Design, predictions and readings: `findings.md` section 0p (registered at d241379) and
the docstring of `domainbed/scripts/t6_analysis.py` (committed at 72e4f40, before any
T6 run had finished). Tables: `results/t6_tables.md`; one row per run (the selected
checkpoint): `results/t6_runs.csv`; raw logs: `results/runs_t6.tar.xz`.

**Throughout: mean ± TWO standard errors over 10 seeds; differences paired by seed;
"real" = |mean| > 2 SE, everything else a null.** AUROC/AUPRC/MCC in absolute units,
accuracy and balanced accuracy in points.

## What was run

320 runs: joint ERM, fine-tuning, ER, PDCL (PDCL_RS), default hparams, held-out round
0-3, seeds 0-9, at 3,000 total steps (checkpoint every 100, as `outputs/b1_short`) and
15,000 (every 500, as `outputs/b1`). New hparam `rank_metrics` (off by default) in
`train_batched.py` logs at every checkpoint, on the held-out round (all its examples,
the rows of `agg_test_acc`) and on the pooled validation splits of the training rounds:
AUROC and AUPRC of the binder score (logit 1 − logit 0; binders positive), balanced
accuracy and MCC of the argmax prediction. Selection: lowest validation loss, final
phase only for sequential methods, all checkpoints for ERM (`paper_assets.pick`).

Checks: (i) with the flag off, a 300-step smoke run (ERM, PDCL_RS, 2 rounds x 2 seeds)
writes results identical field-for-field to the trainer at d241379; with the flag on,
every existing field is also identical. (ii) Accuracy recomputed from the logged
predictions equals `agg_test_acc` to 3e-8 in all 320 runs. (iii) The rerun's accuracy
levels match the paper's tables within 0.2 points in all 8 cells.

## Levels (held-out round)

| Steps | Method | AUROC | AUPRC | Bal. acc. | MCC | Acc. |
|---|---|---|---|---|---|---|
| 3,000 | Joint ERM | 0.734 ± 0.002 | 0.743 ± 0.003 | 66.5 ± 0.3 | 0.329 ± 0.005 | 66.6 ± 0.4 |
| 3,000 | Fine-tuning | 0.728 ± 0.002 | 0.737 ± 0.005 | 66.1 ± 0.4 | 0.324 ± 0.007 | 65.9 ± 0.5 |
| 3,000 | ER | 0.702 ± 0.004 | 0.704 ± 0.005 | 64.1 ± 0.7 | 0.281 ± 0.013 | 64.0 ± 0.7 |
| 3,000 | PDCL | 0.726 ± 0.002 | 0.734 ± 0.004 | 66.0 ± 0.4 | 0.321 ± 0.007 | 65.8 ± 0.4 |
| 15,000 | Joint ERM | 0.735 ± 0.002 | 0.744 ± 0.003 | 66.5 ± 0.3 | 0.328 ± 0.005 | 66.4 ± 0.3 |
| 15,000 | Fine-tuning | 0.677 ± 0.005 | 0.676 ± 0.005 | 62.5 ± 0.6 | 0.252 ± 0.012 | 62.7 ± 0.6 |
| 15,000 | ER | 0.673 ± 0.004 | 0.670 ± 0.004 | 62.4 ± 0.4 | 0.248 ± 0.008 | 62.5 ± 0.4 |
| 15,000 | PDCL | 0.676 ± 0.006 | 0.673 ± 0.005 | 62.6 ± 0.4 | 0.253 ± 0.009 | 62.7 ± 0.4 |
| — | Class majority | 0.500 | 0.500 | 50.0 | 0.000 | 45.3 |

Class majority = predict the majority class of the three training rounds. It is below
50% accuracy because the majority flips between rounds (round 1 is 59% binders, the
others 39-53%), so the training majority is the held-out minority in rounds 0-2.
Every method is far above it on every metric.

## Key differences (mean ± 2 SE; bold = real)

| Steps | Difference | AUROC | AUPRC | Bal. acc. | MCC | Acc. |
|---|---|---|---|---|---|---|
| 3,000 | PDCL − FT | **−0.0017 ± 0.0014** | **−0.0035 ± 0.0024** | −0.11 ± 0.19 | −0.0030 ± 0.0045 | −0.06 ± 0.28 |
| 3,000 | ER − FT | **−0.0257 ± 0.0043** | **−0.0331 ± 0.0053** | **−2.06 ± 0.75** | **−0.0439 ± 0.0137** | **−1.90 ± 0.75** |
| 15,000 | PDCL − FT | −0.0006 ± 0.0056 | −0.0021 ± 0.0067 | +0.11 ± 0.50 | +0.0005 ± 0.0099 | +0.05 ± 0.55 |
| 15,000 | ER − FT | **−0.0042 ± 0.0038** | −0.0057 ± 0.0059 | −0.12 ± 0.44 | −0.0049 ± 0.0089 | −0.14 ± 0.56 |
| 15,000 | ERM − FT | **+0.0577 ± 0.0045** | **+0.0680 ± 0.0051** | **+3.98 ± 0.57** | **+0.0760 ± 0.0109** | **+3.75 ± 0.57** |
| 15,000 | ERM − ER | **+0.0619 ± 0.0046** | **+0.0736 ± 0.0049** | **+4.10 ± 0.38** | **+0.0808 ± 0.0070** | **+3.90 ± 0.39** |
| 15,000 | ERM − PDCL | **+0.0582 ± 0.0062** | **+0.0701 ± 0.0055** | **+3.87 ± 0.49** | **+0.0754 ± 0.0094** | **+3.70 ± 0.46** |

All other pairs are in `results/t6_tables.md`.

## Verdicts

| Prediction | Numbers | Verdict |
|---|---|---|
| (a) PDCL − FT within 2 SE of zero in AUROC at both lengths | 3,000: −0.0017 ± 0.0014 (real); 15,000: −0.0006 ± 0.0056 (null) | **fails** (at 3,000) |
| (b) ER below FT in AUROC at 3,000 | −0.0257 ± 0.0043 (real) | holds |
| (c) Joint ERM above every sequential method in AUROC at 15,000 | +0.058, +0.062, +0.058 (all real) | holds |
| (d) Accuracy differences agree in sign with the paper | 8 of 8 paper-real differences keep sign (strict: 10 of 12; the two flips are paper nulls, PDCL − FT at both lengths) | holds |

**(a) fails, narrowly, and the failure is small.** At 3,000 steps PDCL is below
fine-tuning in AUROC by 0.0017 (2 SE = 0.0014; |mean|/2SE = 1.27), and in AUPRC by
0.0035 ± 0.0024. Nine of the ten seeds are negative; by round, round 0 carries most of
it (−0.0047 ± 0.0036), the other three rounds are nulls. Balanced accuracy, MCC and
accuracy are nulls at 3,000, and every metric is a null at 15,000. As registered, "if
(a) fails, the paper's central claim depends on the metric": on the threshold metrics
PDCL equals fine-tuning; on the ranking metrics at the short budget it is very slightly
but consistently worse (about 0.2 AUROC points, against a 2.6-point deficit for ER and
a 0.6-point gap of fine-tuning to joint ERM). It is not better than fine-tuning on any
metric at either length. The paper's statement should read "PDCL matches fine-tuning in
accuracy and is within 0.002 of it (slightly below) in AUROC", not "equals it on every
metric".

**(b) holds and is real on every metric at 3,000.** At 15,000 ER is also below FT in
AUROC by a real but small 0.0042 ± 0.0038, while its accuracy difference is a null.

**(c) holds by a wide margin**: at 15,000 the sequential methods lose about 0.06 AUROC
and 0.07 AUPRC to joint ERM; the ranking metrics show the same collapse with training
length as accuracy (fine-tuning: 0.728 → 0.677 AUROC; joint ERM unchanged, 0.734 →
0.735).

**(d) holds**: the reruns reproduce the paper's accuracy levels within 0.2 points and
every real difference with the same sign and similar size.

Secondary (validation splits, pooled): the same ordering at 3,000 (ERM 0.779 > PDCL
0.759 ≈ FT 0.756 > ER 0.740) and the same collapse at 15,000 (sequential 0.72-0.73 vs
ERM 0.777); validation AUROC is 0.04-0.05 above held-out AUROC throughout.

## Departures

- Runs were batched differently from the paper's runs (80 replay runs per process on
  GPU 1, the rest on GPU 0) and written under different paths; the replay draws of ER
  and PDCL depend on the batch's output paths, so these are fresh replicates, not
  bit-identical reruns. Data were read from the `pdcl-scope` worktree's `data/`.
- Validation metrics are pooled over the three training rounds' validation splits
  (`agg_val_acc` is a mean of per-round accuracies); they are secondary and not used for
  selection.
- The reading of (d) (score only paper-real differences) was fixed in the analysis
  docstring before results; the strict count is given beside it.
- No other departures: lengths, checkpoint frequencies, hparams, envs and seeds are
  those of `outputs/b1_short` and `outputs/b1`.
