# A3 tables (written by domainbed/scripts/a3_analysis.py)

## 1. Search (joint ERM only, whole stream `rounds`, seeds 0–4)

Validation accuracy = mean over the four rounds of the accuracy on the 20% validation split, as `final_acc`. Checkpoints every 200 steps; frozen heads up to 8,000 steps, the fine-tuned model up to 4,000. The peak step is read off the same five seeds, so 'accuracy at S' is optimistic; the ten-seed runs at the selected length are in section 2.

| Model | Learning rate | Seeds | Peak step S | Per-task length S/4 | Validation accuracy at S | At the last step | Step of lowest validation loss | Selected |
|---|---|---|---|---|---|---|---|---|
| Frozen ESM-2 650M, per residue, SeqCNN head | 0.0001 | 5 | 4400 | 1100 | 70.43 ± 0.54 | 69.76 ± 0.50 | 2000 | yes |
| Frozen ESM-2 650M, per residue, SeqCNN head | 0.0003 | 5 | 5400 | 1350 | 70.16 ± 0.64 | 69.86 ± 0.67 | 800 |  |
| Frozen ESM-2 650M, per residue, SeqCNN head | 0.001 | 5 | 7800 | 1950 | 70.28 ± 0.59 | 69.32 ± 0.92 | 800 |  |
| Frozen ESM-2 650M, per residue, SeqCNN head | 3e-05 | 5 | 7800 | 1950 | 70.33 ± 0.42 | 69.74 ± 0.34 | 4400 |  |
| Fine-tuned ESM-2 8M | 0.0001 | 5 | 2800 | 700 | 70.08 ± 0.50 | 69.52 ± 0.50 | 400 | yes |
| Fine-tuned ESM-2 8M | 0.0003 | 5 | 3400 | 850 | 69.55 ± 0.56 | 68.94 ± 0.58 | 800 |  |
| Fine-tuned ESM-2 8M | 1e-05 | 5 | 400 | 100 | 68.10 ± 0.35 | 64.92 ± 0.95 | 400 |  |
| Fine-tuned ESM-2 8M | 3e-05 | 5 | 400 | 100 | 68.55 ± 0.57 | 67.12 ± 0.43 | 200 |  |
| Frozen ESM-2 650M, mean-pooled, MLP head | 0.0001 | 5 | 7200 | 1800 | 71.73 ± 0.83 | 71.30 ± 0.60 | 200 |  |
| Frozen ESM-2 650M, mean-pooled, MLP head | 0.0003 | 5 | 2800 | 700 | 71.35 ± 0.39 | 70.75 ± 0.52 | 200 |  |
| Frozen ESM-2 650M, mean-pooled, MLP head | 0.001 | 5 | 7600 | 1900 | 70.77 ± 0.16 | 70.18 ± 0.53 | 200 |  |
| Frozen ESM-2 650M, mean-pooled, MLP head | 1e-05 | 5 | 4400 | 1100 | 72.07 ± 0.70 | 71.91 ± 0.54 | 2000 | yes |
| Frozen ESM-2 650M, mean-pooled, MLP head | 3e-05 | 5 | 5000 | 1250 | 72.02 ± 0.72 | 71.35 ± 0.68 | 800 |  |

Curve of the selected learning rate (mean ± s.e. over seeds 0–4):

| Step | Fine-tuned ESM-2 8M | Frozen ESM-2 650M, mean-pooled, MLP head | Frozen ESM-2 650M, per residue, SeqCNN head |
|---|---|---|---|
| 0 | 53.68 ± 1.20 | 50.51 ± 0.84 | 51.50 ± 0.94 |
| 400 | 68.25 ± 0.31 | 67.84 ± 0.18 | 67.97 ± 0.64 |
| 800 | 69.77 ± 0.39 | 69.26 ± 0.43 | 68.60 ± 0.64 |
| 1200 | 69.24 ± 0.63 | 69.83 ± 0.21 | 69.35 ± 0.17 |
| 1600 | 69.59 ± 0.54 | 70.33 ± 0.29 | 69.32 ± 0.60 |
| 2000 | 69.01 ± 0.37 | 70.78 ± 0.44 | 69.63 ± 0.18 |
| 2400 | 69.47 ± 0.53 | 70.85 ± 0.46 | 69.53 ± 0.34 |
| 2800 | 70.08 ± 0.50 | 71.11 ± 0.24 | 68.83 ± 0.52 |
| 3200 | 69.24 ± 0.65 | 70.84 ± 0.17 | 69.46 ± 0.24 |
| 3600 | 69.45 ± 0.45 | 71.17 ± 0.29 | 69.33 ± 0.15 |
| 3999 | 69.52 ± 0.50 |  |  |
| 4000 |  | 71.47 ± 0.61 | 69.73 ± 0.59 |
| 4400 |  | 72.07 ± 0.70 | 70.43 ± 0.54 |
| 4800 |  | 71.99 ± 0.58 | 69.50 ± 0.41 |
| 5200 |  | 71.88 ± 0.40 | 69.84 ± 0.46 |
| 5600 |  | 71.79 ± 0.59 | 70.00 ± 0.51 |
| 6000 |  | 71.43 ± 0.60 | 69.45 ± 0.38 |
| 6400 |  | 71.50 ± 0.65 | 70.20 ± 0.58 |
| 6800 |  | 71.66 ± 0.55 | 70.02 ± 0.34 |
| 7200 |  | 71.73 ± 0.58 | 69.61 ± 0.91 |
| 7600 |  | 71.64 ± 0.49 | 70.07 ± 0.63 |
| 7999 |  | 71.91 ± 0.54 | 69.76 ± 0.50 |

## 2. Target check

Target: joint ERM at least 70% leave-one-round-out test accuracy (checkpoint of lowest validation loss), or at least 75% whole-stream final accuracy on `rounds`. Leave-one-round-out: mean over the four held-out rounds per seed, then mean ± s.e. over seeds. Final accuracy: validation accuracy at the last step of a joint run of the selected length, mean over rounds.

| Model | Candidate | Learning rate | Leave-one-round-out test accuracy | Rounds held out 0 / 1 / 2 / 3 | Whole-stream final accuracy, `rounds` | Joint steps | Target reached |
|---|---|---|---|---|---|---|---|
| SeqCNN (benchmark) |  | 5e-05 | 66.5 (findings.md) |  | 70.10 ± 0.28 | 4000 | reference |
| Frozen ESM-2 650M, mean-pooled, MLP head | 1 | 1e-05 | 65.27 ± 0.15 (n=10) | 59.3 / 66.5 / 69.2 / 66.1 | 71.43 ± 0.45 (n=10) | 4400 | no |
| Frozen ESM-2 650M, per residue, SeqCNN head | 1 | 0.0001 | 65.78 ± 0.38 (n=5) | 61.1 / 66.7 / 70.7 / 64.6 | 70.11 ± 0.25 (n=10) | 4400 | no |
| Fine-tuned ESM-2 8M | 2 | 0.0001 | 64.85 ± 0.29 (n=5) | 60.4 / 64.5 / 69.3 / 65.2 | 69.70 ± 0.47 (n=10) | 2800 | no |

## 3. Continual runs with the chosen model (Frozen ESM-2 650M, mean-pooled, MLP head)

1100 steps per task (4400 joint steps), memory 200, whole stream, seeds 0–9; mean ± s.e. over seeds. SeqCNN columns: E1 (`results/e1_runs_main.csv`, 1,000 steps per task).

| Stream | Method | Seeds | Final accuracy | Forgetting | Learned accuracy | SeqCNN final accuracy | SeqCNN forgetting |
|---|---|---|---|---|---|---|---|
| rounds | Joint | 10 | 71.43 ± 0.45 |  |  | 70.10 ± 0.28 |  |
| rounds | Fine-tuning | 10 | 67.87 ± 0.34 | 2.69 ± 0.46 | 69.86 ± 0.20 | 66.54 ± 0.56 | 3.80 ± 0.67 |
| rounds | Replay (ER) | 10 | 67.49 ± 0.42 | 2.29 ± 0.61 | 69.01 ± 0.32 | 66.85 ± 0.44 | 2.31 ± 0.38 |
| rounds | PDCL | 10 | 68.04 ± 0.29 | 2.44 ± 0.50 | 69.82 ± 0.29 | 66.62 ± 0.47 | 3.55 ± 0.50 |
| aglen | Joint | 10 | 70.93 ± 0.24 |  |  | 69.83 ± 0.25 |  |
| aglen | Fine-tuning | 10 | 67.41 ± 0.31 | 4.11 ± 0.29 | 70.50 ± 0.29 | 68.00 ± 0.44 | 3.18 ± 0.55 |
| aglen | Replay (ER) | 10 | 67.19 ± 0.31 | 3.79 ± 0.54 | 69.96 ± 0.24 | 65.52 ± 0.33 | 4.66 ± 0.29 |
| aglen | PDCL | 10 | 68.23 ± 0.35 | 3.15 ± 0.25 | 70.59 ± 0.28 | 68.24 ± 0.41 | 2.90 ± 0.47 |
| target | Joint | 10 | 71.03 ± 0.36 |  |  | 69.51 ± 0.32 |  |
| target | Fine-tuning | 10 | 64.37 ± 0.65 | 7.58 ± 0.58 | 70.04 ± 0.33 | 67.48 ± 0.60 | 3.44 ± 0.60 |
| target | Replay (ER) | 10 | 66.48 ± 0.46 | 4.20 ± 0.59 | 69.57 ± 0.31 | 65.85 ± 0.37 | 4.39 ± 0.45 |
| target | PDCL | 10 | 66.49 ± 0.57 | 4.71 ± 0.48 | 70.01 ± 0.31 | 68.32 ± 0.45 | 2.23 ± 0.31 |

### Paired differences in final accuracy (points; **bold** = beyond two standard errors)

| Stream | Replay (ER) − Fine-tuning | PDCL − Fine-tuning | PDCL − Replay (ER) | Joint − Fine-tuning |
|---|---|---|---|---|
| rounds | -0.39 ± 0.41 | +0.16 ± 0.12 | +0.55 ± 0.37 | **+3.56 ± 0.59** |
| rounds (SeqCNN, E1) | +0.30 ± 0.35 | +0.08 ± 0.24 | -0.22 ± 0.24 | **+3.56 ± 0.50** |
| aglen | -0.22 ± 0.43 | **+0.82 ± 0.13** | **+1.04 ± 0.41** | **+3.52 ± 0.26** |
| aglen (SeqCNN, E1) | **-2.48 ± 0.49** | +0.24 ± 0.15 | **+2.72 ± 0.45** | **+1.83 ± 0.49** |
| target | **+2.11 ± 0.43** | **+2.12 ± 0.36** | +0.01 ± 0.34 | **+6.66 ± 0.38** |
| target (SeqCNN, E1) | **-1.62 ± 0.60** | **+0.84 ± 0.37** | **+2.46 ± 0.36** | **+2.03 ± 0.39** |

### Paired differences in forgetting (points; negative = forgets less)

| Stream | Replay (ER) − Fine-tuning | PDCL − Fine-tuning | PDCL − Replay (ER) |
|---|---|---|---|
| rounds | -0.39 ± 0.59 | -0.24 ± 0.30 | +0.15 ± 0.48 |
| aglen | -0.32 ± 0.57 | **-0.96 ± 0.21** | -0.64 ± 0.49 |
| target | **-3.38 ± 0.66** | **-2.87 ± 0.48** | +0.51 ± 0.48 |

### Per-task final accuracy and forgetting

| Stream | Method | Accuracy task 0 | Accuracy task 1 | Accuracy task 2 | Accuracy task 3 | Forgetting task 0 | Forgetting task 1 | Forgetting task 2 |
|---|---|---|---|---|---|---|---|---|
| rounds | Joint | 71.5 ± 1.2 | 70.4 ± 0.4 | 73.5 ± 0.8 | 70.4 ± 0.5 |  |  |  |
| rounds | Fine-tuning | 62.7 ± 0.8 | 67.4 ± 0.6 | 72.5 ± 0.9 | 68.9 ± 0.4 | 6.3 ± 1.1 | 1.9 ± 0.6 | -0.1 ± 0.7 |
| rounds | Replay (ER) | 64.2 ± 1.1 | 66.9 ± 0.6 | 71.3 ± 1.0 | 67.6 ± 0.3 | 5.5 ± 1.4 | 1.3 ± 0.6 | 0.1 ± 0.7 |
| rounds | PDCL | 63.0 ± 0.8 | 67.6 ± 0.6 | 72.8 ± 0.9 | 68.7 ± 0.4 | 6.1 ± 1.4 | 1.7 ± 0.7 | -0.5 ± 0.8 |
| aglen | Joint | 74.2 ± 0.5 | 68.4 ± 0.6 | 71.3 ± 0.5 | 69.9 ± 0.4 |  |  |  |
| aglen | Fine-tuning | 69.3 ± 0.5 | 63.6 ± 0.6 | 67.1 ± 0.7 | 69.7 ± 0.5 | 4.3 ± 0.6 | 4.4 ± 0.6 | 3.6 ± 1.0 |
| aglen | Replay (ER) | 70.3 ± 0.6 | 64.9 ± 0.8 | 64.8 ± 1.2 | 68.8 ± 0.6 | 3.3 ± 0.4 | 3.2 ± 0.9 | 4.9 ± 1.2 |
| aglen | PDCL | 70.4 ± 0.5 | 65.4 ± 0.7 | 67.1 ± 0.7 | 70.0 ± 0.6 | 3.1 ± 0.6 | 2.7 ± 0.6 | 3.6 ± 0.9 |
| target | Joint | 73.4 ± 0.7 | 72.7 ± 0.5 | 66.6 ± 0.5 | 71.4 ± 0.5 |  |  |  |
| target | Fine-tuning | 63.4 ± 1.6 | 65.0 ± 0.8 | 59.2 ± 0.8 | 69.9 ± 0.5 | 8.8 ± 1.3 | 7.5 ± 0.8 | 6.4 ± 0.6 |
| target | Replay (ER) | 67.2 ± 1.1 | 67.7 ± 0.6 | 61.6 ± 0.7 | 69.4 ± 0.5 | 5.2 ± 1.0 | 4.0 ± 0.8 | 3.4 ± 0.7 |
| target | PDCL | 69.0 ± 1.3 | 66.3 ± 0.8 | 60.8 ± 0.6 | 69.9 ± 0.4 | 3.3 ± 0.9 | 6.2 ± 0.7 | 4.7 ± 0.6 |

## 4. Dual variables (PDCL)

Final = at the last step; mean = over the checkpoints after the task's own phase. ER's fixed weight is 1. ε_k = 1.1 × the training loss at the end of task k's phase.

| Stream | Task | Mean dual | Final dual | Largest dual at a checkpoint | ε | Stored examples | SeqCNN mean dual | SeqCNN ε |
|---|---|---|---|---|---|---|---|---|
| rounds | 0 | 0.012 ± 0.002 | 0.003 ± 0.001 | 0.039 ± 0.007 | 0.493 ± 0.002 | 66.9 ± 7.3 | 0.013 ± 0.002 | 0.564 ± 0.002 |
| rounds | 1 | 0.009 ± 0.001 | 0.002 ± 0.001 | 0.038 ± 0.005 | 0.501 ± 0.003 | 65.6 ± 7.4 | 0.012 ± 0.002 | 0.550 ± 0.002 |
| rounds | 2 | 0.016 ± 0.003 | 0.004 ± 0.002 | 0.042 ± 0.008 | 0.267 ± 0.002 | 67.5 ± 0.2 | 0.021 ± 0.004 | 0.387 ± 0.004 |
| aglen | 0 | 0.006 ± 0.001 | 0.001 ± 0.000 | 0.041 ± 0.012 | 0.430 ± 0.003 | 65.3 ± 9.0 | 0.002 ± 0.001 | 0.501 ± 0.003 |
| aglen | 1 | 0.003 ± 0.000 | 0.003 ± 0.001 | 0.010 ± 0.001 | 0.479 ± 0.003 | 67.4 ± 9.0 | 0.001 ± 0.001 | 0.571 ± 0.003 |
| aglen | 2 | 0.003 ± 0.001 | 0.003 ± 0.002 | 0.007 ± 0.003 | 0.482 ± 0.002 | 67.3 ± 0.2 | 0.004 ± 0.001 | 0.537 ± 0.002 |
| target | 0 | 0.004 ± 0.001 | 0.001 ± 0.001 | 0.024 ± 0.008 | 0.479 ± 0.003 | 74.0 ± 9.4 | 0.005 ± 0.001 | 0.526 ± 0.003 |
| target | 1 | 0.004 ± 0.001 | 0.002 ± 0.001 | 0.017 ± 0.006 | 0.413 ± 0.002 | 58.6 ± 9.4 | 0.003 ± 0.001 | 0.463 ± 0.002 |
| target | 2 | 0.003 ± 0.001 | 0.002 ± 0.001 | 0.007 ± 0.002 | 0.499 ± 0.002 | 67.4 ± 0.2 | 0.002 ± 0.001 | 0.562 ± 0.003 |

## 5. Loss on the stored examples against validation loss (last step)

Per earlier task: mean cross-entropy on the examples the run stores and replays, the validation loss of the same task, and the constraint level ε. A constraint is met when the stored-example loss is at or below ε.

| Stream | Method | Task | Stored-example loss | Validation loss | Gap (validation − stored) | ε | Stored accuracy | Fine-tuning validation loss |
|---|---|---|---|---|---|---|---|---|
| rounds | Replay (ER) | 0 | 0.016 ± 0.001 | 1.111 ± 0.033 | 1.095 ± 0.034 | 0.493 ± 0.002 | 100.0 ± 0.0 | 0.721 ± 0.011 |
| rounds | Replay (ER) | 1 | 0.016 ± 0.001 | 0.734 ± 0.016 | 0.717 ± 0.016 | 0.506 ± 0.003 | 100.0 ± 0.0 | 0.604 ± 0.009 |
| rounds | Replay (ER) | 2 | 0.012 ± 0.001 | 0.650 ± 0.013 | 0.638 ± 0.013 | 0.220 ± 0.002 | 100.0 ± 0.0 | 0.545 ± 0.009 |
| rounds | PDCL | 0 | 0.488 ± 0.009 | 0.694 ± 0.010 | 0.205 ± 0.014 | 0.493 ± 0.002 | 74.4 ± 1.1 | 0.721 ± 0.011 |
| rounds | PDCL | 1 | 0.464 ± 0.007 | 0.603 ± 0.010 | 0.140 ± 0.014 | 0.501 ± 0.003 | 76.8 ± 1.1 | 0.604 ± 0.009 |
| rounds | PDCL | 2 | 0.261 ± 0.004 | 0.542 ± 0.009 | 0.281 ± 0.008 | 0.267 ± 0.002 | 91.9 ± 0.7 | 0.545 ± 0.009 |
| aglen | Replay (ER) | 0 | 0.003 ± 0.000 | 1.181 ± 0.019 | 1.178 ± 0.019 | 0.430 ± 0.003 | 100.0 ± 0.0 | 0.672 ± 0.019 |
| aglen | Replay (ER) | 1 | 0.007 ± 0.001 | 1.195 ± 0.025 | 1.189 ± 0.026 | 0.453 ± 0.003 | 100.0 ± 0.0 | 0.774 ± 0.014 |
| aglen | Replay (ER) | 2 | 0.017 ± 0.002 | 1.084 ± 0.033 | 1.067 ± 0.033 | 0.435 ± 0.002 | 99.9 ± 0.1 | 0.635 ± 0.010 |
| aglen | PDCL | 0 | 0.388 ± 0.014 | 0.623 ± 0.013 | 0.235 ± 0.021 | 0.430 ± 0.003 | 81.1 ± 1.2 | 0.672 ± 0.019 |
| aglen | PDCL | 1 | 0.457 ± 0.008 | 0.710 ± 0.011 | 0.252 ± 0.016 | 0.479 ± 0.003 | 78.0 ± 1.6 | 0.774 ± 0.014 |
| aglen | PDCL | 2 | 0.452 ± 0.009 | 0.628 ± 0.009 | 0.175 ± 0.011 | 0.482 ± 0.002 | 77.9 ± 0.8 | 0.635 ± 0.010 |
| target | Replay (ER) | 0 | 0.005 ± 0.001 | 1.295 ± 0.052 | 1.290 ± 0.052 | 0.479 ± 0.003 | 100.0 ± 0.0 | 0.783 ± 0.027 |
| target | Replay (ER) | 1 | 0.004 ± 0.000 | 1.148 ± 0.038 | 1.144 ± 0.038 | 0.399 ± 0.002 | 100.0 ± 0.0 | 0.708 ± 0.016 |
| target | Replay (ER) | 2 | 0.010 ± 0.001 | 1.139 ± 0.031 | 1.128 ± 0.031 | 0.456 ± 0.002 | 100.0 ± 0.0 | 0.820 ± 0.018 |
| target | PDCL | 0 | 0.448 ± 0.005 | 0.646 ± 0.017 | 0.198 ± 0.017 | 0.479 ± 0.003 | 79.7 ± 1.3 | 0.783 ± 0.027 |
| target | PDCL | 1 | 0.390 ± 0.011 | 0.676 ± 0.018 | 0.286 ± 0.019 | 0.413 ± 0.002 | 83.5 ± 1.0 | 0.708 ± 0.016 |
| target | PDCL | 2 | 0.481 ± 0.003 | 0.775 ± 0.015 | 0.294 ± 0.013 | 0.499 ± 0.002 | 79.4 ± 1.1 | 0.820 ± 0.018 |

## 7. Registered prediction

- Fine-tuning forgets less than 6 points on `rounds`: measured 2.69 ± 0.46 (SeqCNN 3.8) — **held**.
- Replay (ER) within two standard errors of fine-tuning on `rounds`: -0.39 ± 0.41 — **held**.
- PDCL within two standard errors of fine-tuning on `rounds`: +0.16 ± 0.12 — **held**.

## 6. Trainer check: the SeqCNN in `train_a3.py` against `train_batched.py`

Cell: `rounds`, 1,000 steps per task, memory 200, seeds 0–9 (E1's cell, `results/e1_runs_main.csv`). Same splits, initial weights and minibatch stream; the replay draws and floating-point arithmetic differ. Differences are paired by seed.

| Method | Seeds | Final accuracy: train_a3 | Final accuracy: train_batched | Final accuracy: difference | Forgetting: train_a3 | Forgetting: train_batched | Forgetting: difference |
|---|---|---|---|---|---|---|---|
| Joint | 10 | 70.39 ± 0.34 | 70.10 ± 0.28 | +0.29 ± 0.16 |  |  |  |
| Fine-tuning | 10 | 66.69 ± 0.48 | 66.54 ± 0.56 | +0.15 ± 0.18 | 3.45 ± 0.62 | 3.80 ± 0.67 | -0.34 ± 0.23 |
| Replay (ER) | 10 | 66.62 ± 0.48 | 66.85 ± 0.44 | -0.22 ± 0.17 | 2.78 ± 0.55 | 2.31 ± 0.38 | +0.47 ± 0.39 |
| PDCL | 10 | 66.74 ± 0.45 | 66.62 ± 0.47 | +0.12 ± 0.14 | 3.41 ± 0.48 | 3.55 ± 0.50 | -0.15 ± 0.24 |

| Method | Task | ε: train_a3 | ε: train_batched | Stored: train_a3 | Stored: train_batched | Mean dual: train_a3 | Mean dual: train_batched |
|---|---|---|---|---|---|---|---|
| Replay (ER) | 0 | 0.563 ± 0.002 | 0.564 ± 0.002 | 66.0 ± 0.0 | 66.0 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Replay (ER) | 1 | 0.548 ± 0.004 | 0.548 ± 0.004 | 66.0 ± 0.0 | 66.0 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Replay (ER) | 2 | 0.311 ± 0.005 | 0.309 ± 0.006 | 68.0 ± 0.0 | 68.0 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| PDCL | 0 | 0.564 ± 0.002 | 0.564 ± 0.002 | 58.6 ± 5.0 | 61.2 ± 5.3 | 0.013 ± 0.002 | 0.013 ± 0.002 |
| PDCL | 1 | 0.550 ± 0.002 | 0.550 ± 0.002 | 73.8 ± 5.0 | 71.1 ± 5.3 | 0.012 ± 0.002 | 0.012 ± 0.002 |
| PDCL | 2 | 0.386 ± 0.004 | 0.387 ± 0.004 | 67.6 ± 0.2 | 67.7 ± 0.2 | 0.022 ± 0.004 | 0.021 ± 0.004 |
