# A8 tables

Written by `python -m domainbed.scripts.a8_analysis` from the raw runs under `outputs/a8` (120 runs: fine-tuning, balanced fine-tuning and ER with weight 1 and memory 200 on four streams; 5,000 steps per task, ten seeds). Mean ± standard error over seeds; differences are paired by seed; **bold** = larger than two standard errors.

## Registered prediction

| Item | Observed | Outcome |
|---|---|---|
| `aglen`: balanced − fine-tuning within two standard errors of zero or below 1 point | −0.06 ± 0.39 (ER − fine-tuning: **+3.14 ± 0.41**) | held |
| `target`: balanced − fine-tuning within two standard errors of zero or below 1 point | −0.26 ± 0.48 (ER − fine-tuning: **+3.19 ± 0.63**) | held |
| Prediction as a whole (balanced loss does not repair the over-training loss) |  | held |

## T1. Final accuracy (%)

| Stream | Fine-tuning | Balanced fine-tuning | ER (weight 1) | Balanced − fine-tuning | ER − fine-tuning | Balanced − ER |
|---|---|---|---|---|---|---|
| `rounds` | 65.59 ± 0.43 | 64.76 ± 0.41 | 66.43 ± 0.46 | **−0.83 ± 0.34** | **+0.84 ± 0.32** | **−1.67 ± 0.24** |
| `rounds:3210` | 66.49 ± 0.39 | 66.08 ± 0.27 | 66.95 ± 0.42 | −0.42 ± 0.34 | +0.45 ± 0.50 | **−0.87 ± 0.37** |
| `aglen` | 62.97 ± 0.39 | 62.91 ± 0.43 | 66.11 ± 0.31 | −0.06 ± 0.39 | **+3.14 ± 0.41** | **−3.21 ± 0.47** |
| `target` | 62.19 ± 0.51 | 61.94 ± 0.67 | 65.38 ± 0.41 | −0.26 ± 0.48 | **+3.19 ± 0.63** | **−3.44 ± 0.72** |

## T2. Forgetting (points)

| Stream | Fine-tuning | Balanced fine-tuning | ER (weight 1) | Balanced − fine-tuning | ER − fine-tuning | Balanced − ER |
|---|---|---|---|---|---|---|
| `rounds` | 2.97 ± 0.45 | 3.71 ± 0.52 | 1.78 ± 0.48 | +0.74 ± 0.58 | **−1.19 ± 0.41** | **+1.93 ± 0.51** |
| `rounds:3210` | 4.18 ± 0.39 | 4.70 ± 0.51 | 2.85 ± 0.36 | +0.52 ± 0.31 | **−1.33 ± 0.51** | **+1.85 ± 0.50** |
| `aglen` | 7.57 ± 0.66 | 8.03 ± 0.47 | 3.23 ± 0.50 | +0.46 ± 0.59 | **−4.34 ± 0.70** | **+4.80 ± 0.49** |
| `target` | 9.21 ± 0.60 | 9.44 ± 0.97 | 4.94 ± 0.37 | +0.23 ± 0.79 | **−4.27 ± 0.71** | **+4.50 ± 1.12** |

## T3. Accuracy of each task at the end of its own phase, mean (%)

| Stream | Fine-tuning | Balanced fine-tuning | ER (weight 1) | Balanced − fine-tuning | ER − fine-tuning | Balanced − ER |
|---|---|---|---|---|---|---|
| `rounds` | 67.74 ± 0.35 | 67.37 ± 0.39 | 67.47 ± 0.41 | −0.36 ± 0.27 | −0.26 ± 0.14 | −0.10 ± 0.33 |
| `rounds:3210` | 69.48 ± 0.30 | 69.49 ± 0.35 | 68.81 ± 0.23 | +0.01 ± 0.34 | −0.67 ± 0.34 | **+0.67 ± 0.33** |
| `aglen` | 68.39 ± 0.42 | 68.90 ± 0.30 | 68.06 ± 0.37 | +0.52 ± 0.43 | −0.32 ± 0.33 | **+0.84 ± 0.26** |
| `target` | 69.10 ± 0.35 | 69.02 ± 0.41 | 69.05 ± 0.34 | −0.08 ± 0.37 | −0.05 ± 0.20 | −0.03 ± 0.25 |

## T4. Accuracy on the last task at the last step (%)

| Stream | Fine-tuning | Balanced fine-tuning | ER (weight 1) | Balanced − fine-tuning | ER − fine-tuning | Balanced − ER |
|---|---|---|---|---|---|---|
| `rounds` | 66.97 ± 0.38 | 67.31 ± 0.34 | 66.53 ± 0.57 | +0.34 ± 0.50 | −0.45 ± 0.50 | +0.79 ± 0.78 |
| `rounds:3210` | 74.65 ± 0.62 | 73.62 ± 0.54 | 72.19 ± 0.83 | −1.04 ± 0.53 | **−2.46 ± 0.66** | **+1.42 ± 0.60** |
| `aglen` | 67.16 ± 0.81 | 66.48 ± 0.48 | 66.65 ± 0.49 | −0.68 ± 0.74 | −0.51 ± 0.76 | −0.17 ± 0.35 |
| `target` | 67.48 ± 0.65 | 67.31 ± 0.59 | 66.93 ± 0.62 | −0.17 ± 0.75 | −0.55 ± 0.61 | +0.38 ± 0.75 |

## T5. Mean accuracy on the three earlier tasks at the last step (%)

| Stream | Fine-tuning | Balanced fine-tuning | ER (weight 1) | Balanced − fine-tuning | ER − fine-tuning | Balanced − ER |
|---|---|---|---|---|---|---|
| `rounds` | 65.13 ± 0.55 | 63.91 ± 0.56 | 66.40 ± 0.47 | **−1.22 ± 0.43** | **+1.27 ± 0.43** | **−2.49 ± 0.34** |
| `rounds:3210` | 63.77 ± 0.42 | 63.56 ± 0.32 | 65.20 ± 0.45 | −0.21 ± 0.40 | **+1.42 ± 0.50** | **−1.63 ± 0.39** |
| `aglen` | 61.58 ± 0.58 | 61.72 ± 0.56 | 65.94 ± 0.38 | +0.14 ± 0.52 | **+4.36 ± 0.58** | **−4.22 ± 0.58** |
| `target` | 60.43 ± 0.59 | 60.14 ± 0.91 | 64.86 ± 0.48 | −0.28 ± 0.77 | **+4.43 ± 0.76** | **−4.72 ± 1.07** |

## T6. The over-training loss and how much of it each arm repairs (final accuracy)

Fine-tuning at 1,000 steps per task is the first round's (`results/e1_runs_main.csv`, same seeds, earlier code). Share repaired = (arm − fine-tuning at 5,000) / (fine-tuning at 1,000 − fine-tuning at 5,000), ratio of means; it means little where the loss itself is small (`rounds`, `rounds:3210`).

| Stream | Fine-tuning, 1,000 steps per task | Fine-tuning, 5,000 | 5,000 − 1,000 | Balanced 5,000 − fine-tuning 1,000 | ER 5,000 − fine-tuning 1,000 | Share of the loss repaired, balanced | Share repaired, ER |
|---|---|---|---|---|---|---|---|
| `rounds` | 66.54 ± 0.56 | 65.59 ± 0.43 | −0.95 ± 0.69 | **−1.78 ± 0.59** | −0.11 ± 0.55 | −0.87 | +0.88 |
| `rounds:3210` | 67.38 ± 0.31 | 66.49 ± 0.39 | **−0.89 ± 0.36** | **−1.30 ± 0.38** | −0.43 ± 0.44 | −0.47 | +0.51 |
| `aglen` | 68.00 ± 0.44 | 62.97 ± 0.39 | **−5.03 ± 0.43** | **−5.09 ± 0.47** | **−1.88 ± 0.28** | −0.01 | +0.63 |
| `target` | 67.48 ± 0.60 | 62.19 ± 0.51 | **−5.29 ± 0.48** | **−5.54 ± 0.69** | **−2.10 ± 0.54** | −0.05 | +0.60 |

## T7. Consistency check: this rerun against H1 (`results/h1_runs.csv`), final accuracy

Same spec fields and seeds as `results/h1_sweeps.json`. Fine-tuning draws the same minibatches in both; ER's replay draws differ, because the trainer seeds them from the set of runs trained together (40 memory runs in H1, 10 here).

| Stream | Arm | H1 | This rerun | Rerun − H1 (paired by seed) | Largest difference of a seed |
|---|---|---|---|---|---|
| `rounds` | Fine-tuning | 65.59 ± 0.43 | 65.59 ± 0.43 | +0.00 ± 0.00 | 0.00 |
| `rounds` | ER (weight 1) | 66.55 ± 0.35 | 66.43 ± 0.46 | −0.11 ± 0.35 | 2.23 |
| `rounds` | ER − fine-tuning | **+0.95 ± 0.43** | **+0.84 ± 0.32** | −0.11 ± 0.35 |  |
| `rounds:3210` | Fine-tuning | 66.49 ± 0.39 | 66.49 ± 0.39 | +0.00 ± 0.00 | 0.00 |
| `rounds:3210` | ER (weight 1) | 66.84 ± 0.48 | 66.95 ± 0.42 | +0.11 ± 0.48 | 3.35 |
| `rounds:3210` | ER − fine-tuning | +0.35 ± 0.38 | +0.45 ± 0.50 | +0.11 ± 0.48 |  |
| `aglen` | Fine-tuning | 62.97 ± 0.39 | 62.97 ± 0.39 | −0.00 ± 0.00 | 0.00 |
| `aglen` | ER (weight 1) | 65.73 ± 0.38 | 66.11 ± 0.31 | **+0.39 ± 0.18** | 1.42 |
| `aglen` | ER − fine-tuning | **+2.76 ± 0.48** | **+3.14 ± 0.41** | **+0.39 ± 0.18** |  |
| `target` | Fine-tuning | 62.19 ± 0.51 | 62.19 ± 0.51 | +0.00 ± 0.00 | 0.00 |
| `target` | ER (weight 1) | 65.38 ± 0.39 | 65.38 ± 0.41 | +0.00 ± 0.29 | 1.88 |
| `target` | ER − fine-tuning | **+3.18 ± 0.47** | **+3.19 ± 0.63** | +0.00 ± 0.29 |  |
