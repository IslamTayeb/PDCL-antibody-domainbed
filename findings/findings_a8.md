# A8. Balanced loss at long training

Design: `findings.md` section 0f, item A8, followed without change. Fine-tuning with the
class-balanced loss (`balanced_loss: true`, no memory) on `rounds`, `rounds:3210`, `aglen`,
`target`; whole stream, 5,000 steps per task (20,000 steps), seeds 0–9. Plain fine-tuning and
ER (replay weight 1, memory 200) were rerun alongside with the settings of
`results/h1_sweeps.json`, so the three arms come from the same code and GPU. Outcome: final
accuracy (validation accuracy at the last step, mean of the four tasks). Differences are
paired by seed; real = beyond two standard errors.

Data: 120 new runs, all finished (spec `results/a8_sweeps.json`, per-run table
`results/a8_runs.csv`, raw logs `results/runs_a8.tar.xz`). Everything below is recomputed by
`python -m domainbed.scripts.a8_analysis` (`results/a8_tables.md`). One process on GPU 6.

## Registered prediction

The balanced loss does not repair the over-training loss: balanced − plain fine-tuning is
within two standard errors of zero or below 1 point on `aglen` and `target`, where ER gains
about 3.

| Stream | Balanced − fine-tuning | ER − fine-tuning | Outcome |
|---|---|---|---|
| `aglen` | −0.06 ± 0.39 | **+3.14 ± 0.41** | **Held** (a null, and below 1 point) |
| `target` | −0.26 ± 0.48 | **+3.19 ± 0.63** | **Held** (a null, and below 1 point) |

The prediction held on both streams. The balanced loss recovers none of the 5.0 and 5.3
points that fine-tuning loses between 1,000 and 5,000 steps per task (share repaired −0.01
and −0.05; ER repairs 0.63 and 0.60).

## Main table

Final accuracy and forgetting at 5,000 steps per task, mean ± standard error over ten seeds;
bold: beyond two standard errors.

| Stream | Measure | Fine-tuning | Balanced fine-tuning | ER (weight 1) | Balanced − fine-tuning | ER − fine-tuning | Balanced − ER |
|---|---|---|---|---|---|---|---|
| `rounds` | final accuracy | 65.59 ± 0.43 | 64.76 ± 0.41 | 66.43 ± 0.46 | **−0.83 ± 0.34** | **+0.84 ± 0.32** | **−1.67 ± 0.24** |
| `rounds:3210` | final accuracy | 66.49 ± 0.39 | 66.08 ± 0.27 | 66.95 ± 0.42 | −0.42 ± 0.34 | +0.45 ± 0.50 | **−0.87 ± 0.37** |
| `aglen` | final accuracy | 62.97 ± 0.39 | 62.91 ± 0.43 | 66.11 ± 0.31 | −0.06 ± 0.39 | **+3.14 ± 0.41** | **−3.21 ± 0.47** |
| `target` | final accuracy | 62.19 ± 0.51 | 61.94 ± 0.67 | 65.38 ± 0.41 | −0.26 ± 0.48 | **+3.19 ± 0.63** | **−3.44 ± 0.72** |
| `rounds` | forgetting | 2.97 ± 0.45 | 3.71 ± 0.52 | 1.78 ± 0.48 | +0.74 ± 0.58 | **−1.19 ± 0.41** | **+1.93 ± 0.51** |
| `rounds:3210` | forgetting | 4.18 ± 0.39 | 4.70 ± 0.51 | 2.85 ± 0.36 | +0.52 ± 0.31 | **−1.33 ± 0.51** | **+1.85 ± 0.50** |
| `aglen` | forgetting | 7.57 ± 0.66 | 8.03 ± 0.47 | 3.23 ± 0.50 | +0.46 ± 0.59 | **−4.34 ± 0.70** | **+4.80 ± 0.49** |
| `target` | forgetting | 9.21 ± 0.60 | 9.44 ± 0.97 | 4.94 ± 0.37 | +0.23 ± 0.79 | **−4.27 ± 0.71** | **+4.50 ± 1.12** |

- Balanced fine-tuning is never above plain fine-tuning. Its difference in final accuracy is
  negative on all four streams and a null on three; on `rounds` it is a real loss of
  0.83 ± 0.34 points, which comes from the earlier tasks (−1.22 ± 0.43 on their mean
  accuracy; the last task is unchanged at +0.34 ± 0.50). This loss on `rounds` was not
  predicted; it is one cell of four and just beyond two standard errors.
- Balanced fine-tuning forgets as much as plain fine-tuning (four nulls, all four positive in
  sign); ER forgets less on every stream, by 1.2 to 4.3 points, all real.
- Balanced fine-tuning is below ER on every stream, by 0.9 to 3.4 points, all real.
- Where ER's gain comes from: accuracy on the three earlier tasks (+4.36 ± 0.58 on `aglen`,
  +4.43 ± 0.76 on `target`), with the last task unchanged (−0.51 ± 0.76, −0.55 ± 0.61). The
  balanced loss moves neither (+0.14 ± 0.52 and −0.28 ± 0.77 on the earlier tasks). How well
  each task is learned in its own phase does not differ between the three arms on these two
  streams by more than 0.9 points (the largest, balanced − ER on `aglen`, is +0.84 ± 0.26).

## The over-training loss

Fine-tuning at 1,000 steps per task is the first round's (`results/e1_runs_main.csv`, same
seeds, earlier code). Share repaired = (arm − fine-tuning at 5,000) / (fine-tuning at 1,000
− fine-tuning at 5,000), ratio of means.

| Stream | Fine-tuning, 1,000 | Fine-tuning, 5,000 | 5,000 − 1,000 | Balanced 5,000 − fine-tuning 1,000 | ER 5,000 − fine-tuning 1,000 | Share repaired, balanced | Share repaired, ER |
|---|---|---|---|---|---|---|---|
| `rounds` | 66.54 ± 0.56 | 65.59 ± 0.43 | −0.95 ± 0.69 | **−1.78 ± 0.59** | −0.11 ± 0.55 | −0.87 | +0.88 |
| `rounds:3210` | 67.38 ± 0.31 | 66.49 ± 0.39 | **−0.89 ± 0.36** | **−1.30 ± 0.38** | −0.43 ± 0.44 | −0.47 | +0.51 |
| `aglen` | 68.00 ± 0.44 | 62.97 ± 0.39 | **−5.03 ± 0.43** | **−5.09 ± 0.47** | **−1.88 ± 0.28** | −0.01 | +0.63 |
| `target` | 67.48 ± 0.60 | 62.19 ± 0.51 | **−5.29 ± 0.48** | **−5.54 ± 0.69** | **−2.10 ± 0.54** | −0.05 | +0.60 |

The shares mean little on the two rounds streams, where the loss itself is under 1 point.
On `aglen` and `target` ER repairs about 60% of the loss and still ends 1.9 and 2.1 points
below fine-tuning at 1,000 steps per task; the balanced loss repairs nothing. The registered
reason (the loss is over-fitting of the last task, not an output bias) is consistent with
this but not shown by it: A8 rules out the output-bias repair, it does not identify what the
memory supplies.

## Consistency check against H1

Same spec fields and seeds as `results/h1_sweeps.json`; final accuracy.

| Stream | Arm | H1 | This rerun | Rerun − H1 (paired by seed) | Largest difference of a seed |
|---|---|---|---|---|---|
| `rounds` | Fine-tuning | 65.59 ± 0.43 | 65.59 ± 0.43 | +0.00 ± 0.00 | 0.00 |
| `rounds` | ER (weight 1) | 66.55 ± 0.35 | 66.43 ± 0.46 | −0.11 ± 0.35 | 2.23 |
| `rounds` | ER − fine-tuning | **+0.95 ± 0.43** | **+0.84 ± 0.32** | −0.11 ± 0.35 | |
| `rounds:3210` | Fine-tuning | 66.49 ± 0.39 | 66.49 ± 0.39 | +0.00 ± 0.00 | 0.00 |
| `rounds:3210` | ER (weight 1) | 66.84 ± 0.48 | 66.95 ± 0.42 | +0.11 ± 0.48 | 3.35 |
| `rounds:3210` | ER − fine-tuning | +0.35 ± 0.38 | +0.45 ± 0.50 | +0.11 ± 0.48 | |
| `aglen` | Fine-tuning | 62.97 ± 0.39 | 62.97 ± 0.39 | +0.00 ± 0.00 | 0.00 |
| `aglen` | ER (weight 1) | 65.73 ± 0.38 | 66.11 ± 0.31 | **+0.39 ± 0.18** | 1.42 |
| `aglen` | ER − fine-tuning | **+2.76 ± 0.48** | **+3.14 ± 0.41** | **+0.39 ± 0.18** | |
| `target` | Fine-tuning | 62.19 ± 0.51 | 62.19 ± 0.51 | +0.00 ± 0.00 | 0.00 |
| `target` | ER (weight 1) | 65.38 ± 0.39 | 65.38 ± 0.41 | +0.00 ± 0.29 | 1.88 |
| `target` | ER − fine-tuning | **+3.18 ± 0.47** | **+3.19 ± 0.63** | +0.00 ± 0.29 | |

- Fine-tuning reproduces H1 run for run: final accuracy and forgetting of all 40 runs agree
  to within 5 × 10⁻⁷ points (the rounding of the stored table).
- ER does not reproduce run for run, and is not expected to: the trainer seeds the replay
  draws from the set of runs trained together (40 memory runs in H1, 10 here), so single
  seeds differ by up to 3.4 points. The means agree: three of the four differences are
  nulls; on `aglen` the rerun is 0.39 ± 0.18 higher, just beyond two standard errors, one
  cell of four. No conclusion of H1 or A8 depends on it: ER − fine-tuning on `aglen` is
  +2.76 in H1 and +3.14 here, both real, and H1's verdicts on the four streams (real, null,
  real, real) are the same here.

## Five-line summary

1. The registered prediction held: at 5,000 steps per task the balanced loss does not repair fine-tuning's over-training loss; balanced − fine-tuning is −0.06 ± 0.39 on `aglen` and −0.26 ± 0.48 on `target`, both nulls, where ER gains +3.14 ± 0.41 and +3.19 ± 0.63.
2. Balanced fine-tuning is never above plain fine-tuning (four negative signs) and is really below it on `rounds` (−0.83 ± 0.34, from the earlier tasks), an unpredicted loss in one cell of four.
3. It forgets as much as plain fine-tuning on all four streams (nulls) and ends below ER on all four (0.9 to 3.4 points, all real); ER's gain is all on the earlier tasks (+4.4 points on `aglen` and `target`).
4. Of the 5.0 and 5.3 points fine-tuning loses from 1,000 to 5,000 steps per task on `aglen` and `target`, the balanced loss repairs none and ER about 60%; A8 rules out an output-bias repair but does not show what the memory supplies.
5. The rerun fine-tuning matches H1 run for run; rerun ER matches in the mean on three streams and is 0.39 ± 0.18 higher on `aglen` (different replay draws), which changes no verdict.
