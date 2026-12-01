# S1. Why does the seed-antibody stream forget? The registered explanation is refuted

Design, prediction and refutation criteria: `findings.md`, section 0g, item S1, followed
without change. Every number is recomputed by `python -m domainbed.scripts.s1_analysis`
(`results/s1_tables.md`, `results/s1_shares.csv`, per-example values in
`results/s1_examples.csv`). No training run except the one joint ERM model of the
secondary version (seed 0, GPU 6; its features are stored in `results/s1_features.npz`,
so the analysis itself needs no GPU).

## 1. What was measured

The explanation under test (`findings_a7.md`, section 7, post hoc): on `seed`,
earlier-task examples have *close* later-task neighbours with the *opposite* label, so
learning a later task overwrites them; on `aglen` and `family` later examples are far
away; on `rounds` they are close but agree.

As registered:

- **Distance** (model-free, primary): mean of the fraction of differing positions of the
  aligned heavy chains, the same for the light chains, and one minus the Jaccard overlap of
  the two antigens' 4-mers. No labels, no model.
- **Close**: at or below the distance under which 90% of the within-task nearest-neighbour
  distances of that stream lie.
- For every example of tasks 0 to 2, its nearest neighbour among the examples of all later
  tasks. **Conflict share** = share of those examples whose nearest later neighbour is
  close and has the opposite label; **agreement share** = close and the same label.
- Streams: `seed`, `aglen`, `family`, `target`, `rounds`, `active` (the six natural ones),
  controls `skew:0.9` and `agrate`.
- **Bootstrap** over the 943 seed antibodies (2,000 replicates, the same draws for every
  stream, 95% percentile intervals).
- **Secondary**: the same with distances in the penultimate features of a joint ERM model,
  seed 0.

Choices the registration left open, fixed in the script before any number was seen:

- Aligned chains are `fv_heavy_aho` (149 positions) and `fv_light_aho` (148); a gap is a
  symbol like any other. Antigen 4-mers are the set of distinct 4-mers.
- Ties: when several later examples are equally near, the example counts with the share of
  them that carry the opposite label (the expectation of a random tie-break). Taking the
  first one instead changes no share by more than 0.003 (column in `results/s1_tables.md`).
- The bootstrap resamples seed antibodies with each example keeping its neighbour and each
  stream its threshold. A second bootstrap that recomputes neighbours and threshold among
  the drawn seed antibodies only (100 replicates) is reported as a check; it thins the
  pool of neighbours to about 63%, so its intervals sit lower for every stream (for `seed`
  0.089 to 0.145 around a point estimate of 0.141) and it changes no comparison.
- "Above beyond the bootstrap interval" = the 95% interval of the paired difference
  excludes zero. "As high as `seed`'s" = the interval of `seed` minus that stream does not
  lie above zero.
- Model-based version: Euclidean distance between the 256 features that enter the
  classifier; the model is joint ERM as the batched trainer trains it (seed 0, 4,000 steps,
  stream `rounds`; 83.2% accuracy on its training and 68.3% on its validation examples).
- The two versions "disagree" if their verdicts on the refutation criteria differ.

Fine-tuning's forgetting (ten seeds, 1,000 steps per task) is read from
`results/e1_runs_main.csv`, `results/a7_runs.csv` and `results/p2_runs.csv`.

## 2. Result

Shares with 95% bootstrap intervals; forgetting is mean ± standard error.

| Stream | Fine-tuning forgets (points) | Conflict share, model-free | Agreement share, model-free | Conflict share, features | Agreement share, features |
|---|---|---|---|---|---|
| `seed` | **9.79 ± 0.53** | 0.141 [0.121, 0.162] | 0.192 [0.166, 0.219] | 0.118 [0.099, 0.137] | 0.184 [0.158, 0.210] |
| `aglen` | 3.18 ± 0.55 | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.002] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| `family` | 2.98 ± 0.42 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.001] |
| `target` | 3.44 ± 0.60 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| `rounds` | 3.80 ± 0.67 | **0.292** [0.275, 0.309] | 0.583 [0.564, 0.600] | **0.231** [0.217, 0.245] | 0.633 [0.617, 0.649] |
| `active` | 2.20 ± 0.46 | 0.225 [0.208, 0.243] | 0.358 [0.341, 0.376] | 0.154 [0.141, 0.169] | 0.399 [0.380, 0.419] |
| `skew:0.9` (control) | 43.97 ± 0.78 | 0.407 [0.388, 0.425] | 0.506 [0.488, 0.523] | 0.337 [0.319, 0.355] | 0.569 [0.551, 0.586] |
| `agrate` (control) | 22.15 ± 0.62 | 0.038 [0.026, 0.050] | 0.051 [0.037, 0.065] | 0.011 [0.006, 0.017] | 0.021 [0.013, 0.030] |

More per stream (model-free; the feature version is in `results/s1_tables.md`):

| Stream | Close, either label | Conflict among the close ones | Agreement − conflict | Median distance to the later nearest neighbour | "Close" threshold |
|---|---|---|---|---|---|
| `seed` | 0.333 | 0.424 | +0.051 [+0.022, +0.079] | 0.232 | 0.088 |
| `aglen` | 0.001 | 0.444 | 0.000 | 0.378 | 0.083 |
| `family` | 0.000 | n/a | 0.000 | 0.374 | 0.083 |
| `target` | 0.000 | n/a | 0.000 | 0.373 | 0.083 |
| `rounds` | 0.874 | 0.334 | +0.291 [+0.258, +0.324] | 0.040 | 0.101 |
| `active` | 0.584 | 0.386 | +0.133 [+0.109, +0.157] | 0.077 | 0.101 |
| `skew:0.9` | 0.913 | 0.446 | +0.099 [+0.064, +0.134] | 0.031 | 0.112 |
| `agrate` | 0.088 | 0.428 | +0.013 [+0.002, +0.024] | 0.360 | 0.083 |

`seed` against the others, paired bootstrap of the conflict share:

| Difference | Model-free | Features |
|---|---|---|
| `seed` − `aglen` | +0.141 [+0.121, +0.162] | +0.118 [+0.099, +0.137] |
| `seed` − `family` | +0.141 [+0.121, +0.162] | +0.118 [+0.099, +0.137] |
| `seed` − `rounds` | **−0.151** [−0.177, −0.123] | **−0.114** [−0.137, −0.089] |
| `seed` − `active` | **−0.084** [−0.109, −0.058] | **−0.037** [−0.060, −0.015] |

Rank order of the six natural streams by conflict share, both versions: `rounds`,
`active`, `seed`, then `aglen`, `family`, `target` at zero. By forgetting: `seed` (9.8),
`rounds` (3.8), `target` (3.4), `aglen` (3.2), `family` (3.0), `active` (2.2). Spearman
rank correlation of conflict share and forgetting over the six: +0.20 (model-free), +0.21
(features).

## 3. The registered prediction

| Part | Model-free | Features | Outcome |
|---|---|---|---|
| `seed` has the highest conflict share of the six natural streams | rank 3 (0.141; `rounds` 0.292, `active` 0.225) | rank 3 (0.118; `rounds` 0.231, `active` 0.154) | **failed** |
| at least twice that of `aglen` and of `family` | 0.141 against 0.001 and 0.000 | 0.118 against 0.000 and 0.000 | held |
| above that of `rounds` and `active` | below both, beyond the interval | below both, beyond the interval | **failed** |
| on `rounds` agreement exceeds conflict by more than on `seed` | +0.291 against +0.051 (difference +0.240 [+0.201, +0.281]) | +0.402 against +0.066 (difference +0.336 [+0.302, +0.370]) | held |

Two of four parts held, two failed, the same in both versions. **The prediction failed.**

## 4. Verdict against each registered refutation criterion

| What refutes the explanation | Observed (both versions) | Verdict on the explanation |
|---|---|---|
| `seed`'s conflict share is not above `aglen`'s and `family`'s beyond the bootstrap interval | it is above both, far beyond the interval (+0.141 model-free and +0.118 in features, intervals excluding zero) | criterion not met: on this point the explanation is **supported** |
| `rounds` or `active` have a conflict share as high as `seed`'s | both are higher: `rounds` 0.292 and `active` 0.225 against 0.141 (features: 0.231 and 0.154 against 0.118), beyond the interval | criterion met: **refuted** |
| across the six natural streams the rank order by conflict share does not put the stream with the most forgetting first | `rounds` is first, `seed` third | criterion met: **refuted** |
| the model-free and the model-based version disagree (then: unsupported) | they agree on every part and every criterion | does not apply |

**Overall: the explanation, as registered, is refuted.** Both versions say so, so the
"unsupported" clause does not apply.

## 5. What the measurement does and does not show

- **One half of the explanation is right.** On `aglen`, `family` and `target` an earlier
  example has no close later neighbour at all (close share 0.000 to 0.001; the nearest
  later example is at a distance of 0.37 against a threshold of 0.08), and on `seed` a
  third of the earlier examples have one (0.333). The streams that forget about 3 points
  are streams of new inputs; `seed` is not.
- **The other half is wrong.** Close later neighbours with the opposite label are *more*
  common on `rounds` (0.292) and `active` (0.225) than on `seed` (0.141), and those two
  streams forget 3.8 and 2.2 points against 9.8. The conflict share does not order the
  natural streams by forgetting (rank correlation +0.2).
- What does differ on `seed` is the balance: among the close later neighbours the label is
  opposite 42% of the time on `seed`, 33% on `rounds` and 39% on `active` (features: 39%,
  27%, 28%), and agreement exceeds conflict by 0.05 on `seed` against 0.29 on `rounds` and
  0.13 on `active`. So on `rounds` a later task mostly *rehearses* the earlier examples
  (58% of them have a close later neighbour with the same label), on `seed` it hardly does
  (19%). This is the fourth part of the prediction, which held. It is a description found
  after the fact; "forgetting follows the lack of agreeing later neighbours rather than
  the presence of conflicting ones" was not registered and is not tested here. It would
  have to explain `aglen`, `family` and `target` too, where there is neither agreement nor
  conflict and forgetting is 3 points, so the agreement share alone does not order the
  streams either (`seed` 0.19, forgetting 9.8; `aglen` 0.00, forgetting 3.2).
- The controls: `skew:0.9` (random split by label, alternating binder rate) has the
  highest conflict share (0.407) and the most forgetting (44 points); `agrate` forgets 22
  points with a conflict share of 0.04, because its shift is in the label rate of whole
  antigens and not between near neighbours. Over all eight streams the rank correlation is
  +0.46. The conflict share sees the label conflict of a constructed alternation but not
  what makes `seed` forget.

## 6. Limits

- One distance (and one feature model, seed 0) and one threshold rule, as registered;
  no other was tried.
- The nearest later neighbour is searched among all examples, training and validation
  alike; the forgetting it is compared with is measured on validation examples of ten
  seeds.
- Six natural streams: a rank comparison over six points is coarse.
- The model-based features come from a model trained on the labels of 80% of the
  examples, so close pairs in feature space lean towards agreement; every conflict share
  is a little lower there (0.118 against 0.141 on `seed`) and no comparison changes.
- Section 5's reading of the agreement share is post hoc.

## Five-line summary

1. Measured as registered (nearest later neighbour, close = within the 90th percentile of within-task nearest-neighbour distances, bootstrap over 943 seed antibodies), the conflict share of `seed` is 0.141 [0.121, 0.162] model-free and 0.118 [0.099, 0.137] in joint-ERM features.
2. That is far above `aglen`, `family` and `target` (0.000 to 0.001: their later tasks hold no close neighbours at all), so the "new inputs" half of the explanation is supported.
3. But `rounds` (0.292) and `active` (0.225) have a higher conflict share than `seed` beyond the bootstrap interval while forgetting 3.8 and 2.2 points against 9.8; `seed` ranks third of six, not first, and the rank correlation with forgetting is +0.2.
4. Two of the four parts of the prediction failed and two of the three refutation criteria are met, identically in the model-free and the model-based version: the registered explanation is refuted.
5. What does set `seed` apart is the balance among close neighbours (agreement minus conflict +0.05 on `seed`, +0.29 on `rounds`, +0.13 on `active`): later tasks rehearse earlier ones on `rounds` and hardly on `seed`; this is a post hoc description, not a tested explanation.
