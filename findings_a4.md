# A4: continuous labels (regression on ddG)

Registered in `findings.md`, section 0f, item A4. This file is written in two steps:
section 1 (the label, the standardisation and the conflict of each stream) was committed
before any method run existed; the sections after it were added when the runs had finished.
All numbers come from `python -m domainbed.scripts.a4_analysis` (tables in
`results/a4_tables.md`).

## 1. Measured before any run

### The column

`ddG` exists, has 10,606 values, none missing, 9,801 distinct. The binary label is exactly
its sign: `is_binder` equals `ddG < 0` on every example (52.4% binders).

| quantile | 0 | 0.001 | 0.01 | 0.05 | 0.25 | 0.5 | 0.75 | 0.95 | 0.99 | 0.999 | 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ddG | -11572.8 | -7161.0 | -3945.3 | -2297.6 | -248.3 | -0.3 | 46.5 | 1372.5 | 2668.7 | 5012.7 | 6972.6 |

- Mean -168.0, standard deviation 1106.6, median -0.32, interquartile range -248.3 to 46.5.
  The distribution has a narrow peak at zero and long tails on both sides (excess
  kurtosis 8.3): 10.4% of the values are within 1 of zero, 28.7% within 10, 46.9% within
  100, and 21.8% are beyond 1,000.
- No exact zeros; the smallest |ddG| is 0.100, so the sign is defined everywhere.
- Outliers: 216 examples (2.0%) lie beyond 3 standard deviations, 31 beyond 5; the extremes
  are 10.3 standard deviations below and 6.5 above the mean. By the box-plot rule (1.5
  interquartile ranges beyond the quartiles) 30.7% of the data are outliers, which says
  that the bulk is far narrower than the standard deviation suggests.
- By label: binders have median -221.6 and mean -726.0, non-binders median 63.3 and mean
  445.8. The negative side is the heavier one.
- 12.0% of the examples share their ddG with another example.

Consequence for the comparison with classification: half of the examples sit within about
0.1 standard deviations of the class boundary. Mean squared error is decided by the tails,
the sign accuracy by this dense middle, so a model can lower its MSE a lot without moving
its sign accuracy, and the reverse.

### Standardisation (fixed here, before any run)

ddG is clipped at its 1% and 99% quantiles over the whole dataset (-3945.3 and 2668.7),
then centred and scaled by the mean (-165.0) and standard deviation (1012.6) of the clipped
values. The target ranges from -3.73 to 2.80 (excess kurtosis 3.3). ddG = 0 maps to 0.1629;
a prediction below that value counts as "binder" for the sign accuracy. A constant
prediction at the mean has MSE 1.000 on the whole dataset.

Why clip: without it, 14 examples beyond 6 standard deviations would each weigh more than
36 times an average example in the squared error. Why only at 1% and 99%: the registration
says "standardised over the whole dataset", and this is the smallest change that removes
the extreme tail; the shape of the bulk is left as it is. This is a departure from the
letter of the registration (which did not mention clipping) and is the only one.

### Conflict, as registered

For each pair of tasks k < l: the absolute difference of the two tasks' mean ddG, in units
of the overall standard deviation (1106.6, raw ddG, as registered), within each group of
similar inputs (same antigen and same seed antibody) that both tasks contain, averaged over
those groups; over the whole tasks when the pair shares no group. A stream's conflict is
the mean over its six pairs. Two details the registration left open, fixed here: groups are
weighted by the smaller of their two example counts (the unweighted mean is given beside
it); and the same measure is also given on the training target (clipped and standardised).

| stream | conflict (registered) | expected with no shift | excess | on the training target | pairs sharing groups | unweighted | same measure on the binary label |
|---|---|---|---|---|---|---|---|
| `rounds` | 0.528 | 0.351 | 0.177 | 0.551 | 6 of 6 (2,354 group pairs) | 0.574 | 0.168 |
| `aglen` | 0.061 | 0.022 | 0.039 | 0.055 | 0 | 0.061 | 0.042 |
| `target` | 0.083 | 0.022 | 0.061 | 0.070 | 0 | 0.083 | 0.068 |
| `agrate` | 0.387 | 0.022 | 0.366 | 0.413 | 0 | 0.387 | 0.343 |
| `seed` (added after A7) | 0.116 | 0.022 | 0.094 | 0.116 | 0 | 0.116 | 0.060 |

"Expected with no shift" is the same measure after shuffling which of the two tasks each
example belongs to (within each shared group for `rounds`, over the two tasks otherwise;
200 shuffles). "Excess" is the measured value minus that.

| stream | task means of ddG / SD | binder rates |
|---|---|---|
| `rounds` | -0.09 -0.25 0.05 -0.17 | 0.49 0.59 0.39 0.53 |
| `aglen` | -0.24 -0.13 -0.12 -0.12 | 0.52 0.51 0.58 0.50 |
| `target` | -0.06 -0.22 -0.14 -0.15 | 0.62 0.50 0.52 0.49 |
| `agrate` | 0.19 -0.04 -0.24 -0.52 | 0.22 0.43 0.59 0.86 |
| `seed` | -0.24 -0.07 -0.06 -0.23 | 0.53 0.55 0.45 0.57 |

**What this already says about the registered prediction.** The prediction had two parts.

1. "`agrate` has by far the largest conflict." This is false for the measure as registered:
   `rounds` has the largest conflict (0.528), `agrate` is second (0.387). The reason is in
   the definition. `rounds` is the only stream whose tasks share groups, so only there is
   the difference taken within groups, and a group holds 11 examples on average: the
   absolute difference of two means of a handful of heavy-tailed values is large even when
   nothing shifts (0.351 expected with no shift). I did not foresee this when I wrote the
   definition. Beyond that floor, `rounds` still has a real within-group shift (excess
   0.177), larger than that of `aglen`, `target` and `seed` and about half that of `agrate`.
2. "The rank order of the four streams by forgetting equals that by conflict." With the
   measured values the registered order is `rounds` > `agrate` > `target` > `aglen`. That
   is the order the runs are tested against; it is not changed after the fact.

Declared now, as a second reading and not a replacement: the order by excess over the
no-shift floor is `agrate` > `rounds` > `target` > `aglen` (it differs from the registered
order only in the top two). Both orders will be reported against the forgetting. Four
points, so either agreement would be a weak result (a random order matches a given one
with probability 1/24).

`seed` (not part of the registered test): conflict 0.116, between `target` and `agrate`
and close to the three small ones. If forgetting follows conflict, `seed` should forget
little in regression; with the binary label it forgot 9.8 points, the most of any stream
that does not use the labels.

### Runs to be made

`ERM`, `Finetune`, `ER`, `PDCL_RS` on `rounds`, `aglen`, `target`, `agrate` and `seed`;
seeds 0 to 9; 4,000 steps (1,000 per task); memory 200; one output, MSE on the target
above; ε = 1.1 × training loss; everything else as in the classification runs.
Forgetting: for each task but the last, its validation MSE at the end of training minus
its lowest validation MSE at the end of a phase (its own or a later one), averaged over
those tasks (positive = forgot). The same on sign accuracy, with the sign turned round,
for comparison with the classification runs.
