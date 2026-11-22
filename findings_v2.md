# V2. H4 with the paper's sample-level rule

Branch `claude/pdcl-v2-h4-paper-rule-ae9992`. Design: `findings.md`, section 0e, V2,
followed without change. 440 runs under `outputs/v2` (spec `results/v2_sweeps.json`, raw
logs in `results/runs_v2.tar.xz`), ten seeds per setting, 4,000 steps (1,000 per task),
GPU 6, one process. Every number below is written by
`python -m domainbed.scripts.v2_analysis` from the raw runs into `results/v2_tables.md`
and `results/v2_runs.csv`. "a ± b" is mean ± standard error over seeds, differences are
paired by seed, and a difference is called real only above two standard errors.

**Assumption in every V2 number:** a new task's examples are first stored uniformly at
random. The paper does not specify this step.

## Answer

**The registered prediction fails, on its second clause.** Selection by the duals of
stored examples is a null in 13 of 16 cells (the first clause, at least 12, holds), but
in one cell it is worse than random by more than 1 point: PDCL, `aglen`, memory 200,
−2.17 ± 0.22. Of the other two real cells one is a loss (PDCL, `aglen`, memory 50,
−0.68 ± 0.31) and one a gain (PDCL, `agrate`, memory 50, +0.45 ± 0.19).

The fixed rule removes almost all of the harm of the old H4 variant (1.6 to 15.7 points
lost there, 0 to 2.2 here), but it does not help anywhere by more than half a point, and
14 of the 16 differences are negative. Averaged over a method's eight cells (not
registered) the loss is small and real: PDCL −0.52 ± 0.14, ER −0.25 ± 0.10.

PDCL-S (selection plus per-example weights, no prediction): against PDCL with random
selection, 5 nulls, 1 gain (`agrate` 50, +0.83 ± 0.31) and 2 losses (`aglen` 50 and 200,
−1.42 ± 0.53 and −2.08 ± 0.31). It lowers forgetting on `skew:0.9` and `agrate` without
a real gain in final accuracy in three of those four cells.

## The paper, read again

Section 4 and Appendix A.10 of arXiv 2310.00154 (PDF fetched 2026-11-22), plus
Algorithm 1 and Section 3.2. The three listed differences of the H4 variant are
**confirmed**:

(a) A.10: "The per-sample upper bound ε(x, y) ... is set 10 % larger than ε_k."
(b) Problem (S_t) constrains only the buffer partitions B_k(t), k < t, and (FB) draws
from "the vector of dual variables associated to the samples in the k-th partition of
the memory buffer". Nothing gives a current-task example a dual or says how the examples
of a new task enter the buffer.
(c) Section 4.1 speaks of "the sample-wise version of Algorithm 1", so the primal step
uses the sample-wise Lagrangian: each stored example's loss is weighted by its own dual.

Three further points the paper leaves open, none listed before, each fixed here by a
stated choice:

1. *Normalisation of the sample-wise Lagrangian.* Not written out. Used here: for each
   earlier task, the mean over the replayed examples of λ(x, y) · (loss − ε(x, y)),
   which equals the task-level term when all duals of the task are equal.
2. *"Initialize λ" (Algorithm 1, line 4) stands inside the loop over tasks*, while
   Section 4.1 says the duals "accumulate ... over the entire learning procedure". The
   registered rule is used: a dual starts at 0 when its example is stored and is never
   reset. For the first cut of a task both readings give the same dual.
3. *The task-level duals under PDCL-S.* The buffer partition (PB) needs one dual per
   task; the paper does not say what it is in the sample-wise version. Here the
   task-level duals keep their usual update and set the partition, but do not weight
   the loss.

## What was implemented

`train_batched.py`, all off by default. The old `selection: "dual"` and the default
runs are bit-identical before and after the change (checked on 8 runs with the same
output paths, every logged number equal).

- `selection: "dual_stored"` (*selection only*). One dual per stored example, 0 when
  stored; each time the example is in a replay batch,
  λ ← [λ + η_d (loss − 1.1 ε_k)]₊ with η_d = `dual_lr` (0.01) and ε_k the task's level
  of this repo. A new task's examples: uniform at random from the pool of 1,000, as in
  the random arm. When an earlier task's share is cut down: draw without replacement
  with probability λ / ‖λ‖₁ among the task's stored examples; if fewer have a positive
  dual than there are places, the rest is filled at random from the others (ours).
  Replay loss weighted as before (task-level duals for PDCL, 1 for ER).
- `sample_weights: true` in addition (*PDCL-S*, PDCL only): the replay term is that of
  point 1 above.

Sanity check before the sweep (2 seeds, 500 steps per task, `agrate` and `skew:0.9`):
0 to 94% of a task's stored examples had a positive dual at a cut, the kept examples
had a higher share of positive duals than the stored ones, and their loss was 0.0 to
0.2 above that of the stored ones (against +0.7 to +1.4 in H4).

## Registered prediction and its outcome

Prediction: "selection only is a null in at least 12 of 16 cells and nowhere worse than
random by more than 1 point." Outcome: **fails** (13 nulls; one cell at −2.17).

| stream | memory | method | random | selection only | selection − random, final acc. | selection − random, forgetting |
|---|---|---|---|---|---|---|
| `skew:0.9` | 50 | PDCL | 59.68 ± 0.62 | 59.44 ± 0.48 | −0.24 ± 0.36 | +0.18 ± 0.48 |
| `skew:0.9` | 50 | ER | 61.51 ± 0.61 | 61.37 ± 0.57 | −0.14 ± 0.16 | +0.37 ± 0.26 |
| `skew:0.9` | 200 | PDCL | 61.42 ± 0.54 | 61.43 ± 0.48 | +0.01 ± 0.33 | −0.22 ± 0.57 |
| `skew:0.9` | 200 | ER | 62.77 ± 0.41 | 62.50 ± 0.31 | −0.27 ± 0.29 | +0.05 ± 0.63 |
| `agrate` | 50 | PDCL | 55.92 ± 0.40 | 56.37 ± 0.41 | **+0.45 ± 0.19** | **−0.66 ± 0.20** |
| `agrate` | 50 | ER | 61.10 ± 0.47 | 61.00 ± 0.55 | −0.10 ± 0.20 | −0.18 ± 0.31 |
| `agrate` | 200 | PDCL | 59.43 ± 0.45 | 58.48 ± 0.53 | −0.95 ± 0.57 | +1.29 ± 0.81 |
| `agrate` | 200 | ER | 64.27 ± 0.40 | 63.89 ± 0.35 | −0.38 ± 0.41 | +0.24 ± 0.58 |
| `aglen` | 50 | PDCL | 67.70 ± 0.33 | 67.02 ± 0.41 | **−0.68 ± 0.31** | **+0.96 ± 0.40** |
| `aglen` | 50 | ER | 64.15 ± 0.29 | 64.11 ± 0.37 | −0.04 ± 0.17 | −0.23 ± 0.23 |
| `aglen` | 200 | PDCL | 68.28 ± 0.34 | 66.11 ± 0.37 | **−2.17 ± 0.22** | **+2.71 ± 0.41** |
| `aglen` | 200 | ER | 65.74 ± 0.46 | 65.21 ± 0.39 | −0.53 ± 0.34 | +0.24 ± 0.45 |
| `rounds` | 50 | PDCL | 66.66 ± 0.49 | 66.60 ± 0.62 | −0.06 ± 0.24 | −0.07 ± 0.36 |
| `rounds` | 50 | ER | 66.63 ± 0.48 | 66.42 ± 0.42 | −0.20 ± 0.32 | +0.33 ± 0.39 |
| `rounds` | 200 | PDCL | 66.82 ± 0.51 | 66.32 ± 0.44 | −0.50 ± 0.30 | +0.43 ± 0.40 |
| `rounds` | 200 | ER | 66.82 ± 0.48 | 66.45 ± 0.44 | −0.37 ± 0.24 | +0.63 ± 0.46 |

(Table 1 of `results/v2_tables.md`.) Final accuracy: 13 nulls, 1 gain, 2 losses.
Forgetting: 13 nulls, 2 cells with more, 1 with less, the same three cells. Accuracy at
the end of each task's own phase does not move (within 0.35 points everywhere).

All eight ER cells are nulls, but that null says little: ER memorises what it replays
(loss of stored examples 0.01 to 0.10 at a cut), so only 0 to 21% of its stored examples
have a positive dual and the draw is close to random. The rule is only really exercised
with PDCL, where 37 to 48% have a positive dual, and there it gives 5 nulls, 1 gain and
2 losses.

## PDCL-S

| stream | memory | PDCL random | selection only | PDCL-S | PDCL-S − random, final acc. | forgetting | PDCL-S − selection only, final acc. | forgetting |
|---|---|---|---|---|---|---|---|---|
| `skew:0.9` | 50 | 59.68 ± 0.62 | 59.44 ± 0.48 | 60.11 ± 0.53 | +0.43 ± 0.32 | **−1.59 ± 0.32** | **+0.67 ± 0.26** | **−1.77 ± 0.41** |
| `skew:0.9` | 200 | 61.42 ± 0.54 | 61.43 ± 0.48 | 61.92 ± 0.68 | +0.50 ± 0.45 | **−2.94 ± 0.68** | +0.49 ± 0.42 | **−2.72 ± 0.56** |
| `agrate` | 50 | 55.92 ± 0.40 | 56.37 ± 0.41 | 56.75 ± 0.43 | **+0.83 ± 0.31** | **−0.99 ± 0.38** | +0.38 ± 0.34 | −0.34 ± 0.41 |
| `agrate` | 200 | 59.43 ± 0.45 | 58.48 ± 0.53 | 60.01 ± 0.64 | +0.58 ± 0.44 | −1.01 ± 0.56 | **+1.53 ± 0.38** | **−2.29 ± 0.56** |
| `aglen` | 50 | 67.70 ± 0.33 | 67.02 ± 0.41 | 66.28 ± 0.61 | **−1.42 ± 0.53** | **+1.80 ± 0.68** | −0.74 ± 0.63 | +0.84 ± 0.73 |
| `aglen` | 200 | 68.28 ± 0.34 | 66.11 ± 0.37 | 66.20 ± 0.39 | **−2.08 ± 0.31** | **+2.51 ± 0.35** | +0.08 ± 0.30 | −0.19 ± 0.42 |
| `rounds` | 50 | 66.66 ± 0.49 | 66.60 ± 0.62 | 66.78 ± 0.59 | +0.12 ± 0.20 | −0.37 ± 0.55 | +0.17 ± 0.27 | −0.30 ± 0.48 |
| `rounds` | 200 | 66.82 ± 0.51 | 66.32 ± 0.44 | 66.79 ± 0.50 | −0.03 ± 0.31 | −0.60 ± 0.53 | +0.47 ± 0.33 | −1.03 ± 0.58 |

(Table 2.) Against random selection: 5 nulls, 1 gain, 2 losses. Against selection only:
6 nulls, 2 gains, 0 losses. PDCL-S stays below ER with random selection on `skew:0.9`
and `agrate` (60.1 and 61.9 against 61.5 and 62.8; 56.8 and 60.0 against 61.1 and 64.3;
table 3), and on `aglen` it is below fine-tuning by 1.7 and 1.8 points, where PDCL with
random selection equals fine-tuning.

## What the duals select

First cut of a task (its stored examples are still a uniform sample, so "stored" is
what a random cut keeps in expectation), selection-only arm, mean over cells:

| method | stored with dual > 0 | misclassified, stored | misclassified, kept |
|---|---|---|---|
| PDCL, `skew:0.9` | 48% | 6–7% | 7–9% |
| PDCL, `agrate`, `aglen`, `rounds` | 37–43% | 22–29% | 38–55% |
| ER, memory 50 | 0–1% | 0% | 0% |
| ER, memory 200 | 4–21% | 0.4–1.7% | 0.8–3.4% |

(Table 4, which also has loss, class balance and the second cut.) As in H4, a positive
dual marks an example whose loss stays above the level, and under PDCL on the three
hard streams that is mostly an example the model gets wrong: the kept set has 1.5 to 2
times the misclassified share of the stored set. The class balance barely moves, except
on `skew:0.9`, where the minority class falls from about 10% to 6–8% of the kept
examples (to 2–5% under PDCL-S). Under PDCL-S the stored examples are fitted better
(0–18% misclassified at the first cut), so fewer wrong examples are kept.

## Against the old H4 variant

The H4 variant lost 1.6 to 15.7 points in 16 of 16 cells; the fixed rule loses 0 to 2.2
and is a null in 13 (table 5; the rerun random arms agree with H4's within 0.4 points).
The difference is what the memory is made of: in H4 the first choice was made from
current-task duals and 46 to 89% of what was stored was misclassified; here the first
choice is random and the dual draw only thins it, so at most 55% of the kept examples
are misclassified (PDCL) and almost none for ER. This supports the suspicion written in
`findings_h4.md` that the harm came from difference (b), the invented duals of
current-task examples, though (a) and (b) were changed together and were not separated.
What remains is the same effect at a tenth of the size and with the same sign: where the
duals do select (PDCL, hard streams), they prefer examples the model cannot fit, and
the cell where this costs most is again `aglen` with memory 200.

## Limits

- The random first choice is our assumption, as are the three choices listed under
  "The paper, read again" and the random fill.
- (a) and (b) were changed together; which one removes the H4 harm was not tested.
- For PDCL the selection also moves the task-level duals and with them the partition
  (e.g. `agrate` 200: 33/100/67 stored per task against 47/86/67 with random
  selection), so "selection only" is not only a change of which examples are kept.
- The memory can hold the same example twice (the pool samples the minibatch stream);
  the two copies share one dual.
- One training length, one `dual_lr`, one ε scale; ten seeds; four streams.
- The ER nulls are nulls of a rule that hardly acts.

## Five-line summary

1. The three differences between H4 and the paper are confirmed; three more open points (Lagrangian normalisation, dual re-initialisation per task, task duals under PDCL-S) were fixed by stated choices.
2. Registered prediction **fails**: 13 of 16 nulls (clause one holds), but PDCL on `aglen` with memory 200 loses 2.17 ± 0.22 points, more than the 1 point allowed.
3. The fixed rule removes nearly all of H4's harm (0–2.2 points lost instead of 1.6–15.7) but never helps by more than 0.45; pooled, it is slightly worse than random (PDCL −0.52 ± 0.14, ER −0.25 ± 0.10).
4. PDCL-S against random selection: 5 nulls, 1 gain (`agrate` 50, +0.83), 2 losses (`aglen`, −1.4 and −2.1); it stays below ER on `skew:0.9` and `agrate`.
5. The duals still pick examples the model gets wrong (38–55% of kept against 22–29% of stored, PDCL on the hard streams); for ER they are almost all zero, so its nulls say little.
