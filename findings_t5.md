# T5. Task order and a fixed replay budget on the real rounds

Branch `pdcl-t5-order-budget`. Design registered in `findings.md`, section 0o (commit
5144a12), before any T5 run existed. How each prediction is read was fixed in the
docstring of `domainbed/scripts/t5_analysis.py` and committed (c02f806) while the runs
were training, before any T5 result was read. All numbers below come from
`results/t5_tables.md`, recomputed by

    python -m domainbed.scripts.t5_analysis outputs/t5 results/t5_runs.csv results/t5_tables.md

Specs: `domainbed/scripts/t5_specs.py` -> `results/t5_sweeps.json` (+ per-GPU files).
Per-run table `results/t5_runs.csv`; leave-one-round-out scores per (method,
order-set, seed) `results/t5_loo.csv`. Raw runs and training logs:
`results/runs_t5.tar.xz`. 1,680 runs, all finished. Ten seeds (0-9), differences
paired by seed. **Every `±` is two standard errors**; "real" means |mean| > 2 SE.

## Verdicts

| | prediction | verdict | the numbers |
|---|---|---|---|
| (a) | LOO: PDCL − FT within 2 SE in ≥ 5 of 6 order-sets, \|mean\| ≤ 0.5 in all | **FAILED** | within 2 SE in 4 of 6; \|mean\| ≤ 0.5 in 6 of 6. Real in j3 (+0.30 ± 0.23) and j5 (+0.27 ± 0.21), both in PDCL's favour |
| (b) | LOO: ER below FT (point) in ≥ 5 of 6 order-sets | **HELD** | 6 of 6, and real in all 6 (−1.16 to −1.89) |
| (c) | Whole stream: PDCL − FT never really negative in 24 orders; FT forgetting < 6 in ≥ 20 | **HELD** | really negative in 0 of 24 (range −0.16 to +0.87); FT forgetting < 6 in 24 of 24 (2.45 to 4.10) |
| (d) | 3,000 steps: budget ER below FT; (ER_budget − ER)/(FT − ER) < 0.5 | **HELD** | ER_budget − FT = −2.82 ± 0.96; FT − ER = +1.97 ± 0.84; ER_budget − ER = −0.85 ± 1.39; fraction recovered −0.43 |
| (e) | Budget ER's loss on stored examples at end < 0.1 | **HELD** | 0.073 ± 0.005 at 3,000 steps, 0.0025 ± 0.0003 at 15,000 |

## T5a, order

**Leave-one-round-out (the paper's metric), per order-set.** Score = held-out accuracy
of the checkpoint of lowest validation loss in the final phase, averaged over the four
held-out rounds. Order-set j applies the j-th permutation of (0,1,2) (lexicographic:
012, 021, 102, 120, 201, 210) to the three training rounds in index order; j = 0 is the
paper's order, j = 5 the reverse.

| order-set | Finetune | ER | PDCL | PDCL − FT | ER − FT | PDCL − ER |
|---|---|---|---|---|---|---|
| 0 (paper) | 66.02 ± 0.53 | 64.13 ± 0.84 | 65.89 ± 0.40 | −0.13 ± 0.26 | −1.89 ± 0.95 * | +1.76 ± 0.82 * |
| 1 | 66.30 ± 0.33 | 64.44 ± 0.58 | 66.22 ± 0.30 | −0.09 ± 0.13 | −1.87 ± 0.64 * | +1.78 ± 0.66 * |
| 2 | 65.22 ± 0.54 | 64.06 ± 0.63 | 65.46 ± 0.40 | +0.24 ± 0.34 | −1.16 ± 0.50 * | +1.40 ± 0.54 * |
| 3 | 65.51 ± 0.40 | 64.02 ± 0.49 | 65.81 ± 0.28 | +0.30 ± 0.23 * | −1.49 ± 0.59 * | +1.79 ± 0.48 * |
| 4 | 65.66 ± 0.23 | 64.27 ± 0.51 | 65.91 ± 0.27 | +0.25 ± 0.29 | −1.39 ± 0.50 * | +1.63 ± 0.61 * |
| 5 | 65.59 ± 0.41 | 64.24 ± 0.63 | 65.86 ± 0.41 | +0.27 ± 0.21 * | −1.35 ± 0.69 * | +1.62 ± 0.69 * |

(a) failed by one order-set: PDCL − FT is real in two of six, where at most one was
allowed. Both real cells are positive and no cell exceeds 0.30 in absolute value. So
the failure is not that the paper's tie turns into a loss under another order: under
four of the five non-paper orders PDCL is above fine-tuning by about a quarter of a
point, twice beyond 2 SE. Pooled over the six order-sets (per seed, then over seeds;
not registered): PDCL − FT = +0.14 ± 0.08 (just real), ER − FT = −1.52 ± 0.37, PDCL −
ER = +1.66 ± 0.35. In the paper's order alone PDCL − FT is −0.13 ± 0.26, a null. The
registered consequence applies in a weak form: "PDCL ties fine-tuning on the rounds"
depends slightly on the order. A fair statement is "PDCL is within 0.3 points of
fine-tuning in every order, and a few tenths above it in some". ER's loss against
fine-tuning, by contrast, is real in every order-set ((b)), and PDCL beats ER in every
order-set.

Per held-out round x order (24 cells, description; `results/t5_tables.md`): PDCL − FT
lies between −0.75 and +0.75 everywhere and is real in 5 of 24 cells, all positive.
ER − FT is real-negative in 16 of 24 cells and real-positive in one (held-out 3, order
120: +0.81 ± 0.54). Held-out round 2 is where ER loses most (−1.8 to −3.4 in every
order). Fine-tuning's own score moves by up to 0.8 points between order-sets (j2 − j0 =
−0.80 ± 0.57, not real; no order-set differs from j0 beyond 2 SE).

**Whole stream (24 orders, 4,000 steps, memory 200).** PDCL − FT is never really
negative (range −0.16 to +0.87; real-positive in 10 of 24). Fine-tuning forgets 2.45 to
4.10 points in every order, far below 6. Averaged over the 24 orders: PDCL − FT final
accuracy +0.39 ± 0.11, forgetting −0.47 ± 0.13 (both real); ER − FT final −0.13 ± 0.28
(null); PDCL − ER +0.52 ± 0.31. The rounds forget little in any order. Per-order table
in `results/t5_tables.md`.

## T5b, fixed replay budget

Leave-one-round-out in the paper's order. ER_budget = 16 current examples + 8 per
earlier round (32 per step in the final phase, as fine-tuning). Checked in the code
before launch: `batch_size` sets the current round's batch, `replay_batch` the number of
stored examples drawn per earlier round (train_batched.py, `replay_batch` clamped to
`batch_size`, applied per earlier round through the `valid` mask).

| steps | FT | ER | ER_budget | ER_budget − FT | ER − FT | ER_budget − ER | fraction recovered |
|---|---|---|---|---|---|---|---|
| 3,000 | 66.02 ± 0.53 | 64.04 ± 0.73 | 63.19 ± 0.87 | −2.82 ± 0.96 * | −1.97 ± 0.84 * | −0.85 ± 1.39 | −0.43 |
| 15,000 | 62.84 ± 0.52 | 62.18 ± 0.55 | 62.88 ± 0.52 | +0.04 ± 0.43 | −0.65 ± 0.46 * | +0.70 ± 0.39 * | 1.07 |

At 3,000 steps (the registered length) matching the budget does not help ER: budget ER
is, if anything, further below fine-tuning (the change −0.85 ± 1.39 is a null). ER's
harm at 3,000 steps is not a budget artefact. At 15,000 steps (description, no
registered prediction) it is different: default ER's loss is smaller (−0.65 ± 0.46)
and budget-matched ER recovers all of it (ER_budget − ER +0.70 ± 0.39, real; ER_budget −
FT +0.04 ± 0.43). So at the longer length the remaining harm of ER is accounted for by
the extra examples per step. Every method is lower at 15,000 than at 3,000 steps
(fine-tuning 62.84 against 66.02), as found before for long training.

Stored examples are memorised under either budget ((e)): loss at the end of training
0.073 (3,000) and 0.0025 (15,000) for budget ER, 0.032 and 0.0012 for default ER.
Halving the replay batch slows memorisation but does not prevent it.

## Departures and notes

1. **How the order is imposed.** The registration names streams `rounds:<perm>`. I
   imposed the order with a new hparam `train_order` of `train_batched.py` (phase d
   trains on round train_order[d]) on the stream `rounds`. The sequence of tasks is
   the same. The difference: `rounds:<perm>` keys each task's train/validation split by
   its position, so a round's split would change with the order; with `train_order`
   every round keeps the split it has in the paper's runs for that seed, so the orders
   differ only in their order, and all orders train in one batch (throughput).
   Verified on smoke runs before launch: `test_envs` is the intended held-out round;
   `val_loss_k` equals the validation loss of round train_order[k]; per-phase
   training-loss drops follow the order; `train_order` equal to the index order gave
   bit-identical Finetune results to omitting it. Absent, the hparam leaves every
   earlier run's behaviour unchanged.
2. **Order-set definition** (fixed before results, in the analysis docstring): order-set
   j applies the same permutation pattern to every held-out round's three training
   rounds, j = 0 being the paper's index order.
3. **Memory and checkpoints.** Leave-one-round-out memory is the default 200 (the
   paper's), as on the whole stream. Checkpoint every 100 steps at 3,000 steps (as the
   paper and A2), every 500 at 15,000 (the repo default), every 250 on the whole stream.
   Selection is `paper_assets.pick(..., 'vloss')` (imported, not re-implemented).
4. **T5b at 3,000 steps repeated** the Finetune and ER runs of T5a order-set 0 (same
   configuration). Finetune came out identical; ER differs by +0.08 ± 0.24 (GPU
   non-determinism and batch composition, known from T4); ER − FT −1.89 against −1.97.
5. **(e)** was read at both lengths ("stays"); it holds at each.
6. **(d)'s budget matching is exact only in the final phase**: with batch_size 16 the
   first phase sees 16 examples per step and the second 24, against 32 for
   fine-tuning. This is as registered.
7. **Processes**: two per GPU (GPUs 0 and 1), seeds 0-4 and 5-9; the 15,000-step runs as
   a second concurrent process on each GPU (`logs/t5_gpu{0,1}_long.log`, in the
   archive). Wall time about 55 minutes.

## Five-line summary

- Order does not change the rounds story: fine-tuning forgets 2.5-4.1 points in every
  one of 24 orders, and PDCL is never really below fine-tuning.
- On the paper's metric PDCL − FT stays within ±0.3 in all six order-sets but is a real
  +0.3 in two of them, so (a) failed narrowly, in PDCL's favour.
- ER is below fine-tuning in all six order-sets (real in each), and PDCL above ER.
- At 3,000 steps matching ER's per-step budget to fine-tuning's does not remove its
  loss (−2.82 ± 0.96 against FT); at 15,000 steps it does (+0.04 ± 0.43).
- Stored examples are memorised under either budget (end loss 0.073 or less).
