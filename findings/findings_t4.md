# T4. Is it how PDCL spreads its weight across tasks?

Branch `pdcl-t4-ladder`. Design: `findings.md`, section 0n (commit 04c6cb8), followed
without change. 130 runs under `outputs/t4` (spec `results/t4_sweeps.json`, split into
`results/t4_sweeps_gpu0.json` (memory 1,000, 60 runs) and `results/t4_sweeps_gpu1.json`
(fine-tuning and memory 200, 70 runs); raw runs and logs in `results/runs_t4.tar.xz`).
Trainer `domainbed/scripts/train_batched.py`, GPUs 0 and 1, one process per GPU, every
replay arm of a GPU trained together in one batch (`--max_models 64`). Every number
below is written by `python -m domainbed.scripts.t4_analysis outputs/t4
results/t4_runs.csv results/t4_tables.md`; full tables in `results/t4_tables.md`,
per-run rows in `results/t4_runs.csv`. How each prediction is read was fixed in the
docstring of `domainbed/scripts/t4_analysis.py` and committed (ac0ecef) before any T4
run finished.

**Every `±` is two standard errors**; `*` marks a difference beyond two standard
errors ("real"). All differences are paired by seed.

Arms (stream `seed:random:16`, 1,000 steps per task, seeds 0-9, `envs: [-1]`):
fine-tuning; ER(1); R0 = ER at weight c_M; R1 = PDCL, `dual_lr` 0, `dual_init` c_M
(duals frozen and equal); R2 = PDCL, `dual_init` c_M (warm start); R3 = PDCL default;
R3a = PDCL, `alpha` 0. c_200 = 0.0104, c_1000 = 0.0645.

## Answer

**(b) failed, so by the registration's own clause the recency skew is not shown to be
the cause of PDCL's long-stream deficit, and the deficit is still unexplained after
four accounts. More basically, at memory 1,000 T4 has no deficit to explain:
ER(1) - PDCL = +0.29 ± 0.54, where T3 had +0.73 ± 0.63 for the same configuration.**
Freezing the duals at c_1000 on every task does what the account says it should do to
the early tasks (forgetting on tasks 0-7 falls by 1.34 ± 1.24, just beyond two SE), but
final accuracy does not move (R1 - R3 = +0.44 ± 0.56). The partition (c) and the
starting value (d) are nulls, as predicted. The implementation check (a) failed at
memory 200.

| | prediction | verdict | numbers |
|---|---|---|---|
| (a) | R1 - R0 within 2 SE at both memories | **FAILED** | m200: -0.66 ± 0.48 *; m1000: +0.18 ± 0.46 |
| (b) | R1 - R3 positive and real at m1000, and R1 forgets tasks 0-7 less than R3 by > 2 SE | **FAILED** | R1 - R3 = +0.44 ± 0.56 (not real); forgetting 0-7: -1.34 ± 1.24 * (this clause holds) |
| (c) | R3a - R3 within 2 SE at both memories | **HELD** | m200: +0.47 ± 0.70; m1000: -0.31 ± 0.44 |
| (d) | R2 - R3 within 2 SE at both memories; R2's mean final dual on tasks 0-7 < 0.01 at m1000 | **HELD** | m200: +0.53 ± 0.78; m1000: -0.46 ± 0.92; R2 dual 0-7 = 0.0015 ± 0.0003 (R3: 0.0033 ± 0.0018) |
| (e) | (R1 - R3) / (ER(1) - R3) >= 0.5 at m1000 | **FAILED** | ER(1) - R3 = +0.29 ± 0.54: no deficit to close (R1 - R3 = +0.44 ± 0.56) |

## What the runs show

* **The skew is there, and a warm start does not remove it.** Default PDCL's final
  duals at memory 1,000 are 0.0005-0.013 on tasks 0-7 and 0.14-0.27 on tasks 10-13; a
  warm start at 0.0645 decays to the same shape (tasks 0-7: 0.0015; tasks 10-14:
  0.11-0.23). At memory 200 the pattern is the same on a smaller scale.
* **Removing the skew helps the early tasks, not final accuracy.** At m1000, R1 (all
  duals 0.0645) forgets tasks 0-7 by 15.2 against R3's 16.6 (-1.34 ± 1.24 *), but
  overall forgetting differs by -0.38 ± 0.69 and final accuracy by +0.44 ± 0.56. At
  m200, R1 - R3 is +0.81 ± 0.83 in final accuracy and -0.83 ± 1.22 in forgetting on
  tasks 0-7: in the predicted direction, not real.
* **Nothing reaches ER(1) on forgetting.** Every arm at weight c_M or with free duals
  forgets more than ER(1) (m1000: +1.98 to +2.82, all real) and gains it back in
  learned accuracy (ER(1) 74.0 against 76.0-76.4), so final accuracies end level: at
  m1000 no arm differs from ER(1) beyond two SE (R0 -0.03 ± 0.36, R1 +0.15 ± 0.49,
  R2 -0.75 ± 0.76, R3 -0.29 ± 0.54, R3a -0.60 ± 0.63). At m200 only R3 is below ER(1)
  (-0.81 ± 0.47 *); R1 is level (-0.00 ± 0.94) and R0 is above it (+0.66 ± 0.60 *).
* **Gain over fine-tuning** (final accuracy, all real). m200: ER(1) +1.56 ± 0.56,
  R0 +2.22 ± 0.66, R1 +1.56 ± 0.96, R2 +1.28 ± 0.85, R3 +0.75 ± 0.62, R3a +1.22 ± 0.79.
  m1000: ER(1) +3.30 ± 0.86, R0 +3.27 ± 0.80, R1 +3.45 ± 0.98, R2 +2.55 ± 0.75,
  R3 +3.01 ± 0.64, R3a +2.70 ± 0.51.
* **At memory 200 weak uniform replay (R0) is the best arm**: R0 - R3 = +1.47 ± 0.67 *,
  R0 - ER(1) = +0.66 ± 0.60 *. R1, which should equal R0, lies between R0 and R3.

## Departures and caveats

1. **The implementation check failed at memory 200 (R1 - R0 = -0.66 ± 0.48).** R1 and
   R0 have the same objective and, as checked, the same memory: every per-task buffer
   size of R1 equals R0's at the last step, at both memories, on every seed; R1's
   logged duals are exactly c_M on every earlier task throughout (smoke and real runs);
   their memory losses (0.028 vs 0.030) and validation losses (1.573 vs 1.562) match.
   The remaining known source of difference is GPU non-determinism: in a smoke test two
   ER runs with identical configuration and seed in the same batch diverged at the
   fifth decimal of the loss within two tasks and ended at different accuracies. So
   identical arms differ by run-to-run noise that seed pairing does not remove, and
   pairing by seed overstates how alike they should be. I read the failure as this, not
   as a bug, but that reading was not registered and the verdict stays FAILED.
2. **Memory partition rounding (transient).** PDCL computes its partition as
   floor(|B| (alpha lambda_k / sum + (1 - alpha) / t)); with equal duals this is
   uniform up to float rounding, and in a smoke run at memory 1,000 some tasks held 199
   where ER held 200 at an intermediate boundary, the newest task taking the remainder.
   At the end of the real runs every per-task buffer of R1 equals R0's.
3. **The deficit itself did not reproduce at memory 1,000.** R3 and ER(1) re-run T3's
   arms with the same configuration and seeds. At m1000 R3 ends at 65.10 here against
   64.75 in T3, ER(1) at 65.39 against 65.48; ER(1) - PDCL is +0.29 ± 0.54 here against
   T3's +0.73 ± 0.63 (2.3 SE there, close to the line). At m200 it is +0.81 ± 0.47 *
   here against T3's +0.45 ± 0.75. The run-to-run noise in (1) is the likely reason the
   two experiments disagree. (e) is read as "no deficit to close", as registered.
4. The memory-1,000 process logged one CUDA allocator OOM warning near its end (the
   allocator retried after freeing its cache and the run continued). nvidia-smi showed
   5-9 GB per GPU during training. All 130 runs wrote 65 records and a `done` marker.
5. Nothing else departed from the registration: arms, tags, seeds, steps, stream and
   memory sizes are as registered, and the hparams are exactly those listed.

## Five-line summary

1. T4 tested whether PDCL's deficit on a 16-task stream comes from its duals decaying
   to zero on early tasks (recency skew); (b) failed, so the deficit has no account.
2. Freezing every dual at PDCL's own mean (R1) cuts forgetting on tasks 0-7 by
   1.34 ± 1.24 at memory 1,000 but leaves final accuracy unchanged (+0.44 ± 0.56).
3. The memory partition (alpha 0: -0.31 ± 0.44 at m1000) and the duals' starting value
   (warm start: -0.46 ± 0.92) are nulls, as predicted; warm duals decay to 0.0015 on
   tasks 0-7.
4. The implementation check failed at memory 200 (R1 - R0 = -0.66 ± 0.48) although the
   two arms have identical objective, memory and logged weights; GPU non-determinism
   is the likely cause, not registered.
5. At memory 1,000 PDCL's deficit against ER(1) did not reproduce (+0.29 ± 0.54 against
   T3's +0.73 ± 0.63); at memory 200 it did (+0.81 ± 0.47), and there weak uniform ER
   (R0) beats both PDCL (+1.47 ± 0.67) and ER(1) (+0.66 ± 0.60).
