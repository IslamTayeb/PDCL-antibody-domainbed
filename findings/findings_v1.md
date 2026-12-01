# V1. Positive control: our PDCL on the paper's sequential MNIST

Design, prediction and criteria are those registered in `findings.md`, section 0e, item
V1, unchanged. This file was started on 2026-11-22 **before any MNIST run existed**;
sections 1 to 3 were committed first. Results and verdict follow from section 4 on.

## 1. What the paper reports for this benchmark (read before any run)

Source: Elenter et al. 2023, arXiv 2310.00154 (25 pages; main text and Appendix A.10).
Sequential MNIST appears in exactly one result: Figure 3, right panel, "MNIST − |B| = 100
(Online)", a bar chart of mean accuracy over five seeds. The bars carry no error bars
and no numbers, so I measured the bar tops in the PDF's vector drawing against the
axis ticks (rendered at 1200 dpi; reading error about ±0.2 points):

| Method in Figure 3 | Mean accuracy (%) | What it is |
|---|---|---|
| PDCL | 57.8 | dual-weighted replay, memory partitioned by the dual variables |
| PDCL₀ | 52.8 | dual-weighted replay, uniform partition |
| ER Reservoir | 48.8 | replay, one reservoir buffer |
| ER Ring | 46.2 | replay, equal share per class |
| A-GEM | 24.3 | gradient projection |

**The paper reports no forgetting for MNIST.** Figure 6 (accuracy and forgetting) covers
Tiny-ImageNet, OrganA and SpeechCommands only. Fine-tuning is not reported either.

Reference values for criterion (iv), fixed now:

- Our `PDCL_RS` has dual weights and the dual-based partition (`DUAL_WEIGHTS = True`,
  `ADAPTIVE = True`, random selection), so it is the paper's **PDCL: 57.8**. Within 5
  points means 52.8 to 62.8.
- Our `ER` is compared with the paper's standard replay, **ER Reservoir: 48.8**. Within 5
  points means 43.8 to 53.8. (Our memory is an equal share per task, which is closer in
  structure to ER Ring, 46.2; that band, 41.2 to 51.2, is reported as well but is not the
  criterion.)
- Forgetting cannot enter criterion (iv); it is reported for our runs only, with the
  definition of the paper's Figure 6.

## 2. Settings: stated by the paper, taken from Mammoth, or ours

Mammoth was read at commit `d5aa312` (17 Nov 2026): `datasets/seq_mnist.py`,
`backbone/MNISTMLP.py`, `models/er.py`, `utils/best_args.py`.

| Setting | Value used | Source |
|---|---|---|
| Protocol | class-incremental, one head with 10 outputs, online (one pass) | paper, Sec. 5 |
| Tasks | 5 tasks of 2 classes | paper ("split into 2 class tasks"); 5 follows from 10 classes |
| Class order | (0,1), (2,3), (4,5), (6,7), (8,9) | Mammoth `seq-mnist` (not stated in the paper) |
| Model carried over between tasks | yes | paper, Sec. 5 and A.10 |
| Network | MLP 784-100-100-10, ReLU | "three-layer MLP with ReLU" (paper); width 100 from Mammoth `mnistmlp` |
| Initialization | PyTorch default for `nn.Linear` | paper, A.10. Mammoth's MLP uses Xavier with zero bias instead; I follow the paper's sentence |
| Optimizer | Adam, default betas, no weight decay | paper, A.10 (Adam); the rest assumed |
| Primal step | 0.01 | paper, A.10 table |
| Dual step | 0.1 | paper, A.10 table |
| ε | 0.005, fixed, the same for every task | paper, A.10 |
| α | 0.5 | paper, A.10 |
| Memory | 100 examples in total | paper, Figure 3 |
| Primal steps per dual step | 1 | assumed (Algorithm 1 leaves T_p open) |
| Epochs | 1 | Mammoth `seq-mnist` default; the paper says "online" |
| Batch size | **10** (primary) | Mammoth `best_args` for ER on `seq-mnist` (batch 10, replay batch 10, lr 0.01, 1 epoch; its smallest listed buffer is 200). The paper says it uses "the reported hyperparameters for the baselines", and its primal step 0.01 is that entry's learning rate |
| Replay batch | 10 stored examples per earlier task per step | Mammoth `best_args` gives a replay batch of 10; "per earlier task" is how this repo's replay works (see below) |
| Input | pixels scaled to [0, 1], no normalization, no augmentation | Mammoth `seq-mnist` (`ToTensor` only); paper A.10 (no augmentation) |
| Evaluation | MNIST test set, accuracy of each task's two classes among all ten, averaged over the five tasks, after the last step | Mammoth class-incremental accuracy |
| Seeds | 10 (the paper used 5) | registered design |

Mammoth's dataset default, used when no tuned entry is taken, is batch 64 and replay
batch 64. Because the paper does not say which it used, **batch 64 / replay 64 is run as
a secondary arm** with everything else equal. The verdict is taken from the primary arm
(batch 10); the secondary arm is reported next to it whatever it shows.

Things that are this repo's and are deliberately **not** changed (they are what is being
tested), each a possible reason for a gap to the paper:

1. **Replay loss.** Loss = current-task loss + Σ over earlier tasks k of w_k ·
   (loss on a batch from task k's memory − ε_k), with w_k = 1 for `ER` and w_k = λ_k for
   `PDCL_RS`. Mammoth's ER instead draws one batch from the whole buffer and averages it
   with the current batch, so its total replay weight does not grow with the number of
   tasks; ours does (4 at the last task).
2. **Memory.** A reservoir sample (`pool_size` 1,000) of the current task's stream is
   kept during the task; at the end of the task the memory is re-partitioned (equal
   shares for `ER`, the paper's rule (PB) for `PDCL_RS`) and filled at random from the
   reservoir. A task is therefore replayed only after it has ended, as in Algorithm 1.
3. **Dual variables** start at 0, are updated every step by
   λ_k ← [λ_k + η_d (loss on the replayed batch of task k − ε_k)]₊, and are carried over
   from task to task (Algorithm 1, line 4, says "Initialize λ" at each task; ours does
   not reset them).
4. Constraint level: `epsilon_scale = 0` selects the fixed ε = 0.005 (an existing option).

Two things of the trainer had to differ for this benchmark and are not PDCL logic:
each task is shown once, in batches drawn without replacement (the antibody runs draw
with replacement); and since the trainer gives every task the same number of steps, each
task gets ⌊11,263 / batch⌋ steps, 11,263 being the size of the smallest task (digits
4, 5). Larger tasks lose up to 11% of their examples. The validation split is the MNIST
test set rather than a random 20% of the task.

## 3. Criteria (from `findings.md` 0e) and how each is read

- (i) fine-tuning ends near 20%: final accuracy between 15 and 25.
- (ii) ER is more than 20 points above fine-tuning (paired by seed).
- (iii) PDCL_RS is not more than two standard errors below ER (paired by seed).
- (iv) ER within 5 points of 48.8 and PDCL_RS within 5 points of 57.8.
- **Reproduced**: (i) to (iv). **Partly**: (i) and (ii) hold and PDCL_RS is well above
  fine-tuning (more than 5 points and beyond two standard errors) but (iii) or (iv)
  fails. **Not reproduced**: PDCL_RS within 5 points of fine-tuning, or its dual
  variables stay near zero (mean over the checkpoints after a task's phase below 0.01)
  while the constraints are violated (loss on the stored examples above ε).
- Registered prediction: reproduced or partly; PDCL_RS far above fine-tuning; no
  prediction that PDCL_RS beats ER.

Outcomes per run: final average accuracy, forgetting (Figure 6's definition: for each
task but the last, its best accuracy at the end of an earlier phase minus its final
accuracy, averaged), dual variables and the loss on stored examples at every checkpoint.

---

Everything below was written after the runs.

## 4. What was run

Trainer: **`domainbed/scripts/train_batched.py`**, the trainer of every earlier
experiment, with the new stream `seqmnist`. Spec: `results/v1_sweeps.json`. 60 runs
(`Finetune`, `ER`, `PDCL_RS` × 10 seeds × 2 arms) in one process on GPU 5, 41 seconds.
Raw logs: `results/runs_v1.tar.xz`; per-run table `results/v1_runs.csv`; all numbers
below are printed by `python -m domainbed.scripts.v1_analysis outputs/v1
results/v1_runs.csv results/v1_tables.md`.

**Lines of PDCL logic touched: none.** The dual update, the constraint level, the replay
loss and its weights, the reservoir, the partition (`partition_sizes`) and the memory
refill (`end_of_domain`, `select`) are the lines that ran for the antibody experiments.
What was added (commit `a21c4e6`):

- `domainbed/seqmnist.py` (new): data loading, the MLP and its initialization.
- `train_batched.py`, a dozen small hooks, all inactive unless the stream is `seqmnist`:
  the two forward functions dispatch to the MLP; the parameter names, the number of
  tasks, the dataset loader and the initial weights come from the new module; the
  train/test split is MNIST's own; each task's batches are cut from one random order
  (one pass); one extra evaluation after the last step of every task; the number of
  examples is read from the labels instead of the token table.
- Check that the antibody behaviour is unchanged: `Finetune`, `ER`, `PDCL_RS` on
  `skew:0.9`, seeds 0 and 1, 400 steps, with the code before and after the change: all
  1,440 logged values (accuracies, losses, dual variables, memory sizes) are identical.

Two seeds of the primary arm were run once as a smoke test of the code before the full
run (after sections 1 to 3 were committed) and then deleted; nothing was changed in
response to their numbers.

## 5. Results

Primary arm: batch 10, 1,126 steps per task, 5,630 steps, ten seeds. Mean ± standard
error over seeds, accuracy in percent on the MNIST test set.

| Method | Final accuracy | Paper (Figure 3) | Forgetting | Accuracy at the end of own task |
|---|---|---|---|---|
| Finetune | 13.9 ± 1.5 | not reported | 87.2 ± 4.0 | 83.6 ± 4.6 |
| ER | 57.9 ± 1.1 | 48.8 (ER Reservoir), 46.2 (ER Ring) | 49.9 ± 1.3 | 97.8 ± 0.1 |
| PDCL_RS | 60.4 ± 1.9 | 57.8 (PDCL), 52.8 (PDCL₀) | 45.8 ± 2.4 | 97.1 ± 0.3 |

| Paired by seed | Final accuracy | Two standard errors | Reading | Forgetting |
|---|---|---|---|---|
| ER − Finetune | +44.0 ± 1.8 | 3.5 | real | −37.3 ± 4.8 (real) |
| PDCL_RS − Finetune | +46.6 ± 3.0 | 6.1 | real | −41.3 ± 3.1 (real) |
| PDCL_RS − ER | +2.6 ± 2.3 | 4.5 | **null** | −4.1 ± 2.9 (null) |

PDCL_RS is ahead of ER in 7 of 10 seeds (differences from −7.5 to +14.2), not beyond two
standard errors. The paper's gap of PDCL over ER Reservoir is 9.0 points; ours is
2.6 ± 2.3, and the shortfall comes from our ER being 9 points better than the paper's,
not from our PDCL being worse (it is 2.6 points above the paper's).

Final accuracy per task (primary arm):

| Method | Task 0 | Task 1 | Task 2 | Task 3 | Task 4 |
|---|---|---|---|---|---|
| Finetune | 0.0 | 0.0 | 0.0 | 0.0 | 69.2 ± 7.7 |
| ER | 64.2 ± 2.4 | 40.1 ± 2.4 | 37.3 ± 2.2 | 53.3 ± 2.5 | 94.5 ± 0.6 |
| PDCL_RS | 61.9 ± 4.1 | 51.1 ± 2.6 | 38.2 ± 2.5 | 57.7 ± 3.4 | 93.2 ± 0.9 |

Dual variables and constraints of PDCL_RS (primary arm; means over the checkpoints after
each task's phase, ε = 0.005):

| Task | λ mean | λ largest | λ at the end | Loss on stored examples | Share of checkpoints above ε | Loss on replayed batches | Test loss | Stored at the end |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.04 ± 0.86 | 4.90 ± 1.13 | 4.16 ± 1.19 | 0.011 ± 0.003 | 0.16 | 0.014 ± 0.003 | 2.58 ± 0.40 | 19.7 ± 1.4 |
| 1 | 9.60 ± 1.40 | 10.25 ± 1.52 | 9.87 ± 1.48 | 0.027 ± 0.006 | 0.24 | 0.034 ± 0.004 | 5.16 ± 0.48 | 28.1 ± 1.7 |
| 2 | 8.49 ± 1.09 | 9.62 ± 1.24 | 9.39 ± 1.25 | 0.043 ± 0.008 | 0.34 | 0.047 ± 0.006 | 4.59 ± 0.34 | 25.8 ± 1.3 |
| 3 | 7.13 ± 0.80 | 7.50 ± 0.85 | 7.34 ± 0.86 | 0.029 ± 0.007 | 0.47 | 0.070 ± 0.008 | 3.58 ± 0.50 | 26.4 ± 0.2 |

For comparison, ER (weight fixed at 1, memory 25 per task) leaves the loss on its stored
examples at 0.027, 0.108, 0.199 and 0.220 for tasks 0 to 3, above ε at 24%, 59%, 82% and
89% of the checkpoints.

What the dual variables do here, in contrast with the antibody data:

- They are far from zero: 4 to 10, against weight 1 in ER and against values near zero
  in the antibody experiments. The constraint ε = 0.005 is tight, the replayed loss
  exceeds it, and λ climbs until the stored examples are fitted (stored-example loss
  about 0.01 to 0.04, 2.5 to 7.6 times lower than ER's).
- The memory partition follows them: task 1, with the largest λ, ends with 28 of the 100
  slots and task 0, with the smallest, with 20 (per-seed range 15 to 36; always 100 in
  total). ER keeps 25 each.
- The constraints hold on the 20 to 28 stored examples and not on the task: the test
  loss of the earlier tasks is 2.6 to 5.2, about a hundred times the stored-example loss.
  This is the memorization gap of F1 and F2, here at its extreme, and it is why
  PDCL_RS still forgets 46 points.

Fine-tuning is two-valued. In 4 of the 10 seeds the network learns every task (97.6% or
more on each at the end of its phase) and ends at 19.5 to 19.6%: the class-incremental
collapse, every earlier task at exactly 0. In the other 6 seeds training itself breaks at
some task: from then on the network is at chance on the current task's two classes (48
to 52%) and ends at 9.8 to 10.2%. With Adam at step 0.01 and no replay the MLP stops
learning in most seeds; ER and PDCL_RS learn every task in every seed (97% at the end of
the own task). This lowers the fine-tuning mean to 13.9 and is unrelated to PDCL.

Secondary arm: batch 64, replay batch 64, 175 steps per task, 875 steps.

| Method | Final accuracy | Forgetting |
|---|---|---|
| Finetune | 11.8 ± 1.2 | 92.4 ± 1.9 |
| ER | 58.3 ± 1.7 | 48.5 ± 1.1 |
| PDCL_RS | 58.2 ± 1.4 | 44.9 ± 2.3 |

ER − Finetune +46.5 ± 2.2 (real), PDCL_RS − Finetune +46.4 ± 1.4 (real), PDCL_RS − ER
−0.1 ± 2.4 (null). Dual variables 2.8 to 4.3 on average. Same picture: PDCL_RS at the
paper's value, ER nine points above the paper's, no difference between the two.

## 6. Verdict by the registered criteria

Primary arm (the secondary arm gives the same answer on every line):

| Criterion | Result | |
|---|---|---|
| (i) fine-tuning near 20% (15 to 25) | 13.9 ± 1.5 | **fails** by 1.1 points; 19.5 in the seeds where fine-tuning trains, 10 where it does not |
| (ii) ER more than 20 points above fine-tuning | +44.0 ± 1.8 | holds |
| (iii) PDCL_RS not more than two standard errors below ER | +2.6 ± 2.3 | holds |
| (iv) ER within 5 points of 48.8 | 57.9 | **fails**: 9.1 points *above* the paper (11.7 above ER Ring) |
| (iv) PDCL_RS within 5 points of 57.8 | 60.4 | holds (+2.6) |
| PDCL_RS within 5 points of fine-tuning | +46.6 ± 3.0 | no |
| Dual variables near zero while constraints are violated | λ = 4 to 10 | no |

**Verdict: partly reproduced, and our PDCL is not broken.**

- It is not "reproduced": (iv) fails for ER and (i) fails.
- It is not "not reproduced": neither of its two conditions holds, by a wide margin.
  PDCL_RS is 46.6 points above fine-tuning and its dual variables are large.
- It is "partly" with one reservation that I state rather than smooth over: "partly"
  requires (i), and (i) misses the band I fixed in section 3 by 1.1 points. The miss is
  a failure of plain fine-tuning to train at this step size in 6 of 10 seeds, not a
  failure to show the collapse (every earlier task ends at exactly 0 in all 10 seeds).
  Read by the letter, the result therefore sits between the registered cases; read by
  what the criterion was for, it is "partly".
- The registered prediction (reproduced or partly; PDCL_RS far above fine-tuning; no
  claim that it beats ER) held.

What the control does and does not show:

- **Shown:** on the paper's own benchmark, with the paper's ε and step sizes, the PDCL
  code of this repo produces large dual variables, a dual-driven memory partition, and
  the paper's accuracy (60.4 ± 1.9 against 57.8). The near-zero dual variables on the
  antibody data are therefore a property of that data and its constraint levels, not of
  a dead dual update.
- **Not shown:** the paper's advantage of PDCL over replay. Against our ER it is a null
  in both arms (+2.6 ± 2.3 and −0.1 ± 2.4). Our ER is stronger than the paper's by 9
  points. The likely reason, not tested here, is the difference listed in section 2,
  item 1: our ER adds one replay term of weight 1 per earlier task (total weight 4 at
  the last task, 40 replayed examples per step), while Mammoth's ER mixes one batch from
  the whole buffer with the current batch. Our ER is thus already a more heavily
  weighted replay than the baseline the paper compares with. This matches the earlier
  finding that PDCL never beats tuned replay.

## 7. Bug check

The registered design asks for a bug hunt only if the control is not reproduced. It was
not needed; the logs nevertheless answer the four points:

- Dual update, sign and step: λ rises while the replayed loss is above ε and is clipped
  at 0; with η_d = 0.1 it reaches 4 to 10 within a phase. Correct sign, working step.
- ε: the logged constraint level is 0.005 for every task (`epsilon_scale = 0`).
- Replay term: PDCL_RS drives the stored-example loss 2.5 to 7.6 times below ER's,
  which it can only do through λ multiplying the replay term.
- Memory: 100 slots in every run and at every task; equal shares for ER; shares that
  follow λ for PDCL_RS with the floor of rule (PB) respected (smallest share 15 ≥
  100 · 0.5 / 4 = 12.5 at the last refill, with four tasks stored).

No bug found. **No earlier experiment (E1–E3, F1–F3, H1–H4, R1) is affected.**

Two differences from Algorithm 1 that this control cannot rule on, because they made no
visible difference here: our dual variables are carried over between tasks instead of
being re-initialized, and our ER/PDCL replay one batch per earlier task.

## 8. Limits

- Accuracy only: the paper gives no forgetting and no fine-tuning number for MNIST, and
  its bars have no error bars, so "within 5 points" is against bar heights read to ±0.2.
- Batch size, hidden width, replay batch, epochs, class order, one primal step per dual
  step and Adam's defaults are assumptions (section 2). The two batch sizes tried agree.
- Each task is cut to 11,263 examples so that all tasks have the same number of steps.
- ER's 9-point surplus over the paper is explained by a difference in the replay loss
  that I name but did not test (it would need a Mammoth-style ER, which is new code).

## Five-line summary

1. Our PDCL works on the paper's sequential MNIST: PDCL_RS reaches 60.4 ± 1.9% (paper: 57.8), 46.6 ± 3.0 points above fine-tuning, with dual variables of 4 to 10 and a memory partition that follows them.
2. Verdict by the registered criteria: partly reproduced. PDCL_RS matches the paper; ER does not (57.9 against the paper's 48.8, nine points too good), and fine-tuning ends at 13.9% instead of near 20% because it stops training in 6 of 10 seeds.
3. PDCL_RS does not beat our ER: +2.6 ± 2.3 at batch 10 and −0.1 ± 2.4 at batch 64, both nulls; the paper's 9-point advantage is over a weaker replay baseline than ours.
4. No bug was found and no line of PDCL logic was touched (antibody runs are value-for-value identical before and after the change), so none of E1–E3, F1–F3, H1–H4, R1 is affected.
5. The near-zero dual variables on the antibody data are a property of that data and its constraint levels; on MNIST with ε = 0.005 the same code holds the constraints on the stored examples (loss 0.01 to 0.04) while the tasks themselves are still forgotten (test loss 2.6 to 5.2).
