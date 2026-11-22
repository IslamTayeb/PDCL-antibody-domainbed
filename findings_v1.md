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
