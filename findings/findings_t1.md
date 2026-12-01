# T1. How many tasks? `seed:random` cut into T = 2, 4, 8 and 16

Design registered in `findings.md`, section 0k, before any run. Ten seeds (0-9),
1,000 steps per task, so a stream of T tasks trains for T x 1,000 steps. All
differences are paired by seed and "real" means beyond two standard errors.

The stream `seed:random:T` deals whole seed antibodies to T tasks at random. The
random order of the 943 seed antibodies is fixed by seed 0 and is the *same* for
every T; only the cuts move, to the task sizes that the `seed` grouping has with T
tasks. The assignment never depends on the run seed. `seed:random:4` reproduces
`seed:random` exactly (asserted).

## 1. Stream properties, before any run

10,606 examples and 943 seed antibodies in every case; overall binder rate 0.524.
No seed antibody is shared between tasks (asserted).

| T | task sizes (min-max) | binder rate (min-max) | swing | seed antibodies per task (min-max) |
|---|---|---|---|---|
| 2 | 5294-5312 | 0.522-0.526 | 0.004 | 471-472 |
| 4 | 2634-2678 | 0.507-0.537 | 0.029 | 232-239 |
| 8 | 1298-1342 | 0.493-0.545 | 0.051 | 112-126 |
| 16 | 638-689 | 0.480-0.564 | 0.085 | 51-67 |

Per task in full:

| T | task sizes | binder rates |
|---|---|---|
| 2 | 5312, 5294 | .522, .526 |
| 4 | 2634, 2678, 2639, 2655 | .537, .508, .528, .523 |
| 8 | 1336, 1298, 1336, 1342, 1316, 1323, 1328, 1327 | .529, .545, .522, .493, .512, .544, .512, .534 |
| 16 | 647, 689, 660, 638, 669, 667, 656, 686, 653, 663, 666, 657, 651, 677, 670, 657 | .564, .496, .546, .544, .480, .564, .486, .500, .545, .480, .556, .533, .489, .535, .551, .518 |

Seed antibodies per task: T = 2: 472, 471; T = 4: 237, 235, 232, 239; T = 8: 121,
116, 118, 117, 112, 120, 113, 126; T = 16: 67, 54, 53, 63, 61, 57, 57, 60, 58, 54,
61, 59, 51, 62, 67, 59.

The tasks stay of nearly equal size at every T (the largest is 8% above the
smallest at T = 16, because whole antibodies cannot be cut). The binder-rate swing
grows with T purely as sampling noise: it is 0.004 at T = 2 and 0.085 at T = 16,
about what dealing a 0.524-rate population into 660-example groups gives. So a
longer stream here is a longer stream, not a more skewed one; nothing in the label
balance is engineered to change with T.

## 2. Code changes for T != 4

* `domainbed/streams.py`: `seed:random:T` added (T >= 2); `seed:random` is the
  T = 4 case and is produced by the same code path.
* `domainbed/scripts/train_batched.py`: the only place that assumed four tasks was
  the default of the `envs` field of a sweep spec (the held-out task of the
  leave-one-task-out runs), which was the literal `[0, 1, 2, 3]`; it is now
  `range(n_tasks)`. Every T1 run passes `envs: [-1]` (the whole stream), so this
  fix changes no T1 number; it only stops a leave-one-task-out sweep on a stream
  with T != 4 asking for tasks that do not exist (T < 4) or skipping tasks
  (T > 4). Everything else was already written for a general number of tasks: the
  number of tasks comes from the stream (`len(streams.task_order(...)[1])`), the
  memory partition `partition_sizes` divides the buffer over the `t` tasks seen so
  far whatever `t` is, the dual variables are a `[runs, tasks]` tensor, and the
  per-phase length is `n_steps // n_tasks`.
* `domainbed/scripts/stream_analysis.py` needed no change: it reads the number of
  tasks off the `env<k>_out_acc` keys of the records.

## 3. How each registered prediction is read

Fixed in the docstring of `domainbed/scripts/t1_analysis.py` and committed before
any T1 result was read. In short, with every difference paired by seed and "real"
meaning beyond two standard errors:

* **(a)** held iff forgetting of fine-tuning at T = 16 minus at T = 2 is positive
  and real; monotonicity in T is reported but does not by itself decide.
* **(b)** held iff g(16) - g(2) is positive and real, where
  g(T) = final accuracy of joint ERM minus fine-tuning.
* **(c)** held iff *both* r(16) - r(2) is negative and real *and* r(16) is negative
  and real, where r(T) = final accuracy of ER at memory 200 minus fine-tuning.
* **(d)** held iff *both* no cell of PDCL minus fine-tuning (four T x two memories)
  is negative and real, *and* (PDCL - ER) at T = 16 minus at T = 2 is positive and
  real at both memories.
* **(e)** held iff PDCL at the default alpha minus PDCL at alpha 0, at memory 200,
  is positive and real at T = 8 or at T = 16. A real difference the other way is
  reported as plainly as a win.

## 4. Results

320 runs (4 values of T x 8 arms x 10 seeds), all finished. Numbers recomputed by
`domainbed/scripts/t1_analysis.py`; the full tables are `results/t1_tables.md` and
the per-run rows `results/t1_runs.csv`. T = 4 reproduces S3 as it must: fine-tuning
forgets 14.7 points and ends 4.9 below joint training.

### Final accuracy and forgetting of every arm

Mean +- standard error over ten seeds, in percent.

| T | arm | memory | final accuracy | forgetting | learned accuracy |
|---|---|---|---|---|---|
| 2 | joint ERM | - | 69.41 ± 0.38 | -0.91 ± 0.39 | 68.96 ± 0.44 |
| 2 | fine-tuning | - | 67.21 ± 0.34 | 10.89 ± 0.52 | 72.66 ± 0.30 |
| 2 | ER | 200 | 67.45 ± 0.38 | 7.01 ± 0.71 | 70.95 ± 0.40 |
| 2 | PDCL (alpha 0.5) | 200 | 67.74 ± 0.33 | 9.44 ± 0.59 | 72.47 ± 0.29 |
| 2 | PDCL (alpha 0) | 200 | 67.81 ± 0.31 | 9.46 ± 0.55 | 72.54 ± 0.30 |
| 2 | ER | 1000 | 69.12 ± 0.30 | 3.11 ± 0.36 | 70.67 ± 0.29 |
| 2 | PDCL (alpha 0.5) | 1000 | 68.50 ± 0.38 | 7.71 ± 0.73 | 72.36 ± 0.24 |
| 2 | PDCL (alpha 0) | 1000 | 68.49 ± 0.41 | 7.71 ± 0.69 | 72.35 ± 0.24 |
| 4 | joint ERM | - | 69.54 ± 0.23 | 0.44 ± 0.31 | 69.36 ± 0.42 |
| 4 | fine-tuning | - | 64.67 ± 0.40 | 14.73 ± 0.50 | 75.72 ± 0.32 |
| 4 | ER | 200 | 65.71 ± 0.35 | 10.43 ± 0.56 | 73.53 ± 0.20 |
| 4 | PDCL (alpha 0.5) | 200 | 65.31 ± 0.34 | 13.63 ± 0.48 | 75.53 ± 0.29 |
| 4 | PDCL (alpha 0) | 200 | 65.36 ± 0.38 | 13.48 ± 0.58 | 75.47 ± 0.27 |
| 4 | ER | 1000 | 67.41 ± 0.32 | 6.48 ± 0.51 | 72.26 ± 0.38 |
| 4 | PDCL (alpha 0.5) | 1000 | 66.65 ± 0.31 | 10.80 ± 0.58 | 74.75 ± 0.31 |
| 4 | PDCL (alpha 0) | 1000 | 66.52 ± 0.32 | 11.04 ± 0.56 | 74.80 ± 0.35 |
| 8 | joint ERM | - | 68.26 ± 0.34 | 1.87 ± 0.11 | 68.89 ± 0.46 |
| 8 | fine-tuning | - | 63.20 ± 0.48 | 16.82 ± 0.54 | 77.90 ± 0.26 |
| 8 | ER | 200 | 64.32 ± 0.37 | 12.28 ± 0.43 | 75.02 ± 0.35 |
| 8 | PDCL (alpha 0.5) | 200 | 64.33 ± 0.40 | 15.11 ± 0.46 | 77.52 ± 0.35 |
| 8 | PDCL (alpha 0) | 200 | 64.27 ± 0.53 | 15.06 ± 0.54 | 77.42 ± 0.39 |
| 8 | ER | 1000 | 65.90 ± 0.40 | 8.54 ± 0.36 | 73.13 ± 0.31 |
| 8 | PDCL (alpha 0.5) | 1000 | 65.75 ± 0.58 | 12.56 ± 0.63 | 76.66 ± 0.40 |
| 8 | PDCL (alpha 0) | 1000 | 65.44 ± 0.42 | 13.10 ± 0.58 | 76.86 ± 0.35 |
| 16 | joint ERM | - | 67.80 ± 0.28 | 2.24 ± 0.16 | 68.44 ± 0.25 |
| 16 | fine-tuning | - | 62.45 ± 0.36 | 17.83 ± 0.48 | 79.03 ± 0.26 |
| 16 | ER | 200 | 63.48 ± 0.45 | 14.66 ± 0.58 | 76.86 ± 0.32 |
| 16 | PDCL (alpha 0.5) | 200 | 62.80 ± 0.34 | 16.64 ± 0.42 | 78.13 ± 0.16 |
| 16 | PDCL (alpha 0) | 200 | 63.23 ± 0.25 | 16.32 ± 0.39 | 78.30 ± 0.19 |
| 16 | ER | 1000 | 65.60 ± 0.23 | 9.76 ± 0.28 | 73.79 ± 0.27 |
| 16 | PDCL (alpha 0.5) | 1000 | 64.66 ± 0.37 | 12.61 ± 0.37 | 76.12 ± 0.31 |
| 16 | PDCL (alpha 0) | 1000 | 64.82 ± 0.36 | 12.46 ± 0.51 | 76.18 ± 0.33 |

A longer stream is harder in every way that matters. Fine-tuning's final accuracy
falls from 67.2 at T = 2 to 62.5 at T = 16 while its forgetting rises from 10.9 to
17.8; its *learned* accuracy rises the other way, from 72.7 to 79.0, because a task
of 660 examples is easy to fit. Joint training also loses a little (69.4 to 67.8):
with T tasks it draws a batch per task, so at T = 16 each step sees 512 examples
and the longer schedule overfits slightly.

### The registered differences, in final accuracy (paired by seed, `*` = real)

| memory | difference | T = 2 | T = 4 | T = 8 | T = 16 |
|---|---|---|---|---|---|
| - | joint - fine-tuning | +2.20 ± 0.35 * | +4.88 ± 0.85 * | +5.06 ± 0.52 * | +5.35 ± 0.99 * |
| 200 | ER - fine-tuning | +0.24 ± 0.91 | +1.04 ± 1.00 * | +1.12 ± 0.62 * | +1.03 ± 1.00 * |
| 200 | PDCL - fine-tuning | +0.54 ± 0.36 * | +0.64 ± 0.45 * | +1.12 ± 0.57 * | +0.35 ± 0.91 |
| 200 | PDCL - ER | +0.29 ± 0.66 | -0.41 ± 0.61 | +0.00 ± 0.64 | -0.68 ± 0.73 |
| 200 | PDCL(alpha .5) - PDCL(alpha 0) | -0.07 ± 0.14 | -0.05 ± 0.33 | +0.06 ± 0.75 | -0.43 ± 0.73 |
| 1000 | ER - fine-tuning | +1.91 ± 0.80 * | +2.74 ± 1.01 * | +2.70 ± 0.85 * | +3.16 ± 1.02 * |
| 1000 | PDCL - fine-tuning | +1.29 ± 0.34 * | +1.98 ± 0.52 * | +2.55 ± 0.94 * | +2.21 ± 0.79 * |
| 1000 | PDCL - ER | -0.62 ± 0.82 | -0.76 ± 0.87 | -0.15 ± 0.57 | -0.95 ± 0.79 * |
| 1000 | PDCL(alpha .5) - PDCL(alpha 0) | +0.01 ± 0.24 | +0.13 ± 0.39 | +0.31 ± 0.79 | -0.16 ± 0.86 |

The same differences in forgetting (negative = forgets less):

| memory | difference | T = 2 | T = 4 | T = 8 | T = 16 |
|---|---|---|---|---|---|
| 200 | ER - fine-tuning | -3.89 ± 1.58 * | -4.30 ± 1.12 * | -4.54 ± 0.44 * | -3.17 ± 1.13 * |
| 200 | PDCL - fine-tuning | -1.45 ± 0.70 * | -1.11 ± 0.54 * | -1.71 ± 0.60 * | -1.19 ± 1.24 |
| 200 | PDCL - ER | +2.44 ± 1.14 * | +3.20 ± 0.77 * | +2.83 ± 0.58 * | +1.98 ± 0.98 * |
| 200 | PDCL(alpha .5) - PDCL(alpha 0) | -0.02 ± 0.24 | +0.14 ± 0.46 | +0.05 ± 0.76 | +0.32 ± 1.07 |
| 1000 | ER - fine-tuning | -7.79 ± 1.09 * | -8.25 ± 1.54 * | -8.28 ± 1.07 * | -8.07 ± 1.22 * |
| 1000 | PDCL - fine-tuning | -3.18 ± 0.86 * | -3.93 ± 1.02 * | -4.25 ± 1.06 * | -5.23 ± 0.77 * |
| 1000 | PDCL - ER | +4.60 ± 1.36 * | +4.32 ± 1.39 * | +4.03 ± 1.01 * | +2.84 ± 0.98 * |
| 1000 | PDCL(alpha .5) - PDCL(alpha 0) | +0.00 ± 0.50 | -0.24 ± 0.42 | -0.53 ± 0.91 | +0.15 ± 1.21 |

Joint minus fine-tuning grows, from 2.2 at T = 2 to 5.3 at T = 16, and nearly all
of that growth happens between T = 2 and T = 4. Both memory methods beat
fine-tuning at every T, by about 1 point at memory 200 and 2 to 3 points at memory
1,000, and neither gap widens with T. PDCL is never above ER in final accuracy at
any T, and at T = 16 with memory 1,000 it is 0.95 below it, real. In forgetting the
two part company exactly as in the rest of the study: ER forgets 3 to 8 points less
than fine-tuning, PDCL 1 to 5 points less, so PDCL forgets 2 to 4.6 points *more*
than ER at every T and memory, and it pays for that with a higher learned accuracy
- PDCL hardly touches the current task, ER does. The one place the longer stream
changes this picture is at memory 1,000, where PDCL's retention advantage over
fine-tuning does grow with T (3.2 to 5.2 points of forgetting), but it still does
not convert into accuracy.

### PDCL's dual variables, the loss on stored examples, and the validation loss

Last step, averaged over the earlier tasks.

| T | memory | arm | dual | epsilon | loss on stored | validation loss | stored - validation | largest dual's share (uniform) | stored per task |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 200 | ER | 0.000 | 0.546 | 0.145 | 0.690 | -0.545 | - | 200 |
| 2 | 200 | PDCL a0.5 | 0.083 | 0.546 | 0.537 | 0.671 | -0.134 | 1.000 (1.000) | 200 |
| 2 | 200 | PDCL a0 | 0.085 | 0.546 | 0.537 | 0.672 | -0.135 | 1.000 (1.000) | 200 |
| 2 | 1000 | ER | 0.000 | 0.546 | 0.382 | 0.575 | -0.193 | - | 1000 |
| 2 | 1000 | PDCL a0.5 | 0.286 | 0.546 | 0.550 | 0.617 | -0.067 | 1.000 (1.000) | 1000 |
| 2 | 1000 | PDCL a0 | 0.291 | 0.546 | 0.550 | 0.618 | -0.068 | 1.000 (1.000) | 1000 |
| 4 | 200 | ER | 0.000 | 0.444 | 0.018 | 0.939 | -0.922 | - | 67 |
| 4 | 200 | PDCL a0.5 | 0.020 | 0.443 | 0.435 | 0.778 | -0.343 | 0.609 (0.333) | 67 |
| 4 | 200 | PDCL a0 | 0.021 | 0.443 | 0.433 | 0.775 | -0.342 | 0.528 (0.333) | 67 |
| 4 | 1000 | ER | 0.000 | 0.475 | 0.086 | 0.784 | -0.698 | - | 333 |
| 4 | 1000 | PDCL a0.5 | 0.078 | 0.451 | 0.435 | 0.694 | -0.259 | 0.424 (0.333) | 333 |
| 4 | 1000 | PDCL a0 | 0.078 | 0.451 | 0.433 | 0.694 | -0.261 | 0.403 (0.333) | 333 |
| 8 | 200 | ER | 0.000 | 0.210 | 0.002 | 1.414 | -1.411 | - | 29 |
| 8 | 200 | PDCL a0.5 | 0.006 | 0.241 | 0.229 | 1.123 | -0.894 | 0.404 (0.143) | 29 |
| 8 | 200 | PDCL a0 | 0.005 | 0.240 | 0.241 | 1.122 | -0.881 | 0.408 (0.143) | 29 |
| 8 | 1000 | ER | 0.000 | 0.240 | 0.009 | 1.309 | -1.301 | - | 143 |
| 8 | 1000 | PDCL a0.5 | 0.025 | 0.239 | 0.229 | 0.994 | -0.766 | 0.433 (0.143) | 143 |
| 8 | 1000 | PDCL a0 | 0.016 | 0.239 | 0.238 | 1.006 | -0.769 | 0.287 (0.143) | 143 |
| 16 | 200 | ER | 0.000 | 0.062 | 0.000 | 2.029 | -2.028 | - | 13 |
| 16 | 200 | PDCL a0.5 | 0.012 | 0.072 | 0.041 | 1.777 | -1.736 | 0.695 (0.067) | 13 |
| 16 | 200 | PDCL a0 | 0.003 | 0.072 | 0.062 | 1.646 | -1.584 | 0.539 (0.067) | 13 |
| 16 | 1000 | ER | 0.000 | 0.066 | 0.001 | 1.929 | -1.928 | - | 67 |
| 16 | 1000 | PDCL a0.5 | 0.057 | 0.070 | 0.063 | 1.649 | -1.586 | 0.295 (0.067) | 67 |
| 16 | 1000 | PDCL a0 | 0.035 | 0.069 | 0.059 | 1.542 | -1.483 | 0.366 (0.067) | 67 |

This is the clearest statement of the memorisation picture in the whole study, and
it gets worse, not better, with T. The constraint level epsilon is 1.1 times the
loss the model reached on the task's own phase, so it tracks how easily the current
task is fitted: it falls from 0.55 at T = 2 to 0.07 at T = 16, because a
660-example task is fitted almost perfectly. The loss on the stored examples falls
with it, to 0.04 at T = 16 with memory 200 - thirteen examples per task,
memorised. The validation loss of the same tasks goes the other way, from 0.67 to
1.78. So the gap "loss on stored minus validation loss" widens from -0.13 at T = 2
to -1.74 at T = 16: what PDCL measures its constraints on is, at T = 16, some forty
times cheaper than what it would like to control. The duals stay near zero
throughout (0.003 to 0.29) because the constraints are satisfied as measured, and
the dual updates PDCL does make are therefore tiny. The allocation is not uniform -
the largest dual takes 0.30 to 0.70 of the mass against a uniform 0.07 at T = 16,
so the mechanism is alive and lopsided - but it is allocating a memory on the
strength of a signal that is nearly all memorisation, which is why moving alpha
changes nothing.

### The registered predictions

**(a) HELD.** Fine-tuning's forgetting grows with T: 10.89, 14.73, 16.82, 17.83 at
T = 2, 4, 8, 16; T = 16 minus T = 2 is +6.94 ± 1.56, real, and monotone in T.

**(b) HELD.** Joint minus fine-tuning grows with T: +2.20, +4.88, +5.06, +5.35;
T = 16 minus T = 2 is +3.15 ± 0.89, real. (Nearly all the growth is between T = 2
and T = 4; from T = 4 to T = 16 the gap moves 0.5 points.)

**(c) FAILED,** in both parts, and in the wrong direction. ER minus fine-tuning at
memory 200 is +0.24, +1.04, +1.12, +1.03 at T = 2, 4, 8, 16. It does not fall as T
grows (the slope is +0.79 ± 1.26, not real, and positive) and it is not negative at
T = 16 (+1.03 ± 1.00, real and positive). A memory of 200 split sixteen ways,
thirteen examples per task, still buys ER a point of final accuracy over
fine-tuning and 3.2 points of retention. Spreading the memory thin does not make
replay harmful here, contrary to what R1 and A5 suggested.

**(d) FAILED,** on its second part; its first part held. PDCL minus fine-tuning is
nowhere below zero: it is positive and real in seven of the eight cells and
positive but not real in the eighth (T = 16, memory 200, +0.35 ± 0.91). So PDCL's
restraint survives a sixteen-task stream, as in every other setting of this study.
But PDCL minus ER does not rise with T - it *falls*: at memory 200 the slope from
T = 2 to T = 16 is -0.97 ± 0.96, real and negative, and at memory 1,000 it is
-0.33 ± 1.21, not real but also negative. PDCL is further behind replay on a long
stream, not closer.

**(e) FAILED.** PDCL with the default alpha minus PDCL with alpha 0, at memory 200:
-0.07 ± 0.14 at T = 2, -0.05 ± 0.33 at T = 4, +0.06 ± 0.75 at T = 8, -0.43 ± 0.73
at T = 16. Neither T = 8 nor T = 16 is real, and neither is T = 2 or T = 4; at
memory 1,000 the four cells are +0.01, +0.13, +0.31, -0.16, also none real. No cell
is real in the other direction either. Allocation by dual variables is a null at
every stream length we tried, two to sixteen tasks, at both memory sizes, in final
accuracy and in forgetting (sixteen cells, none real). This was the prediction that
would have given PDCL's third claim a setting where it works; it did not.

### Does a longer stream give PDCL's idea a setting where it works?

No, and the reason is visible in the numbers rather than inferred. A longer stream
does deliver the harder problem it promised: fine-tuning forgets 6.9 points more at
sixteen tasks than at two and ends 5.3 below joint training, and the memory must be
divided over fifteen earlier tasks rather than three, so there is far more for an
allocation rule to decide. PDCL's restraint survives that - it is never below
fine-tuning in any of the eight cells - but it does not convert, and its deficit
against plain replay grows rather than shrinks (-0.97 ± 0.96 at memory 200 from
T = 2 to T = 16, real). Its memory allocation is a flat null in all sixteen cells.
The mechanism by which the longer stream defeats the idea is the one this study has
met before, only sharper: the constraint level is tied to the loss reached on the
current task, and cutting the data into smaller tasks makes each task easier to fit
(learned accuracy rises from 72.7 to 79.0), so epsilon shrinks from 0.55 to 0.07
and the loss on the thirteen stored examples per task shrinks with it to 0.04,
while the validation loss of those same tasks climbs to 1.78. The constraints PDCL
solves are therefore nearly vacuous, the duals stay near zero, and allocating a
memory in proportion to them allocates it in proportion to noise - more tasks only
give that noise more degrees of freedom. A longer stream is not the setting that
rescues PDCL's third claim; on this data the claim is a null at two, four, eight
and sixteen tasks alike, and the setting that would rescue it would have to fix
what the constraints are measured on, not how many of them there are.
