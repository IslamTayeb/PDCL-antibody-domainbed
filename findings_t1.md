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

Written after the runs; see below.
