"""Task streams: ways to group the examples of the dataset into tasks.

The benchmark's stream is 'rounds' (the four design rounds). Every other stream
regroups the same 10,606 examples, so that the cost of retaining an earlier
task can be varied while data, model and methods stay fixed.

    rounds            the four design rounds, in order
    rounds:3210       the design rounds in another order
    skew:Q[:T]        T (default 4) equal tasks; a fraction Q of the binders goes
                      to the even tasks and 1-Q to the odd ones (non-binders the
                      other way round). Q=0.5 is a random split; Q -> 1 makes the
                      binder rate alternate between high and low.
    drift:D           four equal tasks; the binder rate rises in equal steps from
                      task to task, by D in total (gradual drift)
    aglen             antigens sorted by length, cut into four groups (no antigen
                      shared between tasks; binder rates stay close)
    target            HIV-1, then the SARS-CoV-2 antigens in three groups by length
    agrate            antigens sorted by their binder rate, cut into four groups
                      (no antigen shared, and the binder rate rises task by task;
                      uses the labels, so a stress test rather than a natural stream)
    seed              whole seed antibodies (heavy and light seed chain) in four groups
                      of about equal numbers of examples; seeds ordered by the first
                      design round they appear in, ties by name (no seed antibody
                      shared between tasks; labels not used)
    seed:rev          the tasks of 'seed' in the reverse order (S3)
    seed:random       whole seed antibodies dealt to four tasks at random (fixed
                      assignment seed 0), with the task sizes of 'seed': the seed
                      antibodies are put in a random order and the list is cut
                      where the running count of examples passes the cumulative
                      task sizes of 'seed' (S3; labels not used)
    seed:random:T     'seed:random' with T tasks instead of four (T1). The random
                      order of the seed antibodies is the same for every T (seed 0);
                      only the cuts move, to the task sizes 'seed' has with T tasks.
                      T = 4 is exactly 'seed:random'.
    rehearse:R        'seed:random' with a fraction R of every seed antibody's designs
                      moved to uniformly random tasks (M2). Fixed seed 0: every seed
                      antibody has a fixed random order of its designs and a fixed
                      uniform number u; with n designs the first floor(R n + u) in
                      that order are moved (R n rounded at random), each to a fixed
                      task drawn uniformly from the four (its own included). So the
                      designs moved at a smaller R are a subset of those moved at a
                      larger R and go to the same tasks; R=0 is 'seed:random' and
                      R=1 is a random split by example (labels not used)
    family            whole antigen families in four groups of about equal numbers of
                      examples; families ordered by the first design round they appear
                      in, ties by name (no family, so no antigen, shared between tasks;
                      labels not used). The metadata has no family column ('target' has
                      two values), so a family is a set of antigens linked by sequence:
                      see antigen_families.
    hetero            four equal tasks with binder shares that make tasks 0 and 2
                      costly to retain and task 1 free (see task_ids)
    active            a simulated active-learning campaign: round 0 is a random
                      quarter; each later round is the quarter of the remaining
                      pool that a model trained on the rounds so far scores highest
                      for binding; the last round is the remainder. The grouping
                      is read from active_stream.txt, written once by
                      scripts/p2_build_stream.py (labels train the scoring model
                      but never group examples).

The grouping never depends on the run's seed; a seed still fixes the
train/validation split inside each task, the initialization and the batches.
"""

import contextlib
import io
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed import datasets


@lru_cache(None)
def frame(data_dir):
    """All examples in the row order of the token cache (round by round)."""
    with contextlib.redirect_stdout(io.StringIO()):
        ds = datasets.AbRosetta(data_dir)
    return pd.concat([env.df for env in ds], ignore_index=True)


def split_by_shares(labels, pos_shares, neg_shares, seed=0):
    """Deal binders and non-binders to tasks in the given shares."""
    rng = np.random.RandomState(seed)
    task = np.zeros(len(labels), dtype=int)
    for value, shares in ((True, pos_shares), (False, neg_shares)):
        rows = rng.permutation(np.flatnonzero(labels == value))
        cuts = (np.cumsum(shares)[:-1] * len(rows)).round().astype(int)
        for k, part in enumerate(np.split(rows, cuts)):
            task[part] = k
    return task


def antigen_families(antigens, k=4, threshold=0.3):
    """Families of antigens by sequence, as {antigen: name of its family}.

    Two antigens are linked when the 4-mers they share are at least 30% of the
    distinct 4-mers of the shorter one (fragments and variants of one protein);
    a family is a connected group of linked antigens, named by the alphabetically
    first of its sequences. Unrelated antigens share almost no 4-mers, so the
    families change little with k (3 to 5) and the threshold (0.2 to 0.5).
    """
    antigens = sorted(antigens)
    kmers = [{a[i:i + k] for i in range(len(a) - k + 1)} for a in antigens]
    root = list(range(len(antigens)))                    # union-find; the root is the smallest index
    def find(i):
        while root[i] != i:
            i = root[i]
        return i
    for i in range(len(antigens)):
        for j in range(i):
            if len(kmers[i] & kmers[j]) >= threshold * min(len(kmers[i]), len(kmers[j])):
                a, b = sorted((find(i), find(j)))
                root[b] = a
    return {a: antigens[find(i)] for i, a in enumerate(antigens)}


def seed_antibody(df):
    """The seed antibody of each example: its heavy and its light seed chain."""
    return df['fv_heavy_aho_seed'] + '|' + df['fv_light_aho_seed']


def group_tasks(group, env, tasks=4):
    """Whole groups dealt to tasks of about equal numbers of examples.

    Groups are ordered by the first design round they appear in (ties by name)
    and the ordered list is cut where the running count of examples passes each
    quarter (a group goes to the task its middle example falls in).
    """
    first = env.groupby(group.values).min()
    counts = group.value_counts()
    order = sorted(counts.index, key=lambda g: (first[g], g))
    mid = counts[order].cumsum() - counts[order] / 2
    task = np.minimum(tasks - 1, (tasks * mid / len(group)).astype(int))
    return group.map(task).values


def task_ids(data_dir, stream):
    df = frame(data_dir)
    labels = df['is_binder'].values.astype(bool)
    name, *args = stream.split(':')
    if name == 'rounds':
        rounds = np.unique(df['env'].values, return_inverse=True)[1]
        order = [int(c) for c in args[0]] if args else sorted(set(rounds))
        return np.argsort(order)[rounds]
    if name == 'active':
        text = (Path(__file__).parent / 'active_stream.txt').read_text().strip()
        assert len(text) == len(df), (len(text), len(df))
        return np.array([int(c) for c in text])
    if name == 'skew':
        q, T = float(args[0]), int(args[1]) if len(args) > 1 else 4
        pos = np.array([q if k % 2 == 0 else 1 - q for k in range(T)])
        return split_by_shares(labels, pos / pos.sum(), pos[::-1] / pos.sum() if T % 2 == 0
                               else (1 - pos) / (1 - pos).sum())
    if name == 'drift':
        # Four equal tasks whose binder rate rises in equal steps; D is the
        # rate of the last task minus that of the first.
        rate = labels.mean() + float(args[0]) * (np.arange(4) - 1.5) / 3
        return split_by_shares(labels, rate / rate.sum(), (1 - rate) / (1 - rate).sum())
    if name == 'hetero':
        # Binder shares of the four tasks: task 1 is a random quarter of the
        # data; tasks 0 and 2 are rich in binders and task 3 is poor in them.
        return split_by_shares(labels, (.35, .25, .35, .05), (.15, .25, .15, .45))
    if name == 'seed':
        group = seed_antibody(df)
        if args == ['rev']:
            task = group_tasks(group, df['env'])
            return task.max() - task
        if args and args[0] == 'random':
            T = int(args[1]) if len(args) > 1 else 4
            assert len(args) <= 2 and T >= 2, stream
            task = group_tasks(group, df['env'], tasks=T)    # the task sizes of 'seed' with T tasks
            counts = group.value_counts()
            # One random order of the seed antibodies, fixed by seed 0 and the same
            # for every T; the list is cut where the running count of examples passes
            # the cumulative task sizes of 'seed'.
            order = np.random.RandomState(0).permutation(sorted(counts.index))
            mid = counts[order].cumsum() - counts[order] / 2
            sizes = np.bincount(task, minlength=T)
            assert len(sizes) == T and sizes.min() > 0, (stream, sizes)
            cuts = np.cumsum(sizes)[:-1]
            return group.map(pd.Series(np.searchsorted(cuts, mid.values, side='right'), index=order)).values
        assert not args, stream
        return group_tasks(group, df['env'])
    if name == 'rehearse':
        r = float(args[0])
        assert 0 <= r <= 1 and len(args) == 1, stream
        base = task_ids(data_dir, 'seed:random')
        group = seed_antibody(df)
        names = sorted(group.unique())
        rng = np.random.RandomState(0)
        rng.permutation(len(names))                          # the draws 'seed:random' made; continue after them
        u = pd.Series(rng.random_sample(len(names)), index=names)
        key, dest = rng.random_sample(len(df)), rng.randint(0, base.max() + 1, len(df))
        rank = pd.Series(key).groupby(group.values).rank(method='first').values - 1   # order of a design within its antibody
        size = group.map(group.value_counts()).values
        moved = rank < np.floor(r * size + group.map(u).values)
        return np.where(moved, dest, base)
    if name == 'family':
        return group_tasks(df['ag'].map(antigen_families(df['ag'].unique())), df['env'])
    if name in ('target', 'aglen', 'agrate'):
        # Whole antigens are kept together, so no antigen (and no seed antibody)
        # is shared between tasks. Antigens are ordered by a property and cut
        # into groups of equal numbers of examples.
        ag = df['ag']
        if name == 'agrate':
            key = df.groupby('ag')['is_binder'].mean()       # the antigen's binder rate
        else:
            key = pd.Series({a: len(a) for a in ag.unique()})  # the antigen's length
        pool = df if name != 'target' else df[df['target'] != 'HIV1']
        groups = 4 if name != 'target' else 3
        counts = pool['ag'].value_counts()
        order = sorted(counts.index, key=lambda a: (key[a], a))
        mid = counts[order].cumsum() - counts[order] / 2
        group = np.minimum(groups - 1, (groups * mid / len(pool)).astype(int))
        task = np.zeros(len(df), dtype=int)                  # HIV-1 is task 0 of 'target'
        task[pool.index] = pool['ag'].map(group).values + (name == 'target')
        return task
    raise ValueError(f"unknown stream {stream!r}")


@lru_cache(None)
def task_order(data_dir, stream):
    """(row order that sorts the examples by task, task sizes)."""
    task = task_ids(data_dir, stream)
    return np.argsort(task, kind='stable'), np.bincount(task).tolist()
