"""A4: regression on the continuous label (ddG). All numbers from the data and raw runs.

    python -m domainbed.scripts.a4_analysis            # writes results/a4_tables.md
                                                       # (and results/a4_runs.csv if runs exist)

Part 1 (no runs needed): the ddG column, the standardisation used for training,
and the registered conflict measure of each stream (findings/findings.md, section 0f, A4).
Part 2: per-run metrics of the regression runs under outputs/a4 (or, if that
directory is absent, the archived table results/a4_runs.csv) and the tables.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed import streams

REPO = Path(__file__).resolve().parents[2]
DATA = 'data'
REGISTERED = ['rounds', 'aglen', 'target', 'agrate']
ADDED = ['seed']                                   # added after A7, not part of the registered test
STREAMS = REGISTERED + ADDED
METHODS = ['ERM', 'Finetune', 'ER', 'PDCL_RS']
CLIP = (0.01, 0.99)                                # quantiles ddG is clipped at before standardising
N_PERM = 200


# --------------------------------------------------------------------------
# part 1: the label
# --------------------------------------------------------------------------
def standardise(ddg, clip=CLIP):
    """The regression target: ddG clipped at fixed quantiles of the whole dataset,
    then centred and scaled by the mean and standard deviation of the clipped values.
    Returns (target, constants); constants['zero'] is where ddG = 0 falls."""
    lo, hi = np.quantile(ddg, clip)
    c = np.clip(ddg, lo, hi)
    mean, sd = c.mean(), c.std()
    return (c - mean) / sd, {'lo': float(lo), 'hi': float(hi), 'mean': float(mean),
                             'sd': float(sd), 'zero': float((0 - mean) / sd)}


def pair_conflict(v, group, a, b, weight='min', whole=False):
    """|difference of the two tasks' means of v|: within the groups the tasks share
    (averaged over those groups), or over the whole tasks when they share none.
    a, b: boolean masks of the two tasks; whole=True forces the whole-task difference.
    Returns (conflict, number of shared groups)."""
    if whole:
        return abs(v[a].mean() - v[b].mean()), 0
    ga, gb = pd.Series(v[a]).groupby(group[a]), pd.Series(v[b]).groupby(group[b])
    ma, mb, na, nb = ga.mean(), gb.mean(), ga.size(), gb.size()
    shared = ma.index.intersection(mb.index)
    if len(shared) == 0:
        return abs(v[a].mean() - v[b].mean()), 0
    d = (ma[shared] - mb[shared]).abs()
    w = np.minimum(na[shared], nb[shared]) if weight == 'min' else pd.Series(1.0, index=shared)
    return float((d * w).sum() / w.sum()), len(shared)


def stream_conflict(v, group, task, weight='min', n_perm=0, seed=0):
    """Mean over pairs k < l of pair_conflict. With n_perm > 0 also the value expected
    with no shift at all: task membership shuffled among the examples of the two tasks
    (within each group they share; over both tasks when they share none)."""
    T = task.max() + 1
    rng = np.random.RandomState(seed)
    pairs = []
    for k in range(T):
        for l in range(k + 1, T):
            a, b = task == k, task == l
            c, n = pair_conflict(v, group, a, b, weight)
            null = np.nan
            if n_perm:
                both = np.flatnonzero(a | b)
                vv, gg, tt = v[both], group[both], (task[both] == l)
                codes = pd.factorize(gg)[0]
                by_group = np.argsort(codes, kind='stable')
                draws = []
                for _ in range(n_perm):
                    if n:
                        # shuffle membership within each group: the members of a group
                        # (positions by_group) receive that group's labels in random order
                        order = np.lexsort((rng.rand(len(both)), codes))
                        perm = np.empty(len(both), dtype=bool)
                        perm[by_group] = tt[order]
                    else:
                        perm = rng.permutation(tt)
                    draws.append(pair_conflict(vv, gg, ~perm, perm, weight, whole=not n)[0])
                null = float(np.mean(draws))
            pairs.append({'k': k, 'l': l, 'conflict': c, 'shared_groups': n, 'null': null})
    return pd.DataFrame(pairs)


def data_part(out):
    df = streams.frame(DATA)
    ddg = df['ddG'].values.astype(float)
    binder = df['is_binder'].values.astype(bool)
    z, const = standardise(ddg)
    sd_raw = ddg.std()
    w = out.append
    w('## 1. The label (no runs)\n')
    w(f"Column `ddG`: {len(ddg)} values, none missing, {len(np.unique(ddg))} distinct. "
      f"`is_binder` equals `ddG < 0` on every example: {bool((binder == (ddg < 0)).all())}.\n")
    qs = [0, .001, .01, .05, .25, .5, .75, .95, .99, .999, 1]
    w('| quantile | ' + ' | '.join(f'{q:g}' for q in qs) + ' |')
    w('|' + '---|' * (len(qs) + 1))
    w('| ddG | ' + ' | '.join(f'{x:.1f}' for x in np.quantile(ddg, qs)) + ' |')
    w('| target (clipped, standardised) | ' + ' | '.join(f'{x:.2f}' for x in np.quantile(z, qs)) + ' |\n')
    m, s = ddg.mean(), sd_raw
    zr = (ddg - m) / s
    kurt = lambda x: float(((x - x.mean()) ** 4).mean() / x.var() ** 2 - 3)
    q1, q3 = np.quantile(ddg, [.25, .75])
    w(f"- mean {m:.1f}, standard deviation {s:.1f}, median {np.median(ddg):.2f}, "
      f"interquartile range {q1:.1f} to {q3:.1f}; excess kurtosis {kurt(ddg):.1f}")
    w(f"- exact zeros: {(ddg == 0).mean():.1%}; smallest |ddG| {np.abs(ddg).min():.3f}; "
      f"|ddG| < 1: {(np.abs(ddg) < 1).mean():.1%}, < 10: {(np.abs(ddg) < 10).mean():.1%}, "
      f"< 100: {(np.abs(ddg) < 100).mean():.1%}, > 1000: {(np.abs(ddg) > 1000).mean():.1%}")
    w(f"- outliers: beyond 3 raw standard deviations {int((np.abs(zr) > 3).sum())} examples "
      f"({(np.abs(zr) > 3).mean():.1%}), beyond 5: {int((np.abs(zr) > 5).sum())}, most extreme "
      f"{zr.min():.1f} and {zr.max():.1f}; beyond 1.5 interquartile ranges of the quartiles: "
      f"{((ddg < q1 - 1.5 * (q3 - q1)) | (ddg > q3 + 1.5 * (q3 - q1))).mean():.1%}")
    w(f"- by label: binders (ddG < 0, {binder.mean():.1%}) median {np.median(ddg[binder]):.1f}, "
      f"mean {ddg[binder].mean():.1f}; non-binders median {np.median(ddg[~binder]):.1f}, "
      f"mean {ddg[~binder].mean():.1f}")
    w(f"- repeated values: {pd.Series(ddg).duplicated(keep=False).mean():.1%} of the examples "
      f"share their ddG with another example\n")
    w(f"**Standardisation (fixed before any run).** ddG is clipped at its {CLIP[0]:.0%} and "
      f"{CLIP[1]:.0%} quantiles over the whole dataset ({const['lo']:.1f} and {const['hi']:.1f}), "
      f"then centred and scaled by the mean ({const['mean']:.1f}) and standard deviation "
      f"({const['sd']:.1f}) of the clipped values. The target then ranges from {z.min():.2f} to "
      f"{z.max():.2f} (excess kurtosis {kurt(z):.1f}); ddG = 0 falls at {const['zero']:.4f}, so a "
      f"prediction below that value is read as 'binder' for the sign accuracy. A predictor that "
      f"always outputs the mean has MSE 1.000 on the whole dataset.\n")

    w('### Conflict of each stream\n')
    group = (df['ag'] + '#' + streams.seed_antibody(df)).values
    rows, pair_rows = [], []
    for s in STREAMS:
        task = streams.task_ids(DATA, s)
        r = {'stream': s}
        for name, v, weight in (('raw', ddg / sd_raw, 'min'), ('target', z, 'min'),
                                ('raw_unweighted', ddg / sd_raw, 'equal'),
                                ('binder_rate', binder.astype(float), 'min')):
            p = stream_conflict(v, group, task, weight, N_PERM if name in ('raw', 'target') else 0)
            r[name] = p['conflict'].mean()
            if name in ('raw', 'target'):
                r[name + '_null'] = p['null'].mean()
            if name == 'raw':
                r['pairs_sharing'] = int((p['shared_groups'] > 0).sum())
                r['shared_groups'] = int(p['shared_groups'].sum())
                for _, q in p.iterrows():
                    pair_rows.append({'stream': s, 'pair': f"{int(q.k)}<{int(q.l)}",
                                      'conflict': q.conflict, 'null': q.null,
                                      'shared_groups': int(q.shared_groups)})
        r['task_means'] = ' '.join(f'{x:.2f}' for x in pd.Series(ddg / sd_raw).groupby(task).mean())
        r['task_means_target'] = ' '.join(f'{x:.2f}' for x in pd.Series(z).groupby(task).mean())
        r['binder_rates'] = ' '.join(f'{x:.2f}' for x in pd.Series(binder).groupby(task).mean())
        rows.append(r)
    c = pd.DataFrame(rows)
    w('| stream | conflict (registered: raw ddG / overall SD) | expected with no shift | excess | '
      'conflict on the training target | expected with no shift | pairs sharing groups (of 6) | '
      'unweighted | same measure on the binary label |')
    w('|---|---|---|---|---|---|---|---|---|')
    for _, r in c.iterrows():
        w(f"| {r.stream}{'' if r.stream in REGISTERED else ' (added)'} | {r.raw:.3f} | {r.raw_null:.3f} | "
          f"{r.raw - r.raw_null:.3f} | {r.target:.3f} | {r.target_null:.3f} | {r.pairs_sharing} "
          f"({r.shared_groups} group pairs) | {r.raw_unweighted:.3f} | {r.binder_rate:.3f} |")
    w('')
    w('| stream | task means of ddG / SD | task means of the target | binder rates |')
    w('|---|---|---|---|')
    for _, r in c.iterrows():
        w(f"| {r.stream} | {r.task_means} | {r.task_means_target} | {r.binder_rates} |")
    w('')
    w('Pairs (registered measure): ' + '; '.join(
        f"{s}: " + ', '.join(f"{q.pair} {q.conflict:.2f}" for _, q in g.iterrows())
        for s, g in pd.DataFrame(pair_rows).groupby('stream', sort=False)) + '\n')
    return c.set_index('stream'), const


# --------------------------------------------------------------------------
# part 2: the runs
# --------------------------------------------------------------------------
ROOT = REPO / 'outputs' / 'a4'
ARCHIVE = REPO / 'results' / 'runs_a4.tar.xz'
NAMES = {'ERM': 'Joint (ERM)', 'Finetune': 'Fine-tuning', 'ER': 'ER', 'PDCL_RS': 'PDCL'}


def run_row(recs):
    """Metrics of one regression run (whole stream, four tasks)."""
    last, args = recs[-1], recs[-1]['args']
    n = sum(1 for k in last if k.startswith('env') and k.endswith('_out_mse'))
    steps = np.array([r['step'] for r in recs])
    phase = (steps[-1] + 1) // n
    mse = [np.array([r[f'env{e}_out_mse'] for r in recs]) for e in range(n)]
    acc = [100 * np.array([r[f'env{e}_out_sign_acc'] for r in recs]) for e in range(n)]
    at = lambda series, step: series[np.argmin(np.abs(steps - step))]
    # ends of phases k .. n-2 (the checkpoint nearest to each), as in stream_analysis.py
    f_mse = [mse[k][-1] - min(at(mse[k], l * phase) for l in range(k + 1, n)) for k in range(n - 1)]
    f_acc = [max(at(acc[k], l * phase) for l in range(k + 1, n)) - acc[k][-1] for k in range(n - 1)]
    row = {'stream': args['stream'], 'seed': args['seed'], 'steps': int(steps[-1] + 1),
           'final_mse': float(np.mean([m[-1] for m in mse])),
           'final_sign_acc': float(np.mean([a[-1] for a in acc])),
           'forgetting_mse': float(np.mean(f_mse)), 'forgetting_sign_acc': float(np.mean(f_acc)),
           'learned_mse': float(np.mean([at(mse[k], (k + 1) * phase) for k in range(n - 1)] + [mse[-1][-1]])),
           'learned_sign_acc': float(np.mean([at(acc[k], (k + 1) * phase) for k in range(n - 1)] + [acc[-1][-1]])),
           'train_mse': float(np.mean([last[f'env{e}_in_mse'] for e in range(n)]))}
    for k in range(n):
        row[f'mse_{k}'], row[f'sign_acc_{k}'] = float(mse[k][-1]), float(acc[k][-1])
    for k in range(n - 1):
        row[f'forget_mse_{k}'], row[f'forget_sign_acc_{k}'] = float(f_mse[k]), float(f_acc[k])
        for key in ('dual', 'eps', 'buf', 'mem_loss', 'val_loss', 'replay_loss'):
            if f'{key}_{k}' in last:
                row[f'{key}_{k}'] = last[f'{key}_{k}']
        if f'dual_{k}' in last:
            after = [r[f'dual_{k}'] for r in recs if r['step'] > (k + 1) * phase]
            row[f'dual_mean_{k}'] = float(np.mean(after))
            row[f'dual_max_{k}'] = float(np.max(after))
    return row


def load_runs():
    """One row per run, from outputs/a4 or, if that is absent, from the archive."""
    root, tmp = ROOT, None
    if not root.exists():
        if not ARCHIVE.exists():
            return None
        import tarfile
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        with tarfile.open(ARCHIVE) as tar:
            tar.extractall(tmp.name)
        root = Path(tmp.name) / 'outputs' / 'a4'
    rows = []
    for done in sorted(root.rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        assert recs[-1]['hparams'].get('regression') and recs[-1]['hparams'].get('buffer_size', 200) == 200
        rows.append({'group': d.parent.parent.name, 'method': d.parent.name} | run_row(recs))
    return pd.DataFrame(rows) if rows else None


def pm(v, digits=3, sign=False):
    v = np.asarray(v, dtype=float)
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    return f"{m:{'+' if sign else ''}.{digits}f} ± {se:.{digits}f}"


def diff(a, b, digits=3):
    """Paired difference a - b by seed; bold when beyond two standard errors."""
    d = (a - b).dropna()
    assert len(d) == 10, len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    s = f"{m:+.{digits}f} ± {se:.{digits}f}"
    return f"**{s}**" if abs(m) > 2 * se else s


def runs_part(out, conflict, runs):
    w = out.append
    col = lambda g, m, c, df=runs: df[(df.group == g) & (df.method == m)].set_index('seed')[c].sort_index()
    n_runs = runs.groupby(['group', 'method']).size()
    assert (n_runs == 10).all() and len(n_runs) == len(STREAMS) * len(METHODS), n_runs
    w(f"## 2. The runs\n")
    w(f"{len(runs)} runs: {len(METHODS)} methods, {len(STREAMS)} streams, seeds 0-9, 4,000 steps "
      f"(1,000 per task), memory 200, one output, MSE on the standardised target. Mean ± standard "
      f"error over seeds; differences are paired by seed; **bold** = beyond two standard errors. "
      f"MSE is in units of the target's variance (a constant prediction at the dataset mean has "
      f"MSE 1.000 on the whole dataset). Sign accuracy = share of validation examples whose "
      f"predicted ddG is on the right side of zero, in percent. Forgetting (MSE) = for each task "
      f"but the last, its validation MSE at the end of training minus its lowest validation MSE at "
      f"the end of a phase (its own or a later one, before the last), averaged; positive = forgot. "
      f"Forgetting (sign accuracy) is the same on accuracy, in points, as in the classification runs.\n")

    df = streams.frame(DATA)
    z, _ = standardise(df['ddG'].values.astype(float))
    w('### 2.1 Main table\n')
    w('| Stream | Method | Final validation MSE | Final sign accuracy (%) | Forgetting (MSE) | '
      'Forgetting (sign accuracy, points) | MSE at the end of each task\'s own phase | Final training MSE |')
    w('|---|---|---|---|---|---|---|---|')
    for g in STREAMS:
        for m in METHODS:
            joint = m == 'ERM'
            w(f"| `{g}` | {NAMES[m]} | {pm(col(g, m, 'final_mse'))} | {pm(col(g, m, 'final_sign_acc'), 2)} | "
              f"{'n/a' if joint else pm(col(g, m, 'forgetting_mse'))} | "
              f"{'n/a' if joint else pm(col(g, m, 'forgetting_sign_acc'), 2)} | "
              f"{'n/a' if joint else pm(col(g, m, 'learned_mse'))} | {pm(col(g, m, 'train_mse'))} |")
    w('')
    task = {g: streams.task_ids(DATA, g) for g in STREAMS}
    w('MSE of a constant prediction, averaged over the four tasks (all examples of each task): ' + '; '.join(
        f"`{g}` {np.mean([np.mean(z[task[g] == k] ** 2) for k in range(4)]):.3f} at the dataset mean, "
        f"{np.mean([np.var(z[task[g] == k]) for k in range(4)]):.3f} at each task's own mean"
        for g in STREAMS) + '.\n')

    w('### 2.2 Per task (final validation MSE; forgetting of each earlier task)\n')
    w('| Stream | Method | Task 0 | Task 1 | Task 2 | Task 3 | Forgot task 0 | Forgot task 1 | Forgot task 2 |')
    w('|---|---|---|---|---|---|---|---|---|')
    for g in STREAMS:
        for m in METHODS:
            w(f"| `{g}` | {NAMES[m]} | " + ' | '.join(pm(col(g, m, f'mse_{k}')) for k in range(4)) + ' | '
              + ' | '.join('n/a' if m == 'ERM' else pm(col(g, m, f'forget_mse_{k}')) for k in range(3)) + ' |')
    w('')

    w('### 2.3 Paired differences\n')
    for value, label, digits in (('final_mse', 'Final validation MSE (negative = better)', 3),
                                 ('final_sign_acc', 'Final sign accuracy, points (positive = better)', 2),
                                 ('forgetting_mse', 'Forgetting, MSE (negative = forgets less)', 3),
                                 ('forgetting_sign_acc', 'Forgetting, sign accuracy, points (negative = forgets less)', 2),
                                 ('learned_mse', "MSE at the end of each task's own phase (negative = learns the current task better)", 3)):
        w(f'**{label}**\n')
        w('| Stream | Joint − fine-tuning | ER − fine-tuning | PDCL − fine-tuning | PDCL − ER |')
        w('|---|---|---|---|---|')
        for g in STREAMS:
            c = lambda m: col(g, m, value)
            joint = diff(c('ERM'), c('Finetune'), digits) if value.startswith('final') else 'n/a'
            w(f"| `{g}` | {joint} | {diff(c('ER'), c('Finetune'), digits)} | "
              f"{diff(c('PDCL_RS'), c('Finetune'), digits)} | {diff(c('PDCL_RS'), c('ER'), digits)} |")
        w('')

    w('### 2.4 PDCL: dual variables, constraint levels and stored-example loss\n')
    w('Dual variable of each earlier task: at the last step, its mean over the checkpoints after the '
      "task's phase, and the largest value at any checkpoint (mean over seeds of each). ε = 1.1 × mean "
      'training loss over the last 200 steps of the phase. Stored = MSE on the stored examples of the task '
      'at the last step; validation = MSE on its validation examples.\n')
    w('| Stream | Task | Dual, last step | Dual, mean after the phase | Dual, largest checkpoint | ε | '
      'PDCL stored | PDCL validation | ER stored | ER validation |')
    w('|---|---|---|---|---|---|---|---|---|---|')
    for g in STREAMS:
        for k in range(3):
            p = lambda c, m='PDCL_RS': pm(col(g, m, f'{c}_{k}'))
            w(f"| `{g}` | {k} | {p('dual')} | {p('dual_mean')} | {p('dual_max')} | {p('eps')} | "
              f"{p('mem_loss')} | {p('val_loss')} | {p('mem_loss', 'ER')} | {p('val_loss', 'ER')} |")
    w('')
    share = lambda g, m: np.mean([(col(g, m, f'mem_loss_{k}') < col(g, m, f'eps_{k}')).mean() for k in range(3)])
    w('Share of (seed, earlier task) pairs whose stored-example loss ends below ε (constraint met on the '
      'memory): ' + '; '.join(f"`{g}` PDCL {share(g, 'PDCL_RS'):.0%}, ER {share(g, 'ER'):.0%}" for g in STREAMS) + '.\n')

    # ---- forgetting against conflict -------------------------------------
    w('### 2.5 Forgetting against conflict\n')
    binary = pd.concat([pd.read_csv(REPO / 'results' / 'e1_runs_main.csv'),
                        pd.read_csv(REPO / 'results' / 'a7_runs.csv')])
    binary = binary[(binary.env == -1) & (binary.steps == 4000)]
    bcol = lambda g, m, c: col(g, m, c, binary)
    f = {g: col(g, 'Finetune', 'forgetting_mse') for g in STREAMS}
    w('| Stream | Conflict (registered) | Excess over no shift | Fine-tuning forgets (MSE) | '
      'as a share of the MSE it had reached | Fine-tuning forgets (sign accuracy, points) | '
      'Binary label: fine-tuning forgets (points) |')
    w('|---|---|---|---|---|---|---|')
    for g in STREAMS:
        rel = f[g] / col(g, 'Finetune', 'learned_mse')
        w(f"| `{g}`{'' if g in REGISTERED else ' (added)'} | {conflict.raw[g]:.3f} | "
          f"{conflict.raw[g] - conflict.raw_null[g]:.3f} | {pm(f[g])} | {pm(100 * rel, 1)}% | "
          f"{pm(col(g, 'Finetune', 'forgetting_sign_acc'), 2)} | {pm(bcol(g, 'Finetune', 'forgetting'), 2)} |")
    w('')
    order = lambda v, names: sorted(names, key=lambda g: -v[g])
    show = lambda names: ' > '.join(f'`{g}`' for g in names)
    mean_f = {g: f[g].mean() for g in STREAMS}
    by_f = order(mean_f, REGISTERED)
    by_c = order(conflict.raw, REGISTERED)
    excess = conflict.raw - conflict.raw_null
    by_x = order(excess, REGISTERED)
    w(f"Registered streams, order by forgetting (fine-tuning, MSE): {show(by_f)}.")
    w(f"Order by registered conflict: {show(by_c)}. Equal: **{by_f == by_c}**.")
    w(f"Order by excess conflict (second reading, declared before the runs): {show(by_x)}. "
      f"Equal: **{by_f == by_x}**.\n")
    rank = lambda v, names: pd.Series({g: v[g] for g in names}).rank()
    for names, label in ((REGISTERED, 'four registered streams'), (STREAMS, 'five streams, with `seed`')):
        rf = rank(mean_f, names)
        w(f"Spearman rank correlation of forgetting ({label}): with registered conflict "
          f"{rf.corr(rank(conflict.raw, names)):+.2f}, with excess conflict {rf.corr(rank(excess, names)):+.2f}, "
          f"with the binary label's fine-tuning forgetting "
          f"{rf.corr(rank({g: bcol(g, 'Finetune', 'forgetting').mean() for g in names}, names)):+.2f}.")
    w('')
    w('Paired differences of fine-tuning forgetting (MSE) between streams, by seed (row − column):\n')
    w('| | ' + ' | '.join(f'`{g}`' for g in STREAMS) + ' |')
    w('|---|' + '---|' * len(STREAMS))
    for a in STREAMS:
        w(f'| `{a}` | ' + ' | '.join('' if a == b else diff(f[a], f[b]) for b in STREAMS) + ' |')
    w('')
    w('The same for all sequential methods (forgetting, MSE):\n')
    w('| Stream | Fine-tuning | ER | PDCL |')
    w('|---|---|---|---|')
    for g in STREAMS:
        w(f"| `{g}` | " + ' | '.join(pm(col(g, m, 'forgetting_mse')) for m in METHODS[1:]) + ' |')
    w('')

    # ---- against the binary label ----------------------------------------
    w('### 2.6 Against the binary-label runs\n')
    w('Binary label: `results/e1_runs_main.csv` (`rounds`, `aglen`, `target`, `agrate`) and '
      '`results/a7_runs.csv` (`seed`); same streams, seeds, steps and memory, cross-entropy on `is_binder`. '
      'Accuracy in percent, differences in points. "Regression" is the sign accuracy of the regression runs.\n')
    w('| Stream | Label | Joint accuracy | Fine-tuning accuracy | Fine-tuning forgets | ER − fine-tuning (accuracy) | '
      'PDCL − fine-tuning (accuracy) | ER − fine-tuning (forgetting) | PDCL − fine-tuning (forgetting) | '
      'PDCL − ER (accuracy) |')
    w('|---|---|---|---|---|---|---|---|---|---|')
    for g in STREAMS:
        for label, c, a, fo in (('binary', bcol, 'final_acc', 'forgetting'),
                                ('regression', lambda g, m, v: col(g, m, v), 'final_sign_acc', 'forgetting_sign_acc')):
            w(f"| `{g}` | {label} | {pm(c(g, 'ERM', a), 2)} | {pm(c(g, 'Finetune', a), 2)} | "
              f"{pm(c(g, 'Finetune', fo), 2)} | {diff(c(g, 'ER', a), c(g, 'Finetune', a), 2)} | "
              f"{diff(c(g, 'PDCL_RS', a), c(g, 'Finetune', a), 2)} | {diff(c(g, 'ER', fo), c(g, 'Finetune', fo), 2)} | "
              f"{diff(c(g, 'PDCL_RS', fo), c(g, 'Finetune', fo), 2)} | {diff(c(g, 'PDCL_RS', a), c(g, 'ER', a), 2)} |")
    w('')
    w('PDCL dual variables, mean after the phase, averaged over the three earlier tasks: ' + '; '.join(
        f"`{g}` binary {np.mean([bcol(g, 'PDCL_RS', f'dual_mean_{k}').mean() for k in range(3)]):.3f}, "
        f"regression {np.mean([col(g, 'PDCL_RS', f'dual_mean_{k}').mean() for k in range(3)]):.3f}"
        for g in STREAMS) + '.\n')
    cells = [(g, a, b, v) for g in STREAMS for a, b in (('ERM', 'Finetune'), ('ER', 'Finetune'), ('PDCL_RS', 'Finetune'), ('PDCL_RS', 'ER'))
             for v in ('final_mse', 'final_sign_acc')] + \
            [(g, a, b, v) for g in STREAMS for a, b in (('ER', 'Finetune'), ('PDCL_RS', 'Finetune'), ('PDCL_RS', 'ER'))
             for v in ('forgetting_mse', 'forgetting_sign_acc')]
    real = sum(abs((d := col(g, a, v) - col(g, b, v)).mean()) > 2 * d.std(ddof=1) / np.sqrt(10) for g, a, b, v in cells)
    w(f"Count of paired differences tested in 2.3 (final and forgetting, MSE and sign accuracy): {len(cells)}, "
      f"of which {real} are beyond two standard errors; about {0.077 * len(cells):.0f} would be by chance "
      f"alone (7.7% at ten seeds), though the cells are not independent.\n")


def main():
    out = ['# A4: regression on the continuous label\n',
           'Written by `python -m domainbed.scripts.a4_analysis`.\n']
    conflict, _ = data_part(out)
    runs = load_runs()
    if runs is not None:
        runs.to_csv(REPO / 'results' / 'a4_runs.csv', index=False)
        runs_part(out, conflict, runs)
    (REPO / 'results' / 'a4_tables.md').write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
