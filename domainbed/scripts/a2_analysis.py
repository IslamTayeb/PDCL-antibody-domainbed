"""A2, the headline results under the paper's metric: tables from the raw runs.

    python -m domainbed.scripts.a2_analysis

Design: findings/findings.md, section 0f, item A2. Protocol of the new runs (copied from
E2's leave-one-task-out set): one task held out (all four choices), the three
others trained in stream order, 1,000 steps each, checkpoint every 100 steps,
seeds 0-9, memory 200 unless the experiment varies it.

Reads outputs/a2/<stream>/<method[__tag]>/env<e>_seed<s>/results.jsonl (falls
back to results/a2_runs.csv when the raw runs are absent) and reuses
results/e2_runs_loo.csv (ERM, fine-tuning, ER, PDCL on aglen and skew:0.9; same
protocol, made for E2). Writes results/a2_runs.csv and results/a2_tables.md.

Metrics of a leave-one-task-out run (stream_analysis.run_row):
    test_acc       accuracy on the held-out task (all of its examples) of the
                   checkpoint with the lowest validation loss inside the final
                   phase (any checkpoint for joint ERM): the paper's metric, "new"
    test_acc_last  the same at the last step
    final_acc      validation accuracy at the last step, averaged over the three
                   training tasks: the old kind of metric on the new runs ("bridge")
"old" is the whole-stream final accuracy of the existing run tables (four tasks,
4,000 steps): results/e1_runs.csv, r1_runs.csv, f1_runs.csv, e2_runs_stream.csv.

Every difference is paired by seed; the four held-out tasks are averaged within a
seed first; "a ± b" is mean ± standard error over the ten seeds (std/sqrt(10),
ddof = 1); bold = beyond two standard errors ("real"); anything else is a null.
A cell is printed only when all ten seeds (and all held-out tasks) are finished.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts.stream_analysis import run_row

ROOT = Path('outputs/a2')
RUNS = Path('results/a2_runs.csv')
HALVES = [list(range(0, 5)), list(range(5, 10))]
NAME = lambda g: g.replace('skew', 'skew:') if g.startswith('skew') else g
LABEL = {'ERM': 'Joint', 'Finetune': 'FT', 'ER': 'ER', 'PDCL_RS': 'PDCL'}

E1_STREAMS = ['rounds', 'aglen', 'target', 'agrate', 'skew0.6', 'skew0.7', 'skew0.8', 'skew0.9', 'skew0.95']
SKEW = ['skew0.6', 'skew0.7', 'skew0.8', 'skew0.9', 'skew0.95']
SWING = {g: round(2 * float(g[4:]) - 1, 2) for g in SKEW}
R1_STREAMS = ['aglen', 'target', 'rounds']
MEMORY = ['200', '1000', '3000', 'full']
MEM_NEW = {'200': '', '1000': '__buf1000', '3000': '__buf3000', 'full': '__full'}
F1_STREAMS = ['skew0.7', 'skew0.8', 'skew0.9', 'skew0.95', 'aglen', 'rounds']
F1_NEW = {'PDCL': 'PDCL_RS', 'PDCL oracle': 'PDCL_RS__val_buf200', 'PDCL split': 'PDCL_RS__split_buf200',
          'Fine-tuning': 'Finetune', 'ER w=1': 'ER'}
E2_STREAMS = ['rounds', 'skew0.6', 'skew0.8', 'skew0.95', 'aglen']
WEIGHTS = [0.01, 0.03, 0.1, 0.3, 1, 3]
W_NEW = {w: 'ER' if w == 1 else f'ER__w{w}' for w in WEIGHTS}
W_OLD_E2 = {w: f'ER__w{w}' for w in WEIGHTS}
F1_WEIGHTS = [0.03, 0.3, 1, 3]
PAIRS = [('ER', 'Finetune'), ('PDCL_RS', 'Finetune'), ('PDCL_RS', 'ER'), ('ERM', 'Finetune')]


# --------------------------------------------------------------------------
# runs
# --------------------------------------------------------------------------
def load():
    """One row per leave-one-task-out run: the new runs and the reused E2 ones."""
    if ROOT.exists():
        rows = []
        for done in sorted(ROOT.rglob('done')):
            d = done.parent
            recs = [json.loads(l) for l in open(d / 'results.jsonl')]
            row = {'source': 'a2', 'group': d.parent.parent.name, 'method': d.parent.name} | run_row(recs)
            duals = [row[k] for k in row if k.startswith('dual_mean_')]
            row['dual_mean'] = float(np.mean(duals)) if duals else np.nan
            row['code_hash'] = recs[-1]['args']['code_hash']
            rows.append(row)
        new = pd.DataFrame(rows)
        old = pd.read_csv('results/e2_runs_loo.csv')
        old.insert(0, 'source', 'e2_loo')
        old['dual_mean'] = old[['dual_mean_0', 'dual_mean_1']].mean(axis=1)
        df = pd.concat([new, old], ignore_index=True)
        df = df.sort_values(['group', 'method', 'env', 'seed']).reset_index(drop=True)
        df.round(5).to_csv(RUNS, index=False)
    return pd.read_csv(RUNS)


def old_tables():
    e1 = pd.read_csv('results/e1_runs.csv')
    r1 = pd.read_csv('results/r1_runs.csv', dtype={'memory': str})
    f1 = pd.read_csv('results/f1_runs.csv')
    e2 = pd.read_csv('results/e2_runs_stream.csv')
    s = lambda d: d.set_index('seed')['final_acc'].sort_index()
    return {
        'e1': lambda g, m: s(e1[(e1.group == g) & (e1.method == m)]),
        'r1': lambda g, m, mem: s(r1[(r1.group == g) & (r1.method == m)
                                     & ((r1.memory == mem) if m != 'Fine-tuning' else True)]),
        'f1': lambda g, m: s(f1[(f1.group == g) & (f1.method == m)
                                & (f1.buffer == (0 if m == 'Fine-tuning' else 200))]),
        'e2': lambda g, m: s(e2[(e2.group == g) & (e2.method == m)]),
    }


DF = None


def new(g, m, value='test_acc', envs=None):
    """Per-seed value of a method on a stream, averaged over the held-out tasks; None if incomplete."""
    d = DF[(DF.group == g) & (DF.method == m)]
    if envs is not None:
        d = d[d.env.isin(envs)]
    c = d.groupby('seed')[value].agg(['mean', 'count'])
    c = c[c['count'] == (len(envs) if envs is not None else 4)]
    return c['mean'].sort_index() if len(c) == 10 else None


# --------------------------------------------------------------------------
# statistics and formatting
# --------------------------------------------------------------------------
def ms(x):
    if x is None:
        return None
    x = np.asarray(x, dtype=float)
    assert len(x) == 10 and not np.isnan(x).any(), x
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def diff(a, b):
    return None if a is None or b is None else ms(a - b)


def real(c):
    return c is not None and abs(c[0]) > 2 * c[1]


def pm(c, nd=2):
    return '—' if c is None else f'{c[0]:.{nd}f} ± {c[1]:.{nd}f}'


def spm(c, nd=2):
    if c is None:
        return '—'
    t = f'{c[0]:+.{nd}f} ± {c[1]:.{nd}f}'
    return f'**{t}**' if real(c) else t


def reading(old, new_):
    """What happens to an old result under the new metric."""
    if old is None or new_ is None:
        return '—'
    if real(old) and real(new_):
        return 'holds' if np.sign(old[0]) == np.sign(new_[0]) else 'REVERSES'
    if real(old):
        return 'weakens to a null'
    if real(new_):
        return 'null before, real now'
    return 'null in both'


def md(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


def split_best(er, meth):
    """meth - ER at the best fixed weight. er: seeds x weights. Returns (same-seed pick, its w,
    split-seed pick, w picked on seeds 0-4, w picked on seeds 5-9); the rule of v3_analysis."""
    d = er.rsub(meth, axis=0)
    pick = lambda seeds: max(er.columns, key=lambda w: er.loc[list(seeds), w].mean())
    w_all, wa, wb = pick(range(10)), pick(HALVES[0]), pick(HALVES[1])
    split = pd.concat([d.loc[HALVES[1], wa], d.loc[HALVES[0], wb]])
    return ms(d[w_all]), w_all, ms(split), wa, wb


CLAIMS = []          # (experiment, label, old, new) of every headline comparison


def claim(exp, label, old, new_):
    CLAIMS.append((exp, label, old, new_))
    return reading(old, new_)


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def binder_rates():
    """Binder rate of each task of each stream (needs the data; None without it)."""
    try:
        from domainbed import streams
        out = {}
        for g in sorted(set(E1_STREAMS) | set(F1_STREAMS) | set(E2_STREAMS)):
            task = streams.task_ids('data', NAME(g))
            y = streams.frame('data')['is_binder'].values.astype(float)
            out[g] = [float(y[task == k].mean()) for k in range(4)]
        return out
    except Exception as e:                                   # noqa
        print('binder rates not computed:', e)
        return None


def counts_table():
    c = DF.groupby(['group', 'method', 'source']).agg(runs=('seed', 'size'), seeds=('seed', 'nunique'),
                                                      envs=('env', 'nunique')).reset_index()
    return md(['Stream', 'Method (run directory)', 'Runs from', 'Runs', 'Seeds', 'Held-out tasks'],
              [[NAME(r.group), r.method, r.source, r.runs, r.seeds, r.envs] for r in c.itertuples()])


def e1_tables(O):
    T = []
    rows = []
    for g in E1_STREAMS:
        rows.append([NAME(g)] + [pm(ms(O['e1'](g, m))) for m in LABEL] + [pm(ms(new(g, m))) for m in LABEL])
    T.append('### E1-1. Levels (%): old = whole-stream final accuracy, new = held-out test accuracy\n\n' + md(
        ['Stream'] + [f'old, {l}' for l in LABEL.values()] + [f'new, {l}' for l in LABEL.values()], rows))
    rows = []
    for g in E1_STREAMS:
        for a, b in PAIRS:
            o = diff(O['e1'](g, a), O['e1'](g, b))
            n = diff(new(g, a), new(g, b))
            rows.append([NAME(g), f'{LABEL[a]} − {LABEL[b]}', spm(o), spm(n),
                         spm(diff(new(g, a, 'test_acc_last'), new(g, b, 'test_acc_last'))),
                         spm(diff(new(g, a, 'final_acc'), new(g, b, 'final_acc'))),
                         claim('E1', f'{NAME(g)}: {LABEL[a]} − {LABEL[b]}', o, n)])
    T.append('### E1-2. Paired differences: old next to new\n\n'
             '"Bridge" is the old kind of metric on the new runs: validation accuracy at the last step over the '
             'three training tasks. It separates the change of metric from the change of protocol (three tasks, '
             'memory of 100 per earlier task in the last phase instead of 66).\n\n' + md(
        ['Stream', 'Difference', 'Old: whole-stream final accuracy', 'New: held-out test accuracy',
         'New, last step', 'Bridge: final accuracy of the three training tasks', 'Reading (old → new)'], rows))
    rows = []
    for g in E1_STREAMS:
        f = ms(new(g, 'Finetune', 'forgetting'))
        rows.append([NAME(g), pm(ms(O['e1'](g, 'Finetune'))), pm(ms(new(g, 'Finetune', 'final_acc'))), pm(f),
                     pm(ms(new(g, 'PDCL_RS', 'dual_mean')), 3)])
    T.append('### E1-3. The new runs as streams of three tasks\n\n' + md(
        ['Stream', 'FT final accuracy, four tasks (old)', 'FT final accuracy, three training tasks',
         'FT forgetting, three training tasks', 'PDCL mean dual variable'], rows))
    return '\n'.join(T)


def skew_tables(rates):
    """Held-out accuracy by the binder rate of the held-out task (tasks 0, 2 high; 1, 3 low)."""
    T = []
    if rates:
        T.append('Binder rate of the four tasks: ' + '; '.join(
            f'`{NAME(g)}` ' + ' / '.join(f'{r:.2f}' for r in rates[g]) for g in SKEW) + '.\n')
    kinds = [('high (tasks 0, 2)', [0, 2]), ('low (tasks 1, 3)', [1, 3])]
    rows = []
    for g in SKEW:
        for lab, envs in kinds + [(f'task {e}', [e]) for e in range(4)]:
            rows.append([NAME(g), lab] + [pm(ms(new(g, m, envs=envs))) for m in LABEL]
                        + [spm(diff(new(g, a, envs=envs), new(g, b, envs=envs))) for a, b in PAIRS])
    T.append('### S-1. Held-out test accuracy (%) by held-out task, E1 methods\n\n'
             'Training order when a task is held out: 0 → 1, 2, 3 (low, high, low); 1 → 0, 2, 3 (high, high, low); '
             '2 → 0, 1, 3 (high, low, low); 3 → 0, 1, 2 (high, low, high). The last training task has the '
             'held-out task\'s binder rate only when task 1 is held out.\n\n' + md(
        ['Stream', 'Held-out task'] + list(LABEL.values()) + [f'{LABEL[a]} − {LABEL[b]}' for a, b in PAIRS], rows))
    # agrate: tasks are groups of antigens ordered by binder rate, so the same check applies.
    rows = []
    for e in range(4):
        others = [k for k in range(4) if k != e]
        rate = (f'{rates["agrate"][e]:.2f}', ' → '.join(f'{rates["agrate"][k]:.2f}' for k in others)) if rates else ('', '')
        rows.append([f'task {e}', rate[0], rate[1]] + [pm(ms(new('agrate', m, envs=[e]))) for m in LABEL]
                    + [spm(diff(new('agrate', a, envs=[e]), new('agrate', b, envs=[e]))) for a, b in PAIRS])
    T.append('### S-1b. `agrate`: held-out test accuracy (%) by held-out task\n\n'
             'Binder rate of the held-out task, and of the three training tasks in training order. A model that '
             'predicts "binder" for everything scores the held-out binder rate; one that predicts "non-binder" for '
             'everything scores one minus it.\n\n' + md(
        ['Held-out task', 'Its binder rate', 'Binder rates trained on, in order'] + list(LABEL.values())
        + [f'{LABEL[a]} − {LABEL[b]}' for a, b in PAIRS], rows))
    rows = []
    for g in SKEW:
        for lab, envs in kinds:
            r = [NAME(g), lab]
            for a, b in [('PDCL_RS__val_buf200', 'PDCL_RS'), ('PDCL_RS__split_buf200', 'PDCL_RS'),
                         ('PDCL_RS__val_buf200', 'ER')] + [(W_NEW[w], 'PDCL_RS') for w in WEIGHTS]:
                r.append(spm(diff(new(g, a, envs=envs), new(g, b, envs=envs))))
            rows.append(r)
    T.append('### S-2. Held-out test accuracy by binder rate of the held-out task, F1 and E2 comparisons\n\n' + md(
        ['Stream', 'Held-out task', 'oracle − PDCL', 'split − PDCL', 'oracle − ER']
        + [f'ER w={w} − PDCL' for w in WEIGHTS], rows))
    return '\n'.join(T)


def r1_tables(O):
    T, rows, lv = [], [], []
    for g in R1_STREAMS:
        ft_o, ft_n = O['r1'](g, 'Fine-tuning', None), new(g, 'Finetune')
        for mem in MEMORY:
            er_o, pd_o = O['r1'](g, 'ER', mem), O['r1'](g, 'PDCL', mem)
            er_n, pd_n = new(g, 'ER' + MEM_NEW[mem]), new(g, 'PDCL_RS' + MEM_NEW[mem])
            lv.append([NAME(g), mem, pm(ms(ft_o)), pm(ms(er_o)), pm(ms(pd_o)), pm(ms(ft_n)), pm(ms(er_n)),
                       pm(ms(pd_n)), pm(ms(new(g, 'PDCL_RS' + MEM_NEW[mem], 'dual_mean')), 3)])
            for lab, o, n in (('ER − FT', diff(er_o, ft_o), diff(er_n, ft_n)),
                              ('PDCL − FT', diff(pd_o, ft_o), diff(pd_n, ft_n)),
                              ('PDCL − ER', diff(pd_o, er_o), diff(pd_n, er_n))):
                rows.append([NAME(g), mem, lab, spm(o), spm(n), claim('R1', f'{NAME(g)}, memory {mem}: {lab}', o, n)])
    T.append('### R1-1. Levels (%)\n\n' + md(
        ['Stream', 'Memory', 'old, FT', 'old, ER', 'old, PDCL', 'new, FT', 'new, ER', 'new, PDCL',
         'new, PDCL mean dual'], lv))
    T.append('### R1-2. Paired differences: old next to new\n\n' + md(
        ['Stream', 'Memory', 'Difference', 'Old: whole-stream final accuracy', 'New: held-out test accuracy',
         'Reading (old → new)'], rows))
    rows = []
    for g in R1_STREAMS:
        for a, lab in (('ER', 'ER'), ('PDCL_RS', 'PDCL')):
            o = {m: O['r1'](g, 'ER' if a == 'ER' else 'PDCL', m) for m in MEMORY}
            rows.append([NAME(g), lab] + [spm(diff(o[m], o['200'])) for m in MEMORY[1:]]
                        + [spm(diff(new(g, a + MEM_NEW[m]), new(g, a))) for m in MEMORY[1:]])
    T.append('### R1-3. Larger memory minus memory 200, same method (paired)\n\n' + md(
        ['Stream', 'Method'] + [f'old, {m} − 200' for m in MEMORY[1:]] + [f'new, {m} − 200' for m in MEMORY[1:]], rows))
    return '\n'.join(T)


def f1_tables(O):
    T, rows, lv = [], [], []
    for g in F1_STREAMS:
        o = {k: O['f1'](g, k) for k in F1_NEW}
        n = {k: new(g, v) for k, v in F1_NEW.items()}
        lv.append([NAME(g)] + [pm(ms(o[k])) for k in F1_NEW] + [pm(ms(n[k])) for k in F1_NEW]
                  + [pm(ms(new(g, F1_NEW[k], 'dual_mean')), 3) for k in ('PDCL', 'PDCL oracle', 'PDCL split')])
        for a, b in (('PDCL oracle', 'PDCL'), ('PDCL split', 'PDCL'), ('PDCL oracle', 'Fine-tuning'),
                     ('PDCL split', 'Fine-tuning'), ('PDCL', 'Fine-tuning'), ('PDCL oracle', 'ER w=1'),
                     ('PDCL', 'ER w=1')):
            do, dn = diff(o[a], o[b]), diff(n[a], n[b])
            rows.append([NAME(g), f'{a} − {b}', spm(do), spm(dn),
                         spm(diff(new(g, F1_NEW[a], 'final_acc'), new(g, F1_NEW[b], 'final_acc'))),
                         claim('F1', f'{NAME(g)}: {a} − {b}', do, dn)])
    T.append('### F1-1. Levels (%), memory 200\n\n' + md(
        ['Stream'] + [f'old, {k}' for k in F1_NEW] + [f'new, {k}' for k in F1_NEW]
        + ['new, mean dual: PDCL', 'oracle', 'split'], lv))
    T.append('### F1-2. Paired differences: old next to new\n\n' + md(
        ['Stream', 'Difference', 'Old: whole-stream final accuracy', 'New: held-out test accuracy',
         'Bridge: final accuracy of the three training tasks', 'Reading (old → new)'], rows))
    rows = []
    for g in F1_STREAMS:
        ero = pd.DataFrame({w: O['f1'](g, f'ER w={w}') for w in F1_WEIGHTS})
        ern = {w: new(g, W_NEW[w]) for w in F1_WEIGHTS}
        ern = None if any(v is None for v in ern.values()) else pd.DataFrame(ern)
        for k in ('PDCL', 'PDCL oracle', 'PDCL split'):
            so = split_best(ero, O['f1'](g, k))
            n = new(g, F1_NEW[k])
            sn = split_best(ern, n) if ern is not None and n is not None else None
            rows.append([NAME(g), k, spm(so[2]), f'{so[3]:g} / {so[4]:g}', spm(sn[2]) if sn else '—',
                         f'{sn[3]:g} / {sn[4]:g}' if sn else '—',
                         claim('F1', f'{NAME(g)}: {k} − split-seed best weight', so[2], sn[2] if sn else None)])
    T.append('### F1-3. Method minus ER at the split-seed best of four fixed weights (0.03, 0.3, 1, 3)\n\n'
             'New numbers exist where the E2 block ran the weights (`rounds`, `aglen`, `skew:0.8`, `skew:0.95`). '
             'In the new column the weight is picked by held-out test accuracy on the other half of the seeds.\n\n'
             + md(['Stream', 'Method', 'Old', 'w picked on 0–4 / 5–9', 'New', 'w picked on 0–4 / 5–9',
                   'Reading (old → new)'], rows))
    return '\n'.join(T)


def e2_tables(O):
    T = []
    lv = [[lab] + [pm(ms(O['e2'](g, mo))) for g in E2_STREAMS] + [pm(ms(new(g, mn))) for g in E2_STREAMS]
          for lab, mo, mn in [('Fine-tuning', 'Finetune', 'Finetune')]
          + [(f'ER w={w}', W_OLD_E2[w], W_NEW[w]) for w in WEIGHTS] + [('PDCL', 'PDCL_RS', 'PDCL_RS')]]
    head = [f'old, {NAME(g)}' for g in E2_STREAMS] + [f'new, {NAME(g)}' for g in E2_STREAMS]
    T.append('### E2-1. Levels (%)\n\n' + md(['Method'] + head, lv))
    for ref, lab in (('PDCL_RS', 'PDCL'), ('Finetune', 'fine-tuning')):
        rows = []
        for w in WEIGHTS:
            o = [diff(O['e2'](g, W_OLD_E2[w]), O['e2'](g, ref)) for g in E2_STREAMS]
            n = [diff(new(g, W_NEW[w]), new(g, ref)) for g in E2_STREAMS]
            for g, a, b in zip(E2_STREAMS, o, n):
                claim('E2', f'{NAME(g)}: ER w={w} − {lab}', a, b)
            rows.append([w] + [spm(c) for c in o] + [spm(c) for c in n])
        if ref == 'Finetune':
            o = [diff(O['e2'](g, 'PDCL_RS'), O['e2'](g, ref)) for g in E2_STREAMS]
            n = [diff(new(g, 'PDCL_RS'), new(g, ref)) for g in E2_STREAMS]
            rows.append(['PDCL'] + [spm(c) for c in o] + [spm(c) for c in n])
        T.append(f'### E2-{2 if ref == "PDCL_RS" else 3}. Fixed-weight replay minus {lab} (paired)\n\n'
                 + md(['w'] + head, rows))
    # one weight for every stream? (E2's pre-registered question, margin 0.5)
    rows = []
    for w in WEIGHTS:
        r = [w]
        for kind in ('old', 'new'):
            d = {g: (diff(O['e2'](g, W_OLD_E2[w]), O['e2'](g, 'PDCL_RS')) if kind == 'old'
                     else diff(new(g, W_NEW[w]), new(g, 'PDCL_RS'))) for g in E2_STREAMS}
            if any(v is None for v in d.values()):
                r += ['—', '—', '—']
                continue
            worst = min(d, key=lambda g: d[g][0])
            r += [f'{NAME(worst)} {spm(d[worst])}', 'yes' if d[worst][0] >= -0.5 else 'no',
                  f'{np.mean([d[g][0] for g in E2_STREAMS]):+.2f}']
        rows.append(r)
    T.append('### E2-4. One fixed weight for every stream? ER(w) minus PDCL\n\n' + md(
        ['w', 'old: worst stream', 'old: never more than 0.5 below PDCL', 'old: mean over streams',
         'new: worst stream', 'new: never more than 0.5 below PDCL', 'new: mean over streams'], rows))
    rows = []
    for g in E2_STREAMS:
        ero = pd.DataFrame({w: O['e2'](g, W_OLD_E2[w]) for w in WEIGHTS})
        ern = {w: new(g, W_NEW[w]) for w in WEIGHTS}
        ern = None if any(v is None for v in ern.values()) else pd.DataFrame(ern)
        for lab, mo in (('PDCL', 'PDCL_RS'), ('Fine-tuning', 'Finetune')):
            so = split_best(ero, O['e2'](g, mo))
            n = new(g, mo)
            sn = split_best(ern, n) if ern is not None and n is not None else None
            rows.append([NAME(g), lab, spm(so[0]), f'{so[1]:g}', spm(so[2]), f'{so[3]:g} / {so[4]:g}',
                         spm(sn[0]) if sn else '—', f'{sn[1]:g}' if sn else '—', spm(sn[2]) if sn else '—',
                         f'{sn[3]:g} / {sn[4]:g}' if sn else '—',
                         claim('E2', f'{NAME(g)}: {lab} − split-seed best weight', so[2], sn[2] if sn else None)])
    T.append('### E2-5. PDCL (and fine-tuning) minus ER at the best of the six fixed weights\n\n'
             '"Same seeds": weight with the highest mean on all ten seeds, scored on them (favours replay). '
             '"Split": picked on seeds 0–4 and scored on 5–9, and the reverse (the rule of `v3_analysis.py`). '
             'New: picked and scored by held-out test accuracy.\n\n' + md(
        ['Stream', 'Method', 'old, same seeds', 'w', 'old, split', 'w on 0–4 / 5–9', 'new, same seeds', 'w',
         'new, split', 'w on 0–4 / 5–9', 'Reading (old → new, split)'], rows))
    return '\n'.join(T)


# --------------------------------------------------------------------------
# registered predictions (findings/findings.md, 0f, A2)
# --------------------------------------------------------------------------
def predictions(O):
    out = []
    V = lambda ok, done=True: '—' if not done else ('**held**' if ok else '**failed**')

    # (a)
    parts, oks, done = [], [], True
    for g in ('aglen', 'target'):
        ft, er, pdcl = new(g, 'Finetune'), new(g, 'ER'), new(g, 'PDCL_RS')
        a, b = diff(er, ft), diff(er, pdcl)
        big = {m: diff(new(g, 'ER' + MEM_NEW[m]), ft) for m in MEMORY[1:]}
        grow = {m: diff(new(g, 'ER' + MEM_NEW[m]), er) for m in MEMORY[1:]}
        if a is None or any(v is None for v in big.values()):
            done = False
            continue
        below = real(a) and a[0] < 0 and real(b) and b[0] < 0
        # "The cost shrinks" needs a cost: judged only where ER is below fine-tuning at 200.
        shrinks = (a[0] < 0 and all(big[m][0] > a[0] for m in big)
                   and real(grow['full']) and grow['full'][0] > 0)
        oks += [below, shrinks]
        parts.append(f'`{g}`: ER − FT {spm(a)}, ER − PDCL {spm(b)} at memory 200 '
                     f'({"both real and negative" if below else "not both real and negative"}; cost shrinks with '
                     f'memory: {"yes" if shrinks else "no" if a[0] < 0 else "no cost to shrink"}); ER − FT at 1,000 / '
                     f'3,000 / full {spm(big["1000"])} / {spm(big["3000"])} / {spm(big["full"])}; ER full − ER 200 '
                     f'{spm(grow["full"])}')
    out.append(f'**(a)** `aglen`, `target`: ER below fine-tuning and PDCL at memory 200, and the cost shrinks with '
               f'memory size: {V(all(oks), done)}. ' + '. '.join(parts) + '.')

    # (b)
    parts, done = [], True
    smaller, real_at = [], {'ER': [], 'PDCL_RS': []}
    for g in SKEW:
        for m in ('ER', 'PDCL_RS'):
            o = diff(O['e1'](g, m), O['e1'](g, 'Finetune'))
            n = diff(new(g, m), new(g, 'Finetune'))
            if n is None:
                done = False
                continue
            if real(o) and o[0] > 0:
                smaller.append(n[0] < o[0])
            if real(n) and n[0] > 0:
                real_at[m].append(SWING[g])
            parts.append(f'`{NAME(g)}` (swing {SWING[g]:.2f}) {LABEL[m]} {spm(o)} → {spm(n)}')
    only_from = all(v == [0.8, 0.9] for v in real_at.values())
    out.append(f'**(b)** On the skew dial the gains of ER and PDCL over fine-tuning are smaller than in final '
               f'accuracy and real only from swing 0.80: {V(all(smaller) and only_from, done)}. Smaller wherever the '
               f'old gain was real: {"yes" if all(smaller) else "no"} ({sum(smaller)} of {len(smaller)} cells). '
               f'Swings with a real positive gain: ER {real_at["ER"] or "none"}, PDCL {real_at["PDCL_RS"] or "none"}. '
               + '; '.join(parts) + '.')

    # (c)
    parts, oks, done = [], [], True
    for g in E1_STREAMS:
        o = diff(O['e1'](g, 'ER'), O['e1'](g, 'Finetune'))
        if not (real(o) and o[0] > 0):
            continue
        n = diff(new(g, 'ER'), new(g, 'PDCL_RS'))
        if n is None:
            done = False
            continue
        oks.append(real(n) and n[0] > 0)
        src = ' (E2\'s own runs, not new)' if g == 'skew0.9' else ''
        parts.append(f'`{NAME(g)}` {spm(n)}{src}; old {spm(diff(O["e1"](g, "ER"), O["e1"](g, "PDCL_RS")))}')
    out.append(f'**(c)** ER is above PDCL on held-out tasks where forgetting is real (streams on which ER − FT is real '
               f'and positive in E1\'s final accuracy; set fixed before the runs): {V(all(oks), done)} '
               f'({sum(oks)} of {len(oks)} streams real and positive). ER − PDCL, held-out: ' + '; '.join(parts) + '.')

    # (d)
    parts, smaller, nulls, done = [], [], [], True
    for g in F1_STREAMS:
        o = diff(O['f1'](g, 'PDCL oracle'), O['f1'](g, 'PDCL'))
        n = diff(new(g, 'PDCL_RS__val_buf200'), new(g, 'PDCL_RS'))
        if n is None:
            done = False
            continue
        if real(o):
            smaller.append(n[0] < o[0])
            nulls.append(not real(n))
        parts.append(f'`{NAME(g)}` {spm(o)} → {spm(n)}')
    out.append(f'**(d)** The oracle\'s gain over default PDCL is smaller than in final accuracy and may be a null: '
               f'{V(all(smaller), done and bool(smaller))} (smaller on {sum(smaller)} of {len(smaller)} streams where '
               f'the old gain was real; a null on {sum(nulls)} of them). Oracle − PDCL: ' + '; '.join(parts) + '.')
    return '\n\n'.join(out) + '\n'


def conclusions():
    out = []
    for exp in ('E1', 'R1', 'F1', 'E2'):
        cells = [(l, o, n, reading(o, n)) for e, l, o, n in CLAIMS if e == exp and n is not None]
        if not cells:
            continue
        count = lambda k: sum(r == k for *_, r in cells)
        out.append(f'**{exp}** ({len(cells)} comparisons): holds {count("holds")}, weakens to a null '
                   f'{count("weakens to a null")}, reverses {count("REVERSES")}, null in both {count("null in both")}, '
                   f'null before and real now {count("null before, real now")}.\n')
        for key, title in (('REVERSES', 'Reverses'), ('weakens to a null', 'Weakens to a null'), ('holds', 'Holds'),
                           ('null before, real now', 'Null before, real now')):
            sel = [c for c in cells if c[3] == key]
            if sel:
                out.append(f'- {title}: ' + '; '.join(f'{l} ({spm(o)} → {spm(n)})' for l, o, n, _ in sel) + '.')
        out.append('')
    return '\n'.join(out) + '\n'


def main():
    global DF
    DF = load()
    O = old_tables()
    rates = binder_rates()
    parts = [
        '# A2. The headline results under the paper\'s metric: tables\n',
        'Generated by `python -m domainbed.scripts.a2_analysis` from the raw runs (`outputs/a2`, per-run table '
        '`results/a2_runs.csv`), the reused leave-one-task-out runs of E2 (`results/e2_runs_loo.csv`: joint, '
        'fine-tuning, ER, PDCL on `aglen` and `skew:0.9`) and the old run tables.\n',
        '**Old** = whole-stream final accuracy (four tasks, 4,000 steps, validation accuracy at the last step '
        'averaged over the tasks). **New** = the paper\'s metric: one task held out, three training tasks of 1,000 '
        'steps, test accuracy on the held-out task of the checkpoint with the lowest validation loss inside the '
        'final phase, averaged over the four held-out tasks within a seed. Differences are paired by seed, mean ± '
        'standard error over ten seeds; **bold** = beyond two standard errors; "—" = runs not finished.\n',
        '**Caveat (registered in section 0f).** The held-out task of a skew stream shares its binder rate with one '
        'training task, so on those streams the new metric mixes retention with label-shift transfer. Section S '
        'reports the skew streams separately for held-out tasks with a high and a low binder rate.\n',
        '**The oracle with a task held out.** `dual_source: "val"` measures each earlier task\'s constraint on '
        'that task\'s validation split, and `train_batched.py` builds these only for the run\'s training tasks '
        '(`job.train_envs`); no example of the held-out task is read during training. The same validation splits '
        'choose the checkpoint, for every method.\n',
        '## E1. Retention dial\n', e1_tables(O),
        '## S. Skew streams by the binder rate of the held-out task\n', skew_tables(rates),
        '## R1. Memory size\n', r1_tables(O),
        '## F1. Oracle and split constraints, memory 200\n', f1_tables(O),
        '## E2. Fixed replay weights\n', e2_tables(O),
        '## Registered predictions\n', predictions(O),
        '## Old results by what happens to them\n', conclusions(),
        '## Runs\n', counts_table(),
    ]
    Path('results/a2_tables.md').write_text('\n'.join(parts))
    print(predictions(O))
    print(conclusions())


if __name__ == '__main__':
    main()
