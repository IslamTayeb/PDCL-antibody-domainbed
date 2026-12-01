"""U1, memory methods scored on unseen antibodies: every number of findings/findings_u1.md.

    python -m domainbed.scripts.u1_analysis            # reads outputs/u1
    python -m domainbed.scripts.u1_analysis --cached   # reads results/u1_runs.csv instead

Design: findings/findings.md, section 0i. Reads outputs/u1/<seed|seed_random>/<method>/env-1_seed<s>/
results.jsonl (spec: results/u1_sweeps.json; raw logs archived in results/runs_u1.tar.xz,
`tar xJf results/runs_u1.tar.xz`); writes results/u1_runs.csv (one row per run) and
results/u1_tables.md.

Runs. Streams `seed` and `seed:random`, seeds 0-9, 4,000 steps (1,000 per task), all with the
hparam `unseen_split` (M1): per run seed, 20% of all seed antibodies are held out of every
training split (a task's designs of those antibodies are its validation-unseen set); of a
task's other designs, 20% at random are its validation-seen set. Arms: joint training (ERM) and
fine-tuning (no memory); at memory 200, 1,000, 3,000 and full: ER with replay weight 0.03, 0.3
and 1, and default PDCL_RS. Staging pool as in S2: 1,000 (the default) at memory 200 and 1,000,
3,000 at memory 3,000, none at full memory (`full_memory`: the memory of an earlier task is its
whole training split).

Conventions. Every metric is computed on each validation set separately, with the definitions
of stream_analysis.py / m1_analysis.py:
    final_acc    accuracy at the last step, averaged over the four tasks
    forgetting   for each task but the last, its best accuracy at the end of a phase (its own
                 or a later one) minus its final one, averaged
    learned_acc  accuracy of each task at the end of its own phase, averaged
    acc_<set>_3  accuracy on the newest task (task 3) at the last step
"a ± b" is mean ± standard error over the ten seeds (std/sqrt(n), ddof=1); differences are paired
by seed; bold = beyond two standard errors ("real").
"ER* (seen)" and "ER* (unseen)" = ER at the split-seed best weight (V3's procedure,
v3_analysis.pick): the weight with the highest mean final accuracy ON THE NAMED VALIDATION SET on
seeds 0-4 is scored on seeds 5-9 and the reverse. The same runs are then scored on either
validation set; every ER* quantity (newest task, forgetting) is read at that same weight.
"ER* (seen)" is what a practitioner could do (validation-unseen antibodies are, by construction,
not available for tuning); "ER* (unseen)" is the selection made on the scored set itself.
"Share of the gap closed" = mean(method - fine-tuning) / mean(joint - fine-tuning) on one
validation set; the interval is the 2.5th to 97.5th percentile of 10,000 bootstrap resamples of
the ten seeds (all runs of a seed are resampled together; generator seed 0, the same resamples
for every quantity).

How the registered predictions (a) to (e) are read. FIXED IN THIS FILE AND COMMITTED BEFORE ANY
U1 RESULT WAS READ. "ER at the best weight" is ER* (seen), the practitioner's choice, in every
verdict; the same quantity at ER* (unseen) is printed next to it and decides nothing.
  (a) held if ER* (seen) minus fine-tuning, final accuracy on validation-unseen, at memory 200
      is not positive beyond two standard errors on `seed` and on `seed:random`.
  (b) read on `seed:random` (the registration makes no prediction on `seed`): held if the mean
      of ER* (seen) minus fine-tuning on validation-unseen rises strictly from 200 to 1,000 to
      3,000 to full, and the share of the joint - fine-tuning gap closed on validation-unseen at
      full memory is at least 0.5 at the point estimate (the interval is printed). The same
      numbers on `seed` are printed and decide nothing.
  (c) held if, for ER* (seen), the share of the gap closed on validation-unseen is smaller than
      on validation-seen at the point estimate in all eight cells (two streams, four memory
      sizes). The bootstrap interval of the difference of the two shares and the same for PDCL
      are printed and decide nothing. A share is not a meaningful target on a stream where
      joint - fine-tuning is not positive beyond two standard errors on one of the validation
      sets; such a stream is named "not testable" and the verdict is read on the other cells.
  (d) PDCL minus ER* (seen), final accuracy on validation-unseen. Strict reading (the verdict):
      held if it is within two standard errors of zero at memory 200, 1,000 and 3,000 on both
      streams and negative beyond two standard errors at full memory on `seed:random`. The
      narrower reading (all four cells on `seed:random` only) is printed next to it, as is
      `seed` at full memory.
  (e) two parts, both needed. PDCL: its accuracy on task 3 at the last step minus
      fine-tuning's is not negative beyond two standard errors in any of the 16 cells (two
      streams, two validation sets, four memory sizes). ER at weight 1: the same difference is
      negative beyond two standard errors in all 12 cells at memory 1,000, 3,000 and full.
      The count of cells is printed for each part.

Per-run columns beyond the accuracies (k = earlier task 0..2; PDCL and ER only):
    dual_k, dual_mean_k, dual_max_k   dual variable at the last step, its mean over the
                 checkpoints after task k's phase, its largest value at any checkpoint
    eps_k        constraint level
    mem_loss_k, seen_loss_k, unseen_loss_k   loss on the replayed stored examples, on
                 validation-seen and on validation-unseen of task k, averaged over the
                 checkpoints after its phase
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts.m1_analysis import run_rows
from domainbed.scripts.v3_analysis import HALVES, pick

ROOT = Path('outputs/u1')
GROUPS = {'seed': 'seed', 'seed_random': 'seed:random'}       # run directory -> stream
MEMORY = ['200', '1000', '3000', 'full']
LABEL = {'200': '200', '1000': '1,000', '3000': '3,000', 'full': 'full'}
POOL = {'200': 1000, '1000': 1000, '3000': 3000}
WEIGHTS = [0.03, 0.3, 1]
ER = [f'ER w={w:g}' for w in WEIGHTS]
JOINT, FT, PDCL = 'Joint (ERM)', 'Fine-tuning', 'PDCL'
SETS = ['unseen', 'seen']
STAR = {s: f'ER* ({s})' for s in SETS}                         # weight chosen on that set
PRACT = STAR['seen']
SETNAME = {'unseen': 'validation-unseen', 'seen': 'validation-seen'}
N_RUNS = 2 * 10 * (2 + 4 * (len(ER) + 1))
N_BOOT = 10000
T = 4


# --------------------------------------------------------------------------
# raw runs -> one row per run
# --------------------------------------------------------------------------
def method_of(recs):
    hp, alg = recs[-1]['hparams'], recs[-1]['args']['algorithm']
    if alg == 'ERM':
        return JOINT, 'none'
    if alg == 'Finetune':
        return FT, 'none'
    mem = 'full' if hp.get('full_memory') else str(hp['buffer_size'])
    if alg == 'ER':
        return f"ER w={hp['replay_weight']:g}", mem
    assert alg == 'PDCL_RS' and hp.get('dual_source', 'memory') == 'memory'
    return PDCL, mem


def load():
    rows = []
    for done in sorted(ROOT.rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        hp, args = recs[-1]['hparams'], recs[-1]['args']
        group = d.parent.parent.name
        assert hp.get('unseen_split') and recs[-1]['step'] == 3999 and args['stream'] == GROUPS[group], d
        method, mem = method_of(recs)
        if mem in POOL:
            assert hp['pool_size'] == POOL[mem], d
        row = {'group': group, 'method': method, 'memory': mem, 'seed': args['seed']} | run_rows(recs)[0]
        if method not in (JOINT, FT):
            steps = np.array([r['step'] for r in recs])
            phase = (steps[-1] + 1) // T
            for k in range(T - 1):
                after = steps > (k + 1) * phase
                dual = np.array([r[f'dual_{k}'] for r in recs])
                row[f'dual_{k}'] = float(dual[-1])
                row[f'dual_mean_{k}'] = float(dual[after].mean())
                row[f'dual_max_{k}'] = float(dual.max())
                row[f'eps_{k}'] = float(recs[-1][f'eps_{k}'])
                row[f'buf_{k}'] = float(recs[-1][f'buf_{k}'])
                for name, key in (('mem_loss', f'mem_loss_{k}'), ('seen_loss', f'env{k}_out_loss'),
                                  ('unseen_loss', f'env{k}_unseen_loss')):
                    v = np.array([r.get(key, np.nan) for r in recs], dtype=float)[after]
                    row[f'{name}_{k}'] = float(v.mean())
            for key in ('dual', 'dual_mean', 'eps', 'mem_loss', 'seen_loss', 'unseen_loss'):
                row[key] = float(np.mean([row[f'{key}_{k}'] for k in range(T - 1)]))
            row['dual_max'] = float(max(row[f'dual_max_{k}'] for k in range(T - 1)))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def ms(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def real(m, s):
    return abs(m) > 2 * s


def pm(m, s, nd=2):
    return f'{m:.{nd}f} ± {s:.{nd}f}'


def spm(m, s, nd=2):
    t = f'{m:+.{nd}f} ± {s:.{nd}f}'
    return f'**{t}**' if real(m, s) else t


def md(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


def er_table(df, g, mem, sel):
    """Seeds x ER weights: final accuracy on validation set `sel`."""
    er = df[(df.group == g) & (df.memory == mem) & df.method.isin(ER)].pivot(
        index='seed', columns='method', values=f'final_acc_{sel}')[ER]
    assert list(er.index) == list(range(10)) and not er.isna().any().any(), (g, mem)
    return er


def star_weights(df, g, mem, sel):
    """The ER weights with the best mean final accuracy on `sel` on seeds 0-4 and on seeds 5-9."""
    er = er_table(df, g, mem, sel)
    return [pick(er, h) for h in HALVES]


def best_all(df, g, mem, sel):
    return pick(er_table(df, g, mem, sel), list(range(10)))


def seeds(df, g, m, mem, col):
    """Column `col` per seed. Joint and fine-tuning have no memory and serve every memory size.
    ER* (set) is ER at the weight picked on the other half of the seeds by final accuracy on that set."""
    for sel, name in STAR.items():
        if m == name:
            w = star_weights(df, g, mem, sel)
            a, b = seeds(df, g, w[0], mem, col), seeds(df, g, w[1], mem, col)
            return pd.concat([a.loc[HALVES[1]], b.loc[HALVES[0]]]).sort_index()
    d = df[(df.group == g) & (df.method == m)]
    if m not in (JOINT, FT):
        d = d[d.memory == mem]
    s = d.set_index('seed')[col].sort_index()
    assert list(s.index) == list(range(10)), (g, m, mem, len(s))
    return s


def stat(df, g, m, mem, col):
    return ms(seeds(df, g, m, mem, col))


def diff(df, g, a, b, mem, col):
    return ms(seeds(df, g, a, mem, col) - seeds(df, g, b, mem, col))


def boot_index():
    return np.random.default_rng(0).integers(0, 10, size=(N_BOOT, 10))


def gap_closed(df, g, m, mem, s):
    """Share of the joint - fine-tuning gap closed on validation set s, with a bootstrap interval."""
    col = f'final_acc_{s}'
    num = (seeds(df, g, m, mem, col) - seeds(df, g, FT, mem, col)).to_numpy()
    den = (seeds(df, g, JOINT, mem, col) - seeds(df, g, FT, mem, col)).to_numpy()
    idx = boot_index()
    boot = num[idx].mean(1) / den[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return num.mean() / den.mean(), lo, hi, boot


def share(x):
    return f'{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]'


def wname(m):
    return f'{float(m[5:]):g}'


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def tables(df):
    out = []
    count = [0]

    def add(title, header, rows, note=''):
        count[0] += 1
        out.append(f'### T{count[0]}. {title}\n\n' + md(header, rows) + note)

    head = [LABEL[m] for m in MEMORY]
    n = df.groupby(['group', 'method', 'memory']).size()
    out.append(f'# U1. Memory methods scored on unseen antibodies\n\n'
               f'Generated by `python -m domainbed.scripts.u1_analysis` from the raw runs under `outputs/u1` '
               f'(archive: `results/runs_u1.tar.xz`). {len(df)} runs of {N_RUNS}; seeds per arm: {n.min()} to '
               f'{n.max()}. Streams `seed` and `seed:random`, split `unseen_split`, 1,000 steps per task, seeds 0 to 9. '
               f'Columns are memory sizes; joint training and fine-tuning have no memory (one set of ten runs each '
               f'per stream, repeated across the columns). Staging pool: 1,000 at memory 200 and 1,000; 3,000 at '
               f'memory 3,000; none at full memory. Mean ± standard error over seeds; differences paired by seed; '
               f'**bold** = beyond two standard errors. ER* (seen) / ER* (unseen) = ER at the split-seed best '
               f'weight, the weight chosen by final accuracy on validation-seen / validation-unseen.\n')

    methods = [JOINT, FT] + ER + [STAR['seen'], STAR['unseen'], PDCL]
    main = [m for m in methods if m != FT]
    closed = {}
    for g, stream in GROUPS.items():
        out.append(f'## Stream `{stream}`\n')
        rows = []
        for s in SETS:
            j, f = (stat(df, g, m, '', f'final_acc_{s}') for m in (JOINT, FT))
            rows.append([SETNAME[s], pm(*j), pm(*f), spm(*diff(df, g, JOINT, FT, '', f'final_acc_{s}')),
                         pm(*stat(df, g, FT, '', f'forgetting_{s}')), pm(*stat(df, g, JOINT, '', f'forgetting_{s}')),
                         pm(*stat(df, g, FT, '', f'acc_{s}_3')), pm(*stat(df, g, JOINT, '', f'acc_{s}_3'))])
        rows.append(['seen − unseen (paired)'] + [
            spm(*ms(seeds(df, g, m, '', 'final_acc_seen') - seeds(df, g, m, '', 'final_acc_unseen'))) for m in (JOINT, FT)]
            + [spm(*ms((seeds(df, g, JOINT, '', 'final_acc_seen') - seeds(df, g, FT, '', 'final_acc_seen'))
                       - (seeds(df, g, JOINT, '', 'final_acc_unseen') - seeds(df, g, FT, '', 'final_acc_unseen'))))]
            + [spm(*ms(seeds(df, g, m, '', 'forgetting_seen') - seeds(df, g, m, '', 'forgetting_unseen'))) for m in (FT, JOINT)]
            + ['', ''])
        add(f'`{stream}`: joint training and fine-tuning (the gap to close)',
            ['Scored on', 'Joint, final (%)', 'Fine-tuning, final (%)', 'Joint − fine-tuning', 'Fine-tuning forgets',
             'Joint forgets', 'Fine-tuning, newest task (%)', 'Joint, newest task (%)'], rows)

        wrows = []
        for sel in SETS:
            wrows.append([f'ER* ({sel}): w picked on seeds 0–4 / 5–9 (on all ten)'] + [
                '{} / {} ({})'.format(*map(wname, star_weights(df, g, mem, sel) + [best_all(df, g, mem, sel)]))
                for mem in MEMORY])
        add(f'`{stream}`: replay weights chosen', ['Selection'] + head, wrows)

        for s in SETS:
            col = f'final_acc_{s}'
            add(f'`{stream}`, {SETNAME[s]}: final accuracy (%)', ['Method'] + head,
                [[m] + [pm(*stat(df, g, m, mem, col)) for mem in MEMORY] for m in methods])
            add(f'`{stream}`, {SETNAME[s]}: final accuracy minus fine-tuning (points, paired)', ['Method'] + head,
                [[m] + [spm(*diff(df, g, m, FT, mem, col)) for mem in MEMORY] for m in main])
            for m in ER + list(STAR.values()) + [PDCL]:
                for mem in MEMORY:
                    closed[g, s, m, mem] = gap_closed(df, g, m, mem, s)
            gap = diff(df, g, JOINT, FT, '', col)
            add(f'`{stream}`, {SETNAME[s]}: share of the joint − fine-tuning gap closed, with a 95% bootstrap '
                f'interval over seeds', ['Method'] + head,
                [[m] + [share(closed[g, s, m, mem]) for mem in MEMORY] for m in ER + list(STAR.values()) + [PDCL]],
                f'\nGap: joint − fine-tuning = {spm(*gap)} points. 1 = joint training, 0 = fine-tuning.\n')
            rows = [[f'PDCL − {m}'] + [spm(*diff(df, g, PDCL, m, mem, col)) for mem in MEMORY]
                    for m in [STAR['seen'], STAR['unseen']] + ER]
            rows += [[f'Joint − {m}'] + [spm(*diff(df, g, JOINT, m, mem, col)) for mem in MEMORY]
                     for m in (STAR['seen'], PDCL)]
            add(f'`{stream}`, {SETNAME[s]}: PDCL against ER (final accuracy, points, paired)', ['Difference'] + head, rows)
            add(f'`{stream}`, {SETNAME[s]}: accuracy on the newest task (task 3) minus fine-tuning (points, paired)',
                ['Method'] + head,
                [[m] + [spm(*diff(df, g, m, FT, mem, f'acc_{s}_3')) for mem in MEMORY] for m in main])
            add(f'`{stream}`, {SETNAME[s]}: forgetting (points) and forgetting minus fine-tuning (paired; negative = '
                f'forgets less)', ['Method'] + head,
                [[m] + [pm(*stat(df, g, m, mem, f'forgetting_{s}')) for mem in MEMORY] for m in methods]
                + [[f'{m} − fine-tuning'] + [spm(*diff(df, g, m, FT, mem, f'forgetting_{s}')) for mem in MEMORY]
                   for m in main[1:]])

        # seen against unseen, same runs
        rows = []
        for m in [STAR['seen'], 'ER w=1', PDCL]:
            rows.append([f'{m} − fine-tuning: seen minus unseen'] + [
                spm(*ms((seeds(df, g, m, mem, 'final_acc_seen') - seeds(df, g, FT, mem, 'final_acc_seen'))
                        - (seeds(df, g, m, mem, 'final_acc_unseen') - seeds(df, g, FT, mem, 'final_acc_unseen'))))
                for mem in MEMORY])
            cells = []
            for mem in MEMORY:
                a, b = closed[g, 'unseen', m, mem], closed[g, 'seen', m, mem]
                lo, hi = np.percentile(a[3] - b[3], [2.5, 97.5])
                cells.append(f'{a[0] - b[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]')
            rows.append([f'{m}: share closed, unseen minus seen [95%]'] + cells)
        add(f'`{stream}`: the gain on validation-seen against the gain on validation-unseen (same runs)',
            ['Quantity'] + head, rows)
        rows = []
        for m in [STAR['seen'], 'ER w=1', PDCL]:
            for s in SETS:
                rows.append([f'{m}, {SETNAME[s]}'] + [
                    spm(*ms(seeds(df, g, m, b, f'final_acc_{s}') - seeds(df, g, m, a, f'final_acc_{s}')))
                    for a, b in (('200', '1000'), ('1000', '3000'), ('3000', 'full'), ('200', 'full'))])
        add(f'`{stream}`: gain in final accuracy from more memory (points, paired by seed)',
            ['Method', '200 → 1,000', '1,000 → 3,000', '3,000 → full', '200 → full'], rows)

        # PDCL's duals
        rows = []
        for key, name, nd in (('dual_mean', 'dual, mean after the phase', 4), ('dual', 'dual, last step', 4),
                              ('dual_max', 'dual, largest at any checkpoint', 4), ('eps', 'constraint level ε', 3),
                              ('mem_loss', 'loss on the replayed stored examples', 3),
                              ('seen_loss', 'validation-seen loss of the earlier tasks', 3),
                              ('unseen_loss', 'validation-unseen loss of the earlier tasks', 3)):
            rows.append([f'PDCL: {name}'] + [pm(*stat(df, g, PDCL, mem, key), nd) for mem in MEMORY])
        rows.append(['PDCL: stored loss − ε'] + [
            spm(*ms(seeds(df, g, PDCL, mem, 'mem_loss') - seeds(df, g, PDCL, mem, 'eps')), 3) for mem in MEMORY])
        rows.append(['PDCL: validation-unseen loss − ε'] + [
            spm(*ms(seeds(df, g, PDCL, mem, 'unseen_loss') - seeds(df, g, PDCL, mem, 'eps')), 3) for mem in MEMORY])
        for key, name, nd in (('dual_mean', 'dual, mean after the phase', 4), ('dual', 'dual, last step', 4),
                              ('eps', 'ε', 3), ('mem_loss', 'stored loss', 3)):
            rows.append([f'PDCL: {name}, tasks 0 / 1 / 2'] + [
                ' / '.join(f"{stat(df, g, PDCL, mem, f'{key}_{k}')[0]:.{nd}f}" for k in range(T - 1)) for mem in MEMORY])
        rows.append(['PDCL: share of runs with a nonzero dual at the last step (any task)'] + [
            f"{(pd.concat([seeds(df, g, PDCL, mem, f'dual_{k}') for k in range(T - 1)], axis=1).max(axis=1) > 0).mean():.1f}"
            for mem in MEMORY])
        for key, name in (('mem_loss', 'loss on the stored examples'), ('seen_loss', 'validation-seen loss'),
                          ('unseen_loss', 'validation-unseen loss')):
            rows.append([f'ER w=1: {name}'] + [pm(*stat(df, g, 'ER w=1', mem, key), 3) for mem in MEMORY])
        add(f'`{stream}`: PDCL\'s dual variables, constraint level and losses (means over the checkpoints after '
            f'each earlier task\'s phase and over the three earlier tasks)', ['Quantity'] + head, rows,
            '\nER has weight 1 on every earlier task; a dual of 0 means the earlier task gets no weight. At full '
            'memory the "stored examples" are the whole training split of the earlier tasks.\n')

    # ---- registered predictions -------------------------------------------
    out.append('## Registered predictions (findings/findings.md, section 0i)\n')
    verdict = lambda ok: '**held**' if ok else '**failed**'
    G = list(GROUPS)
    name = GROUPS
    rows = []
    U = 'final_acc_unseen'
    gain = {(g, m, mem): diff(df, g, m, FT, mem, U) for g in G for m in STAR.values() for mem in MEMORY}
    pos = lambda d: d[0] > 2 * d[1]
    neg = lambda d: d[0] < -2 * d[1]

    # (a)
    ok = not any(pos(gain[g, PRACT, '200']) for g in G)
    rows.append(['(a)', 'On validation-unseen, ER at the best weight has no real gain over fine-tuning at memory 200 '
                        'on either stream', verdict(ok),
                 '; '.join(f'`{name[g]}`: ER* (seen) − FT {spm(*gain[g, PRACT, "200"])}, '
                           f'ER* (unseen) − FT {spm(*gain[g, STAR["unseen"], "200"])}' for g in G)])
    # (b)
    g = 'seed_random'
    series = [gain[g, PRACT, mem][0] for mem in MEMORY]
    grows = all(a < b for a, b in zip(series[:-1], series[1:]))
    full = closed[g, 'unseen', PRACT, 'full']
    txt = []
    for h in G:
        s_ = [gain[h, PRACT, mem] for mem in MEMORY]
        g_ = all(a[0] < b[0] for a, b in zip(s_[:-1], s_[1:]))
        f_ = closed[h, 'unseen', PRACT, 'full']
        d_ = ms(seeds(df, h, PRACT, 'full', U) - seeds(df, h, PRACT, '200', U))
        txt.append(f'`{name[h]}`' + (' (no prediction)' if h == 'seed' else '') + ': ER* (seen) − FT '
                   + ', '.join(f'{LABEL[mem]}: {spm(*x)}' for mem, x in zip(MEMORY, s_))
                   + f'; strictly growing: {"yes" if g_ else "no"}; full − 200 {spm(*d_)}; share closed at full '
                   f'{share(f_)} ({"at least" if f_[0] >= 0.5 else "below"} 0.5; interval '
                   f'{"above" if f_[1] >= 0.5 else "not above"} 0.5); at ER* (unseen): '
                   f'{share(closed[h, "unseen", STAR["unseen"], "full"])}')
    rows.append(['(b)', 'On validation-unseen, ER\'s gain grows with memory and at full memory closes at least half '
                        'of the gap on `seed:random`', verdict(grows and full[0] >= 0.5), '; '.join(txt)])
    # (c)
    cells, txt = [], []
    for h in G:
        testable = all(pos(diff(df, h, JOINT, FT, '', f'final_acc_{s}')) for s in SETS)
        part = []
        for mem in MEMORY:
            a, b = closed[h, 'unseen', PRACT, mem], closed[h, 'seen', PRACT, mem]
            lo, hi = np.percentile(a[3] - b[3], [2.5, 97.5])
            if testable:
                cells.append(a[0] < b[0])
            part.append(f'{LABEL[mem]}: unseen {a[0]:+.2f} vs seen {b[0]:+.2f} (difference [{lo:+.2f}, {hi:+.2f}])')
        pd_ = ', '.join(f'{LABEL[mem]}: {closed[h, "unseen", PDCL, mem][0]:+.2f} vs {closed[h, "seen", PDCL, mem][0]:+.2f}'
                        for mem in MEMORY)
        txt.append(f'`{name[h]}`' + ('' if testable else ' (NOT TESTABLE: joint − fine-tuning is not real on a '
                                     'validation set)') + ', ER* (seen): ' + ', '.join(part) + f'; PDCL: {pd_}')
    rows.append(['(c)', 'At every memory size the share of the gap closed is smaller on validation-unseen than on '
                        'validation-seen', verdict(all(cells)) if cells else '**not testable**',
                 f'{sum(cells)} of {len(cells)} testable cells smaller on unseen. ' + '; '.join(txt)])
    # (d)
    d = {(h, m, mem): diff(df, h, PDCL, m, mem, U) for h in G for m in STAR.values() for mem in MEMORY}
    null = lambda h: all(not real(*d[h, PRACT, mem]) for mem in MEMORY[:3])
    strict = null('seed') and null('seed_random') and neg(d['seed_random', PRACT, 'full'])
    narrow = null('seed_random') and neg(d['seed_random', PRACT, 'full'])
    rows.append(['(d)', 'On validation-unseen, PDCL − ER at the best weight is within two standard errors of zero at '
                        'memory 200 to 3,000 and negative beyond two standard errors at full memory on `seed:random`',
                 verdict(strict) + f' (narrower reading, `seed:random` only: {"held" if narrow else "failed"})',
                 '; '.join(f'`{name[h]}`: PDCL − ER* (seen) ' + ', '.join(f'{LABEL[mem]}: {spm(*d[h, PRACT, mem])}' for mem in MEMORY)
                           + '; PDCL − ER* (unseen) ' + ', '.join(f'{LABEL[mem]}: {spm(*d[h, STAR["unseen"], mem])}' for mem in MEMORY)
                           for h in G)])
    # (e)
    e = {(h, s, m, mem): diff(df, h, m, FT, mem, f'acc_{s}_3') for h in G for s in SETS for m in (PDCL, 'ER w=1')
         for mem in MEMORY}
    p_cells = [not neg(e[h, s, PDCL, mem]) for h in G for s in SETS for mem in MEMORY]
    r_cells = [neg(e[h, s, 'ER w=1', mem]) for h in G for s in SETS for mem in MEMORY[1:]]
    txt = []
    for m in (PDCL, 'ER w=1'):
        for h in G:
            for s in SETS:
                txt.append(f'{m} − FT on task 3, `{name[h]}`, {s}: '
                           + ', '.join(f'{LABEL[mem]}: {spm(*e[h, s, m, mem])}' for mem in MEMORY))
    rows.append(['(e)', 'PDCL does not lose accuracy on the newest task on either validation set at any memory size, '
                        'and ER at weight 1 does from memory 1,000 on', verdict(all(p_cells) and all(r_cells)),
                 f'PDCL part {"held" if all(p_cells) else "failed"}: no real loss in {sum(p_cells)} of {len(p_cells)} cells. '
                 f'ER part {"held" if all(r_cells) else "failed"}: real loss in {sum(r_cells)} of {len(r_cells)} cells. '
                 + '; '.join(txt)])
    out.append(md(['#', 'Prediction', 'Outcome', 'Numbers'], rows))

    # ---- cross-check against M1 --------------------------------------------
    m1 = Path('results/m1_runs.csv')
    if m1.exists():
        old = pd.read_csv(m1)
        rows = []
        for g in G:
            for o, m, mem in (('ERM', JOINT, ''), ('Finetune', FT, ''), ('ER__w1_full', 'ER w=1', 'full'),
                              ('PDCL_RS', PDCL, '200')):
                for s in SETS:
                    a = seeds(df, g, m, mem, f'final_acc_{s}')
                    b = old[(old.group == g) & (old.method == o)].set_index('seed')[f'final_acc_{s}'].sort_index()
                    rows.append([f'`{name[g]}`', m + (f', memory {LABEL[mem]}' if mem else ''), SETNAME[s],
                                 pm(*ms(a)), pm(*ms(b)), spm(*ms(a - b)), f'{(a - b).abs().max():.2f}'])
        count[0] += 1
        out.append(f'### T{count[0]}. Cross-check: the four arms M1 also ran (same seeds, split and settings; only '
                   'the composition of the training batch differs)\n\n'
                   + md(['Stream', 'Arm', 'Scored on', 'U1', 'M1', 'U1 − M1 (paired)', 'max abs difference'], rows))
    return '\n'.join(out)


def main():
    if '--cached' in sys.argv:
        df = pd.read_csv('results/u1_runs.csv', dtype={'memory': str}, keep_default_na=False,
                         na_values={c: [''] for c in pd.read_csv('results/u1_runs.csv', nrows=0).columns
                                    if c not in ('memory', 'method', 'group')})
    else:
        df = load()
        assert len(df) == N_RUNS, len(df)
        df.to_csv('results/u1_runs.csv', index=False)
    text = tables(df)
    Path('results/u1_tables.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
