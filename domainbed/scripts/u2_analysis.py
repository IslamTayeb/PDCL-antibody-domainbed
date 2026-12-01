"""U2, the paper's metric on the natural streams A2 did not cover: tables from the raw runs.

    python -m domainbed.scripts.u2_analysis

Design and predictions (a) to (e): findings/findings.md, section 0j, followed without change.
Protocol copied from A2 (results/a2_sweeps.json): one task held out (all four
choices), the three others trained in stream order, 1,000 steps each (3,000 steps),
checkpoint every 100 steps, seeds 0-9, default hyperparameters; memory 200 unless
varied; memory 1,000 = buffer_size 1000 (default pool_size 1000); full = full_memory.
Spec: results/u2_sweeps.json.

Reads outputs/u2/<stream>/<method[__tag]>/env<e>_seed<s>/results.jsonl (falls back
to results/u2_runs.csv when the raw runs are absent). Writes results/u2_runs.csv
and results/u2_tables.md.

Metrics of a run (stream_analysis.run_row):
    test_acc       accuracy on the held-out task (all of its examples) of the
                   checkpoint with the lowest validation loss inside the final
                   phase (any checkpoint for joint ERM): the paper's metric, "new"
    test_acc_last  the same at the last step
    final_acc      validation accuracy at the last step, averaged over the three
                   training tasks ("bridge": the old kind of metric on the new runs)
"old" is the whole-stream final accuracy of the existing run tables (four tasks,
4,000 steps): seed: results/a7_runs.csv (joint, fine-tuning, ER, PDCL at memory
200) and results/s2_runs.csv (the other arms; differences against S2's own
fine-tuning runs); seed:random: results/s3_runs.csv; family: results/a7_runs.csv;
active: results/p2_runs.csv. Arms without an old run are printed as "—".

Every difference is paired by seed; the four held-out tasks are averaged within a
seed first; "a ± b" is mean ± standard error over the ten seeds (std/sqrt(10),
ddof = 1); bold = beyond two standard errors ("real"); anything else is a null.
A cell is printed only when all ten seeds (and all held-out tasks) are finished.
Comparisons between different sets of runs (U2 against M1, new against old levels)
are differences of means with the two standard errors added in quadrature.

HOW EACH REGISTERED PREDICTION IS READ (fixed and committed before any U2 result
was read; see predictions()):

(a) Streams seed, seed:random, family; memory 200; stream averages. Arms: ER (w=1),
    ER w=0.03, ER w=0.3, PDCL. HELD iff no arm is above fine-tuning beyond two
    standard errors on any of the three streams and PDCL is not below fine-tuning
    beyond two standard errors on any of them (ER below fine-tuning is allowed by
    the text). 12 cells.
(b) Streams seed, seed:random; arms joint, fine-tuning, ER (w=1, 200), PDCL (200).
    HELD iff every one of the 8 mean held-out accuracies lies in [58, 63] and is at
    least 3 points below the old whole-stream final accuracy of the same arm, the
    gap being beyond two standard errors (unpaired).
(c) Two halves, both needed. (c1) PDCL at memory 1,000 and full is not above
    fine-tuning beyond two standard errors on any of the four streams (8 cells).
    (c2) ER with full memory is above fine-tuning beyond two standard errors on
    seed:random and on none of seed, family, active. ER at memory 1,000 is reported
    and not part of the reading.
(d) PDCL (memory 200, 1,000, full) is not below fine-tuning beyond two standard
    errors on any of the four streams: 12 stream-average cells. Cells by held-out
    task are reported next to it and are not part of the reading.
(e) Stream active, by held-out task, memory 200, comparisons ER - FT, PDCL - FT,
    joint - FT. With binder rates 0.54 / 0.75 / 0.52 / 0.29 every held-out task's
    rate differs from the last trained task's by at least 0.22, so the literal
    contrast (differs / does not differ) cannot be drawn on this stream. The
    prediction is therefore read through A2's label-prior account, which gives a
    sign for every held-out task: a method that retains earlier tasks predicts
    nearer the pooled binder rate of the three training tasks, fine-tuning nearer
    the rate of the last one; the method should gain where the pooled rate is
    nearer the held-out rate than the last task's rate is, and lose otherwise.
    HELD iff (i) at least one of the 12 by-task differences is real, (ii) every real
    one has the predicted sign, and (iii) for every comparison that has a real
    by-task difference, the largest absolute difference is on the held-out task
    whose rate is furthest from the last trained task's. No real by-task difference
    = FAILED (there is nothing to carry).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts.stream_analysis import run_row

ROOT = Path('outputs/u2')
RUNS = Path('results/u2_runs.csv')
STREAMS = ['seed', 'seed_random', 'family', 'active']
NAME = {'seed': 'seed', 'seed_random': 'seed:random', 'family': 'family', 'active': 'active'}
# run directory -> label
ARMS = {'ERM': 'Joint', 'Finetune': 'Fine-tuning', 'ER': 'ER w=1, memory 200', 'ER__w0.03': 'ER w=0.03, memory 200',
        'ER__w0.3': 'ER w=0.3, memory 200', 'PDCL_RS': 'PDCL, memory 200', 'ER__buf1000': 'ER w=1, memory 1,000',
        'PDCL_RS__buf1000': 'PDCL, memory 1,000', 'ER__full': 'ER w=1, full memory',
        'PDCL_RS__full': 'PDCL, full memory'}
MEM = {'200': '', '1,000': '__buf1000', 'full': '__full'}
# the old run of an arm on 'seed' in S2's table: (method, memory)
S2_ARM = {'ERM': ('Joint (ERM)', None), 'Finetune': ('Fine-tuning', None), 'ER': ('ER w=1', '200'),
          'ER__w0.03': ('ER w=0.03', '200'), 'ER__w0.3': ('ER w=0.3', '200'), 'PDCL_RS': ('PDCL', '200'),
          'ER__buf1000': ('ER w=1', '1000'), 'PDCL_RS__buf1000': ('PDCL', '1000'), 'ER__full': ('ER w=1', 'full'),
          'PDCL_RS__full': ('PDCL', 'full')}
MAIN = ['ERM', 'Finetune', 'ER', 'PDCL_RS']
M1_ARM = {'ERM': 'ERM', 'Finetune': 'Finetune', 'ER__full': 'ER__w1_full', 'PDCL_RS': 'PDCL_RS'}

DF = None


# --------------------------------------------------------------------------
# runs
# --------------------------------------------------------------------------
def load():
    if ROOT.exists():
        rows = []
        for done in sorted(ROOT.rglob('done')):
            d = done.parent
            recs = [json.loads(l) for l in open(d / 'results.jsonl')]
            row = {'group': d.parent.parent.name, 'method': d.parent.name} | run_row(recs)
            duals = [row[k] for k in row if k.startswith('dual_mean_')]
            row['dual_mean'] = float(np.mean(duals)) if duals else np.nan
            args = recs[-1]['args']
            row['n_ckpt'] = len(recs)
            row['hparams'] = json.dumps(args.get('hparams'))
            row['checkpoint_freq'] = args.get('checkpoint_freq')
            row['code_hash'] = args.get('code_hash')
            rows.append(row)
        df = pd.DataFrame(rows).sort_values(['group', 'method', 'env', 'seed']).reset_index(drop=True)
        df.round(5).to_csv(RUNS, index=False)
    return pd.read_csv(RUNS)


def new(g, m, value='test_acc', envs=None):
    """Per-seed value of an arm on a stream, averaged over the held-out tasks; None if incomplete."""
    d = DF[(DF.group == g) & (DF.method == m)]
    if envs is not None:
        d = d[d.env.isin(envs)]
    c = d.groupby('seed')[value].agg(['mean', 'count'])
    c = c[c['count'] == (len(envs) if envs is not None else 4)]
    return c['mean'].sort_index() if len(c) == 10 else None


def old_tables():
    """old(g, m) -> (per-seed whole-stream final accuracy of the arm, of fine-tuning in the same table) or (None, None)."""
    a7, s3, p2 = (pd.read_csv(f'results/{f}_runs.csv') for f in ('a7', 's3', 'p2'))
    s2 = pd.read_csv('results/s2_runs.csv', dtype={'memory': str})
    s = lambda d: (d.set_index('seed')['final_acc'].sort_index() if len(d) == 10 else None)
    plain = {'seed': a7, 'family': a7, 'seed_random': s3, 'active': p2}

    def old(g, m, s2_only=False):
        if m in MAIN and not s2_only:
            t = plain[g]
            return s(t[(t.group == g) & (t.method == m)]), s(t[(t.group == g) & (t.method == 'Finetune')])
        if g == 'seed':
            meth, mem = S2_ARM[m]
            return (s(s2[(s2.group == 'seed') & (s2.method == meth) & (s2.memory == mem)]),
                    s(s2[(s2.group == 'seed') & (s2.method == 'Fine-tuning')]))
        return None, None
    return old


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


def unpaired(a, b):
    """Difference of two means from different sets of runs; standard errors in quadrature."""
    if a is None or b is None:
        return None
    return a[0] - b[0], float(np.hypot(a[1], b[1]))


def real(c):
    return c is not None and abs(c[0]) > 2 * c[1]


def pm(c, nd=2):
    return '—' if c is None else f'{c[0]:.{nd}f} ± {c[1]:.{nd}f}'


def spm(c, nd=2):
    if c is None:
        return '—'
    t = f'{c[0]:+.{nd}f} ± {c[1]:.{nd}f}'
    return f'**{t}**' if real(c) else t


def md(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


def reading(old, new_):
    if old is None or new_ is None:
        return '—'
    if real(old) and real(new_):
        return 'holds' if np.sign(old[0]) == np.sign(new_[0]) else 'REVERSES'
    if real(old):
        return 'weakens to a null'
    if real(new_):
        return 'null before, real now'
    return 'null in both'


# --------------------------------------------------------------------------
# stream facts
# --------------------------------------------------------------------------
def binder_rates():
    """{stream: (binder rate of each task, number of examples of each task)}; needs the data."""
    from domainbed import streams
    y = streams.frame('data')['is_binder'].values.astype(float)
    out = {}
    for g in STREAMS:
        task = streams.task_ids('data', NAME[g])
        out[g] = ([float(y[task == k].mean()) for k in range(4)], [int((task == k).sum()) for k in range(4)])
    return out


def prior(rates, sizes, e):
    """For held-out task e: its rate, the rate of the last trained task, the pooled rate of the three
    training tasks, and the sign the label-prior account gives a memory method minus fine-tuning."""
    train = [k for k in range(4) if k != e]
    last = rates[train[-1]]
    pooled = float(np.average([rates[k] for k in train], weights=[sizes[k] for k in train]))
    sign = int(np.sign(abs(last - rates[e]) - abs(pooled - rates[e])))
    return rates[e], last, pooled, sign


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def level_table(O):
    rows = []
    for g in STREAMS:
        for m, lab in ARMS.items():
            o = ms(O(g, m)[0])
            n = ms(new(g, m))
            rows.append([NAME[g], lab, pm(n), pm(o), spm(unpaired(n, o)), pm(ms(new(g, m, 'test_acc_last'))),
                         pm(ms(new(g, m, 'final_acc'))),
                         pm(ms(new(g, m, 'dual_mean')), 3) if m.startswith('PDCL') else ''])
    return md(['Stream', 'Arm', 'New: held-out test accuracy', 'Old: whole-stream final accuracy',
               'New − old (unpaired)', 'New, last step', 'Bridge: final accuracy of the three training tasks',
               'PDCL mean dual variable'], rows)


def main_table(O):
    """The compact table of the report: one row per stream and arm."""
    rows = []
    for g in STREAMS:
        ft = new(g, 'Finetune')
        for m, lab in ARMS.items():
            o, oft = O(g, m)
            rows.append([NAME[g], lab, pm(ms(new(g, m))), pm(ms(o)),
                         '' if m == 'Finetune' else spm(diff(new(g, m), ft)),
                         '' if m == 'Finetune' else spm(diff(o, oft))])
    return md(['Stream', 'Arm', 'Held-out accuracy (new)', 'Whole-stream final accuracy (old)',
               'Arm − fine-tuning, new', 'Arm − fine-tuning, old'], rows)


def vs_ft_table(O):
    rows = []
    for g in STREAMS:
        ft = new(g, 'Finetune')
        for m, lab in ARMS.items():
            if m == 'Finetune':
                continue
            o, oft = O(g, m)
            do, dn = diff(o, oft), diff(new(g, m), ft)
            rows.append([NAME[g], lab, spm(do), spm(dn),
                         spm(diff(new(g, m, 'test_acc_last'), new(g, 'Finetune', 'test_acc_last'))),
                         spm(diff(new(g, m, 'final_acc'), new(g, 'Finetune', 'final_acc'))), reading(do, dn)])
    return md(['Stream', 'Arm − fine-tuning', 'Old: whole-stream final accuracy', 'New: held-out test accuracy',
               'New, last step', 'Bridge: final accuracy of the three training tasks', 'Reading (old → new)'], rows)


def pdcl_er_table(O):
    rows = []
    for g in STREAMS:
        for mem, suf in MEM.items():
            o = diff(O(g, 'PDCL_RS' + suf)[0], O(g, 'ER' + suf)[0])
            n = diff(new(g, 'PDCL_RS' + suf), new(g, 'ER' + suf))
            rows.append([NAME[g], f'PDCL − ER w=1, memory {mem}', spm(o), spm(n),
                         spm(diff(new(g, 'PDCL_RS' + suf, 'final_acc'), new(g, 'ER' + suf, 'final_acc'))),
                         reading(o, n)])
        for w in ('0.03', '0.3'):
            o = diff(O(g, 'PDCL_RS', True)[0], O(g, f'ER__w{w}')[0])     # both from S2 (seed only)
            n = diff(new(g, 'PDCL_RS'), new(g, f'ER__w{w}'))
            rows.append([NAME[g], f'PDCL − ER w={w}, memory 200', spm(o), spm(n),
                         spm(diff(new(g, 'PDCL_RS', 'final_acc'), new(g, f'ER__w{w}', 'final_acc'))), reading(o, n)])
    return md(['Stream', 'Difference', 'Old: whole-stream final accuracy', 'New: held-out test accuracy',
               'Bridge: final accuracy of the three training tasks', 'Reading (old → new)'], rows)


def memory_table():
    rows = []
    for g in STREAMS:
        for a, lab in (('ER', 'ER w=1'), ('PDCL_RS', 'PDCL')):
            rows.append([NAME[g], lab] + [spm(diff(new(g, a + MEM[m]), new(g, a))) for m in ('1,000', 'full')])
    return md(['Stream', 'Method', '1,000 − 200', 'full − 200'], rows)


def rate_table(R):
    rows = []
    for g in STREAMS:
        rates, sizes = R[g]
        for e in range(4):
            r, last, pooled, sign = prior(rates, sizes, e)
            train = [k for k in range(4) if k != e]
            rows.append([NAME[g], e, sizes[e], f'{r:.3f}', ' → '.join(f'{rates[k]:.3f}' for k in train),
                         f'{last:.3f}', f'{pooled:.3f}', f'{abs(last - r):.3f}', f'{abs(pooled - r):.3f}',
                         {1: 'gain', -1: 'loss', 0: 'none'}[sign]])
    return md(['Stream', 'Held-out task', 'Examples', 'Its binder rate', 'Rates trained on, in order',
               'Rate of the last trained task', 'Pooled rate of the three training tasks',
               '|last − held-out|', '|pooled − held-out|',
               'Label-prior account: a retaining method against fine-tuning'], rows)


BY_TASK = [('ERM', 'Finetune'), ('ER', 'Finetune'), ('PDCL_RS', 'Finetune'), ('PDCL_RS', 'ER'),
           ('ER__full', 'Finetune'), ('PDCL_RS__full', 'Finetune')]
SHORT = {'ERM': 'Joint', 'Finetune': 'FT', 'ER': 'ER', 'PDCL_RS': 'PDCL', 'ER__full': 'ER full',
         'PDCL_RS__full': 'PDCL full', 'ER__w0.03': 'ER w=0.03', 'ER__w0.3': 'ER w=0.3',
         'ER__buf1000': 'ER 1,000', 'PDCL_RS__buf1000': 'PDCL 1,000'}


def by_task_table(R, g):
    rates, sizes = R[g]
    rows = []
    for e in range(4):
        r, last, pooled, sign = prior(rates, sizes, e)
        rows.append([e, f'{r:.2f}', f'{last:.2f}', f'{pooled:.2f}']
                    + [pm(ms(new(g, m, envs=[e]))) for m in ('ERM', 'Finetune', 'ER', 'PDCL_RS', 'ER__full',
                                                             'PDCL_RS__full')]
                    + [spm(diff(new(g, a, envs=[e]), new(g, b, envs=[e]))) for a, b in BY_TASK])
    return md(['Held-out task', 'Its binder rate', 'Rate of last trained task', 'Pooled training rate',
               'Joint', 'FT', 'ER', 'PDCL', 'ER full', 'PDCL full']
              + [f'{SHORT[a]} − {SHORT[b]}' for a, b in BY_TASK], rows)


def by_task_all_arms(g):
    rows = []
    for m, lab in ARMS.items():
        rows.append([lab] + [pm(ms(new(g, m, envs=[e]))) for e in range(4)]
                    + ['' if m == 'Finetune' else spm(diff(new(g, m, envs=[e]), new(g, 'Finetune', envs=[e])))
                       for e in range(4)])
    return md(['Arm'] + [f'held-out {e}' for e in range(4)] + [f'− FT, held-out {e}' for e in range(4)], rows)


def m1_table():
    m1 = pd.read_csv('results/m1_runs.csv')
    col = lambda g, m, c: (lambda d: d.set_index('seed')[c].sort_index() if len(d) == 10 else None)(
        m1[(m1.group == g) & (m1.method == m)])
    rows, drows = [], []
    for g in ('seed', 'seed_random'):
        for m, mm in M1_ARM.items():
            u, s, n = ms(col(g, mm, 'final_acc_unseen')), ms(col(g, mm, 'final_acc_seen')), ms(new(g, m))
            rows.append([NAME[g], ARMS[m], pm(s), pm(u), pm(n), spm(unpaired(n, u)), spm(unpaired(n, s))])
            if m != 'Finetune':
                drows.append([NAME[g], f'{ARMS[m]} − fine-tuning',
                              spm(diff(col(g, mm, 'final_acc_seen'), col(g, 'Finetune', 'final_acc_seen'))),
                              spm(diff(col(g, mm, 'final_acc_unseen'), col(g, 'Finetune', 'final_acc_unseen'))),
                              spm(diff(new(g, m), new(g, 'Finetune')))])
    return ('### M-1. Levels (%)\n\nM1: four tasks, 4,000 steps, last step, 20% of the seed antibodies held out of '
            'training in every task; validation-unseen = the designs of those antibodies, from all four tasks. U2: a '
            'whole task (a quarter of the seed antibodies) held out, three tasks trained, checkpoint chosen by '
            'validation loss. The arms M1 ran: joint, fine-tuning, ER with full memory, PDCL at memory 200.\n\n'
            + md(['Stream', 'Arm', 'M1 validation-seen', 'M1 validation-unseen', 'U2 held-out task',
                  'U2 − M1 unseen (unpaired)', 'U2 − M1 seen (unpaired)'], rows)
            + '\n### M-2. Method minus fine-tuning (paired within each experiment)\n\n'
            + md(['Stream', 'Difference', 'M1 validation-seen', 'M1 validation-unseen', 'U2 held-out task'], drows))


def counts_table():
    c = DF.groupby(['group', 'method']).agg(runs=('seed', 'size'), seeds=('seed', 'nunique'),
                                            envs=('env', 'nunique'), ckpt_min=('n_ckpt', 'min'),
                                            ckpt_max=('n_ckpt', 'max'), steps=('steps', 'max'),
                                            hp=('hparams', lambda x: ' / '.join(sorted(set(map(str, x))))),
                                            code=('code_hash', lambda x: ' / '.join(sorted(set(map(str, x)))))
                                            ).reset_index()
    return md(['Stream', 'Run directory', 'Runs', 'Seeds', 'Held-out tasks', 'Checkpoints (min)', 'Checkpoints (max)',
               'Steps', 'hparams', 'Code hash'],
              [[NAME[r.group], r.method, r.runs, r.seeds, r.envs, r.ckpt_min, r.ckpt_max, r.steps, f'`{r.hp}`', r.code]
               for r in c.itertuples()])


# --------------------------------------------------------------------------
# registered predictions (findings/findings.md, 0j); readings in the module docstring
# --------------------------------------------------------------------------
def predictions(O, R):
    out, verdict = [], {}
    V = lambda ok, done=True: '—' if not done else ('**held**' if ok else '**failed**')

    # (a)
    parts, bad, done = [], [], True
    for g in ('seed', 'seed_random', 'family'):
        for m in ('ER', 'ER__w0.03', 'ER__w0.3', 'PDCL_RS'):
            d = diff(new(g, m), new(g, 'Finetune'))
            if d is None:
                done = False
                continue
            parts.append(f'`{NAME[g]}` {SHORT[m]} {spm(d)}')
            if real(d) and (d[0] > 0 or m == 'PDCL_RS'):
                bad.append(f'`{NAME[g]}` {SHORT[m]} {spm(d)}')
    verdict['a'] = V(not bad, done)
    out.append(f'**(a)** On `seed`, `seed:random`, `family` at memory 200, ER and PDCL are within two standard errors '
               f'of fine-tuning, or ER is below it; no method gains a real point: {verdict["a"]}. '
               f'Cells against it: {"; ".join(bad) if bad else "none"}. Arm − fine-tuning, held-out: '
               + '; '.join(parts) + '.')

    # (b)
    parts, oks, done = [], [], True
    for g in ('seed', 'seed_random'):
        for m in MAIN:
            n, o = ms(new(g, m)), ms(O(g, m)[0])
            if n is None or o is None:
                done = False
                continue
            gap = unpaired(o, n)
            in_range = 58 <= n[0] <= 63
            below = gap[0] >= 3 and real(gap)
            oks.append(in_range and below)
            parts.append(f'`{NAME[g]}` {SHORT[m]} {pm(n)} ({"inside" if in_range else "OUTSIDE"} 58–63; old final '
                         f'{pm(o)}, old − new {spm(gap)}, {"at least 3 and real" if below else "NOT at least 3 and real"})')
    verdict['b'] = V(all(oks), done)
    out.append(f'**(b)** Held-out accuracy on `seed` and `seed:random` is at the level of M1\'s validation-unseen '
               f'(58 to 63%), well below final accuracy on the usual split: {verdict["b"]} '
               f'({sum(oks)} of {len(oks)} cells meet both conditions). ' + '; '.join(parts) + '.')

    # (c)
    parts, bad1, done = [], [], True
    for g in STREAMS:
        for mem in ('1,000', 'full'):
            d = diff(new(g, 'PDCL_RS' + MEM[mem]), new(g, 'Finetune'))
            if d is None:
                done = False
                continue
            parts.append(f'`{NAME[g]}` PDCL {mem} {spm(d)}')
            if real(d) and d[0] > 0:
                bad1.append(f'`{NAME[g]}` PDCL {mem} {spm(d)}')
    er_full = {g: diff(new(g, 'ER__full'), new(g, 'Finetune')) for g in STREAMS}
    er_1000 = {g: diff(new(g, 'ER__buf1000'), new(g, 'Finetune')) for g in STREAMS}
    done = done and all(v is not None for v in er_full.values())
    gain = {g: real(er_full[g]) and er_full[g][0] > 0 for g in STREAMS}
    c2 = gain['seed_random'] and not any(gain[g] for g in STREAMS if g != 'seed_random')
    verdict['c'] = V(not bad1 and c2, done)
    out.append(f'**(c)** A larger memory brings no real gain over fine-tuning for PDCL on any of the four streams; '
               f'for full-memory ER it brings a real gain on `seed:random` only: {verdict["c"]}. '
               f'(c1) PDCL, no real gain in 8 cells: {V(not bad1, done)} (cells against it: '
               f'{"; ".join(bad1) if bad1 else "none"}); ' + '; '.join(parts) + '. '
               f'(c2) full-memory ER real gain on `seed:random` and nowhere else: {V(c2, done)}; ER full − FT: '
               + '; '.join(f'`{NAME[g]}` {spm(er_full[g])}' for g in STREAMS)
               + '. Not part of the reading, ER memory 1,000 − FT: '
               + '; '.join(f'`{NAME[g]}` {spm(er_1000[g])}' for g in STREAMS) + '.')

    # (d)
    parts, bad, done = [], [], True
    for g in STREAMS:
        for mem, suf in MEM.items():
            d = diff(new(g, 'PDCL_RS' + suf), new(g, 'Finetune'))
            if d is None:
                done = False
                continue
            parts.append(f'`{NAME[g]}` {mem} {spm(d)}')
            if real(d) and d[0] < 0:
                bad.append(f'`{NAME[g]}` memory {mem} {spm(d)}')
    task_bad = []
    for g in STREAMS:
        for suf in MEM.values():
            for e in range(4):
                d = diff(new(g, 'PDCL_RS' + suf, envs=[e]), new(g, 'Finetune', envs=[e]))
                if real(d) and d[0] < 0:
                    task_bad.append(f'`{NAME[g]}` {SHORT["PDCL_RS" + suf]}, held-out {e}: {spm(d)}')
    verdict['d'] = V(not bad, done)
    out.append(f'**(d)** PDCL is not below fine-tuning beyond two standard errors in any cell (12 stream-average '
               f'cells): {verdict["d"]}. Cells against it: {"; ".join(bad) if bad else "none"}. PDCL − FT: '
               + '; '.join(parts) + f'. Not part of the reading, the 48 cells by held-out task: real and negative in '
               f'{len(task_bad)}' + (': ' + '; '.join(task_bad) if task_bad else '') + '.')

    # (e)
    g = 'active'
    rates, sizes = R[g]
    far = int(np.argmax([abs(prior(rates, sizes, e)[1] - rates[e]) for e in range(4)]))
    parts, n_real, wrong, not_far, done = [], 0, [], [], True
    for a in ('ER', 'PDCL_RS', 'ERM'):
        ds = [diff(new(g, a, envs=[e]), new(g, 'Finetune', envs=[e])) for e in range(4)]
        if any(d is None for d in ds):
            done = False
            continue
        any_real = False
        for e, d in enumerate(ds):
            sign = prior(rates, sizes, e)[3]
            if real(d):
                n_real += 1
                any_real = True
                if np.sign(d[0]) != sign:
                    wrong.append(f'{SHORT[a]} − FT, held-out {e}: {spm(d)} (predicted {"gain" if sign > 0 else "loss"})')
        big = int(np.argmax([abs(d[0]) for d in ds]))
        if any_real and big != far:
            not_far.append(f'{SHORT[a]} − FT is largest on held-out {big}')
        parts.append(f'{SHORT[a]} − FT by held-out task 0 / 1 / 2 / 3: ' + ' / '.join(spm(d) for d in ds))
    ok = n_real > 0 and not wrong and not not_far
    verdict['e'] = V(ok, done)
    pred = ' / '.join({1: 'gain', -1: 'loss', 0: 'none'}[prior(rates, sizes, e)[3]] for e in range(4))
    out.append(f'**(e)** On `active` the differences between methods are carried by held-out tasks whose binder rate '
               f'differs from the last trained task\'s: {verdict["e"]}. Binder rates '
               + ' / '.join(f'{r:.2f}' for r in rates) + f'; distance of the held-out rate from the last trained '
               f'task\'s: ' + ' / '.join(f'{abs(prior(rates, sizes, e)[1] - rates[e]):.2f}' for e in range(4))
               + f' (furthest: held-out {far}); sign the label-prior account gives a retaining method against '
               f'fine-tuning: {pred}. (i) real by-task differences: {n_real} of 12; (ii) real ones with the wrong sign: '
               f'{"; ".join(wrong) if wrong else "none"}; (iii) comparisons whose largest difference is not on '
               f'held-out {far}: {"; ".join(not_far) if not_far else "none"}. ' + '. '.join(parts) + '.')
    return '\n\n'.join(out) + '\n', verdict


def main():
    global DF
    DF = load()
    O = old_tables()
    R = binder_rates()
    pred, verdict = predictions(O, R)
    parts = [
        '# U2. The paper\'s metric on `seed`, `seed:random`, `family`, `active`: tables\n',
        'Generated by `python -m domainbed.scripts.u2_analysis` from the raw runs (`outputs/u2`, per-run table '
        '`results/u2_runs.csv`) and the old run tables.\n',
        '**New** = the paper\'s metric: one task held out, three training tasks of 1,000 steps in stream order, test '
        'accuracy on the held-out task of the checkpoint with the lowest validation loss inside the final phase, '
        'averaged over the four held-out tasks within a seed. **Old** = whole-stream final accuracy (four tasks, '
        '4,000 steps, validation accuracy at the last step averaged over the tasks): `seed` from A7 (joint, '
        'fine-tuning, ER, PDCL at memory 200) and S2 (other arms, against S2\'s own fine-tuning), `seed:random` from '
        'S3, `family` from A7, `active` from P2. Differences are paired by seed, mean ± standard error over ten '
        'seeds; **bold** = beyond two standard errors; "—" = no such run.\n',
        '## 0. Main table\n', main_table(O),
        '## 1. Levels (%)\n', level_table(O),
        '## 2. Every arm minus fine-tuning\n', vs_ft_table(O),
        '## 3. PDCL minus ER\n', pdcl_er_table(O),
        '## 4. Larger memory minus memory 200, same method (held-out, paired)\n', memory_table(),
        '## 5. Binder rates of the held-out tasks\n',
        'The label-prior account of A2: fine-tuning predicts near the binder rate of the task it trained on last, a '
        'method that retains earlier tasks nearer the pooled rate of its three training tasks; the method gains '
        'where the pooled rate is the nearer of the two to the held-out task\'s rate.\n', rate_table(R),
    ]
    for g in STREAMS:
        parts += [f'### 5-{NAME[g]}. `{NAME[g]}` by held-out task: held-out test accuracy (%)\n', by_task_table(R, g),
                  f'All arms on `{NAME[g]}` by held-out task:\n', by_task_all_arms(g)]
    parts += ['## 6. Comparison with M1 (validation-unseen) on `seed` and `seed:random`\n', m1_table(),
              '## 7. Registered predictions (findings/findings.md, 0j)\n', pred,
              '## Runs\n', counts_table()]
    Path('results/u2_tables.md').write_text('\n'.join(parts))
    print(main_table(O))
    print(pred)
    print(len(DF), 'runs;', DF.n_ckpt.value_counts().to_dict(), 'checkpoints')


if __name__ == '__main__':
    main()
