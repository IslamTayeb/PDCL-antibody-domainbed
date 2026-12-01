"""A7, more natural streams ('seed', 'family'): every number of findings/findings_a7.md.

    python -m domainbed.scripts.a7_analysis --stream   # metadata and stream properties (no runs needed)
    python -m domainbed.scripts.a7_analysis            # stream + runs

Stream properties are recomputed from the dataset and domainbed/streams.py. Run metrics are
recomputed from the raw runs under outputs/a7 (results.jsonl; archived as
results/runs_a7.tar.xz). Writes results/a7_stream.md, results/a7_runs.csv, results/a7_tables.md.

Methods: ERM (joint), Finetune, Finetune__bal (class-balanced loss, hparam balanced_loss),
ER, PDCL_RS; memory 200; seeds 0-9; 4,000 steps (1,000 per task). "a ± b" is mean ± standard
error over the ten seeds; differences are paired by seed; bold = beyond two standard errors.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed import streams
from domainbed.scripts import stream_analysis as sa

ROOT, DATA_DIR = Path('outputs/a7'), 'data'
STREAMS = ['seed', 'family']
REFERENCE = ['aglen', 'rounds', 'active']            # earlier streams, for comparison only
JOINT, FT, BAL, ER, PDCL = 'ERM', 'Finetune', 'Finetune__bal', 'ER', 'PDCL_RS'
METHODS = [JOINT, FT, BAL, ER, PDCL]
LABEL = {JOINT: 'Joint (ERM)', FT: 'Fine-tuning', BAL: 'Fine-tuning, balanced loss', ER: 'ER', PDCL: 'PDCL'}
T = 4


def md(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
                     + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


# --------------------------------------------------------------------------
# metadata and streams
# --------------------------------------------------------------------------
def load():
    df = streams.frame(DATA_DIR).copy()
    df['seed_ab'] = streams.seed_antibody(df)
    df['family'] = df['ag'].map(streams.antigen_families(df['ag'].unique()))
    return df


def pattern(rate):
    steps = np.diff(rate)
    if (steps > 0).all() or (steps < 0).all():
        return 'drifts (monotone)'
    if (np.sign(steps[1:]) != np.sign(steps[:-1])).all():
        return 'alternates (' + ', '.join(f'{s:+.3f}' for s in steps) + ')'
    return 'neither (' + ', '.join(f'{s:+.3f}' for s in steps) + ')'


def metadata_tables(df):
    out = ['## M1. Metadata columns\n\n' + md(
        ['Column', 'Distinct values', 'What it is'],
        [[c, df[c].nunique(), what] for c, what in (
            ('env', 'the design round (env0 to env3)'),
            ('target', 'antigen target label: ' + ', '.join(f'{k} {v}' for k, v in df['target'].value_counts().items())),
            ('ag', 'antigen sequence'), ('pdb', 'structure the complex was taken from'),
            ('fv_heavy_aho_seed', 'heavy chain of the seed antibody'),
            ('fv_light_aho_seed', 'light chain of the seed antibody'),
            ('seed_ab', 'seed antibody = heavy and light seed chain (derived)'),
            ('family', 'antigen family by sequence (derived, see M2)'),
            ('edist', 'edit distance of the design to its seed'),
            ('ddG', 'computed binding energy change (the label is its sign)'),
            ('is_more_stable', 'equals the label'), ('is_binder', 'the label'))])
        + '\nOther columns: ' + ', '.join(c for c in df.columns if c not in (
            'env', 'target', 'ag', 'pdb', 'fv_heavy_aho_seed', 'fv_light_aho_seed', 'seed_ab', 'family', 'edist',
            'ddG', 'is_more_stable', 'is_binder')) + ' (sequences and identifiers). **There is no design-method '
        'column**, so no `method` stream is built.\n']
    per_seed = df.groupby('seed_ab')
    first = lambda col: df.groupby(col)['env'].min().value_counts().sort_index()
    out.append(
        f'Seed antibodies: {df["seed_ab"].nunique()}, {per_seed.size().min()} to {per_seed.size().max()} examples each '
        f'(median {int(per_seed.size().median())}); {int((per_seed["ag"].nunique() == 1).sum())} of them are designed '
        f'against one antigen only, and every one has a single target label. First design round of a seed antibody: '
        + ', '.join(f'{k} {v}' for k, v in first('seed_ab').items()) + '. First design round of an antigen: '
        + ', '.join(f'{k} {v}' for k, v in first('ag').items()) + '.\n')
    fam = df.groupby('family').agg(n=('ag', 'size'), ags=('ag', 'nunique'), rate=('is_binder', 'mean'),
                                   first=('env', 'min'), pdb=('pdb', lambda s: ', '.join(sorted(set(s))[:4])),
                                   hiv=('target', lambda s: (s == 'HIV1').mean()))
    big = fam.sort_values('n', ascending=False).head(8)
    tgt = df.groupby('target').agg(n=('ag', 'size'), ags=('ag', 'nunique'), rate=('is_binder', 'mean'))
    out.append('## M2. Antigen families\n\n'
               'The only family-like column is `target`: ' + '; '.join(
                   f'{k}: {int(r.n)} examples ({r.n / len(df):.1%}), {int(r.ags)} antigens, binder rate {r.rate:.3f}'
                   for k, r in tgt.iterrows())
               + '. Two groups of 17% and 83% cannot make four tasks of equal size, and the larger label covers '
               'unrelated proteins. The label-free grouping used instead: two antigens are linked when the 4-mers they '
               'share are at least 30% of the distinct 4-mers of the shorter one; a family is a connected group of '
               f'linked antigens (`streams.antigen_families`). This gives **{len(fam)} families**, '
               f'{int((fam.ags > 1).sum())} of them with more than one antigen; first design round of a family: '
               + ', '.join(f'{k} {v}' for k, v in fam['first'].value_counts().sort_index().items())
               + '. The largest:\n\n' + md(
                   ['Family (first structures)', 'Examples', 'Antigens', 'Binder rate', 'First round', 'HIV-1 label share'],
                   [[r.pdb, r.n, r.ags, f'{r.rate:.3f}', r.first, f'{r.hiv:.2f}'] for r in big.itertuples()]))
    rows = []
    ags = df['ag'].unique()
    for k in (3, 4, 5):
        for th in (0.2, 0.3, 0.5):
            f = pd.Series(streams.antigen_families(ags, k, th))
            n = df['ag'].map(f).value_counts()
            rows.append([k, th, f.nunique(), int((f.value_counts() > 1).sum()), n.iloc[0], n.iloc[1]])
    out.append('How much the families depend on the two constants:\n\n' + md(
        ['k', 'Threshold', 'Families', 'With more than one antigen', 'Largest (examples)', 'Second largest'], rows))
    return '\n'.join(out)


def stream_tables(df, name):
    task = streams.task_ids(DATA_DIR, name)
    rate = np.array([df.loc[task == k, 'is_binder'].mean() for k in range(T)])
    env = pd.crosstab(task, df['env'], normalize='index')
    out = [f'## Stream `{name}`\n\n' + md(
        ['Task', 'Examples', 'Binder rate', 'Change', 'Seed antibodies', 'Antigens', 'Families', 'HIV-1 share',
         'Share from env0 / env1 / env2 / env3'],
        [[k, int((task == k).sum()), f'{rate[k]:.3f}', '' if k == 0 else f'{rate[k] - rate[k - 1]:+.3f}',
          df.loc[task == k, 'seed_ab'].nunique(), df.loc[task == k, 'ag'].nunique(),
          df.loc[task == k, 'family'].nunique(), f"{(df.loc[task == k, 'target'] == 'HIV1').mean():.3f}",
          ' / '.join(f'{v:.2f}' for v in env.loc[k])] for k in range(T)])]
    swing = rate.max() - rate.min()
    out.append(f'Swing (highest minus lowest task binder rate): **{swing:.3f}**. Pattern: {pattern(rate)}. '
               f'Majority-class accuracy of the tasks: ' + ', '.join(f'{100 * max(r, 1 - r):.1f}' for r in rate) + '.\n')
    cols = (('ag', 'antigen'), ('seed_ab', 'seed antibody (heavy and light seed)'), ('family', 'antigen family'),
            ('fv_heavy_aho_seed', 'heavy seed chain'), ('fv_light_aho_seed', 'light seed chain'))
    shared = {c: [df.loc[task == k, c].isin(set(df.loc[task < k, c])).mean() for k in range(1, T)] for c, _ in cols}
    out.append('Share of each later task\'s examples whose group occurs in an earlier task:\n\n' + md(
        ['Group', 'Task 1', 'Task 2', 'Task 3'], [[label] + [f'{v:.3f}' for v in shared[c]] for c, label in cols]))
    return '\n'.join(out), rate, shared


def all_streams(df):
    out, rates = [], {}
    for name in STREAMS:
        text, rates[name], _ = stream_tables(df, name)
        out.append(text)
    rows = []
    for name in STREAMS + REFERENCE:
        _, rate, shared = stream_tables(df, name)
        rows.append([f'`{name}`', ', '.join(f'{r:.3f}' for r in rate), f'{rate.max() - rate.min():.3f}',
                     ', '.join(f'{v:.2f}' for v in shared['ag']), ', '.join(f'{v:.2f}' for v in shared['seed_ab']),
                     ', '.join(f'{v:.2f}' for v in shared['family'])])
    out.append('## Next to the earlier streams\n\n' + md(
        ['Stream', 'Binder rate of tasks 0 to 3', 'Swing', 'Antigen seen earlier (tasks 1, 2, 3)',
         'Seed antibody seen earlier', 'Family seen earlier'], rows))
    return '\n'.join(out), rates


# --------------------------------------------------------------------------
# the runs
# --------------------------------------------------------------------------
def seeds(df, m, value):
    return df[df['method'] == m].set_index('seed')[value].sort_index()


def stat(df, m, value):
    v = seeds(df, m, value)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def diff(df, a, b, value='final_acc'):
    d = (seeds(df, a, value) - seeds(df, b, value)).dropna()
    assert len(d) == 10, (a, b, len(d))
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def real(v):
    return abs(v[0]) > 2 * v[1]


def pm(v, bold=False, sign=False):
    s = f'{v[0]:+.2f} ± {v[1]:.2f}' if sign else f'{v[0]:.2f} ± {v[1]:.2f}'
    return f'**{s}**' if bold and real(v) else s


def sign_of(v):
    return 'positive and real' if v[0] > 2 * v[1] else 'negative and real' if v[0] < -2 * v[1] else 'null'


# Registered in findings/findings_a7.md, section 4, before any run: (lo, hi) ranges per stream.
RANGES = {
    'seed': {'forget': (2, 5), 'er': (-2.5, -0.5), 'bal': (-1.5, 0.3), 'joint': (1.5, 3.5)},
    'family': {'forget': (2.5, 6), 'er': (-3, -1), 'bal': (-1.5, 0.3), 'joint': (1.5, 3.5)},
}


def run_tables(df, name, rate):
    out = [f'# Stream `{name}`\n']
    seq = [FT, BAL, ER, PDCL]
    out.append('## T1. Final accuracy, forgetting and learned accuracy\n\n' + md(
        ['Method', 'Final accuracy (%)', 'Forgetting (points)', 'Learned accuracy (%)']
        + [f'Task {k} final (%)' for k in range(T)],
        [[LABEL[m], pm(stat(df, m, 'final_acc'))]
         + (['n/a', 'n/a'] if m == JOINT else [pm(stat(df, m, 'forgetting')), pm(stat(df, m, 'learned_acc'))])
         + [pm(stat(df, m, f'acc_{k}')) for k in range(T)] for m in METHODS])
        + '\nForgetting and learned accuracy are not defined for joint training. Majority-class accuracy of the '
        'tasks: ' + ', '.join(f'{100 * max(r, 1 - r):.1f}' for r in rate) + '.\n')
    pairs = [(ER, FT), (PDCL, FT), (BAL, FT), (JOINT, FT), (PDCL, ER), (BAL, ER)]
    cols = ['final_acc', 'forgetting', 'learned_acc'] + [f'acc_{k}' for k in range(T)]
    names = ['Final accuracy', 'Forgetting', 'Learned accuracy'] + [f'Task {k} final' for k in range(T)]
    out.append('## T2. Paired differences (points)\n\n' + md(
        ['Difference'] + names,
        [[f'{LABEL[a]} − {LABEL[b]}'] + [
            'n/a' if JOINT in (a, b) and c in ('forgetting', 'learned_acc') else pm(diff(df, a, b, c), True, True)
            for c in cols] for a, b in pairs]))
    out.append('## T3. Forgetting per task (best accuracy at the end of a phase minus final accuracy, points)\n\n'
               + md(['Method'] + [f'Task {k}' for k in range(T - 1)],
                    [[LABEL[m]] + [pm(stat(df, m, f'forget_{k}')) for k in range(T - 1)] for m in seq]))
    p, e = df[df['method'] == PDCL], df[df['method'] == ER]
    sem = lambda v: f'{v.mean():.4f} ± {v.std(ddof=1) / np.sqrt(len(v)):.4f}'
    out.append('## T4. PDCL\'s dual variables and memory\n\n' + md(
        ['Task k', 'Dual at the last step', 'Dual, mean over checkpoints after its phase',
         'Largest over seeds (last step)', 'Constraint level ε', 'Replay loss, last 250 steps',
         'Stored examples (PDCL)', 'Stored examples (ER)'],
        [[k, sem(p[f'dual_{k}']), sem(p[f'dual_mean_{k}']), f"{p[f'dual_{k}'].max():.4f}", sem(p[f'eps_{k}']),
          sem(p[f'replay_loss_{k}']), f"{p[f'buf_{k}'].mean():.1f}", f"{e[f'buf_{k}'].mean():.1f}"]
         for k in range(T - 1)]))

    er, pd_, bal, jf = diff(df, ER, FT), diff(df, PDCL, FT), diff(df, BAL, FT), diff(df, JOINT, FT)
    ftf = stat(df, FT, 'forgetting')
    dmax = max(p[f'dual_mean_{k}'].mean() for k in range(T - 1))
    R = RANGES[name]
    held = lambda ok: 'held' if ok else '**failed**'
    inside = lambda v, r: r[0] <= v <= r[1]
    swing = rate.max() - rate.min()
    rows = [
        ['0f', f'Swing {swing:.3f} is below 0.40, so like `aglen`: ER below fine-tuning', pm(er, sign=True),
         held(er[0] < -2 * er[1]) + f' ({sign_of(er)})'],
        ['0f', 'and PDCL at fine-tuning (within two standard errors)', pm(pd_, sign=True),
         held(not real(pd_)) + f' ({sign_of(pd_)})'],
        ['A7.1', f'Fine-tuning forgets {R["forget"][0]} to {R["forget"][1]} points', pm(ftf),
         held(inside(ftf[0], R['forget']))],
        ['A7.2', f'ER − fine-tuning: negative and real, {R["er"][0]} to {R["er"][1]}', pm(er, sign=True),
         held(er[0] < -2 * er[1] and inside(er[0], R['er'])) + f' ({sign_of(er)}, '
         f'{"inside" if inside(er[0], R["er"]) else "outside"} the range)'],
        ['A7.3', 'PDCL − fine-tuning: a null, mean within ±0.5', pm(pd_, sign=True),
         held(not real(pd_) and abs(pd_[0]) <= 0.5) + f' ({sign_of(pd_)})'],
        ['A7.4', f'Balanced − fine-tuning: not a real gain, mean {R["bal"][0]} to +{R["bal"][1]}', pm(bal, sign=True),
         held(not bal[0] > 2 * bal[1] and inside(bal[0], R['bal'])) + f' ({sign_of(bal)})'],
        ['A7.5', f'Joint − fine-tuning: real, +{R["joint"][0]} to +{R["joint"][1]}', pm(jf, sign=True),
         held(jf[0] > 2 * jf[1] and inside(jf[0], R['joint'])) + f' ({sign_of(jf)})'],
        ['A7.6', 'PDCL\'s dual variables stay below 0.1 (mean after the phase, every task)',
         f'largest task mean {dmax:.4f}', held(dmax < 0.1)],
    ]
    out.insert(1, '## Predictions\n\n"0f": the rule registered in findings/findings.md before the streams existed. "A7.x": '
               'registered in findings/findings_a7.md after the streams were measured and before any method was run.\n\n'
               + md(['Registered', 'Prediction', 'Observed', 'Outcome'], rows))
    repaired = {m: diff(df, m, FT) for m in (ER, PDCL)}
    return '\n'.join(out), {'forget': ftf, 'gain': repaired, 'jf': jf}


def posthoc(df, runs):
    """Not registered: looked at after the results, to say why `seed` forgets and `family` does not."""
    y = df['is_binder'].astype(float)
    rows = []
    for col, label in (('env', 'design round'), ('target', 'target label'), ('family', 'antigen family'),
                       ('ag', 'antigen'), ('seed_ab', 'seed antibody')):
        r, n = y.groupby(df[col]).transform('mean'), y.groupby(df[col]).transform('size')
        loo = (r * n - y) / (n - 1).clip(lower=1)        # the group's rate without the example itself
        rows.append([label, df[col].nunique(), f'{((r - y.mean()) ** 2).mean() / y.var(ddof=0):.3f}',
                     f'{100 * ((loo > 0.5) == (y > 0.5))[n > 1].mean():.1f}'])
    out = ['## X1. How much of the label each grouping carries (dataset only)\n\n' + md(
        ['Grouping', 'Groups', 'Share of the label variance between groups',
         'Accuracy of "the majority label of the example\'s group, the example left out" (%)'], rows)]
    rows = []
    for name in STREAMS + ['aglen', 'rounds']:
        task = streams.task_ids(DATA_DIR, name)
        cells = []
        for col in ('ag', 'family'):
            share, conflict = [], []
            for k in range(T - 1):
                a, b = df[task == k], df[task > k]
                both = a[col].isin(set(b[col]))
                share.append(both.mean())
                if both.any():
                    ra, rb = a.groupby(col)['is_binder'].mean(), b.groupby(col)['is_binder'].mean()
                    conflict.append((a.loc[both, col].map(ra) - a.loc[both, col].map(rb)).abs().mean())
            cells += [f'{np.mean(share):.2f}', f'{np.mean(conflict):.3f}' if conflict else 'n/a']
        ft = runs[(runs['group'] == name) & (runs['method'] == FT)]['forgetting'] if name in STREAMS else None
        rows.append([f'`{name}`'] + cells + [pm((ft.mean(), ft.std(ddof=1) / np.sqrt(len(ft)))) if ft is not None
                                             else {'aglen': '3.18 (E1)', 'rounds': '3.80 (E1)'}[name]])
    out.append('## X2. Inputs that come back with other labels\n\nFor each task k but the last: the share of its '
               'examples whose antigen (or family) occurs again in a later task, and, over those examples, the mean '
               'absolute difference between that antigen\'s (family\'s) binder rate in task k and in the later tasks. '
               'Averaged over k = 0, 1, 2.\n\n' + md(
                   ['Stream', 'Antigen occurs later (share)', 'Binder-rate gap on those antigens',
                    'Family occurs later (share)', 'Binder-rate gap on those families', 'Fine-tuning forgets'], rows))
    rows = []
    for name in STREAMS:
        for m in (FT, ER, PDCL):
            acc = []
            for d in sorted((ROOT / name / m).glob('env-1_seed*')):
                recs = {r['step']: r for r in map(json.loads, open(d / 'results.jsonl'))}
                acc.append([[100 * recs[s][f'env{e}_out_acc'] for e in range(T)] for s in (1000, 2000, 3000, 3999)])
            acc = np.mean(acc, 0)
            for i in range(T):
                rows.append([f'`{name}`', LABEL[m], f'end of phase {i}'] + [f'{v:.1f}' for v in acc[i]])
    out.append('## X3. Validation accuracy of every task at the end of every phase (%, mean over seeds)\n\n' + md(
        ['Stream', 'Method', 'When', 'Task 0', 'Task 1', 'Task 2', 'Task 3'], rows))
    return '# Not registered: why `seed` forgets\n\n' + '\n'.join(out)


def main():
    df = load()
    stream_text, rates = all_streams(df)
    text = ('# A7: metadata and the streams `seed` and `family`\n\nWritten by '
            '`python -m domainbed.scripts.a7_analysis` from the dataset and `domainbed/streams.py`; no runs.\n\n'
            + metadata_tables(df) + '\n' + stream_text)
    Path('results/a7_stream.md').write_text(text)
    print(text)
    if '--stream' in sys.argv:
        return
    runs = sa.table(ROOT)
    assert (runs['steps'] == 4000).all()
    runs.to_csv('results/a7_runs.csv', index=False)
    parts, summary = [], {}
    for name in STREAMS:
        d = runs[runs['group'] == name]
        n = d.groupby('method').size()
        assert sorted(n.index) == sorted(METHODS) and (n == 10).all() and (d['stream'] == name).all(), n
        t, summary[name] = run_tables(d, name, rates[name])
        parts.append(t)
    rows = []
    for name in STREAMS:
        s = summary[name]
        best = max((ER, PDCL), key=lambda m: s['gain'][m][0])
        ok = s['forget'][0] >= 6 and s['gain'][best][0] >= 1 and s['gain'][best][0] > 2 * s['gain'][best][1]
        rows.append([f'`{name}`', pm(s['forget']), pm(s['jf'], True, True), pm(s['gain'][ER], True, True),
                     pm(s['gain'][PDCL], True, True), 'yes' if ok else 'no'])
    verdict = ('## A7.7. Does a natural grouping produce forgetting that a memory method repairs?\n\n'
               'Registered: no. "Yes" would need fine-tuning to forget at least 6 points and ER or PDCL to gain at '
               'least 1 point over fine-tuning beyond two standard errors.\n\n' + md(
                   ['Stream', 'Fine-tuning forgets', 'Joint − fine-tuning', 'ER − fine-tuning', 'PDCL − fine-tuning',
                    'Forgetting repaired by a memory method'], rows))
    text = ('# A7 tables\n\nWritten by `python -m domainbed.scripts.a7_analysis` from the raw runs under '
            f'`outputs/a7` ({len(runs)} runs: five methods, seeds 0-9, 4,000 steps, memory 200, streams `seed` and '
            '`family`). Mean ± standard error over seeds; differences are paired by seed; bold = beyond two standard '
            'errors.\n\n' + verdict + '\n' + '\n'.join(parts) + '\n' + posthoc(df, runs))
    Path('results/a7_tables.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
