"""V3, split-seed weight selection (re-analysis, no runs).

    python -m domainbed.scripts.v3_analysis

Every "method minus the best fixed replay weight" of E2, F1 and H1 picked the
weight on the ten seeds it was scored on, which favours replay. Here the weight
with the highest mean final accuracy on seeds 0-4 is scored on seeds 5-9 and the
reverse; the ten paired differences (method - ER at the chosen weight, one per
seed) give the split-seed mean ± standard error (std/sqrt(n), ddof=1).
The old number is recomputed next to it: weight picked on all ten seeds, paired
difference over the same ten seeds. A difference is "real" if |mean| > 2 SE.

Reads results/e2_runs_stream.csv, results/f1_runs.csv, results/h1_runs.csv;
writes results/v3_tables.md.
"""
import numpy as np
import pandas as pd

HALVES = [list(range(0, 5)), list(range(5, 10))]

E2_STREAMS = {'rounds': 'rounds', 'aglen': 'aglen', 'skew0.6': 'skew:0.6', 'skew0.8': 'skew:0.8',
              'skew0.95': 'skew:0.95'}
E2_ER = {w: f'ER__w{w}' for w in (0.01, 0.03, 0.1, 0.3, 1, 3)}
F1_STREAMS = {g: g.replace('skew', 'skew:') for g in ('skew0.7', 'skew0.8', 'skew0.9', 'skew0.95', 'aglen', 'rounds')}
F1_ER = {w: f'ER w={w}' for w in (0.03, 0.3, 1, 3)}
F1_METHODS = ['PDCL', 'PDCL oracle', 'PDCL split']
H1_STREAMS = {'rounds': 'rounds', 'rounds3210': 'rounds:3210', 'aglen': 'aglen', 'target': 'target'}
H1_ER = {w: f'ER__w{w}' for w in (0.03, 0.3, 1)}


def ms(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def real(m, s):
    return abs(m) > 2 * s


def pm(m, s):
    t = f'{m:+.2f} ± {s:.2f}'
    return f'**{t}**' if real(m, s) else t


def pick(er, seeds):
    """Weight with the highest mean final accuracy on the given seeds (first one on a tie)."""
    return max(er.columns, key=lambda w: er.loc[seeds, w].mean())


def compare(sub, method, er_names):
    """sub: the runs of one stream (and memory size). Returns the old and the split-seed numbers."""
    acc = sub.pivot(index='seed', columns='method', values='final_acc')
    assert list(acc.index) == list(range(10)), 'expected seeds 0-9'
    er = acc[list(er_names.values())].rename(columns={v: k for k, v in er_names.items()})
    assert not er.isna().any().any() and not acc[method].isna().any()
    d = er.rsub(acc[method], axis=0)                       # method - ER(w), per seed and weight
    d.columns = er.columns = [f'{w:g}' for w in er.columns]
    w_all = pick(er, list(acc.index))
    w = [pick(er, h) for h in HALVES]                      # picked on 0-4, picked on 5-9
    split = pd.concat([d.loc[HALVES[1], w[0]], d.loc[HALVES[0], w[1]]])
    assert len(split) == 10
    return {'old': ms(d[w_all]), 'w_old': w_all, 'split': ms(split), 'w_a': w[0], 'w_b': w[1],
            'on_b': d.loc[HALVES[1], w[0]].mean(), 'on_a': d.loc[HALVES[0], w[1]].mean()}


def change(old, new):
    if np.sign(old[0]) != np.sign(new[0]):
        return 'sign changed' + (' (real → real)' if real(*old) and real(*new) else
                                 ' (was real)' if real(*old) else ' (now real)' if real(*new) else ' (null both)')
    if real(*old) and not real(*new):
        return 'lost significance'
    if real(*new) and not real(*old):
        return 'gained significance'
    return ''


def collect():
    rows = []
    e2 = pd.read_csv('results/e2_runs_stream.csv')
    for g, name in E2_STREAMS.items():
        rows.append({'exp': 'E2', 'stream': name, 'memory': 200, 'method': 'PDCL',
                     **compare(e2[e2.group == g], 'PDCL_RS', E2_ER)})
    f1 = pd.read_csv('results/f1_runs.csv')
    for b in (200, 1000):
        for g, name in F1_STREAMS.items():
            for m in F1_METHODS:
                rows.append({'exp': 'F1', 'stream': name, 'memory': b, 'method': m,
                             **compare(f1[(f1.group == g) & (f1.buffer == b)], m, F1_ER)})
    h1 = pd.read_csv('results/h1_runs.csv')
    for g, name in H1_STREAMS.items():
        rows.append({'exp': 'H1', 'stream': name, 'memory': 200, 'method': 'PDCL',
                     **compare(h1[h1.group == g], 'PDCL_RS', H1_ER)})
    df = pd.DataFrame(rows)
    df['change'] = [change(o, n) for o, n in zip(df.old, df.split)]
    return df


def table(d):
    out = ['| Stream | Memory | Method | Old, same seeds | w (all ten) | Split seeds | w on 0–4 | w on 5–9 | '
           'scored on 5–9 | scored on 0–4 | Change |', '|' + '---|' * 11]
    for r in d.itertuples():
        out.append(f'| {r.stream} | {r.memory} | {r.method} | {pm(*r.old)} | {r.w_old} | {pm(*r.split)} | '
                   f'{r.w_a} | {r.w_b} | {r.on_b:+.2f} | {r.on_a:+.2f} | {r.change} |')
    return '\n'.join(out) + '\n'


def predictions(df):
    get = lambda e, s, m='PDCL', b=200: df[(df.exp == e) & (df.stream == s) & (df.method == m) & (df.memory == b)].iloc[0]
    verdict = lambda ok: 'held' if ok else 'failed'
    out = []
    flips = df[df.change.str.startswith('sign changed')]
    out.append(f'1. No comparison changes sign: **{verdict(flips.empty)}** ({len(flips)} of {len(df)} change sign'
               + (': ' + '; '.join(f'{r.exp} {r.stream}, memory {r.memory}, {r.method} '
                                   f'({r.old[0]:+.2f} → {r.split[0]:+.2f})' for r in flips.itertuples()) if len(flips) else '')
               + ').')
    a, b = get('E2', 'skew:0.8'), get('E2', 'skew:0.95')
    shrink = [abs(r.old[0]) - abs(r.split[0]) for r in (a, b)]
    ok = all(s < 0.5 for s in shrink) and real(*b.split) and b.split[0] < 0
    out.append(f'2. E2, replay\'s gaps shrink by less than 0.5 and `skew:0.95` stays real: **{verdict(ok)}** '
               f'(replay − PDCL on `skew:0.8` {-a.old[0]:+.2f} → {-a.split[0]:+.2f} ± {a.split[1]:.2f}, shrinks by {shrink[0]:+.2f}; '
               f'`skew:0.95` {-b.old[0]:+.2f} → {-b.split[0]:+.2f} ± {b.split[1]:.2f}, shrinks by {shrink[1]:+.2f}, '
               f'{"real" if real(*b.split) else "not real"}).')
    a, b = get('H1', 'aglen'), get('H1', 'target')
    ok = not real(*a.split) or not real(*b.split)
    out.append(f'3. H1, at least one of the `aglen` and `target` gaps becomes a null: **{verdict(ok)}** '
               f'(`aglen` {pm(*a.old)} → {pm(*a.split)}; `target` {pm(*b.old)} → {pm(*b.split)}).')
    o = df[(df.exp == 'F1') & (df.method == 'PDCL oracle')]
    out_of = o[[real(*x) for x in o.split]]
    out.append(f'4. F1, the oracle is within two standard errors of the split-seed best weight everywhere: '
               f'**{verdict(out_of.empty)}** ({len(o) - len(out_of)} of {len(o)} cells within'
               + (''.join(f'; outside: {r.stream}, memory {r.memory}, {r.split[0]:+.2f} ± {r.split[1]:.2f}'
                          for r in out_of.itertuples())) + '). '
               f'The oracle is below the split-seed best weight by more than two standard errors in '
               f'{sum(r.split[0] < 0 for r in out_of.itertuples())} cells.')
    return '\n'.join(out) + '\n'


def main():
    df = collect()
    title = {'E2': 'E2. PDCL minus the best of six fixed weights (0.01, 0.03, 0.1, 0.3, 1, 3), memory 200, '
                   '1,000 steps per task',
             'F1': 'F1. Default PDCL, oracle and split minus the best of four fixed weights (0.03, 0.3, 1, 3)',
             'H1': 'H1. PDCL minus the best of three fixed weights (0.03, 0.3, 1), memory 200, 5,000 steps per task'}
    out = ['# V3. Split-seed weight selection\n',
           'Generated by `python -m domainbed.scripts.v3_analysis` from `results/e2_runs_stream.csv`, '
           '`results/f1_runs.csv` and `results/h1_runs.csv`; no new runs.\n',
           'Every entry is **method − ER at the chosen weight**, final accuracy in points, paired by seed, '
           'mean ± standard error (negative = replay ahead; E2 and F1 tables elsewhere print the opposite sign, '
           'ER(best w) − PDCL). *Old*: weight with the highest mean final accuracy on all ten seeds, difference over '
           'the same ten seeds. *Split*: weight picked on seeds 0–4 and scored on seeds 5–9, weight picked on seeds '
           '5–9 and scored on seeds 0–4, mean ± SE (std/√10, ddof = 1) over the ten differences; the two half means '
           'are in the "scored on" columns. Bold: |mean| > 2 SE. Every cell has all ten seeds.\n']
    for e in ('E2', 'F1', 'H1'):
        out += [f'## {title[e]}\n', table(df[df.exp == e])]
    out.append('## What changed\n')
    for label, key in (('Sign changed', 'sign changed'), ('Lost significance', 'lost significance'),
                       ('Gained significance', 'gained significance')):
        d = df[df.change.str.startswith(key)]
        out.append(f'**{label}** ({len(d)} of {len(df)}):' + (' none.' if d.empty else ''))
        out += [f'- {r.exp}, {r.stream}, memory {r.memory}, {r.method}: {pm(*r.old)} (w = {r.w_old}) → '
                f'{pm(*r.split)} (w = {r.w_a} / {r.w_b})' for r in d.itertuples()]
        out.append('')
    same = (df.w_a == df.w_old) & (df.w_b == df.w_old)
    out.append(f'Both halves pick the all-ten-seed weight in {same.sum()} of {len(df)} comparisons (there the split '
               f'number equals the old one). Mean of split − old over all comparisons: '
               f'{np.mean([n[0] - o[0] for o, n in zip(df.old, df.split)]):+.2f} points '
               f'(positive = the method gains against replay).\n')
    out += ['## Registered predictions\n', predictions(df)]
    text = '\n'.join(out)
    open('results/v3_tables.md', 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
