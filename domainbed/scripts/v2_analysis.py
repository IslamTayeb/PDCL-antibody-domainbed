"""V2, "H4 with the paper's rule": per-run table and tables from the raw runs.

    python -m domainbed.scripts.v2_analysis

Reads every finished run under outputs/v2 (results.jsonl, and selection.jsonl of the
runs with selection='dual_stored'); writes results/v2_runs.csv (one row per run) and
results/v2_tables.md. The comparison with the old H4 variant reads results/h4_runs.csv
(written by h4_analysis.py from the H4 runs).

Arms (column 'arm'):
    random   default random selection
    stored   selection='dual_stored': duals of stored examples only, level 1.1 eps_k,
             a new task's examples stored at random (our assumption; the paper does
             not specify this step), the draw by duals when a share is cut down
    pdcls    'stored' + sample_weights: each replayed example weighted by its own dual

Per run with selection='dual_stored', from the three times a stored task is cut down
(task 0 at the end of phases 2 and 3, task 1 at the end of phase 3):

    first_*   mean over the two first cuts of a task (task 0 after phase 2, task 1
              after phase 3). There the stored examples are a uniform sample of the
              task, so stored_* is what a random cut keeps in expectation.
    second_*  the second cut of task 0 (after phase 3)
    *_pos     share with a positive dual variable (percent)
    *_loss    mean cross-entropy under the model at the time of the cut
    *_wrong   share misclassified at that time (percent)
    *_minority  share of the class that is the minority among the stored (percent)
    *_cutfrac   share of the stored examples that is dropped (percent)

All differences are paired by seed; "a ± b" is mean ± standard error over the ten
seeds; bold = larger than two standard errors.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts import stream_analysis as sa

ROOT = Path('outputs/v2')
STREAMS = ['skew0.9', 'agrate', 'aglen', 'rounds']
NAME = {'skew0.9': 'skew:0.9', 'agrate': 'agrate', 'aglen': 'aglen', 'rounds': 'rounds'}
MEMORIES = [50, 200]
ALGS = [('PDCL_RS', 'PDCL'), ('ER', 'ER')]
CELLS = [(g, m, a) for g in STREAMS for m in MEMORIES for a, _ in ALGS]
method = lambda a, m, arm: f'{a}__m{m}_{arm}'
N_RUNS = 440


# --------------------------------------------------------------------------
# raw runs -> one row per run
# --------------------------------------------------------------------------
def selection_row(path):
    recs = {(r['task'], r['phase']): r for r in map(json.loads, open(path))}
    assert sorted(recs) == [(0, 1), (0, 2), (1, 2)], path
    out = {}
    for prefix, cuts in (('first', [(0, 1), (1, 2)]), ('second', [(0, 2)])):
        acc = {}
        for c in cuts:
            r = recs[c]
            binder_is_minority = r['stored_binder'] < 0.5
            acc.setdefault('cutfrac', []).append(100 * (1 - r['kept_n'] / r['stored_n']))
            for name in ('stored', 'kept'):
                b = r[f'{name}_binder']
                acc.setdefault(f'{name}_minority', []).append(100 * (b if binder_is_minority else 1 - b))
                acc.setdefault(f'{name}_loss', []).append(r[f'{name}_loss'])
                acc.setdefault(f'{name}_wrong', []).append(100 * r[f'{name}_wrong'])
                acc.setdefault(f'{name}_pos', []).append(100 * r[f'{name}_dual_nonzero'])
        out |= {f'{prefix}_{k}': float(np.mean(v)) for k, v in acc.items()}
    return out


def load():
    rows = []
    for done in sorted(ROOT.rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        hp, alg = recs[-1]['hparams'], recs[-1]['args']['algorithm']
        replay = alg != 'Finetune'
        row = {'group': d.parent.parent.name, 'method': d.parent.name} | sa.run_row(recs)
        row['memory'] = hp['buffer_size'] if replay else 0
        sel = hp.get('selection')
        assert sel in (None, 'dual_stored'), sel
        row['arm'] = '' if not replay else 'random' if sel is None else \
            'pdcls' if hp.get('sample_weights') else 'stored'
        assert (d / 'selection.jsonl').exists() == (sel == 'dual_stored'), d
        if sel == 'dual_stored':
            assert hp.get('sample_epsilon_scale', 1.1) == 1.1
            row |= selection_row(d / 'selection.jsonl')
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def seeds(df, group, meth, value='final_acc'):
    d = df[(df['group'] == group) & (df['method'] == meth)]
    assert len(d) == 10, (group, meth, len(d))
    return d.set_index('seed')[value].sort_index()


def ms(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def stat(df, group, meth, value='final_acc'):
    return ms(seeds(df, group, meth, value))


def diff(df, group, a, b, value='final_acc'):
    return ms(seeds(df, group, a, value) - seeds(df, group, b, value))


def pm(m, s, nd=2):
    return f'{m:.{nd}f} ± {s:.{nd}f}'


def spm(m, s, nd=2):
    t = f'{m:+.{nd}f} ± {s:.{nd}f}'
    return f'**{t}**' if abs(m) > 2 * s else t


def md(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


def count(diffs):
    null = sum(abs(m) <= 2 * s for m, s in diffs)
    pos = sum(m > 2 * s for m, s in diffs)
    neg = sum(m < -2 * s for m, s in diffs)
    return int(null), int(pos), int(neg)


def tables(df, h4):
    out = ['# V2: H4 with the paper\'s rule, tables\n',
           'Generated by `python -m domainbed.scripts.v2_analysis` from the raw runs under '
           '`outputs/v2`. Ten seeds per cell; "a ± b" is mean ± standard error over seeds; '
           'differences are paired by seed; bold = larger than two standard errors. '
           'Accuracies in percent, differences in points. Assumption in every number of the '
           '`stored` and `pdcls` arms: a new task\'s examples are first stored uniformly at random '
           '(the paper does not specify this step).\n']

    # ---- 1 ----------------------------------------------------------------
    out.append('## 1. Selection only minus random selection (the pre-registered outcome)\n')
    rows, diffs = [], []
    for g, m, a in CELLS:
        s, r = method(a, m, 'stored'), method(a, m, 'random')
        d = diff(df, g, s, r)
        diffs.append(d)
        rows.append([NAME[g], m, dict(ALGS)[a], pm(*stat(df, g, r)), pm(*stat(df, g, s)), spm(*d),
                     spm(*diff(df, g, s, r, 'forgetting')), spm(*diff(df, g, s, r, 'learned_acc'))])
    out.append(md(['stream', 'memory', 'method', 'final acc., random', 'final acc., selection only',
                   'selection − random, final acc.', 'selection − random, forgetting',
                   'selection − random, learned acc.'], rows))
    null, pos, neg = count(diffs)
    worst = min(m for m, _ in diffs)
    holds = null >= 12 and worst >= -1
    verdict = {'null': null, 'positive': pos, 'negative': neg, 'worst': round(float(worst), 2),
               'prediction_holds': bool(holds)}
    out.append(f'Cells of 16 with final accuracy within two standard errors: **{null}**; selection '
               f'better: {pos}; selection worse: {neg}. Largest loss against random: {worst:+.2f} points. '
               f'Pre-registered prediction (at least 12 nulls and nowhere worse than random by more than '
               f'1 point): **{"holds" if holds else "fails"}** '
               f'(nulls: {"yes" if null >= 12 else "no"}; 1-point bound: {"yes" if worst >= -1 else "no"}).\n')
    nf, pf, ngf = count([diff(df, g, method(a, m, 'stored'), method(a, m, 'random'), 'forgetting')
                         for g, m, a in CELLS])
    out.append(f'Forgetting (not the registered outcome): {nf} nulls, {pf} cells with more forgetting, '
               f'{ngf} with less.\n')
    pooled = []
    for a, lab in ALGS:
        for value in ('final_acc', 'forgetting'):
            per_seed = np.mean([seeds(df, g, method(a, m, 'stored'), value).values
                                - seeds(df, g, method(a, m, 'random'), value).values
                                for g in STREAMS for m in MEMORIES], axis=0)
            pooled.append([lab, value, spm(*ms(per_seed))])
    out.append('Average over the eight cells of each method (per seed, then over seeds; not pre-registered):\n')
    out.append(md(['method', 'metric', 'selection − random'], pooled))

    # ---- 2 ----------------------------------------------------------------
    out.append('## 2. PDCL-S (selection and per-example weights; PDCL only; no prediction)\n')
    rows, d_r, d_s = [], [], []
    for g in STREAMS:
        for m in MEMORIES:
            p, s, r = (method('PDCL_RS', m, arm) for arm in ('pdcls', 'stored', 'random'))
            d_r.append(diff(df, g, p, r))
            d_s.append(diff(df, g, p, s))
            rows.append([NAME[g], m, pm(*stat(df, g, r)), pm(*stat(df, g, s)), pm(*stat(df, g, p)),
                         spm(*d_r[-1]), spm(*diff(df, g, p, r, 'forgetting')),
                         spm(*d_s[-1]), spm(*diff(df, g, p, s, 'forgetting')),
                         spm(*diff(df, g, p, 'Finetune'))])
    out.append(md(['stream', 'memory', 'final acc., PDCL random', 'PDCL selection only', 'PDCL-S',
                   'PDCL-S − random, final acc.', 'PDCL-S − random, forgetting',
                   'PDCL-S − selection only, final acc.', 'PDCL-S − selection only, forgetting',
                   'PDCL-S − fine-tuning, final acc.'], rows))
    verdict['pdcls_vs_random'] = dict(zip(('null', 'positive', 'negative'), count(d_r)))
    verdict['pdcls_vs_stored'] = dict(zip(('null', 'positive', 'negative'), count(d_s)))
    out.append('Cells of 8, final accuracy: PDCL-S − random: {null} nulls, {positive} better, {negative} worse. '
               .format(**verdict['pdcls_vs_random'])
               + 'PDCL-S − selection only: {null} nulls, {positive} better, {negative} worse.\n'
               .format(**verdict['pdcls_vs_stored']))
    rows = []
    for g in STREAMS:
        for m in MEMORIES:
            for arm in ('random', 'stored', 'pdcls'):
                me = method('PDCL_RS', m, arm)
                rows.append([NAME[g], m, arm] + [pm(*stat(df, g, me, f'dual_mean_{k}'), 3) for k in range(3)])
    out.append('Task-level dual variables of PDCL (mean over the steps after the task\'s phase). In the '
               '`pdcls` arm they are still updated and set the memory partition, but do not weight the loss:\n')
    out.append(md(['stream', 'memory', 'arm', 'task 1', 'task 2', 'task 3'], rows))

    # ---- 3 ----------------------------------------------------------------
    out.append('## 3. Each setting against fine-tuning, final accuracy\n')
    rows = []
    for g in STREAMS:
        rows.append([NAME[g], 'Fine-tuning', '', pm(*stat(df, g, 'Finetune')), '',
                     pm(*stat(df, g, 'Finetune', 'forgetting'))])
        for m in MEMORIES:
            for a, lab in ALGS:
                for arm in ('random', 'stored') + (('pdcls',) if a == 'PDCL_RS' else ()):
                    me = method(a, m, arm)
                    rows.append([NAME[g], f'{lab}, memory {m}', arm, pm(*stat(df, g, me)),
                                 spm(*diff(df, g, me, 'Finetune')), pm(*stat(df, g, me, 'forgetting'))])
    out.append(md(['stream', 'method', 'arm', 'final acc.', '− fine-tuning', 'forgetting'], rows))

    # ---- 4 ----------------------------------------------------------------
    out.append('## 4. What the dual variables select\n')
    out.append('A task\'s stored examples before ("stored") and after ("kept") its share of the memory is '
               'cut down, under the model at that time. First cuts (task 1 after phase 2, task 2 after '
               'phase 3, averaged): the stored examples are a uniform sample of the task, so "stored" is '
               'what a random cut keeps in expectation, and each dual has accumulated over one phase.\n')
    arms = [(g, m, a, arm) for g, m, a in CELLS for arm in ('stored',) + (('pdcls',) if a == 'PDCL_RS' else ())]
    for prefix, title in (('first', 'First cuts'), ('second', 'Second cut of task 1 (after phase 3)')):
        rows = []
        for g, m, a, arm in arms:
            me = method(a, m, arm)
            s = lambda k, nd=2: pm(*stat(df, g, me, f'{prefix}_{k}'), nd)
            rows.append([NAME[g], m, dict(ALGS)[a], arm, s('cutfrac', 0), s('stored_pos', 0), s('kept_pos', 0),
                         s('stored_loss'), s('kept_loss'), s('stored_wrong', 1), s('kept_wrong', 1),
                         s('stored_minority', 1), s('kept_minority', 1)])
        out.append(f'{title}:\n')
        out.append(md(['stream', 'memory', 'method', 'arm', 'dropped (%)', 'dual > 0, stored (%)',
                       'dual > 0, kept (%)', 'loss, stored', 'loss, kept', 'misclassified, stored (%)',
                       'misclassified, kept (%)', 'minority class, stored (%)', 'minority class, kept (%)'], rows))

    # ---- 5 ----------------------------------------------------------------
    out.append('## 5. Against the old H4 variant\n')
    out.append('H4 numbers from `results/h4_runs.csv` (same cells, seeds and training length; its own '
               'random-selection runs). "Stored at first choice" for H4 is `kept_wrong` of its selection '
               'records; for V2 the first choice is random, so the column shows the first cut.\n')
    hseeds = lambda g, me, v: h4[(h4['group'] == g) & (h4['method'] == me)].set_index('seed')[v].sort_index()
    rows = []
    for g, m, a in CELLS:
        hd = ms(hseeds(g, f'{a}__m{m}_dual', 'final_acc') - hseeds(g, f'{a}__m{m}_random', 'final_acc'))
        hf = ms(hseeds(g, f'{a}__m{m}_dual', 'forgetting') - hseeds(g, f'{a}__m{m}_random', 'forgetting'))
        rr = ms(seeds(df, g, method(a, m, 'random')).values - hseeds(g, f'{a}__m{m}_random', 'final_acc').values)
        rows.append([NAME[g], m, dict(ALGS)[a], spm(*hd), spm(*diff(df, g, method(a, m, 'stored'), method(a, m, 'random'))),
                     spm(*hf), spm(*diff(df, g, method(a, m, 'stored'), method(a, m, 'random'), 'forgetting')),
                     pm(*ms(hseeds(g, f'{a}__m{m}_dual', 'kept_wrong')), 1),
                     pm(*stat(df, g, method(a, m, 'stored'), 'first_kept_wrong'), 1), spm(*rr)])
    out.append(md(['stream', 'memory', 'method', 'H4: dual − random, final acc.', 'V2: selection − random, final acc.',
                   'H4: forgetting', 'V2: forgetting', 'H4: misclassified among stored (%)',
                   'V2: misclassified among kept, first cut (%)', 'random arm, V2 − H4 (same seeds)'], rows))
    Path('results/v2_tables.md').write_text('\n'.join(out))
    return verdict


def main():
    df = load()
    assert len(df) == N_RUNS, len(df)
    df.to_csv('results/v2_runs.csv', index=False)
    verdict = tables(df, pd.read_csv('results/h4_runs.csv'))
    print(f'{len(df)} runs; {json.dumps(verdict)}')


if __name__ == '__main__':
    main()
