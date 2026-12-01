"""A6, regularised memory (token masking of stored examples): every number of findings/findings_a6.md.

    python -m domainbed.scripts.a6_analysis

Recomputed from the raw runs under outputs/a6 (results.jsonl; archived as
results/runs_a6.tar.xz). Writes results/a6_runs.csv, results/a6_curves.csv, results/a6_tables.md.

Streams `aglen` and `skew:0.9`, memory 200, seeds 0-9, 4,000 steps (1,000 per task). Arms:
Finetune; ER and PDCL_RS plain and with hparam replay_mask 0.15 / 0.30 (tags m0.15, m0.30);
ER with replay_weight 0.01, 0.03, 0.1, 0.3, 3 (tags w...; plain ER is weight 1), unmasked.
"a ± b" is mean ± standard error over the ten seeds; differences are paired by seed; bold =
beyond two standard errors. Split-seed best weight as in v3_analysis.py: the weight with the
highest mean final accuracy on seeds 0-4 is scored on seeds 5-9 and the reverse.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts import stream_analysis as sa
from domainbed.scripts.v3_analysis import HALVES, pick

ROOT = Path('outputs/a6')
GROUPS = {'aglen': 'aglen', 'skew0.9': 'skew:0.9'}
FT, ER, PDCL = 'Finetune', 'ER', 'PDCL_RS'
MASKS = ('0.15', '0.30')
ER_W = {0.01: 'ER__w0.01', 0.03: 'ER__w0.03', 0.1: 'ER__w0.1', 0.3: 'ER__w0.3', 1: 'ER', 3: 'ER__w3'}
ARMS = [FT, ER] + [f'ER__m{m}' for m in MASKS] + [PDCL] + [f'PDCL_RS__m{m}' for m in MASKS] \
    + [ER_W[w] for w in (0.01, 0.03, 0.1, 0.3, 3)]
LABEL = {FT: 'Fine-tuning', ER: 'ER (plain, weight 1)', PDCL: 'PDCL (plain)'}
LABEL.update({f'ER__m{m}': f'ER, masked {m}' for m in MASKS})
LABEL.update({f'PDCL_RS__m{m}': f'PDCL, masked {m}' for m in MASKS})
LABEL.update({v: f'ER, weight {w:g}' for w, v in ER_W.items() if w != 1})
T, N_BOOT = 4, 20000
LAST_PHASE = 3000                       # checkpoints after this step are inside the last phase


def md(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
                     + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


def ms(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def real(v):
    return abs(v[0]) > 2 * v[1]


def pm(v, bold=False, sign=False, digits=2):
    s = f'{v[0]:+.{digits}f} ± {v[1]:.{digits}f}' if sign else f'{v[0]:.{digits}f} ± {v[1]:.{digits}f}'
    return f'**{s}**' if bold and real(v) else s


def sign_of(v):
    return 'positive and real' if v[0] > 2 * v[1] else 'negative and real' if v[0] < -2 * v[1] else 'null'


# --------------------------------------------------------------------------
# raw runs -> one row per run, and curves
# --------------------------------------------------------------------------
def load():
    rows, curves = [], []
    for done in sorted(ROOT.rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        row = {'group': d.parent.parent.name, 'method': d.parent.name} | sa.run_row(recs)
        last = recs[-1]
        row['replay_mask'] = float(last['hparams'].get('replay_mask', 0) or 0)
        row['replay_weight'] = float(last['hparams'].get('replay_weight', 1.0))
        row['buffer_size'] = last['hparams']['buffer_size']
        if 'mem_loss_0' in last and row['method'] != FT:
            late = [r for r in recs if r['step'] > LAST_PHASE]
            for key in ('mem_loss', 'mem_acc', 'val_loss'):
                # earlier tasks 0-2, at the last step and averaged over the last phase's checkpoints
                row[f'{key}_final'] = float(np.mean([last[f'{key}_{k}'] for k in range(T - 1)]))
                row[f'{key}_late'] = float(np.mean([[r[f'{key}_{k}'] for k in range(T - 1)] for r in late]))
            row['train_loss_final'] = float(np.mean([last[f'env{k}_in_loss'] for k in range(T - 1)]))
            row['val_acc_final'] = float(np.mean([last[f'env{k}_out_acc'] for k in range(T - 1)]))
            row['replay_loss_final'] = float(np.mean([last[f'replay_loss_{k}'] for k in range(T - 1)]))
            row['dual_final'] = float(np.mean([last[f'dual_{k}'] for k in range(T - 1)]))
            row['dual_late'] = float(np.mean([[r[f'dual_{k}'] for k in range(T - 1)] for r in late]))
            row['dual_max'] = float(max(r[f'dual_{k}'] for r in recs for k in range(T - 1)))
            for r in recs:
                c = {'group': row['group'], 'method': row['method'], 'seed': row['seed'], 'step': r['step']}
                for k in range(T - 1):
                    stored = r[f'buf_{k}'] > 0
                    for key in ('dual', 'mem_loss', 'mem_acc', 'val_loss', 'eps'):
                        c[f'{key}_{k}'] = r[f'{key}_{k}'] if stored else np.nan
                curves.append(c)
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(curves)


def seeds(df, m, value):
    v = df[df['method'] == m].set_index('seed')[value].sort_index()
    assert list(v.index) == list(range(10)), (m, value, list(v.index))
    return v


def stat(df, m, value):
    return ms(seeds(df, m, value))


def diff(df, a, b, value='final_acc'):
    return ms(seeds(df, a, value) - seeds(df, b, value))


def boot_ratio(num, den):
    """mean(num) / mean(den) with a 95% paired-bootstrap interval over seeds."""
    num, den = np.asarray(num), np.asarray(den)
    i = np.random.RandomState(0).randint(0, len(num), (N_BOOT, len(num)))
    b = num[i].mean(1) / den[i].mean(1)
    return num.mean() / den.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def ratio_text(r):
    return f'{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]'


def best_weight(df):
    """Per-seed final accuracy of ER at the split-seed best weight, and the weights picked."""
    er = pd.DataFrame({f'{w:g}': seeds(df, m, 'final_acc') for w, m in ER_W.items()})
    w = [pick(er, h) for h in HALVES]                    # picked on 0-4, picked on 5-9
    split = pd.concat([er.loc[HALVES[1], w[0]], er.loc[HALVES[0], w[1]]]).sort_index()
    w_all = pick(er, list(er.index))
    return split, w, er[w_all], w_all


# --------------------------------------------------------------------------
def tables(df, curves, name):
    out = [f'# Stream `{name}`\n']
    out.append('## T1. Every arm: final accuracy, forgetting, and the arm minus fine-tuning\n\n' + md(
        ['Arm', 'Final accuracy (%)', 'Forgetting (points)', 'Learned accuracy (%)', 'Arm − fine-tuning, final accuracy',
         'Arm − fine-tuning, forgetting'],
        [[LABEL[m], pm(stat(df, m, 'final_acc')), pm(stat(df, m, 'forgetting')), pm(stat(df, m, 'learned_acc'))]
         + (['', ''] if m == FT else [pm(diff(df, m, FT), True, True), pm(diff(df, m, FT, 'forgetting'), True, True)])
         for m in ARMS]))

    # masked - plain
    rows, shares = [], {}
    harm = diff(df, ER, FT)
    cols = ('final_acc', 'forgetting', 'learned_acc')
    for base in (ER, PDCL):
        for m in MASKS:
            arm = f'{base}__m{m}'
            rows.append([LABEL[arm] + ' − ' + LABEL[base]] + [pm(diff(df, arm, base, c), True, True) for c in cols])
    for base, short in ((ER, 'ER'), (PDCL, 'PDCL')):
        rows.append([f'{short}, masked 0.30 − {short}, masked 0.15']
                    + [pm(diff(df, f'{base}__m0.30', f'{base}__m0.15', c), True, True) for c in cols])
    out.append('## T2. Masked minus plain (paired, points)\n\n'
               + md(['Difference', 'Final accuracy', 'Forgetting', 'Learned accuracy'], rows))

    # share of replay's harm removed (defined where plain ER is really below fine-tuning)
    text = f'## T3. Share of replay\'s harm removed by masking\n\nPlain ER − fine-tuning: {pm(harm, True, True)}. '
    if harm[0] < -2 * harm[1]:
        den = (seeds(df, FT, 'final_acc') - seeds(df, ER, 'final_acc')).values
        rows = []
        for m in MASKS:
            num = (seeds(df, f'ER__m{m}', 'final_acc') - seeds(df, ER, 'final_acc')).values
            shares[m] = boot_ratio(num, den)
            rows.append([f'ER, masked {m}', pm(diff(df, f'ER__m{m}', ER), True, True),
                         pm(diff(df, f'ER__m{m}', FT), True, True), ratio_text(shares[m])])
        text += ('Share = mean(masked ER − plain ER) / mean(fine-tuning − plain ER), 95% paired bootstrap over '
                 'seeds.\n\n' + md(['Arm', 'Masked − plain ER', 'Masked ER − fine-tuning (harm left)',
                                    'Share of the harm removed [95%]'], rows))
    else:
        text += 'Plain ER is not below fine-tuning beyond two standard errors on this stream, so there is no harm ' \
                'to remove and no share is defined.\n'
    out.append(text)

    # split-seed best weight
    split, w, same, w_all = best_weight(df)
    fixed = [[f'{wt:g}' + (' (plain ER)' if wt == 1 else ''), pm(stat(df, m, 'final_acc')),
              '' if m == ER else pm(diff(df, m, ER), True, True), pm(diff(df, m, FT), True, True)]
             for wt, m in ER_W.items()]
    out.append('## T4. ER at fixed replay weights (unmasked)\n\n'
               + md(['Weight', 'Final accuracy (%)', 'Minus plain ER', 'Minus fine-tuning'], fixed)
               + f'\nBest weight on all ten seeds: {w_all}; picked on seeds 0–4: {w[0]}; picked on seeds 5–9: {w[1]}. '
               f'ER at the split-seed best weight: {pm(ms(split))}.\n')
    rows, short = [], {}
    arms = [PDCL] + [f'PDCL_RS__m{m}' for m in MASKS] + [ER] + [f'ER__m{m}' for m in MASKS] + [FT]
    for arm in arms:
        d = seeds(df, arm, 'final_acc') - split
        short[arm] = d
        rows.append([LABEL[arm], pm(ms(d), True, True), pm(ms(seeds(df, arm, 'final_acc') - same), True, True)])
    out.append('## T5. Arm minus ER at the best fixed weight (negative = a shortfall)\n\n' + md(
        ['Arm', f'Split-seed best weight ({w[0]} / {w[1]})', f'Weight picked on all ten seeds ({w_all})'], rows))
    rows, removed = [], {}
    plain = short[PDCL]
    for m in MASKS:
        d = short[f'PDCL_RS__m{m}'] - plain             # = masked PDCL - plain PDCL, seed by seed
        if ms(plain)[0] < 0:
            removed[m] = boot_ratio(d.values, -plain.values)
        rows.append([f'PDCL, masked {m}', pm(ms(plain), True, True), pm(ms(short[f'PDCL_RS__m{m}']), True, True),
                     pm(ms(d), True, True), ratio_text(removed[m]) if m in removed else 'not defined (no shortfall)'])
    out.append('## T6. PDCL\'s shortfall to the split-seed best weight, plain against masked\n\n' + md(
        ['Arm', 'Plain PDCL − ER(best w)', 'Masked PDCL − ER(best w)', 'Paired difference of the two shortfalls',
         'Share of the shortfall removed [95%]'], rows)
        + '\nBoth shortfalls are taken against the same ER run of the same seed, so their paired difference equals '
        'masked PDCL − plain PDCL of T2. Share = that difference / (ER(best w) − plain PDCL), 95% paired bootstrap; '
        'it is unstable when the plain shortfall is not itself beyond two standard errors '
        f'(here the plain shortfall is {sign_of(ms(plain))}).\n')

    # memorisation
    mem_arms = [ER] + [f'ER__m{m}' for m in MASKS] + [PDCL] + [f'PDCL_RS__m{m}' for m in MASKS] \
        + [ER_W[w] for w in (0.01, 0.1, 3)]
    gap = lambda m: ms(seeds(df, m, 'val_loss_final') - seeds(df, m, 'mem_loss_final'))
    out.append('## T7. Did masking stop the memorisation? Earlier tasks 0–2 at the last step\n\n' + md(
        ['Arm', 'Loss on stored examples (unmasked)', 'Accuracy on stored examples (%)', 'Validation loss',
         'Validation accuracy (%)', 'Validation − stored loss', 'Training-split loss',
         'Replay loss in training (masked where masking is on), last 250 steps'],
        [[LABEL[m], pm(stat(df, m, 'mem_loss_final'), digits=3), pm(ms(100 * seeds(df, m, 'mem_acc_final')), digits=1),
          pm(stat(df, m, 'val_loss_final'), digits=3), pm(ms(100 * seeds(df, m, 'val_acc_final')), digits=1),
          pm(gap(m), True, True, 3), pm(stat(df, m, 'train_loss_final'), digits=3),
          pm(stat(df, m, 'replay_loss_final'), digits=3)] for m in mem_arms])
        + '\nStored examples are evaluated with their full, unmasked input. "Training-split loss" is the loss on '
        'the whole training split of the earlier tasks, the population the stored examples were drawn from: a '
        'stored loss far below it is memorisation of the stored examples themselves.\n')
    rows = []
    for base in (ER, PDCL):
        for m in MASKS:
            arm = f'{base}__m{m}'
            rows.append([LABEL[arm] + ' − ' + LABEL[base]] + [
                pm(diff(df, arm, base, c), True, True, 3) for c in ('mem_loss_final', 'val_loss_final')]
                + [pm(ms(100 * (seeds(df, arm, 'mem_acc_final') - seeds(df, base, 'mem_acc_final'))), True, True, 1),
                   pm(ms((seeds(df, arm, 'val_loss_final') - seeds(df, arm, 'mem_loss_final'))
                         - (seeds(df, base, 'val_loss_final') - seeds(df, base, 'mem_loss_final'))), True, True, 3)])
    out.append('Masked minus plain, paired:\n\n' + md(
        ['Difference', 'Stored loss', 'Validation loss', 'Stored accuracy (points)', 'Validation − stored loss'], rows))
    c = curves[curves['group'] == df['group'].iloc[0]]
    steps = [1250, 2000, 2250, 3000, 3250, 3500, 3750, 3999]
    at_end = c[c['step'] == c['step'].max()]
    task = lambda m, key, k, scale=1: ms(scale * at_end[at_end['method'] == m].set_index('seed')[f'{key}_{k}'].sort_index())
    out.append('By earlier task at the last step (stored examples unmasked; validation accuracy from the per-run '
               'table):\n\n' + md(
        ['Arm'] + [f'Stored accuracy, task {k} (%)' for k in range(T - 1)]
        + [f'Stored loss, task {k}' for k in range(T - 1)] + [f'Validation accuracy, task {k} (%)' for k in range(T)],
        [[LABEL[m]] + [pm(task(m, 'mem_acc', k, 100), digits=1) for k in range(T - 1)]
         + [pm(task(m, 'mem_loss', k), digits=3) for k in range(T - 1)]
         + [pm(stat(df, m, f'acc_{k}'), digits=1) for k in range(T)] for m in mem_arms[:6]]))

    def curve(m, key):
        d = c[c['method'] == m]
        v = d[[f'{key}_{k}' for k in range(T - 1)]].mean(axis=1)       # mean over the tasks stored so far
        return v.groupby(d['step']).mean()
    for key, title in (('mem_loss', 'Loss on stored examples (unmasked), mean over the earlier tasks stored so far'),
                       ('val_loss', 'Validation loss of the same tasks')):
        out.append(f'{title}, by step (mean over seeds):\n\n' + md(
            ['Arm'] + [str(s) for s in steps],
            [[LABEL[m]] + [f'{curve(m, key)[s]:.3f}' for s in steps] for m in mem_arms[:6]]))

    # duals
    parms = [PDCL] + [f'PDCL_RS__m{m}' for m in MASKS]
    sem4 = lambda v: pm(ms(v), digits=4)
    final = c[c['step'] == c['step'].max()]
    out.append('## T8. PDCL\'s dual variables with and without masking\n\n' + md(
        ['Arm', 'Task k', 'Dual at the last step', 'Dual, mean over checkpoints after its phase',
         'Largest over seeds (last step)', 'Constraint level ε', 'Replay loss in training, last 250 steps',
         'Stored loss (unmasked), last step'],
        [[LABEL[m], k, sem4(seeds(df, m, f'dual_{k}')), sem4(seeds(df, m, f'dual_mean_{k}')),
          f"{seeds(df, m, f'dual_{k}').max():.4f}", sem4(seeds(df, m, f'eps_{k}')),
          sem4(seeds(df, m, f'replay_loss_{k}')),
          sem4(final[final['method'] == m].set_index('seed')[f'mem_loss_{k}'].sort_index())]
         for m in parms for k in range(T - 1)]))
    out.append('Mean dual variable over the earlier tasks: ' + '; '.join(
        f'{LABEL[m]}: last step {sem4(seeds(df, m, "dual_final"))}, last phase {sem4(seeds(df, m, "dual_late"))}, '
        f'largest at any checkpoint {seeds(df, m, "dual_max").mean():.3f}, '
        f'seeds with a last-step mean of at least 0.1: {int((seeds(df, m, "dual_final") >= 0.1).sum())} of 10'
        for m in parms) + '.\n')
    out.append('Masked minus plain PDCL, mean dual over the earlier tasks, paired: ' + '; '.join(
        f'masked {m}: last step {pm(diff(df, f"PDCL_RS__m{m}", PDCL, "dual_final"), True, True, 4)}, last phase '
        f'{pm(diff(df, f"PDCL_RS__m{m}", PDCL, "dual_late"), True, True, 4)}' for m in MASKS) + '.\n')
    out.append('Mean dual over the earlier tasks stored so far, by step (mean over seeds):\n\n' + md(
        ['Arm'] + [str(s) for s in steps],
        [[LABEL[m]] + [f'{curve(m, "dual")[s]:.4f}' for s in steps] for m in parms]))
    return '\n'.join(out), {'harm': harm, 'shares': shares, 'removed': removed, 'short_plain': ms(plain),
                            'er': {m: diff(df, f'ER__m{m}', ER) for m in MASKS},
                            'pdcl': {m: diff(df, f'PDCL_RS__m{m}', PDCL) for m in MASKS}}


def predictions(S):
    a, s = S['aglen'], S['skew0.9']
    held = lambda ok: 'held' if ok else '**failed**'
    half = lambda r: held(r[0] < 0.5) + (' (the interval includes 0.5)' if r[1] < 0.5 <= r[2] else '') \
        + (', but not as a partial effect: the share is negative, masking made it worse' if r[2] < 0 else '')
    rows = []
    for m in MASKS:
        v = a['er'][m]
        rows.append(['user (0f)', f'`aglen`: ER masked {m} is above plain ER beyond two standard errors',
                     pm(v, sign=True), held(v[0] > 2 * v[1]) + f' ({sign_of(v)})'])
    for m in MASKS:
        v = s['pdcl'][m]
        rows.append(['user (0f)', f'`skew:0.9`: PDCL masked {m} has a smaller shortfall to the split-seed best fixed '
                     'weight than plain PDCL, beyond two standard errors',
                     f'{pm(v, sign=True)} (plain shortfall {pm(s["short_plain"], sign=True)})',
                     held(v[0] > 2 * v[1]) + f' ({sign_of(v)})'])
    for m in MASKS:
        if m in a['shares']:
            rows.append(['mine (0f)', f'`aglen`: masking {m} removes less than half of replay\'s harm',
                         ratio_text(a['shares'][m]), half(a['shares'][m])])
        else:
            rows.append(['mine (0f)', f'`aglen`: masking {m} removes less than half of replay\'s harm',
                         f'plain ER − fine-tuning {pm(a["harm"], sign=True)}', 'not tested (no real harm)'])
    for m in MASKS:
        if m in s['removed']:
            rows.append(['mine (0f)', f'`skew:0.9`: masking {m} removes less than half of PDCL\'s shortfall',
                         ratio_text(s['removed'][m]), half(s['removed'][m])])
        else:
            rows.append(['mine (0f)', f'`skew:0.9`: masking {m} removes less than half of PDCL\'s shortfall',
                         f'plain shortfall {pm(s["short_plain"], sign=True)}', 'not tested (no shortfall)'])
    return '## Registered predictions (findings/findings.md, section 0f, item A6)\n\n' + md(
        ['Whose', 'Prediction', 'Observed', 'Outcome'], rows)


def main():
    df, curves = load()
    assert (df['steps'] == 4000).all() and (df['buffer_size'] == 200).all()
    df.to_csv('results/a6_runs.csv', index=False)
    mean = curves.groupby(['group', 'method', 'step']).mean(numeric_only=True).drop(columns='seed').reset_index()
    mean.to_csv('results/a6_curves.csv', index=False, float_format='%.5f')
    parts, S = [], {}
    for g, name in GROUPS.items():
        d = df[df['group'] == g]
        n = d.groupby('method').size()
        assert sorted(n.index) == sorted(ARMS) and (n == 10).all() and (d['stream'] == name).all(), n
        for m in ARMS:                                   # the arms are what their names say
            r = d[d['method'] == m]
            assert (r['replay_mask'] == (float(m.split('__m')[1]) if '__m' in m else 0)).all(), m
            assert (r['replay_weight'] == (float(m.split('__w')[1]) if '__w' in m else 1)).all(), m
        text, S[g] = tables(d, curves, name)
        parts.append(text)
    text = ('# A6 tables\n\nWritten by `python -m domainbed.scripts.a6_analysis` from the raw runs under '
            f'`outputs/a6` ({len(df)} runs: twelve arms, seeds 0-9, 4,000 steps, memory 200, streams `aglen` and '
            '`skew:0.9`). Mean ± standard error over seeds; differences are paired by seed; bold = beyond two '
            'standard errors. Masking: each time a stored example is replayed, each of its residues is replaced by '
            'the padding token with probability 0.15 or 0.30 (hparam `replay_mask`); current-task examples and all '
            'evaluation use the full input.\n\n' + predictions(S) + '\n' + '\n'.join(parts))
    Path('results/a6_tables.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
