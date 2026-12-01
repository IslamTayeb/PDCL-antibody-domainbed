"""P2, the simulated active-learning stream 'active': every number of findings/findings_p2.md.

    python -m domainbed.scripts.p2_analysis            # stream + runs
    python -m domainbed.scripts.p2_analysis --stream   # stream properties only (no runs needed)

Stream properties are recomputed from domainbed/active_stream.txt and the dataset; what the
two scoring models did is read from results/p2_scoring.json (written by p2_build_stream.py,
the only numbers here that need the scoring models themselves). Run metrics are recomputed
from the raw runs under outputs/p2 (results.jsonl; archived as results/runs_p2.tar.xz).

Writes results/p2_stream.md, results/p2_runs.csv and results/p2_tables.md.

Methods: ERM (joint), Finetune, Finetune__bal (class-balanced loss, hparam balanced_loss),
ER, PDCL_RS; memory 200; seeds 0-9; 4,000 steps. "a ± b" is mean ± standard error over the
ten seeds; differences are paired by seed; bold = beyond two standard errors. The share of
ER's gain recovered by balancing is mean(balanced − fine-tuning) / mean(ER − fine-tuning)
with a 95% paired-bootstrap interval over seeds (20,000 draws), as in h2_analysis.py.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed import streams
from domainbed.scripts import stream_analysis as sa

ROOT, GROUP, DATA_DIR = Path('outputs/p2'), 'active', 'data'
JOINT, FT, BAL, ER, PDCL = 'ERM', 'Finetune', 'Finetune__bal', 'ER', 'PDCL_RS'
METHODS = [JOINT, FT, BAL, ER, PDCL]
LABEL = {JOINT: 'Joint (ERM)', FT: 'Fine-tuning', BAL: 'Fine-tuning, balanced loss', ER: 'ER', PDCL: 'PDCL'}
N_BOOT = 20000


def md(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
                     + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


# --------------------------------------------------------------------------
# the stream
# --------------------------------------------------------------------------
def stream_tables():
    df = streams.frame(DATA_DIR).copy()
    task = streams.task_ids(DATA_DIR, 'active')
    df['task'] = task
    df['seed_ab'] = df['fv_heavy_aho_seed'] + '|' + df['fv_light_aho_seed']
    T = 4
    rate = df.groupby('task')['is_binder'].mean().values
    ag_rate = df['ag'].map(df.groupby('ag')['is_binder'].mean())
    out = ['## S1. Rounds\n\n' + md(
        ['Round', 'Examples', 'Binder rate', 'Change from the round before', 'Distinct antigens (of 172)',
         'Distinct seed antibodies (of 943)', 'Binder rate expected from its antigen mix', 'HIV-1 share',
         'Mean edit distance to seed'],
        [[k, int((task == k).sum()), f'{rate[k]:.3f}', '' if k == 0 else f'{rate[k] - rate[k - 1]:+.3f}',
          df.loc[task == k, 'ag'].nunique(), df.loc[task == k, 'seed_ab'].nunique(),
          f'{ag_rate[task == k].mean():.3f}', f"{(df.loc[task == k, 'target'] == 'HIV1').mean():.3f}",
          f"{df.loc[task == k, 'edist'].mean():.1f}"] for k in range(T)])]
    steps = np.diff(rate)
    pattern = ('gradual (monotone)' if (steps > 0).all() or (steps < 0).all() else
               'alternating' if (np.sign(steps[1:]) != np.sign(steps[:-1])).all() else
               'neither: one rise, then a monotone fall')
    out.append(f'All examples: {len(df)}, binder rate {df["is_binder"].mean():.3f}. '
               f'Swing (highest minus lowest round binder rate): **{rate.max() - rate.min():.3f}**. '
               f'Rate from round 1 to round 3: {rate[1]:.3f} → {rate[2]:.3f} → {rate[3]:.3f}. Pattern: {pattern}. '
               '"Expected from its antigen mix" is the mean over the round\'s examples of their antigen\'s '
               'binder rate in the whole dataset.\n')
    comp = pd.crosstab(df['task'], df['env'], normalize='index')
    out.append('## S2. Where each round\'s examples come from (share of the original design rounds)\n\n' + md(
        ['Round'] + [f'{c} (binder rate {df.loc[df["env"] == c, "is_binder"].mean():.2f})' for c in comp.columns],
        [[k] + [f'{v:.3f}' for v in comp.loc[k]] for k in range(T)]))
    for col, name, one in (('ag', 'antigens', 'antigen'),
                           ('seed_ab', 'seed antibodies (heavy and light seed)', 'seed antibody')):
        sets = [set(df.loc[task == k, col]) for k in range(T)]
        rows = []
        for a, b in itertools.combinations(range(T), 2):
            rows.append([f'{a}, {b}', len(sets[a] & sets[b]), f'{len(sets[a] & sets[b]) / len(sets[a] | sets[b]):.3f}',
                         f'{df.loc[task == b, col].isin(sets[a]).mean():.3f}',
                         f'{df.loc[task == a, col].isin(sets[b]).mean():.3f}'])
        seen = [df.loc[task == k, col].isin(set().union(*sets[:k])).mean() for k in range(1, T)]
        out.append(f'## S{len(out)}. Shared {name}\n\n' + md(
            ['Rounds a, b', 'Shared (count)', 'Shared / in either', 'Examples of b on a shared one',
             'Examples of a on a shared one'], rows)
            + f'\nIn all four rounds: {len(set.intersection(*sets))} of {df[col].nunique()}. Examples of rounds 1, 2, 3 '
            f'whose {one} occurs in an earlier round: '
            + ', '.join(f'{v:.3f}' for v in seen) + '.\n')
    rec = json.loads(Path('results/p2_scoring.json').read_text())
    out.append(f'## S{len(out)}. The scoring models (from results/p2_scoring.json)\n\n' + md(
        ['Chooses round', 'Trained on rounds', 'Steps', 'Validation accuracy on its training rounds',
         'Pool size', 'Pool binder rate', 'Accuracy on the pool', 'AUC on the pool',
         'Pool share predicted binder', 'Binder rate of the chosen quarter', 'Binder rate of what is left'],
        [[r['round_chosen'], ', '.join(map(str, r['trained_on_rounds'])), r['steps'],
          f"{100 * r['val_acc_trained_rounds']:.1f}", r['pool_n'], f"{r['pool_binder_rate']:.3f}",
          f"{100 * r['pool_acc']:.1f}", f"{r['pool_auc']:.3f}", f"{r['pool_predicted_binder_share']:.3f}",
          f"{r['chosen_binder_rate']:.3f}", f"{r['left_binder_rate']:.3f}"] for r in rec]))
    return '\n'.join(out), rate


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


def share(df, value='final_acc'):
    num = (seeds(df, BAL, value) - seeds(df, FT, value)).values
    den = (seeds(df, ER, value) - seeds(df, FT, value)).values
    i = np.random.RandomState(0).randint(0, len(num), (N_BOOT, len(num)))
    boot = num[i].mean(1) / den[i].mean(1)
    return num.mean() / den.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def run_tables(df, rate):
    out = []
    seq = [FT, BAL, ER, PDCL]
    out.append('## T1. Final accuracy, forgetting and learned accuracy\n\n' + md(
        ['Method', 'Final accuracy (%)', 'Forgetting (points)', 'Learned accuracy (%)']
        + [f'Round {k} final (%)' for k in range(4)],
        [[LABEL[m], pm(stat(df, m, 'final_acc'))]
         + (['n/a', 'n/a'] if m == JOINT else [pm(stat(df, m, 'forgetting')), pm(stat(df, m, 'learned_acc'))])
         + [pm(stat(df, m, f'acc_{k}')) for k in range(4)] for m in METHODS])
        + '\nForgetting and learned accuracy are not defined for joint training. Majority-class accuracy of the '
        'rounds: ' + ', '.join(f'{100 * max(r, 1 - r):.1f}' for r in rate) + '.\n')
    pairs = [(BAL, FT), (ER, FT), (PDCL, FT), (JOINT, FT), (PDCL, ER), (BAL, ER), (BAL, PDCL)]
    cols = ['final_acc', 'forgetting', 'learned_acc'] + [f'acc_{k}' for k in range(4)]
    names = ['Final accuracy', 'Forgetting', 'Learned accuracy'] + [f'Round {k} final' for k in range(4)]
    out.append('## T2. Paired differences (points)\n\n' + md(
        ['Difference'] + names,
        [[f'{LABEL[a]} − {LABEL[b]}'] + [
            'n/a' if JOINT in (a, b) and c in ('forgetting', 'learned_acc') else pm(diff(df, a, b, c), True, True)
            for c in cols] for a, b in pairs]))
    out.append('## T3. Forgetting per round (best accuracy at the end of a phase minus final accuracy, points)\n\n'
               + md(['Method'] + [f'Round {k}' for k in range(3)],
                    [[LABEL[m]] + [pm(stat(df, m, f'forget_{k}')) for k in range(3)] for m in seq]))
    er, bal = diff(df, ER, FT), diff(df, BAL, FT)
    if er[0] > 2 * er[1]:
        s = share(df)
        share_text = f'{s[0]:.2f} [{s[1]:.2f}, {s[2]:.2f}]'
    else:
        s, share_text = None, 'not defined (ER − fine-tuning is not above two standard errors)'
    out.append('## T4. Share of ER\'s gain in final accuracy recovered by the balanced loss\n\n' + md(
        ['ER − fine-tuning', 'Balanced − fine-tuning', 'Share recovered [95%]'],
        [[pm(er, True, True), pm(bal, True, True), share_text]]))
    p = df[df['method'] == PDCL]
    e = df[df['method'] == ER]
    sem = lambda v: f'{v.mean():.4f} ± {v.std(ddof=1) / np.sqrt(len(v)):.4f}'
    out.append('## T5. PDCL\'s dual variables and memory\n\n' + md(
        ['Round k', 'Dual at the last step', 'Dual, mean over checkpoints after its phase', 'Largest over seeds (last step)',
         'Constraint level ε', 'Replay loss, last 250 steps', 'Stored examples (PDCL)', 'Stored examples (ER)'],
        [[k, sem(p[f'dual_{k}']), sem(p[f'dual_mean_{k}']), f"{p[f'dual_{k}'].max():.4f}", sem(p[f'eps_{k}']),
          sem(p[f'replay_loss_{k}']), f"{p[f'buf_{k}'].mean():.1f}", f"{e[f'buf_{k}'].mean():.1f}"]
         for k in range(3)])
        + '\nER weights every earlier round\'s replay loss by 1; PDCL weights it by the dual variable.\n')

    # predictions
    pd_, pe = diff(df, PDCL, FT), diff(df, PDCL, ER)
    ftf, jf = stat(df, FT, 'forgetting'), diff(df, FT, JOINT)
    dmax = max(p[f'dual_mean_{k}'].mean() for k in range(3))
    inside = lambda v, lo, hi: 'inside' if lo <= v <= hi else 'outside'
    sign = lambda v: ('positive and real' if v[0] > 2 * v[1] else 'negative and real' if v[0] < -2 * v[1] else 'null')
    held = lambda ok: 'held' if ok else '**failed**'
    rows = [
        ['0e', 'Binder rate falls from round 1 to round 3', f'{rate[1]:.3f} → {rate[2]:.3f} → {rate[3]:.3f}',
         held(rate[1] > rate[2] > rate[3])],
        ['0e', 'Swing at least 0.40', f'{rate.max() - rate.min():.3f}', held(rate.max() - rate.min() >= 0.40)],
        ['0e', 'ER gains over fine-tuning', pm(er, sign=True), held(er[0] > 2 * er[1])],
        ['0e', 'PDCL gains over fine-tuning', pm(pd_, sign=True), held(pd_[0] > 2 * pd_[1])],
        ['0e', 'Balanced fine-tuning recovers at least half of ER\'s gain', share_text,
         'not tested (no real ER gain)' if s is None else held(s[0] >= 0.5)],
        ['step 2', 'Fine-tuning forgets 8 to 18 points', pm(ftf), held(8 <= ftf[0] <= 18)],
        ['step 2', 'Fine-tuning ends 3 to 7 points below joint training', pm(jf, sign=True), held(-7 <= jf[0] <= -3)],
        ['step 2', 'ER − fine-tuning: real, +1.5 to +4', pm(er, sign=True),
         held(er[0] > 2 * er[1] and 1.5 <= er[0] <= 4) + f' ({sign(er)}, {inside(er[0], 1.5, 4)} the range)'],
        ['step 2', 'PDCL − fine-tuning: real, +0.5 to +2.5', pm(pd_, sign=True),
         held(pd_[0] > 2 * pd_[1] and 0.5 <= pd_[0] <= 2.5) + f' ({sign(pd_)}, {inside(pd_[0], 0.5, 2.5)} the range)'],
        ['step 2', 'PDCL is below ER (0 to 2 points; no claim that the gap is real)', pm(pe, sign=True),
         held(-2 <= pe[0] <= 0)],
        ['step 2', 'Balanced − fine-tuning: real, +1 to +3.5', pm(bal, sign=True),
         held(bal[0] > 2 * bal[1] and 1 <= bal[0] <= 3.5) + f' ({sign(bal)}, {inside(bal[0], 1, 3.5)} the range)'],
        ['step 2', 'Share recovered between 0.5 and 1.5 (below the 1.8 to 3.0 of `drift`)', share_text,
         'not tested (no real ER gain)' if s is None else held(0.5 <= s[0] <= 1.5)],
        ['step 2', 'PDCL\'s dual variables stay below 0.1 (mean after the phase, every round)',
         f'largest round mean {dmax:.4f}', held(dmax < 0.1)],
    ]
    head = '## Predictions\n\n"0e": registered in findings/findings.md before the stream existed. "step 2": registered in ' \
           'findings/findings_p2.md after the stream was measured and before any method was run.\n\n' \
           + md(['Registered', 'Prediction', 'Observed', 'Outcome'], rows)
    return head + '\n' + '\n'.join(out)


def main():
    text, rate = stream_tables()
    Path('results/p2_stream.md').write_text(
        '# P2: the stream `active`\n\nWritten by `python -m domainbed.scripts.p2_analysis` from '
        '`domainbed/active_stream.txt`, the dataset and `results/p2_scoring.json`.\n\n' + text)
    print(text)
    if '--stream' in sys.argv:
        return
    df = sa.table(ROOT)
    df = df[df['group'] == GROUP]
    n = df.groupby('method').size()
    assert sorted(n.index) == sorted(METHODS) and (n == 10).all(), n
    assert (df['steps'] == 4000).all() and (df['stream'] == 'active').all()
    df.to_csv('results/p2_runs.csv', index=False)
    text = run_tables(df, rate)
    Path('results/p2_tables.md').write_text(
        '# P2 tables\n\nWritten by `python -m domainbed.scripts.p2_analysis` from the raw runs under `outputs/p2` '
        f'({len(df)} runs: five methods, seeds 0-9, 4,000 steps, memory 200, stream `active`). Mean ± standard '
        'error over seeds; differences are paired by seed; bold = beyond two standard errors.\n\n' + text)
    print(text)


if __name__ == '__main__':
    main()
