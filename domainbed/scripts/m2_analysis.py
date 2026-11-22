"""M2, rehearsal dose-response on the streams `rehearse:R`: every number of findings_m2.md.

    python -m domainbed.scripts.m2_analysis --stream   # the five streams, measured (no runs needed)
    python -m domainbed.scripts.m2_analysis            # streams + runs + figure

Registered in findings.md, section 0h, item M2. `rehearse:R` (domainbed/streams.py) starts
from the assignment of `seed:random` and moves a fraction R of every seed antibody's designs
to uniformly random tasks. Run metrics are recomputed from the raw runs under outputs/m2
(results.jsonl; archived as results/runs_m2.tar.xz; spec results/m2_sweeps.json); the S3
numbers of `seed:random` are read from results/s3_runs.csv. Writes results/m2_stream.md,
results/m2_runs.csv, results/m2_tables.md and paper/figures/fig_m2_rehearse.{pdf,png}.

Methods: ERM (joint), Finetune, ER (weight 1), PDCL_RS; memory 200; seeds 0-9; 4,000 steps
(1,000 per task). "a ± b" is mean ± standard error over the ten seeds; differences are paired
by seed; bold = beyond two standard errors.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed import streams
from domainbed.scripts import stream_analysis as sa
from domainbed.scripts.a7_analysis import DATA_DIR, T, md, pm, real, stat

ROOT = Path('outputs/m2')
RS = ['0', '0.25', '0.5', '0.75', '1']
GROUP = {r: 'r' + r.replace('.', '') for r in RS}                    # R -> run directory
JOINT, FT, ER, PDCL = 'ERM', 'Finetune', 'ER', 'PDCL_RS'
METHODS = [JOINT, FT, ER, PDCL]
LABEL = {JOINT: 'Joint (ERM)', FT: 'Fine-tuning', ER: 'ER', PDCL: 'PDCL'}


# --------------------------------------------------------------------------
# the streams
# --------------------------------------------------------------------------
def stream_rows(df):
    """One dict of measured properties per R."""
    ab = streams.seed_antibody(df)
    base = streams.task_ids(DATA_DIR, 'seed:random')
    assert (streams.task_ids(DATA_DIR, 'rehearse:0') == base).all(), 'rehearse:0 must equal seed:random'
    rows, moved_before = [], np.zeros(len(df), bool)
    for r in RS:
        task = streams.task_ids(DATA_DIR, f'rehearse:{r}')
        changed = task != base
        assert (moved_before <= changed).all(), 'designs that changed task at a smaller R must also change at a larger R'
        moved_before = changed
        rate = np.array([df.loc[task == k, 'is_binder'].mean() for k in range(T)])
        later = [ab[task == k].isin(set(ab[task > k])).mean() for k in range(T - 1)]
        earlier = [ab[task == k].isin(set(ab[task < k])).mean() for k in range(1, T)]
        ag_later = [df.loc[task == k, 'ag'].isin(set(df.loc[task > k, 'ag'])).mean() for k in range(T - 1)]
        n_tasks = pd.Series(task).groupby(ab.values).nunique()
        rows.append({'R': r, 'sizes': np.bincount(task, minlength=T), 'rate': rate, 'swing': rate.max() - rate.min(),
                     'later': later, 'earlier': earlier, 'ag_later': ag_later, 'n_tasks': n_tasks.mean(),
                     'one_task': (n_tasks == 1).mean(), 'changed': changed.mean(),
                     'abs': [ab[task == k].nunique() for k in range(T)]})
    return rows


def stream_part(df):
    rows = stream_rows(df)
    f3 = lambda v: ', '.join(f'{x:.3f}' for x in v)
    text = '## Summary\n\n' + md(
        ['R', 'Examples per task', 'Binder rate of tasks 0 to 3', 'Swing',
         'Seed antibody occurs in a later task (share of the examples of tasks 0, 1, 2)', 'Mean of the three',
         'Mean number of tasks a seed antibody appears in'],
        [[r['R'], ', '.join(str(n) for n in r['sizes']), f3(r['rate']), f"{r['swing']:.3f}", f3(r['later']),
          f"{np.mean(r['later']):.3f}", f"{r['n_tasks']:.2f}"] for r in rows])
    text += '\n## More\n\n' + md(
        ['R', 'Designs whose task differs from `seed:random` (share)', 'Seed antibodies per task',
         'Seed antibodies that stay in one task (share)',
         'Seed antibody occurs in an earlier task (share of the examples of tasks 1, 2, 3)',
         'Antigen occurs in a later task (share of the examples of tasks 0, 1, 2)'],
        [[r['R'], f"{r['changed']:.3f}", ', '.join(str(n) for n in r['abs']), f"{r['one_task']:.3f}",
          f3(r['earlier']), f3(r['ag_later'])] for r in rows])
    return text, rows


# --------------------------------------------------------------------------
# the runs
# --------------------------------------------------------------------------
def wide(runs, method, value):
    """seed x R table of one method's metric."""
    d = runs[runs['method'] == method].pivot(index='seed', columns='R', values=value)[RS]
    assert d.shape == (10, len(RS)) and not d.isna().any().any(), (method, value)
    return d


def mse(v):
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def verdict(steps, half, last):
    """The registered criteria. steps: paired (mean, se) of forgetting, each R minus the R below."""
    no_rise = all(not (s[0] > 2 * s[1]) for s in steps)
    half_below = half[0] < -2 * half[1]
    small = last[0] < 2
    if not half_below or not no_rise:
        return 'refuted', no_rise, half_below, small
    return ('held' if small else 'neither held nor refuted'), no_rise, half_below, small


def run_part(swing):
    new = sa.table(ROOT)
    assert (new['steps'] == 4000).all()
    back = {g: r for r, g in GROUP.items()}
    new.insert(0, 'R', new['group'].map(back))
    for r in RS:
        d = new[new['R'] == r]
        n = d.groupby('method').size()
        assert sorted(n.index) == sorted(METHODS) and (n == 10).all() and (d['stream'] == f'rehearse:{r}').all(), (r, n)
    assert len(new) == len(RS) * len(METHODS) * 10
    new.to_csv('results/m2_runs.csv', index=False)

    F = {m: wide(new, m, 'final_acc') for m in METHODS}
    G = {m: wide(new, m, 'forgetting') for m in METHODS}
    L = {m: wide(new, m, 'learned_acc') for m in METHODS}
    col = lambda t, bold=False, sign=False: [pm(mse(t[r]), bold, sign) for r in RS]
    main = '## Main table (per R; accuracies in %, forgetting and paired differences in points)\n\n' + md(
        [''] + [f'R = {r} (swing {swing[r]:.3f})' for r in RS], [
            ['Fine-tuning forgets'] + col(G[FT]),
            ['Fine-tuning, learned accuracy'] + col(L[FT]),
            ['Fine-tuning, final accuracy'] + col(F[FT]),
            ['Joint (ERM), final accuracy'] + col(F[JOINT]),
            ['ER, final accuracy'] + col(F[ER]),
            ['PDCL, final accuracy'] + col(F[PDCL]),
            ['Joint − fine-tuning'] + col(F[JOINT] - F[FT], True, True),
            ['ER − fine-tuning'] + col(F[ER] - F[FT], True, True),
            ['PDCL − fine-tuning'] + col(F[PDCL] - F[FT], True, True),
            ['PDCL − ER'] + col(F[PDCL] - F[ER], True, True),
            ['Fine-tuning learned − joint final'] + col(L[FT] - F[JOINT], True, True),
            ['ER forgets'] + col(G[ER]), ['PDCL forgets'] + col(G[PDCL]),
            ['ER − fine-tuning, forgetting'] + col(G[ER] - G[FT], True, True),
            ['PDCL − fine-tuning, forgetting'] + col(G[PDCL] - G[FT], True, True),
            ['ER − fine-tuning, learned accuracy'] + col(L[ER] - L[FT], True, True),
            ['PDCL − fine-tuning, learned accuracy'] + col(L[PDCL] - L[FT], True, True),
            ['Joint, the forgetting formula applied to it (reference)'] + col(G[JOINT]),
            ['Joint, accuracy of each task at the step its phase would end (reference)'] + col(L[JOINT])])
    main += ('\n"Learned accuracy": validation accuracy of each task at the end of its own phase, averaged. The last two '
             'rows apply the same formulas to joint training, which has no phases: they show what the formulas give for a '
             'model that sees all tasks all the time (the forgetting formula takes a maximum over checkpoints, so it is '
             'slightly positive from noise alone).\n')

    # paired step-to-step differences, for forgetting, learned and final accuracy of fine-tuning
    pairs = [(RS[i], RS[i + 1]) for i in range(len(RS) - 1)] + [('0', '0.5'), ('0', '1')]
    step = lambda t: [pm(mse(t[b] - t[a]), True, True) for a, b in pairs]
    steps = '## Paired differences between values of R (the larger R minus the smaller, by seed, points)\n\n' + md(
        [''] + [f'{a} → {b}' for a, b in pairs], [
            ['Fine-tuning, forgetting'] + step(G[FT]), ['Fine-tuning, learned accuracy'] + step(L[FT]),
            ['Fine-tuning, final accuracy'] + step(F[FT]), ['Joint, final accuracy'] + step(F[JOINT]),
            ['Joint − fine-tuning'] + step(F[JOINT] - F[FT]),
            ['ER, forgetting'] + step(G[ER]), ['PDCL, forgetting'] + step(G[PDCL])])

    st = [mse(G[FT][b] - G[FT][a]) for a, b in pairs[:len(RS) - 1]]
    half, last = mse(G[FT]['0.5'] - G[FT]['0']), mse(G[FT]['1'])
    out, no_rise, half_below, small = verdict(st, half, last)
    yes = lambda ok: 'yes' if ok else '**no**'
    rows = [[f'step {a} → {b} lowers forgetting or leaves it within two standard errors', pm(s, True, True),
             yes(not s[0] > 2 * s[1])] for (a, b), s in zip(pairs, st)]
    rows += [['R = 0.5 is below R = 0 beyond two standard errors', pm(half, True, True), yes(half_below)],
             ['R = 1 forgets less than 2 points', pm(last), yes(small)],
             ['falls at every step (the means are strictly decreasing)',
              ', '.join(f'{G[FT][r].mean():.2f}' for r in RS), yes(all(s[0] < 0 for s in st))],
             ['**verdict against the registered criteria**', '', f'**{out}**']]
    pred = ('## The registered prediction: fine-tuning\'s forgetting falls monotonically with R\n\n'
            + md(['Criterion', 'Observed', 'Met'], rows)
            + '\nHeld = all of the first six rows; refuted = R = 0.5 not below R = 0 beyond two standard errors, or any '
            'step up in R raises forgetting beyond two standard errors.\n')

    # per task
    per = '## Fine-tuning per task\n\n' + md(
        ['R'] + [f'Forgetting, task {k}' for k in range(T - 1)] + [f'Final accuracy, task {k}' for k in range(T)],
        [[r] + [pm(stat(new[new['R'] == r], FT, f'forget_{k}')) for k in range(T - 1)]
         + [pm(stat(new[new['R'] == r], FT, f'acc_{k}')) for k in range(T)] for r in RS])
    p = new[new['method'] == PDCL]
    sem = lambda v: f'{v.mean():.4f} ± {v.std(ddof=1) / np.sqrt(len(v)):.4f}'
    per += '\n## PDCL\'s dual variables (mean over the checkpoints after the task\'s phase)\n\n' + md(
        ['R'] + [f'Task {k}' for k in range(T - 1)],
        [[r] + [sem(p.loc[p['R'] == r, f'dual_mean_{k}']) for k in range(T - 1)] for r in RS])

    # R = 0 against S3's seed:random
    s3 = pd.read_csv('results/s3_runs.csv')
    s3 = s3[s3['group'] == 'seed_random']
    r0 = new[new['R'] == '0']
    rows, worst = [], 0.0
    for m in METHODS:
        for v, name in (('final_acc', 'final accuracy'), ('forgetting', 'forgetting'), ('learned_acc', 'learned accuracy')):
            if m == JOINT and v != 'final_acc':
                continue
            a = r0[r0['method'] == m].set_index('seed')[v].sort_index()
            b = s3[s3['method'] == m].set_index('seed')[v].sort_index()
            assert len(a) == len(b) == 10
            worst = max(worst, (a - b).abs().max())
            rows.append([LABEL[m], name, pm(mse(a)), pm(mse(b)), pm(mse(a - b), True, True), f'{(a - b).abs().max():.3f}'])
    repro = ('## R = 0 against S3\'s `seed:random` (same stream, same seeds, runs repeated)\n\n' + md(
        ['Method', 'Metric', 'M2, R = 0', 'S3, `seed:random`', 'M2 − S3 (paired)', 'Largest difference of a seed'], rows)
        + f'\nLargest difference of any seed and metric: {worst:.3f} points.\n')

    text = ('# M2 tables\n\nWritten by `python -m domainbed.scripts.m2_analysis` from the raw runs under `outputs/m2` '
            f'({len(new)} runs: four methods, seeds 0-9, 4,000 steps, memory 200, streams `rehearse:R` for R in '
            + ', '.join(RS) + '). Mean ± standard error over seeds; differences are paired by seed; bold = beyond two '
            'standard errors.\n\n' + '\n'.join([main, steps, pred, per, repro]))
    Path('results/m2_tables.md').write_text(text)
    print(text)
    figure(F, G, L)


def figure(F, G, L):
    import matplotlib.pyplot as plt
    from domainbed.scripts import paper_assets as pa
    pa.style()
    fig, axes = pa.panels(3, h=62)
    x = np.array([float(r) for r in RS])

    def line(ax, t, m, label, **kw):
        ax.errorbar(x, t.mean().values, yerr=(t.std(ddof=1) / np.sqrt(len(t))).values, color=pa.COLOR[m],
                    marker='o', capsize=2, label=label, **kw)
    a, b, c = axes
    line(a, G[FT], FT, 'Fine-tuning')
    line(a, G[JOINT], JOINT, 'Joint (same formula)', linestyle='--')
    a.axhline(2, color=pa.GREY, linewidth=0.6, linestyle=':')
    a.set_ylabel('Forgetting (points)')
    a.set_ylim(bottom=0)
    line(b, L[FT], FT, 'Fine-tuning, end of own phase')
    line(b, F[JOINT], JOINT, 'Joint, final', linestyle='--')
    b.set_ylabel('Learned accuracy (%)')
    line(c, F[FT], FT, 'Fine-tuning')
    line(c, F[JOINT], JOINT, 'Joint')
    c.set_ylabel('Final accuracy (%)')
    lo = min(ax.get_ylim()[0] for ax in (b, c))
    hi = max(ax.get_ylim()[1] for ax in (b, c))
    for ax in (b, c):
        ax.set_ylim(lo, hi)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(RS)
        ax.set_xlabel('Share of each seed antibody\'s designs\nmoved to random tasks, R')
        pa.top_legend(ax, ncol=1)
    pa.FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.6, w_pad=2.5)
    fig.savefig(pa.FIG / 'fig_m2_rehearse.png', dpi=300)
    fig.savefig(pa.FIG / 'fig_m2_rehearse.pdf', dpi=600)
    plt.close(fig)


def main():
    df = streams.frame(DATA_DIR)
    stream_text, rows = stream_part(df)
    text = ('# M2: the streams `rehearse:R`\n\nWritten by `python -m domainbed.scripts.m2_analysis --stream` from the '
            'dataset and `domainbed/streams.py`; no runs. `rehearse:0` equals `seed:random` example for example '
            '(asserted), and the designs that change task at a smaller R also change task at a larger R (asserted).\n\n'
            + stream_text)
    Path('results/m2_stream.md').write_text(text)
    print(text)
    if '--stream' in sys.argv:
        return
    run_part({r['R']: r['swing'] for r in rows})


if __name__ == '__main__':
    main()
