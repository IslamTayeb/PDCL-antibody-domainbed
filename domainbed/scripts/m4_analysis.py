"""M4, seen and unseen seed antibodies over the paper's long joint run: every number of findings/findings_m4.md.

    python -m domainbed.scripts.m4_analysis

Registered in findings/findings.md, section 0h, item M4. Stream 'rounds' with the split of M1
(hparam 'unseen_split' of train_batched.py: per run seed 20% of all seed antibodies held
out of training, then 20% of each round's other designs), one round left out (all four),
joint ERM, 15,000 steps, checkpoints every 500 steps and at the last step (as in the
paper's 15,000-step runs, outputs/b1), seeds 0-9. Raw runs under outputs/m4 (results.jsonl;
archived as results/runs_m4.tar.xz; spec results/m4_sweeps.json).

Curves (accuracy in percent):
    train    training splits of the three training rounds, averaged
    seen     validation-seen of the three training rounds, averaged (agg_val_acc)
    unseen   validation-unseen of the three training rounds, averaged (agg_unseen_acc)
    test     all examples of the held-out round (agg_test_acc)
For each seed a curve is first averaged over the four held-out rounds (as trajectory() of
paper_assets.py); "a ± b" is mean ± standard error over the ten seeds.

The step of best test accuracy is the checkpoint at which the mean test curve (over seeds
and held-out rounds) is highest: one step for all runs, so that the change to step 15,000
is not inflated by picking each run's own maximum. Changes from that step to the last are
paired by seed. The per-run variant (each run's own best step) is reported as a check.
Writes results/m4_runs.csv, results/m4_curves.csv, results/m4_tables.md and
findings/figures/fig_m4_seen_unseen.{pdf,png}.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from domainbed.scripts import paper_assets as pa

ROOT = Path('outputs/m4/rounds/ERM')
CURVES = ('train', 'seen', 'unseen', 'test')
LABEL = {'train': 'Training', 'seen': 'Validation, Seen Antibodies', 'unseen': 'Validation, Unseen Antibodies',
         'test': 'Held-Out Round'}
SHORT = {'train': 'Training', 'seen': 'Val., Seen', 'unseen': 'Val., Unseen', 'test': 'Held-Out Round'}   # figure legend
COLOR = {'train': pa.GREY, 'seen': pa.CYAN, 'unseen': pa.ORANGE, 'test': pa.RED}


def load():
    """acc[curve][env, seed, checkpoint], steps, and loss on the two validation sets."""
    runs = {}
    for d in sorted(ROOT.glob('env*_seed*')):
        if (d / 'done').exists():
            e, s = d.name.split('_')
            runs[int(e[3:]), int(s[4:])] = [json.loads(l) for l in open(d / 'results.jsonl')]
    assert sorted(runs) == [(e, s) for e in range(4) for s in range(10)], len(runs)
    steps = np.array([r['step'] + 1 for r in runs[0, 0]])
    get = {'train': lambda r, e: np.mean([r[f'env{i}_in_acc'] for i in range(4) if i != e]),
           'seen': lambda r, e: r['agg_val_acc'], 'unseen': lambda r, e: r['agg_unseen_acc'],
           'test': lambda r, e: r['agg_test_acc']}
    acc = {c: 100 * np.array([[[get[c](r, e) for r in runs[e, s]] for s in range(10)] for e in range(4)])
           for c in CURVES}
    loss = {'seen': np.array([[[r['agg_val_loss'] for r in runs[e, s]] for s in range(10)] for e in range(4)]),
            'unseen': np.array([[[r['agg_unseen_loss'] for r in runs[e, s]] for s in range(10)] for e in range(4)])}
    for (e, s), recs in runs.items():
        assert recs[-1]['hparams'].get('unseen_split') and recs[-1]['step'] == 14999
    sizes = {name: np.mean([[runs[e, s][-1][f'env{i}_{name}_n'] for i in range(4) if i != e]
                            for e in range(4) for s in range(10)]) for name in ('in', 'out', 'unseen')}
    return steps, acc, loss, sizes


def stat(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def pm(m, s, signed=True, bold=True, nd=2):
    text = f'{m:+.{nd}f} ± {s:.{nd}f}' if signed else f'{m:.{nd}f} ± {s:.{nd}f}'
    return f'**{text}**' if bold and abs(m) > 2 * s else text


def md(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


def verdict(d):
    """d[curve]: per-seed change from the step of best test accuracy to the last step."""
    seen, unseen, test = (stat(d[c]) for c in ('seen', 'unseen', 'test'))
    fall_u, fall_t = -unseen[0], -test[0]
    gap = stat(d['seen'] - d['unseen'])
    parts = [('validation-seen changes by at least −0.5 points', pm(*seen), seen[0] >= -0.5),
             ('validation-unseen falls by at least 1 point', pm(*unseen), fall_u >= 1),
             ('validation-unseen falls by at least half of the fall in test accuracy',
              f'{fall_u:.2f} against {fall_t / 2:.2f} (half of {fall_t:.2f})', fall_u >= fall_t / 2)]
    ref = [('validation-unseen falls by less than a third of the fall in test accuracy',
            f'{fall_u:.2f} against {fall_t / 3:.2f} (a third of {fall_t:.2f})', fall_u < fall_t / 3),
           ('validation-seen falls as much as validation-unseen (difference within two standard errors)',
            f'seen − unseen change {pm(*gap)}', abs(gap[0]) <= 2 * gap[1])]
    held, refuted = all(p[2] for p in parts), any(r[2] for r in ref)
    if refuted:
        word = 'refuted'
    elif held:
        word = 'held'
    else:
        word = 'not held, not refuted'
    rows = [[t, o, 'met' if ok else '**not met**'] for t, o, ok in parts]
    rows += [['refutation: ' + t, o, '**applies**' if ok else 'does not apply'] for t, o, ok in ref]
    return word, md(['Criterion', 'Observed', 'Outcome'], rows)


def figure(steps, acc, best):
    pa.style()
    fig, (a, b, c) = pa.panels(3)
    seed_mean = {k: v.mean(0) for k, v in acc.items()}                 # [seed, checkpoint]
    x = steps / 1000
    for ax, keep in ((a, CURVES), (b, CURVES[1:])):
        for k in keep:
            m, s = seed_mean[k].mean(0), seed_mean[k].std(0, ddof=1) / np.sqrt(10)
            ax.plot(x, m, color=COLOR[k], label=SHORT[k], zorder=3)
            ax.fill_between(x, m - s, m + s, color=COLOR[k], alpha=0.25, linewidth=0, zorder=2)
        ax.set_ylabel('Accuracy (%)')
    lo = min(seed_mean[k].mean(0)[1:].min() for k in CURVES[1:])
    hi = max(seed_mean[k].mean(0).max() for k in CURVES[1:])
    b.set_ylim(np.floor(lo - 0.5), np.ceil(hi + 0.5))
    for k in CURVES[1:]:
        d = seed_mean[k] - seed_mean[k][:, [best]]
        m, s = d.mean(0), d.std(0, ddof=1) / np.sqrt(10)
        c.plot(x[best:], m[best:], color=COLOR[k], zorder=3)
        c.fill_between(x[best:], (m - s)[best:], (m + s)[best:], color=COLOR[k], alpha=0.25, linewidth=0, zorder=2)
    c.axhline(0, color='black', linewidth=0.6, zorder=2)
    c.set_ylabel('Change in Accuracy (Points)')
    c.set_xlim(a.get_xlim())
    for ax in (b, c):
        ax.axvline(x[best], color='black', linestyle='--', linewidth=1, zorder=2,
                   label='Best Test Step' if ax is c else None)
    for ax in (a, b, c):
        ax.set_xlabel('Training Step (×10³)')
    pa.top_legend(a, ncol=2)
    pa.top_legend(c, ncol=1)
    pa.SIDE.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.6, w_pad=2.5)
    fig.savefig(pa.SIDE / 'fig_m4_seen_unseen.pdf', dpi=600)
    fig.savefig(pa.SIDE / 'fig_m4_seen_unseen.png', dpi=300)
    plt.close(fig)


def main():
    steps, acc, loss, sizes = load()
    seed_mean = {k: v.mean(0) for k, v in acc.items()}                 # [seed, checkpoint]
    best = int(np.argmax(seed_mean['test'].mean(0)))
    last = len(steps) - 1

    runs = pd.DataFrame([{'env': e, 'seed': s, 'step': int(steps[i])} | {c: acc[c][e, s, i] for c in CURVES}
                         | {f'{c}_loss': loss[c][e, s, i] for c in loss}
                         for e in range(4) for s in range(10) for i in range(len(steps))])
    runs.round(4).to_csv('results/m4_runs.csv', index=False)
    curve_rows = []
    for i, st in enumerate(steps):
        row = [int(st)]
        for c in CURVES:
            row += list(stat(seed_mean[c][:, i]))
        for c in loss:
            row += list(stat(loss[c].mean(0)[:, i]))
        curve_rows.append(row)
    cols = ['step'] + [f'{c}_{x}' for c in CURVES for x in ('mean', 'se')] + [f'{c}_loss_{x}' for c in loss for x in ('mean', 'se')]
    pd.DataFrame(curve_rows, columns=cols).round(4).to_csv('results/m4_curves.csv', index=False)

    d = {c: seed_mean[c][:, last] - seed_mean[c][:, best] for c in CURVES}
    word, crit = verdict(d)
    out = ['# M4 tables\n',
           'Written by `python -m domainbed.scripts.m4_analysis` from the raw runs under `outputs/m4` (40 runs: joint '
           'ERM, `rounds`, each round left out once, seeds 0-9, 15,000 steps, split `unseen_split`). Accuracy in '
           'percent; mean ± standard error over seeds after averaging over the four held-out rounds; changes are '
           f'paired by seed; bold = beyond two standard errors. Examples per training round, on average: train '
           f"{sizes['in']:.0f}, validation-seen {sizes['out']:.0f}, validation-unseen {sizes['unseen']:.0f}.\n",
           '## Accuracy over training\n',
           md(['Step'] + [LABEL[c] for c in CURVES] + ['Loss, validation-seen', 'Loss, validation-unseen'],
              [[int(st)] + [pm(*stat(seed_mean[c][:, i]), signed=False, bold=False) for c in CURVES]
               + [pm(*stat(loss[c].mean(0)[:, i]), signed=False, bold=False, nd=3) for c in loss]
               for i, st in enumerate(steps)]),
           f'## Change from the step of best test accuracy (step {int(steps[best])}) to step {int(steps[last])}\n',
           md(['Curve', f'At step {int(steps[best])}', f'At step {int(steps[last])}', 'Change (paired)'],
              [[LABEL[c], pm(*stat(seed_mean[c][:, best]), signed=False, bold=False),
                pm(*stat(seed_mean[c][:, last]), signed=False, bold=False), pm(*stat(d[c]))] for c in CURVES]
              + [['Seen − unseen', pm(*stat(seed_mean['seen'][:, best] - seed_mean['unseen'][:, best])),
                  pm(*stat(seed_mean['seen'][:, last] - seed_mean['unseen'][:, last])), pm(*stat(d['seen'] - d['unseen']))],
                 ['Unseen − test', pm(*stat(seed_mean['unseen'][:, best] - seed_mean['test'][:, best])),
                  pm(*stat(seed_mean['unseen'][:, last] - seed_mean['test'][:, last])), pm(*stat(d['unseen'] - d['test']))]]),
           f'## The registered criteria\n', crit, f'Verdict: the prediction is **{word}**.\n']

    # per held-out round, same step
    rows = []
    for e in range(4):
        rows.append([f'Round {e} held out'] + [pm(*stat(acc[c][e, :, last] - acc[c][e, :, best])) for c in CURVES[1:]]
                    + [pm(*stat(acc['test'][e, :, best]), signed=False, bold=False)])
    out += [f'## Per held-out round (same steps, {int(steps[best])} to {int(steps[last])})\n',
            md(['', 'Change, validation-seen', 'Change, validation-unseen', 'Change, held-out round',
                f'Test accuracy at step {int(steps[best])}'], rows)]

    # checks: other reference steps; each run's own best test step; peaks of each curve
    rows = []
    for i in sorted({1, 2, 4, 6, 10, best} - {last}):
        dd = {c: seed_mean[c][:, last] - seed_mean[c][:, i] for c in CURVES}
        rows.append([f'Step {int(steps[i])}' + (' (best test)' if i == best else '')] + [pm(*stat(dd[c])) for c in CURVES[1:]]
                    + [verdict(dd)[0]])
    own = {c: np.zeros((4, 10)) for c in CURVES}
    own_step = np.zeros((4, 10))
    for e in range(4):
        for s in range(10):
            i = int(np.argmax(acc['test'][e, s]))
            own_step[e, s] = steps[i]
            for c in CURVES:
                own[c][e, s] = acc[c][e, s, last] - acc[c][e, s, i]
    dd = {c: own[c].mean(0) for c in CURVES}
    rows.append([f'Each run\'s own best test step (mean step {own_step.mean():.0f}; inflates the fall in test accuracy)']
                + [pm(*stat(dd[c])) for c in CURVES[1:]] + [verdict(dd)[0]])
    out += ['## Checks: other reference steps (change to the last step)\n',
            md(['From', 'Validation-seen', 'Validation-unseen', 'Held-out round', 'Criteria would give'], rows)]
    peak = [[LABEL[c], int(steps[int(np.argmax(seed_mean[c].mean(0)))]), f'{seed_mean[c].mean(0).max():.2f}',
             pm(*stat(seed_mean[c][:, last] - seed_mean[c][:, int(np.argmax(seed_mean[c].mean(0)))]))] for c in CURVES]
    out += ['## Where each mean curve peaks\n', md(['Curve', 'Step of its highest mean', 'Mean there', 'Change from there to the last step'], peak)]
    Path('results/m4_tables.md').write_text('\n'.join(out))
    print('\n'.join(out))
    figure(steps, acc, best)


if __name__ == '__main__':
    main()
