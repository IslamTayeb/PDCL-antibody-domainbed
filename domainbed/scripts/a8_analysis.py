"""A8, "Balanced loss at long training": per-run table and tables from the raw runs.

    python -m domainbed.scripts.a8_analysis

Reads outputs/a8/<stream>/<method>/env-1_seed<s>/results.jsonl (spec
results/a8_sweeps.json) through stream_analysis.table: fine-tuning (Finetune),
fine-tuning with the class-balanced loss (Finetune__bal, hparam balanced_loss, no
memory) and ER with replay weight 1 and memory 200 (ER__w1) on `rounds`,
`rounds:3210`, `aglen`, `target`; 5,000 steps per task, seeds 0-9. If outputs/a8
is absent the per-run table is read back from results/a8_runs.csv.
Writes results/a8_runs.csv (one row per run, columns of stream_analysis.py plus
last_acc and earlier_acc) and results/a8_tables.md.

Also read, for comparison only:
  results/h1_runs.csv        H1's fine-tuning and ER (weight 1), same settings and
                             seeds, earlier code and GPUs (consistency check)
  results/e1_runs_main.csv   fine-tuning at 1,000 steps per task, same seeds (the
                             over-training loss = 1,000 minus 5,000 steps per task)

Final accuracy = validation accuracy at the last step, mean of the four tasks.
Differences are paired by seed; "a ± b" is mean ± standard error over seeds;
bold = larger than two standard errors.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts import stream_analysis as sa

ROOT = Path('outputs/a8')
STREAMS = ['rounds', 'rounds3210', 'aglen', 'target']
NAME = {'rounds': 'rounds', 'rounds3210': 'rounds:3210', 'aglen': 'aglen', 'target': 'target'}
FT, BAL, ER = 'Finetune', 'Finetune__bal', 'ER__w1'
METHODS = [FT, BAL, ER]
LABEL = {FT: 'Fine-tuning', BAL: 'Balanced fine-tuning', ER: 'ER (weight 1)'}
PAIRS = [(BAL, FT, 'Balanced − fine-tuning'), (ER, FT, 'ER − fine-tuning'), (BAL, ER, 'Balanced − ER')]
VALUES = [('final_acc', 'Final accuracy (%)'), ('forgetting', 'Forgetting (points)'),
          ('learned_acc', 'Accuracy of each task at the end of its own phase, mean (%)'),
          ('last_acc', 'Accuracy on the last task at the last step (%)'),
          ('earlier_acc', 'Mean accuracy on the three earlier tasks at the last step (%)')]
RUNS, TABLES, H1, E1 = 'results/a8_runs.csv', 'results/a8_tables.md', 'results/h1_runs.csv', \
    'results/e1_runs_main.csv'
PREDICTED = ['aglen', 'target']


def seeds(df, g, m, value):
    v = df[(df['group'] == g) & (df['method'] == m)].set_index('seed')[value].sort_index()
    assert len(v) == 10, (g, m, len(v))
    return v


def ms(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def stat(df, g, m, value):
    return ms(seeds(df, g, m, value))


def diff(df, g, a, b, value='final_acc'):
    return ms(seeds(df, g, a, value) - seeds(df, g, b, value))


def pm(v, nd=2):
    return f'{v[0]:.{nd}f} ± {v[1]:.{nd}f}'


def spm(v, nd=2):
    t = f'{v[0]:+.{nd}f} ± {v[1]:.{nd}f}'.replace('-', '−')
    return f'**{t}**' if abs(v[0]) > 2 * v[1] else t


def md(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


def held(d):
    """Registered: within two standard errors of zero, or below 1 point."""
    return abs(d[0]) <= 2 * d[1] or d[0] < 1


def tables(df, h1, e1):
    T = []
    add = lambda title, header, rows, note='': T.append(
        f'## T{len(T) + 1}. {title}\n\n' + (note + '\n\n' if note else '') + md(header, rows))

    for value, title in VALUES:
        rows = [[f'`{NAME[g]}`'] + [pm(stat(df, g, m, value)) for m in METHODS]
                + [spm(diff(df, g, a, b, value)) for a, b, _ in PAIRS] for g in STREAMS]
        add(title, ['Stream'] + [LABEL[m] for m in METHODS] + [p[2] for p in PAIRS], rows)

    rows = []
    for g in STREAMS:
        short, long_, bal = seeds(e1, g, FT, 'final_acc'), seeds(df, g, FT, 'final_acc'), \
            seeds(df, g, BAL, 'final_acc')
        er = seeds(df, g, ER, 'final_acc')
        rows.append([f'`{NAME[g]}`', pm(ms(short)), pm(ms(long_)), spm(ms(long_ - short)),
                     spm(ms(bal - short)), spm(ms(er - short)),
                     f'{(bal - long_).mean() / (short - long_).mean():+.2f}'.replace('-', '−'),
                     f'{(er - long_).mean() / (short - long_).mean():+.2f}'.replace('-', '−')])
    add('The over-training loss and how much of it each arm repairs (final accuracy)',
        ['Stream', 'Fine-tuning, 1,000 steps per task', 'Fine-tuning, 5,000', '5,000 − 1,000',
         'Balanced 5,000 − fine-tuning 1,000', 'ER 5,000 − fine-tuning 1,000',
         'Share of the loss repaired, balanced', 'Share repaired, ER'], rows,
        'Fine-tuning at 1,000 steps per task is the first round\'s (`results/e1_runs_main.csv`, same seeds, '
        'earlier code). Share repaired = (arm − fine-tuning at 5,000) / (fine-tuning at 1,000 − fine-tuning at '
        '5,000), ratio of means; it means little where the loss itself is small (`rounds`, `rounds:3210`).')

    rows = []
    for g in STREAMS:
        for m in (FT, ER):
            d = seeds(df, g, m, 'final_acc') - seeds(h1, g, m, 'final_acc')
            rows.append([f'`{NAME[g]}`', LABEL[m], pm(stat(h1, g, m, 'final_acc')), pm(stat(df, g, m, 'final_acc')),
                         spm(ms(d)), f'{d.abs().max():.2f}'])
        rows.append([f'`{NAME[g]}`', 'ER − fine-tuning', spm(diff(h1, g, ER, FT)), spm(diff(df, g, ER, FT)),
                     spm(ms((seeds(df, g, ER, 'final_acc') - seeds(df, g, FT, 'final_acc'))
                            - (seeds(h1, g, ER, 'final_acc') - seeds(h1, g, FT, 'final_acc')))), ''])
    add('Consistency check: this rerun against H1 (`results/h1_runs.csv`), final accuracy',
        ['Stream', 'Arm', 'H1', 'This rerun', 'Rerun − H1 (paired by seed)', 'Largest difference of a seed'], rows,
        'Same spec fields and seeds as `results/h1_sweeps.json`. Fine-tuning draws the same minibatches in both; '
        'ER\'s replay draws differ, because the trainer seeds them from the set of runs trained together '
        '(40 memory runs in H1, 10 here).')

    verdict = []
    for g in PREDICTED:
        d = diff(df, g, BAL, FT)
        verdict.append([f'`{NAME[g]}`: balanced − fine-tuning within two standard errors of zero or below 1 point',
                        f'{spm(d)} (ER − fine-tuning: {spm(diff(df, g, ER, FT))})',
                        'held' if held(d) else '**failed**'])
    ok = all(held(diff(df, g, BAL, FT)) for g in PREDICTED)
    verdict.append(['Prediction as a whole (balanced loss does not repair the over-training loss)', '',
                    'held' if ok else '**failed**'])
    head = '## Registered prediction\n\n' + md(['Item', 'Observed', 'Outcome'], verdict)
    return head + '\n' + '\n'.join(T)


def main():
    if ROOT.exists():
        df = sa.table(ROOT)
        df['last_acc'] = df['acc_3']
        df['earlier_acc'] = df[['acc_0', 'acc_1', 'acc_2']].mean(axis=1)
        df = df.sort_values(['group', 'method', 'seed']).reset_index(drop=True)
        df.round(6).to_csv(RUNS, index=False)
    df = pd.read_csv(RUNS)
    n = df.groupby(['group', 'method']).size()
    assert len(n) == len(STREAMS) * len(METHODS) and (n == 10).all(), n
    assert (df['steps'] == 20000).all()
    h1, e1 = pd.read_csv(H1), pd.read_csv(E1)
    assert (h1['steps'] == 20000).all() and (e1['steps'] == 4000).all()
    text = ('# A8 tables\n\nWritten by `python -m domainbed.scripts.a8_analysis` from the raw runs under '
            f'`outputs/a8` ({len(df)} runs: fine-tuning, balanced fine-tuning and ER with weight 1 and memory 200 '
            'on four streams; 5,000 steps per task, ten seeds). Mean ± standard error over seeds; differences are '
            'paired by seed; **bold** = larger than two standard errors.\n\n' + tables(df, h1, e1))
    Path(TABLES).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
