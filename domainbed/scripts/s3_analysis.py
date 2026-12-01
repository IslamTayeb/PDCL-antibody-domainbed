"""S3, robustness of the seed-antibody stream: every number of findings/findings_s3.md.

    python -m domainbed.scripts.s3_analysis --stream   # the two variants, measured (no runs needed)
    python -m domainbed.scripts.s3_analysis            # stream + runs

Registered in findings/findings.md, section 0g, item S3. Variants of the stream 'seed'
(domainbed/streams.py): 'seed:rev' (task order reversed) and 'seed:random' (whole seed
antibodies dealt to four tasks at random, assignment seed 0, task sizes of 'seed').
Run metrics are recomputed from the raw runs under outputs/s3 (results.jsonl; archived as
results/runs_s3.tar.xz; spec results/s3_sweeps.json); the numbers of the original 'seed'
stream are read from results/a7_runs.csv (A7, same settings). Writes results/s3_stream.md,
results/s3_runs.csv, results/s3_tables.md.

Methods: ERM (joint), Finetune, ER, PDCL_RS; memory 200; seeds 0-9; 4,000 steps (1,000 per
task). "a ± b" is mean ± standard error over the ten seeds; differences are paired by seed;
bold = beyond two standard errors.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed import streams
from domainbed.scripts import stream_analysis as sa
from domainbed.scripts.a7_analysis import DATA_DIR, T, diff, load, md, pm, real, stat, stream_tables

ROOT = Path('outputs/s3')
VARIANTS = {'seed_rev': 'seed:rev', 'seed_random': 'seed:random'}     # run directory -> stream
JOINT, FT, ER, PDCL = 'ERM', 'Finetune', 'ER', 'PDCL_RS'
METHODS = [JOINT, FT, ER, PDCL]
LABEL = {JOINT: 'Joint (ERM)', FT: 'Fine-tuning', ER: 'ER', PDCL: 'PDCL'}


def recurrence(df, task):
    """Per task k but the last: share of its examples whose antigen occurs in a later task,
    and over those the mean absolute gap between the antigen's binder rate in k and later."""
    rows = []
    for k in range(T - 1):
        a, b = df[task == k], df[task > k]
        both = a['ag'].isin(set(b['ag']))
        ra, rb = a.groupby('ag')['is_binder'].mean(), b.groupby('ag')['is_binder'].mean()
        rows.append((both.mean(), (a.loc[both, 'ag'].map(ra) - a.loc[both, 'ag'].map(rb)).abs().mean()))
    return rows


def stream_part(df):
    out, rates, summary = [], {}, []
    for name in ['seed'] + list(VARIANTS.values()):
        text, rate, shared = stream_tables(df, name)
        task = streams.task_ids(DATA_DIR, name)
        rec = recurrence(df, task)
        pairs = [[f'Task {a}'] + ['' if b <= a else
                                  f"{len(set(df.loc[task == a, 'ag']) & set(df.loc[task == b, 'ag']))} antigens; "
                                  f"{df.loc[task == a, 'ag'].isin(set(df.loc[task == b, 'ag'])).mean():.3f} / "
                                  f"{df.loc[task == b, 'ag'].isin(set(df.loc[task == a, 'ag'])).mean():.3f}"
                                  for b in range(1, T)] for a in range(T - 1)]
        text += ('\nAntigens that come back: share of each task\'s examples whose antigen occurs in a later task, '
                 'and over those the mean absolute difference between the antigen\'s binder rate in the task and in '
                 'the later tasks:\n\n' + md(['', 'Task 0', 'Task 1', 'Task 2', 'Mean'], [
                     ['Antigen occurs later (share)'] + [f'{s:.3f}' for s, _ in rec] + [f'{np.mean([s for s, _ in rec]):.3f}'],
                     ['Binder-rate gap on those antigens'] + [f'{g:.3f}' for _, g in rec]
                     + [f'{np.mean([g for _, g in rec]):.3f}']])
                 + '\nAntigens shared by each pair of tasks (number; share of the row task\'s examples on them / '
                 'share of the column task\'s examples on them):\n\n' + md(['', 'Task 1', 'Task 2', 'Task 3'], pairs))
        out.append(text if name != 'seed' else text.replace('## Stream `seed`', '## Stream `seed` (the original, for reference)'))
        rates[name] = rate
        summary.append([f'`{name}`', ', '.join(str(int((task == k).sum())) for k in range(T)),
                        ', '.join(f'{r:.3f}' for r in rate), f'{rate.max() - rate.min():.3f}',
                        ', '.join(f'{v:.2f}' for v in shared['ag']), ', '.join(f'{v:.2f}' for v in shared['family']),
                        f'{np.mean([s for s, _ in rec]):.2f}', f'{np.mean([g for _, g in rec]):.3f}'])
    head = '## Summary\n\n' + md(
        ['Stream', 'Examples per task', 'Binder rate of tasks 0 to 3', 'Swing', 'Antigen seen earlier (tasks 1, 2, 3)',
         'Family seen earlier', 'Antigen occurs later (mean share)', 'Binder-rate gap on those'], summary)
    return head + '\n' + '\n'.join(out), rates


def variant_tables(d, name, a7):
    """d: the runs of one variant; a7: the runs of the original stream."""
    cols = [('final_acc', 'Final accuracy (%)'), ('forgetting', 'Forgetting (points)'), ('learned_acc', 'Learned accuracy (%)')]
    out = [f'# Stream `{name}`\n', '## Final accuracy, forgetting and learned accuracy\n\n' + md(
        ['Method'] + [c for _, c in cols] + [f'Task {k} final (%)' for k in range(T)],
        [[LABEL[m]] + [('n/a' if m == JOINT and c != 'final_acc' else pm(stat(d, m, c))) for c, _ in cols]
         + [pm(stat(d, m, f'acc_{k}')) for k in range(T)] for m in METHODS])]
    out.append('## Forgetting per task (points)\n\n' + md(
        ['Method'] + [f'Task {k}' for k in range(T - 1)],
        [[LABEL[m]] + [pm(stat(d, m, f'forget_{k}')) for k in range(T - 1)] for m in (FT, ER, PDCL)]))
    p = d[d['method'] == PDCL]
    sem = lambda v: f'{v.mean():.4f} ± {v.std(ddof=1) / np.sqrt(len(v)):.4f}'
    out.append('## PDCL\'s dual variables\n\n' + md(
        ['Task k', 'Dual, mean over checkpoints after its phase', 'Dual at the last step', 'Constraint level ε',
         'Replay loss, last 250 steps'],
        [[k, sem(p[f'dual_mean_{k}']), sem(p[f'dual_{k}']), sem(p[f'eps_{k}']), sem(p[f'replay_loss_{k}'])]
         for k in range(T - 1)]))
    return '\n'.join(out)


def main_rows(runs):
    """One column per stream: the main table and the registered prediction."""
    res = {}
    for g, d in runs.items():
        res[g] = {'joint': stat(d, JOINT, 'final_acc'), 'ft': stat(d, FT, 'final_acc'), 'er': stat(d, ER, 'final_acc'),
                  'pdcl': stat(d, PDCL, 'final_acc'), 'forget': stat(d, FT, 'forgetting'),
                  'jf': diff(d, JOINT, FT), 'ef': diff(d, ER, FT), 'pf': diff(d, PDCL, FT), 'pe': diff(d, PDCL, ER),
                  'ef_forget': diff(d, ER, FT, 'forgetting'), 'ef_learn': diff(d, ER, FT, 'learned_acc'),
                  'ef_last': diff(d, ER, FT, f'acc_{T - 1}'),
                  'pf_forget': diff(d, PDCL, FT, 'forgetting'), 'pf_learn': diff(d, PDCL, FT, 'learned_acc')}
    return res


def main():
    df = load()
    stream_text, rates = stream_part(df)
    text = ('# S3: the variants `seed:rev` and `seed:random` of the seed-antibody stream\n\nWritten by '
            '`python -m domainbed.scripts.s3_analysis --stream` from the dataset and `domainbed/streams.py`; no runs.\n\n'
            + stream_text)
    Path('results/s3_stream.md').write_text(text)
    print(text)
    if '--stream' in sys.argv:
        return
    new = sa.table(ROOT)
    assert (new['steps'] == 4000).all()
    new.to_csv('results/s3_runs.csv', index=False)
    a7 = pd.read_csv('results/a7_runs.csv')
    runs = {'seed': a7[(a7['group'] == 'seed') & a7['method'].isin(METHODS)]}
    for g, name in VARIANTS.items():
        d = new[new['group'] == g]
        n = d.groupby('method').size()
        assert sorted(n.index) == sorted(METHODS) and (n == 10).all() and (d['stream'] == name).all(), n
        runs[name] = d
    res = main_rows(runs)
    names = list(runs)
    swing = {s: rates[s].max() - rates[s].min() for s in names}
    row = lambda label, key, sign=True, bold=True: [label] + [pm(res[s][key], bold, sign) for s in names]
    main = '## Main table (final accuracy, %, and paired differences in points)\n\n' + md(
        [''] + [f'`{s}` (swing {swing[s]:.3f})' + (', A7' if s == 'seed' else '') for s in names], [
            row('Joint (ERM)', 'joint', False, False), row('Fine-tuning', 'ft', False, False),
            row('ER', 'er', False, False), row('PDCL', 'pdcl', False, False),
            row('Fine-tuning forgets', 'forget', False, False), row('Joint − fine-tuning', 'jf'),
            row('ER − fine-tuning', 'ef'), row('PDCL − fine-tuning', 'pf'), row('PDCL − ER', 'pe'),
            row('ER − fine-tuning, forgetting', 'ef_forget'), row('ER − fine-tuning, learned accuracy', 'ef_learn'),
            row('ER − fine-tuning, last task', 'ef_last'),
            row('PDCL − fine-tuning, forgetting', 'pf_forget'), row('PDCL − fine-tuning, learned accuracy', 'pf_learn')])
    held = lambda ok: 'held' if ok else '**failed**'
    rows = []
    for s in names[1:]:
        r = res[s]
        parts = [r['forget'][0] >= 6, r['jf'][0] >= 3, r['ef'][0] < 1, r['pf'][0] < 1]
        rows += [[f'`{s}`', 'fine-tuning forgets at least 6 points', pm(r['forget']), held(parts[0])],
                 ['', 'fine-tuning ends at least 3 points below joint training', pm(r['jf'], True, True), held(parts[1])],
                 ['', 'ER gains less than 1 point over fine-tuning', pm(r['ef'], True, True), held(parts[2])],
                 ['', 'PDCL gains less than 1 point over fine-tuning', pm(r['pf'], True, True), held(parts[3])],
                 ['', '**the prediction as a whole**', f'{sum(parts)} of 4 parts', held(all(parts))],
                 ['', 'refutation: fine-tuning forgets less than 4 points', pm(r['forget']),
                  '**refuted**' if r['forget'][0] < 4 else 'not refuted']]
    pred = '## The registered prediction, per variant\n\n' + md(['Variant', 'Part', 'Observed', 'Outcome'], rows)
    text = ('# S3 tables\n\nWritten by `python -m domainbed.scripts.s3_analysis` from the raw runs under `outputs/s3` '
            f'({len(new)} runs: four methods, seeds 0-9, 4,000 steps, memory 200, streams `seed:rev` and '
            '`seed:random`) and, for the original `seed`, from `results/a7_runs.csv`. Mean ± standard error over '
            'seeds; differences are paired by seed; bold = beyond two standard errors.\n\n' + main + '\n' + pred + '\n'
            + '\n'.join(variant_tables(runs[s], s, runs['seed']) for s in names[1:]))
    Path('results/s3_tables.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
