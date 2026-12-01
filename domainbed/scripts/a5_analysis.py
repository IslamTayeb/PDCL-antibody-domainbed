"""A5, "Predicted crossover": per-run table and tables from the raw runs.

    python -m domainbed.scripts.a5_analysis

Reads outputs/a5/skew0.9/<method>/env-1_seed<s>/results.jsonl (spec
results/a5_sweeps.json): fine-tuning, ER (replay weight 1) and PDCL (PDCL_RS as
published) on `skew:0.9`, 1,000 steps per task, memory 200 to 2,000, seeds 0-9.
If outputs/a5 is absent the per-run table is read back from results/a5_runs.csv.
Writes results/a5_runs.csv (one row per run), results/a5_curves.csv (dual
variables and losses of the earlier tasks at every checkpoint of the last
phase, mean over seeds) and results/a5_tables.md.

Per-run columns beyond those of stream_analysis.run_row (k = earlier task 0..2;
"last step" = the checkpoint after the last optimizer step; "last phase" = the
checkpoints at steps 3,100, 3,200, ..., 3,900 and 3,999):
    dual_k            dual variable of task k at the last step (run_row)
    dual_phase_k      the same, averaged over the checkpoints of the last phase
    dual_last, dual_phase   their means over the three earlier tasks
    mem_loss_k, eps_k, val_loss_k   loss on the stored examples of task k, its
                      constraint level and its validation loss, at the last step;
                      without _k: mean over k
    stored_k, distinct_k   stored examples of task k in the last phase, and how
                      many of them are distinct (the staging pool samples the
                      phase's minibatches, so an example can be stored twice)
    views_k           times a stored example of task k is replayed in the last
                      phase: 1,000 steps x min(32, stored_k) / stored_k
    views_distinct_k  the same per distinct example (/ distinct_k)

Crossover as registered (findings/findings.md, 0f, A5): the smallest memory at which
dual_last >= 0.1 in a majority of seeds (more than half).
Differences are paired by seed; "a ± b" is mean ± standard error over seeds;
bold = larger than two standard errors.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts.stream_analysis import run_row

ROOT = Path('outputs/a5')
MEMORY = [200, 400, 600, 800, 1200, 2000]
FT, ER, PDCL = 'Fine-tuning', 'ER', 'PDCL'
METHOD = {'Finetune': FT, 'ER': ER, 'PDCL_RS': PDCL}
PHASE, BATCH, K = 1000, 32, 3
THRESHOLD = 0.1
RUNS, CURVES, TABLES = 'results/a5_runs.csv', 'results/a5_curves.csv', 'results/a5_tables.md'


def load():
    rows, curves = [], []
    for done in sorted(ROOT.rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        last, hp = recs[-1], recs[-1]['hparams']
        method = METHOD[last['args']['algorithm']]
        assert last['args']['stream'] == 'skew:0.9' and last['step'] == 4 * PHASE - 1
        assert hp['batch_size'] == BATCH
        memory = 0 if method == FT else int(hp['buffer_size'])
        row = {'group': d.parent.parent.name, 'method': method, 'memory': memory} | run_row(recs)
        row['earlier_val_loss'] = float(np.mean([last[f'env{k}_out_loss'] for k in range(K)]))
        if method != FT:
            final =[r for r in recs if r['step'] > K * PHASE]
            assert len(final) == 10, len(final)
            for k in range(K):
                row[f'dual_phase_{k}'] = float(np.mean([r[f'dual_{k}'] for r in final]))
                row[f'mem_loss_{k}'] = last[f'mem_loss_{k}']
                row[f'val_loss_{k}'] = last[f'val_loss_{k}']
                row[f'stored_{k}'] = last[f'buf_{k}']
                row[f'distinct_{k}'] = last[f'buf_unique_{k}']
                # the memory is refilled at the end of a phase only
                assert all(r[f'buf_{k}'] == last[f'buf_{k}'] for r in final)
                shown = PHASE * min(BATCH, last[f'buf_{k}'])
                row[f'views_{k}'] = shown / last[f'buf_{k}']
                row[f'views_distinct_{k}'] = shown / last[f'buf_unique_{k}']
            for key, src in (('dual_last', 'dual'), ('dual_phase', 'dual_phase'), ('mem_loss', 'mem_loss'),
                             ('eps', 'eps'), ('val_loss', 'val_loss'), ('stored', 'stored'),
                             ('distinct', 'distinct'), ('views', 'views'),
                             ('views_distinct', 'views_distinct')):
                row[key] = float(np.mean([row[f'{src}_{k}'] for k in range(K)]))
            for r in final:
                curves.append({'method': method, 'memory': memory, 'seed': row['seed'], 'step': r['step']}
                              | {f'{key}_{k}': r[f'{key}_{k}'] for key in ('dual', 'mem_loss', 'val_loss')
                                 for k in range(K)})
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(['method', 'memory', 'seed']).reset_index(drop=True)
    cv = pd.DataFrame(curves).groupby(['method', 'memory', 'step']).mean().drop(columns='seed').reset_index()
    return df, cv


def seeds(df, m, mem, value):
    d = df[(df['method'] == m) & (df['memory'] == (0 if m == FT else mem))]
    v = d.set_index('seed')[value].sort_index()
    assert len(v) == 10, (m, mem, len(v))
    return v


def ms(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def stat(df, m, mem, value):
    return ms(seeds(df, m, mem, value))


def diff(df, a, b, mem, value='final_acc'):
    return ms(seeds(df, a, mem, value) - seeds(df, b, mem, value))


def pm(v, nd=2):
    return f'{v[0]:.{nd}f} ± {v[1]:.{nd}f}'


def spm(v, nd=2):
    t = f'{v[0]:+.{nd}f} ± {v[1]:.{nd}f}'.replace('-', '−')
    return f'**{t}**' if abs(v[0]) > 2 * v[1] else t


def md(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


def crossover(df):
    """(memory or None, {memory: seeds at or above the threshold})."""
    count = {mem: int((seeds(df, PDCL, mem, 'dual_last') >= THRESHOLD).sum()) for mem in MEMORY}
    hit = [mem for mem in MEMORY if count[mem] > 5]
    return (hit[0] if hit else None), count


def tables(df):
    T = []
    add = lambda title, header, rows, note='': T.append(
        f'## T{len(T) + 1}. {title}\n\n' + (note + '\n\n' if note else '') + md(header, rows))
    label = lambda mem: f'{mem:,}'

    cross, count = crossover(df)
    for key, title in (('dual', 'PDCL: dual variable of each earlier task at the last step'),
                       ('dual_phase', 'PDCL: dual variable of each earlier task, averaged over the last phase')):
        mean = 'dual_last' if key == 'dual' else 'dual_phase'
        rows = []
        for mem in MEMORY:
            v = seeds(df, PDCL, mem, mean)
            rows.append([label(mem)] + [pm(stat(df, PDCL, mem, f'{key}_{k}'), 3) for k in range(K)]
                        + [pm(ms(v), 3), f'{v.min():.3f} to {v.max():.3f}',
                           f'{int((v >= THRESHOLD).sum())} of 10', f'{int((v > 0).sum())} of 10'])
        add(title, ['Memory', 'Task 1', 'Task 2', 'Task 3', 'Mean over tasks', 'Range over seeds',
                    f'Seeds with mean ≥ {THRESHOLD}', 'Seeds with mean > 0'], rows)

    rows = []
    for a, b in zip(MEMORY[:-1], MEMORY[1:]):
        rows.append([f'{label(b)} − {label(a)}',
                     spm(ms(seeds(df, PDCL, b, 'dual_last') - seeds(df, PDCL, a, 'dual_last')), 3),
                     spm(ms(seeds(df, PDCL, b, 'dual_phase') - seeds(df, PDCL, a, 'dual_phase')), 3)])
    a, b = MEMORY[0], MEMORY[-1]
    rows.append([f'{label(b)} − {label(a)}',
                 spm(ms(seeds(df, PDCL, b, 'dual_last') - seeds(df, PDCL, a, 'dual_last')), 3),
                 spm(ms(seeds(df, PDCL, b, 'dual_phase') - seeds(df, PDCL, a, 'dual_phase')), 3)])
    add('PDCL: change of the mean dual variable with memory size (paired by seed)',
        ['Memory sizes', 'At the last step', 'Averaged over the last phase'], rows)

    rows = []
    for m in (PDCL, ER):
        for mem in MEMORY:
            ratio = seeds(df, m, mem, 'mem_loss') / seeds(df, m, mem, 'eps')
            gap = seeds(df, m, mem, 'val_loss') - seeds(df, m, mem, 'mem_loss')
            over = np.mean([(seeds(df, m, mem, f'mem_loss_{k}') > seeds(df, m, mem, f'eps_{k}')).mean()
                            for k in range(K)])
            rows.append([m, label(mem), pm(stat(df, m, mem, 'mem_loss'), 3), pm(stat(df, m, mem, 'eps'), 3),
                         pm(ms(ratio), 2), f'{100 * over:.0f}%', pm(stat(df, m, mem, 'val_loss'), 3),
                         pm(ms(gap), 3)])
    ft = pm(stat(df, FT, 0, 'earlier_val_loss'), 3)
    add('Loss on the stored examples of the earlier tasks at the last step, against the constraint level and '
        'the validation loss (mean over the three earlier tasks)',
        ['Method', 'Memory', 'Stored loss', 'Constraint level', 'Stored / level',
         'Task-seed pairs with stored loss above level', 'Validation loss', 'Validation − stored'], rows,
        'The constraint level of a task is 1.1 × its training loss when its phase ended; ER does not use it. '
        'A dual variable rises only while the loss on the replayed batch is above the level. '
        f'Fine-tuning\'s validation loss on the earlier tasks at the last step: {ft}.')

    cell = lambda mem, key: ' / '.join(f"{stat(df, PDCL, mem, f'{key}_{k}')[0]:.3f}" for k in range(K))
    rows = [[label(mem), cell(mem, 'mem_loss'), cell(mem, 'eps'), cell(mem, 'val_loss'), cell(mem, 'dual')]
            for mem in MEMORY]
    add('PDCL, task by task at the last step (tasks 1 / 2 / 3; means over seeds)',
        ['Memory', 'Stored loss', 'Constraint level', 'Validation loss', 'Dual variable'], rows,
        'Tasks 1 and 3 have a binder rate of 0.91, tasks 2 and 4 of 0.11, so the last task agrees with task 2 '
        'and conflicts with tasks 1 and 3.')

    rows = []
    for m in (PDCL, ER):
        for mem in MEMORY:
            d = df[(df['method'] == m) & (df['memory'] == mem)]
            cell = lambda key, nd=0: ' / '.join(f"{d[f'{key}_{k}'].mean():.{nd}f}" for k in range(K))
            rows.append([m, label(mem), f'{96000 / mem:.0f}', cell('stored'), cell('distinct'),
                         cell('views'), f"{d['views'].mean():.0f}", f"{d['views_distinct'].mean():.0f}"])
    add('Times a stored example is replayed in the last phase (1,000 steps, 32 stored examples per earlier '
        'task and step)',
        ['Method', 'Memory', 'Registered estimate (96,000 / M)', 'Stored, tasks 1 / 2 / 3',
         'Distinct, tasks 1 / 2 / 3', 'Replays per stored example, tasks 1 / 2 / 3', 'Mean over tasks',
         'Per distinct example'], rows,
        'For comparison, a current-task example is seen about 15 times per phase (32,000 draws from about '
        '2,120 training examples).')

    for value, title in (('final_acc', 'Final accuracy (%)'), ('forgetting', 'Forgetting (points)')):
        ft = pm(stat(df, FT, 0, value))
        rows = [[label(mem), ft, pm(stat(df, ER, mem, value)), pm(stat(df, PDCL, mem, value)),
                 spm(diff(df, PDCL, FT, mem, value)), spm(diff(df, ER, FT, mem, value)),
                 spm(diff(df, PDCL, ER, mem, value))] for mem in MEMORY]
        add(title, ['Memory', 'Fine-tuning', 'ER', 'PDCL', 'PDCL − fine-tuning', 'ER − fine-tuning', 'PDCL − ER'],
            rows)

    # registered prediction
    means = [stat(df, PDCL, mem, 'dual_last')[0] for mem in MEMORY]
    steps_up = sum(b > a for a, b in zip(means[:-1], means[1:]))
    ends = ms(seeds(df, PDCL, MEMORY[-1], 'dual_last') - seeds(df, PDCL, MEMORY[0], 'dual_last'))
    increases = steps_up == len(MEMORY) - 1 and ends[0] > 2 * ends[1]
    in_range = cross is not None and 400 <= cross <= 1200
    seeds_txt = ', '.join(f'{label(mem)}: {count[mem]}' for mem in MEMORY)
    head = ('## Registered prediction\n\n' + md(['Item', 'Observed', 'Outcome'], [
        [f'Crossover (smallest memory with mean final dual ≥ {THRESHOLD} in more than 5 of 10 seeds) at about '
         '600; fails if below 400 or above 1,200',
         (f'{label(cross)}' if cross else f'none on the grid (above {label(MEMORY[-1])})')
         + f'. Seeds at or above {THRESHOLD}, by memory: {seeds_txt}',
         'held' if in_range else '**failed**'],
        ['Final duals increase with memory',
         f'mean final dual by memory: ' + ', '.join(f'{v:.3f}' for v in means)
         + f'; {steps_up} of {len(MEMORY) - 1} steps up; {label(MEMORY[-1])} − {label(MEMORY[0])} = '
         + spm(ends, 3), 'held' if increases else '**failed**'],
        ['Prediction as a whole', '', 'held' if in_range and increases else '**failed**']]))
    return head + '\n' + '\n'.join(T)


def main():
    if ROOT.exists():
        df, cv = load()
        df.round(6).to_csv(RUNS, index=False)
        cv.round(6).to_csv(CURVES, index=False)
    df = pd.read_csv(RUNS)
    n = df.groupby(['method', 'memory']).size()
    assert len(n) == 1 + 2 * len(MEMORY) and (n == 10).all(), n
    assert (df['steps'] == 4 * PHASE).all()
    text = ('# A5 tables\n\nWritten by `python -m domainbed.scripts.a5_analysis` from the raw runs under '
            f'`outputs/a5` ({len(df)} runs: fine-tuning, and ER with weight 1 and PDCL at six memory sizes; '
            '`skew:0.9`, 1,000 steps per task, ten seeds). Mean ± standard error over seeds; differences are '
            'paired by seed; **bold** = larger than two standard errors. Tasks are numbered 1 to 4; tasks 1 to 3 '
            'are the earlier tasks of the last phase.\n\n' + tables(df))
    Path(TABLES).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
