"""M1 and M3, seen versus unseen seed antibodies: every number of findings/findings_m1.md.

    python -m domainbed.scripts.m1_analysis

Registered in findings/findings.md, section 0h, items M1 and M3. The runs use the trainer's hparam
'unseen_split' (domainbed/scripts/train_batched.py): per run seed, 20% of all seed
antibodies are held out of every training split; of the other examples of a task, 20% are
held out at random. Each task has three parts, all logged at every checkpoint of a run:

    train               env<k>_in_*
    validation-seen     env<k>_out_*      held-out designs of antibodies that are trained on
    validation-unseen   env<k>_unseen_*   all the task's designs of held-out antibodies

Metrics are recomputed from the raw runs under outputs/m1 (results.jsonl; archived as
results/runs_m1.tar.xz; spec results/m1_sweeps.json), with the definitions of
stream_analysis.py applied to each validation set separately:

    final_acc    accuracy at the last step, averaged over the four tasks
    forgetting   for each task but the last, its best accuracy at the end of a phase (its
                 own or a later one) minus its final one, averaged
    learned_acc  accuracy of each task at the end of its own phase, averaged

Streams seed, seed:random, rounds, aglen, family, target; methods ERM (joint), Finetune,
ER at weight 1 with full memory, PDCL_RS at memory 200; seeds 0-9; 4,000 steps (1,000 per
task). "a ± b" is mean ± standard error over the ten seeds; differences are paired by seed;
bold = beyond two standard errors. Ratios are ratios of means over seeds with a 95%
percentile bootstrap interval (seeds resampled with replacement, 10,000 times, generator
seed 0). Writes results/m1_runs.csv, results/m1_curves.csv, results/m1_tables.md.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed import streams

ROOT = Path('outputs/m1')
DATA_DIR = 'data'
STREAMS = {'seed': 'seed', 'seed_random': 'seed:random', 'rounds': 'rounds', 'aglen': 'aglen',
           'family': 'family', 'target': 'target'}                      # run directory -> stream
JOINT, FT, ER, PDCL = 'ERM', 'Finetune', 'ER__w1_full', 'PDCL_RS'
METHODS = [JOINT, FT, ER, PDCL]
LABEL = {JOINT: 'Joint (ERM)', FT: 'Fine-tuning', ER: 'ER, full memory', PDCL: 'PDCL, memory 200'}
SETS = {'seen': 'out', 'unseen': 'unseen'}
T = 4
HOLDS_FORGET, HOLDS_GAP, REFUTED_FORGET = 0.4, 0.5, 0.7                # the registered bar
N_BOOT = 10000


# --------------------------------------------------------------------------
def run_rows(recs):
    """One row per run, plus its per-checkpoint curve rows."""
    steps = np.array([r['step'] for r in recs])
    phase = (steps[-1] + 1) // T
    row, last = {}, recs[-1]
    for name, key in list(SETS.items()) + [('train', 'in')]:
        acc = [100 * np.array([r[f'env{k}_{key}_acc'] for r in recs]) for k in range(T)]
        at = lambda k, step: acc[k][np.argmin(np.abs(steps - step))]
        forget = [max(at(k, l * phase) for l in range(k + 1, T)) - acc[k][-1] for k in range(T - 1)]
        own = [at(k, (k + 1) * phase) for k in range(T - 1)] + [acc[-1][-1]]
        row[f'final_acc_{name}'] = float(np.mean([a[-1] for a in acc]))
        row[f'forgetting_{name}'] = float(np.mean(forget))
        row[f'learned_acc_{name}'] = float(np.mean(own))
        for k in range(T):
            row[f'acc_{name}_{k}'] = float(acc[k][-1])
            row[f'own_{name}_{k}'] = float(own[k])
            row[f'n_{name}_{k}'] = int(last[f'env{k}_{key}_n'])
        for k in range(T - 1):
            row[f'forget_{name}_{k}'] = float(forget[k])
    row['own_gap'] = row['learned_acc_seen'] - row['learned_acc_unseen']
    for k in range(T):
        row[f'own_gap_{k}'] = row[f'own_seen_{k}'] - row[f'own_unseen_{k}']
    curve = [{'step': int(r['step']) + 1} | {f'{name}_{k}': 100 * r[f'env{k}_{key}_acc']
                                           for name, key in (('train', 'in'), ('seen', 'out'), ('unseen', 'unseen'))
                                           for k in range(T)} for r in recs]
    return row, curve


def load():
    rows, curves = [], []
    for done in sorted(ROOT.rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        assert recs[-1]['hparams'].get('unseen_split') and recs[-1]['step'] == 3999, d
        head = {'group': d.parent.parent.name, 'method': d.parent.name, 'seed': recs[-1]['args']['seed']}
        row, curve = run_rows(recs)
        rows.append(head | row)
        curves += [head | c for c in curve]
    return pd.DataFrame(rows), pd.DataFrame(curves)


# --------------------------------------------------------------------------
def stat(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def real(m, s):
    return abs(m) > 2 * s


def pm(m, s, signed=False, bold=False, nd=2):
    text = f'{m:+.{nd}f} ± {s:.{nd}f}' if signed else f'{m:.{nd}f} ± {s:.{nd}f}'
    return f'**{text}**' if bold and real(m, s) else text


def md(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


def values(df, group, method, col):
    """The column over seeds 0-9, in seed order."""
    d = df[(df['group'] == group) & (df['method'] == method)].sort_values('seed')
    assert list(d['seed']) == list(range(10)), (group, method, list(d['seed']))
    return d[col].values


def ratio(num, den, seed=0):
    """Ratio of means over seeds, with a 95% percentile bootstrap interval (paired by seed)."""
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(num), (N_BOOT, len(num)))
    boot = num[idx].mean(1) / den[idx].mean(1)
    return num.mean() / den.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def rt(r):
    return f'{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]'


def verdict(rf, rg):
    """The registered bar, from the two ratios (estimate, low, high) unseen / seen."""
    if rf[1] <= HOLDS_FORGET and rf[2] >= REFUTED_FORGET:
        return 'undecided', 'the interval of the forgetting ratio spans both bars'
    if rf[0] >= REFUTED_FORGET:
        return 'refuted', ('the interval lies above 0.70' if rf[1] >= REFUTED_FORGET
                           else 'estimate at or above 0.70; the interval reaches below 0.70')
    if rf[0] <= HOLDS_FORGET and rg[0] <= HOLDS_GAP:
        clean = rf[2] <= HOLDS_FORGET and rg[2] <= HOLDS_GAP
        return 'holds', 'both intervals lie below their bars' if clean else 'an interval crosses its bar'
    if rf[0] <= HOLDS_FORGET:
        return 'does not hold, not refuted', ('forgetting ratio at or below 0.40, but joint − fine-tuning on '
                                              'validation-unseen is more than half of that on validation-seen')
    return 'does not hold, not refuted', 'forgetting ratio between the bars (above 0.40, below 0.70)'


# --------------------------------------------------------------------------
def stream_facts(df):
    frame = streams.frame(DATA_DIR)
    ab = streams.seed_antibody(frame).values
    rows = []
    for g, name in STREAMS.items():
        task = streams.task_ids(DATA_DIR, name)
        tasks_of = pd.Series(task).groupby(ab).nunique()
        later = [np.isin(ab[task == k], ab[task > k]).mean() for k in range(T - 1)]
        d = df[(df['group'] == g) & (df['method'] == FT)]
        n = {s: np.mean([d[f'n_{s}_{k}'].mean() for k in range(T)]) for s in ('train', 'seen', 'unseen')}
        lo = min(d[f'n_unseen_{k}'].min() for k in range(T))
        rows.append([f'`{name}`', f'{int((tasks_of > 1).sum())} of {len(tasks_of)}',
                     ', '.join(f'{v:.2f}' for v in later),
                     f"{n['train']:.0f}", f"{n['seen']:.0f}", f"{n['unseen']:.0f}", f'{lo}'])
    return md(['Stream', 'Seed antibodies in more than one task',
               'Share of a task\'s examples whose seed antibody occurs in a later task (tasks 0, 1, 2)',
               'Train, per task', 'Validation-seen, per task', 'Validation-unseen, per task',
               'Smallest validation-unseen set of a task (any seed)'], rows)


def main_table(df, g):
    cols = []
    for s in SETS:
        v = {m: {c: values(df, g, m, f'{c}_{s}') for c in ('final_acc', 'forgetting', 'learned_acc')} for m in METHODS}
        col = [pm(*stat(v[m]['final_acc'])) for m in METHODS]
        col += [pm(*stat(v[m]['forgetting'])) for m in METHODS]
        col += [pm(*stat(v[m]['final_acc'] - v[FT]['final_acc']), signed=True, bold=True) for m in (JOINT, ER, PDCL)]
        col += [pm(*stat(v[m]['forgetting'] - v[FT]['forgetting']), signed=True, bold=True) for m in (ER, PDCL)]
        col += [pm(*stat(v[m]['learned_acc'])) for m in (FT, ER)]
        cols.append(col)
    d = [values(df, g, m, 'final_acc_seen') - values(df, g, m, 'final_acc_unseen') for m in METHODS]
    labels = ([f'Final accuracy, {LABEL[m]} (%)' for m in METHODS] + [f'Forgetting, {LABEL[m]} (points)' for m in METHODS]
              + ['Joint − fine-tuning', 'ER − fine-tuning', 'PDCL − fine-tuning',
                 'ER − fine-tuning, forgetting', 'PDCL − fine-tuning, forgetting',
                 'Accuracy at the end of the own phase, fine-tuning (%)', 'Accuracy at the end of the own phase, ER (%)'])
    third = [pm(*stat(x), signed=True, bold=True) for x in d] + [''] * (len(labels) - 4)
    return md(['', 'Validation-seen', 'Validation-unseen', 'Seen − unseen (paired)'],
              [[l, a, b, c] for l, a, b, c in zip(labels, cols[0], cols[1], third)])


def bar_rows(df):
    """Per stream: the two registered ratios and the verdict."""
    rows, out = [], {}
    for g, name in STREAMS.items():
        f = {s: values(df, g, FT, f'forgetting_{s}') for s in SETS}
        j = {s: values(df, g, JOINT, f'final_acc_{s}') - values(df, g, FT, f'final_acc_{s}') for s in SETS}
        rf, rg = ratio(f['unseen'], f['seen']), ratio(j['unseen'], j['seen'])
        v = verdict(rf, rg)
        out[g] = dict(rf=rf, rg=rg, verdict=v, f=f, j=j)
        registered = g in ('seed', 'seed_random')
        rows.append([f'`{name}`', pm(*stat(f['seen'])), pm(*stat(f['unseen'])),
                     pm(*stat(f['seen'] - f['unseen']), signed=True, bold=True), rt(rf),
                     pm(*stat(j['seen']), signed=True, bold=True), pm(*stat(j['unseen']), signed=True, bold=True), rt(rg),
                     (f'**{v[0]}** ({v[1]})' if registered else f'({v[0]}; not part of the registered verdict)')])
    table = md(['Stream', 'Fine-tuning forgets, seen', 'Fine-tuning forgets, unseen', 'Seen − unseen (paired)', 'Ratio unseen / seen [95%]',
                'Joint − fine-tuning, seen', 'Joint − fine-tuning, unseen', 'Ratio unseen / seen [95%]',
                'Registered bar'], rows)
    return table, out


def replay_rows(df):
    rows, out = [], {}
    for g, name in STREAMS.items():
        for m in (ER, PDCL):
            d = {s: values(df, g, m, f'final_acc_{s}') - values(df, g, FT, f'final_acc_{s}') for s in SETS}
            fo = {s: values(df, g, m, f'forgetting_{s}') - values(df, g, FT, f'forgetting_{s}') for s in SETS}
            ms, mu = stat(d['seen']), stat(d['unseen'])
            if real(*mu) and mu[0] > 0:
                surv = 'survives on unseen'
            elif real(*ms) and ms[0] > 0:
                surv = 'real on seen only'
            else:
                surv = 'no real gain on either'
            r = ratio(d['unseen'], d['seen']) if real(*ms) and ms[0] > 0 else None
            out[g, m] = dict(seen=ms, unseen=mu, surv=surv, ratio=r)
            rows.append([f'`{name}`', LABEL[m], pm(*ms, signed=True, bold=True), pm(*mu, signed=True, bold=True),
                         pm(*stat(d['seen'] - d['unseen']), signed=True, bold=True), rt(r) if r else 'n/a (no real gain on seen)',
                         pm(*stat(fo['seen']), signed=True, bold=True), pm(*stat(fo['unseen']), signed=True, bold=True), surv])
    return md(['Stream', 'Method', 'Gain over fine-tuning, seen', 'Gain, unseen', 'Seen − unseen (paired)',
               'Ratio unseen / seen [95%]', 'Forgetting vs fine-tuning, seen', 'Forgetting vs fine-tuning, unseen',
               'Gain in final accuracy'], rows), out


def m3_rows(df):
    """Fine-tuning: own-phase seen − unseen gap next to forgetting on each set; the registered test."""
    ref_gap, ref_f = values(df, 'seed', FT, 'own_gap'), values(df, 'seed', FT, 'forgetting_seen')
    rows, per_task, out = [], [], {}
    for g, name in STREAMS.items():
        gap, fs, fu = (values(df, g, FT, c) for c in ('own_gap', 'forgetting_seen', 'forgetting_unseen'))
        tr, se, un = (values(df, g, FT, f'learned_acc_{s}') for s in ('train', 'seen', 'unseen'))
        rgap, rfor = ratio(gap, ref_gap), ratio(fs, ref_f)
        dfor = stat(fs - ref_f)
        if g == 'seed':
            text = 'reference'
        else:
            less_mem = rgap[0] < 0.5
            hidden = not (real(*dfor) and dfor[0] < 0)          # forgetting on seen not below seed's
            if less_mem or hidden:
                text = 'explained: ' + ('memorises less (gap below half of `seed`\'s)' if less_mem
                                        else 'forgets as much as `seed` on validation-seen')
            elif rgap[0] >= 0.5 and rfor[0] < 0.5:
                text = '**not explained**: gap at least half of `seed`\'s, forgetting on seen below half of `seed`\'s'
            else:
                text = ('neither: gap at least half of `seed`\'s; forgetting on seen below `seed`\'s but not '
                        'below half of it')
        out[g] = dict(gap=stat(gap), fs=stat(fs), fu=stat(fu), rgap=rgap, rfor=rfor, text=text)
        rows.append([f'`{name}`', pm(*stat(tr)), pm(*stat(se)), pm(*stat(un)), pm(*stat(gap), signed=True, bold=True),
                     pm(*stat(fs)), pm(*stat(fu)), '1' if g == 'seed' else rt(rgap), '1' if g == 'seed' else rt(rfor), text])
        per_task.append([f'`{name}`'] + [pm(*stat(values(df, g, FT, f'own_gap_{k}')), signed=True, bold=True) for k in range(T)]
                        + [pm(*stat(values(df, g, FT, f'forget_seen_{k}'))) for k in range(T - 1)]
                        + [pm(*stat(values(df, g, FT, f'forget_unseen_{k}'))) for k in range(T - 1)])
    main = md(['Stream', 'Train, own phase (%)', 'Validation-seen, own phase (%)', 'Validation-unseen, own phase (%)',
               'Own-phase gap seen − unseen (points)', 'Forgetting, seen', 'Forgetting, unseen',
               'Gap / `seed`\'s gap [95%]', 'Forgetting on seen / `seed`\'s [95%]', 'Registered test'], rows)
    tasks = md(['Stream'] + [f'Gap, task {k}' for k in range(T)] + [f'Forgets on seen, task {k}' for k in range(T - 1)]
               + [f'Forgets on unseen, task {k}' for k in range(T - 1)], per_task)
    return main, tasks, out


def joint_gap(df):
    rows = []
    for g, name in STREAMS.items():
        cells = [f'`{name}`']
        for m in METHODS:
            cells.append(pm(*stat(values(df, g, m, 'final_acc_seen') - values(df, g, m, 'final_acc_unseen')),
                            signed=True, bold=True))
        cells.append(pm(*stat(values(df, g, JOINT, 'final_acc_train'))))
        rows.append(cells)
    return md(['Stream'] + [f'{LABEL[m]}: final seen − unseen' for m in METHODS] + ['Joint: final train accuracy (%)'], rows)


def main():
    df, curves = load()
    n = len(df)
    assert n == 240, n
    df.to_csv('results/m1_runs.csv', index=False)
    keys = [c for c in curves.columns if c not in ('group', 'method', 'seed', 'step')]
    curves.groupby(['group', 'method', 'step'])[keys].mean().round(3).reset_index().to_csv('results/m1_curves.csv', index=False)

    bar, B = bar_rows(df)
    rep, R = replay_rows(df)
    m3, m3_tasks, M3 = m3_rows(df)
    out = ['# M1 and M3 tables\n',
           f'Written by `python -m domainbed.scripts.m1_analysis` from the raw runs under `outputs/m1` ({n} runs: six '
           'streams, four methods, seeds 0-9, 4,000 steps, split `unseen_split`). Mean ± standard error over seeds; '
           'differences are paired by seed; bold = beyond two standard errors. Ratios are ratios of means with a 95% '
           'bootstrap interval over seeds.\n',
           '## The split, measured\n', stream_facts(df),
           '## M1: the registered bar\n',
           'Holds: fine-tuning\'s forgetting on validation-unseen at most 0.40 of that on validation-seen and joint − '
           'fine-tuning on validation-unseen at most 0.50 of that on validation-seen. Refuted: forgetting ratio at least '
           '0.70. Undecided: the interval of the forgetting ratio spans both bars.\n', bar]
    v = [B[g]['verdict'][0] for g in ('seed', 'seed_random')]
    overall = ('supported (holds on both)' if v == ['holds', 'holds'] else
               'refuted on both' if v == ['refuted', 'refuted'] else
               'not supported (it must hold on both `seed` and `seed:random`)')
    out.append(f'Verdict: `seed` **{v[0]}**, `seed:random` **{v[1]}**; the hypothesis is **{overall}**.\n')
    out += ['## M1: replay\'s gain over fine-tuning on each validation set (final accuracy, points)\n', rep]
    for g, name in STREAMS.items():
        out += [f'## M1: stream `{name}`\n', main_table(df, g)]
    out += ['## M1: final seen − unseen accuracy of every method (points)\n', joint_gap(df),
            '## M3: what fine-tuning memorises, next to what it forgets\n',
            'Own phase = accuracy of each task at the end of its own phase, averaged over the four tasks. Registered '
            'test for `aglen`, `family`, `target`: the hypothesis explains why the stream forgets less only if its '
            'own-phase gap is less than half of `seed`\'s, or its forgetting on validation-seen is as large as `seed`\'s '
            '(here: not below it beyond two standard errors, paired by seed); it does not if the gap is at least half '
            'of `seed`\'s and forgetting on validation-seen is less than half of `seed`\'s.\n', m3,
            '### Per task\n', m3_tasks]
    Path('results/m1_tables.md').write_text('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    main()
