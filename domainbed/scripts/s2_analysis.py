"""S2, "Can memory repair the forgetting on the seed-antibody stream?": every number from the raw runs.

    python -m domainbed.scripts.s2_analysis            # reads outputs/s2
    python -m domainbed.scripts.s2_analysis --cached   # reads results/s2_runs.csv instead

Design: findings/findings.md, section 0g, item S2. Reads
outputs/s2/seed/<method>/env-1_seed<s>/results.jsonl (spec: results/s2_sweeps.json; raw logs
archived in results/runs_s2.tar.xz, `tar xJf results/runs_s2.tar.xz`); writes
results/s2_runs.csv (one row per run) and results/s2_tables.md.

Arms. Joint (ERM) and fine-tuning have no memory. At memory 200, 1,000 and 3,000: ER with a fixed
replay weight w (six weights), PDCL (PDCL_RS, default: constraints measured on the replayed
stored examples), PDCL oracle (dual_source=val: measured on the validation set), PDCL split
(dual_source=split: half of the memory replayed, the other half held back and only measured on).
At "full" (hparam full_memory: the memory of an earlier task is its whole training split): ER
(six weights) and default PDCL. Staging pool as in R1 and P1: 1,000 (the default) at memory 200
and 1,000, 3,000 at memory 3,000, none at full memory.

Conventions (those of F1, P1, V3). "a ± b" is mean ± standard error over the ten seeds
(std/sqrt(n), ddof=1); differences are paired by seed; bold = beyond two standard errors ("real").
"ER*" = ER at the split-seed best weight (V3's procedure): the weight with the highest mean final
accuracy on seeds 0-4 is scored on seeds 5-9 and the reverse; every ER* quantity (accuracy on
the newest task, learned accuracy, forgetting) is read at that same weight.
"Share of the gap closed" = mean(method - fine-tuning) / mean(joint - fine-tuning); the interval
is the 2.5th to 97.5th percentile of 10,000 bootstrap resamples of the ten seeds (the three runs
of a seed are resampled together; generator seed 0).

How the registered predictions are read (fixed in this file before any S2 result was read):
  (a) held if no share closed at memory 200 (ER*, every fixed weight, PDCL, split, oracle) is
      above 0.25 at the point estimate.
  (b) held if ER*'s share rises strictly from 200 to 1,000 to 3,000 to full and is above 0.5 at
      full, both at the point estimate (the interval is printed next to it).
  (c) held if PDCL - ER* is negative at 1,000, 3,000 and full and beyond two standard errors at full.
  (d) held if oracle - PDCL at memory 200 is positive beyond two standard errors and split - PDCL
      is not.
  (e) "ER's loss on the newest task" is the one A7 observed: ER with weight 1, final accuracy on
      task 3 minus fine-tuning's. Held if it is negative beyond two standard errors at memory
      1,000 and its mean is closer to zero at full memory than at 1,000. The same at ER* and at
      every weight is printed next to it.

Per-run columns beyond those of stream_analysis.run_row (k = earlier task, 0..2):
    last_acc     validation accuracy on the newest task (task 3) at the last step
    earlier_acc  the same averaged over tasks 0..2
    mem_loss, val_loss, held_loss   loss on the replayed stored examples, on the validation set
                 and (split) on the held-back half, averaged over the checkpoints after task k's
                 phase (the one on the phase boundary included) and over k
    *_final      the same at the last step
    eps          constraint level, mean over k
    dual_mean    dual variable, mean over the checkpoints after the phase and over k
    dual_final   dual variable at the last step, mean over k
    dual_max     largest dual variable at any checkpoint and task
    excess       the loss the run's dual update is driven by (mem / val / held by arm) minus
                 epsilon_k, averaged over the checkpoints after the boundary and over k
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts.stream_analysis import run_row
from domainbed.scripts.v3_analysis import HALVES, pick

ROOT = Path('outputs/s2')
REPEAT = Path('outputs/s2_repeat')    # 20 runs repeated alone, for the cross-check only
GROUP = 'seed'
MEMORY = ['200', '1000', '3000', 'full']
FINITE = MEMORY[:3]
LABEL = {'200': '200', '1000': '1,000', '3000': '3,000', 'full': 'full'}
POOL = {'200': 1000, '1000': 1000, '3000': 3000}
WEIGHTS = [0.01, 0.03, 0.1, 0.3, 1, 3]
ER = [f'ER w={w:g}' for w in WEIGHTS]
JOINT, FT, STAR = 'Joint (ERM)', 'Fine-tuning', 'ER*'
DEFAULT, ORACLE, SPLIT = 'PDCL', 'PDCL oracle', 'PDCL split'
PDCL = [DEFAULT, SPLIT, ORACLE]
SOURCE = {'memory': DEFAULT, 'val': ORACLE, 'split': SPLIT}
MEASURED = {DEFAULT: 'mem', ORACLE: 'val', SPLIT: 'held'}
N_RUNS = 10 * (2 + 3 * (len(ER) + 3) + len(ER) + 1)
N_BOOT = 10000


def arms(mem):
    return ER + ([DEFAULT] if mem == 'full' else PDCL)


# --------------------------------------------------------------------------
# raw runs -> one row per run
# --------------------------------------------------------------------------
def method_of(recs):
    hp, alg = recs[-1]['hparams'], recs[-1]['args']['algorithm']
    if alg == 'ERM':
        return JOINT, ''
    if alg == 'Finetune':
        return FT, ''
    mem = 'full' if hp.get('full_memory') else str(hp['buffer_size'])
    if alg == 'ER':
        return f"ER w={hp['replay_weight']:g}", mem
    return SOURCE[hp.get('dual_source', 'memory')], mem


def load():
    rows = []
    for done in sorted(ROOT.rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        method, mem = method_of(recs)
        hp = recs[-1]['hparams']
        row = {'group': d.parent.parent.name, 'method': method, 'memory': mem,
               'pool_size': hp.get('pool_size', 0) if mem in POOL else 0} | run_row(recs)
        assert row['stream'] == 'seed' and row['steps'] == 4000 and row['n_tasks'] == 4, d
        if mem in POOL:
            assert hp['pool_size'] == POOL[mem], d
        n, steps = 4, np.array([r['step'] for r in recs])
        phase = row['steps'] // n
        row['last_acc'] = row[f'acc_{n - 1}']
        row['earlier_acc'] = float(np.mean([row[f'acc_{k}'] for k in range(n - 1)]))
        if method != JOINT:
            acc = {}
            put = lambda key, v: acc.setdefault(key, []).append(float(v))
            for k in range(n - 1):
                after = steps >= (k + 1) * phase
                assert steps[after][0] == (k + 1) * phase
                series = {}
                for key in ('mem', 'val', 'held'):
                    v = np.array([r.get(f'{key}_loss_{k}', np.nan) for r in recs], dtype=float)[after]
                    series[key] = v
                    put(f'{key}_loss', v.mean())
                    put(f'{key}_loss_final', v[-1])
                    row[f'{key}_loss_{k}'] = float(v.mean())
                if method != FT:
                    assert hp['epsilon_scale'] == 1.1 and hp['dual_lr'] == 0.01
                    put('dual_mean', row[f'dual_mean_{k}'])
                    put('dual_final', row[f'dual_{k}'])
                    put('dual_max', max(r[f'dual_{k}'] for r in recs))
                    put('eps', row[f'eps_{k}'])
                    row[f'buf_unique_{k}'] = recs[-1][f'buf_unique_{k}']
                    if method in MEASURED:
                        put('excess', series[MEASURED[method]][1:].mean() - row[f'eps_{k}'])
            row |= {key: float(np.max(v) if key == 'dual_max' else np.mean(v)) for key, v in acc.items()}
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def ms(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def real(m, s):
    return abs(m) > 2 * s


def pm(m, s, nd=2):
    return f'{m:.{nd}f} ± {s:.{nd}f}'


def spm(m, s, nd=2):
    t = f'{m:+.{nd}f} ± {s:.{nd}f}'
    return f'**{t}**' if real(m, s) else t


def md(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


def star_weights(df, mem):
    """The ER weights with the highest mean final accuracy on seeds 0-4 and on seeds 5-9."""
    er = df[(df.memory == mem) & df.method.isin(ER)].pivot(index='seed', columns='method', values='final_acc')[ER]
    assert list(er.index) == list(range(10)) and not er.isna().any().any()
    return [pick(er, h) for h in HALVES]


def seeds(df, m, mem, value='final_acc'):
    """Value per seed. Joint and fine-tuning have no memory and serve every memory size; ER* is
    ER at the weight picked (by final accuracy) on the other half of the seeds."""
    if m == STAR:
        w = star_weights(df, mem)
        a, b = seeds(df, w[0], mem, value), seeds(df, w[1], mem, value)
        return pd.concat([a.loc[HALVES[1]], b.loc[HALVES[0]]]).sort_index()
    d = df[df.method == m]
    if m not in (JOINT, FT):
        d = d[d.memory == mem]
    s = d.set_index('seed')[value].sort_index()
    assert list(s.index) == list(range(10)), (m, mem, len(s))
    return s


def stat(df, m, mem, value='final_acc'):
    return ms(seeds(df, m, mem, value))


def diff(df, a, b, mem, value='final_acc'):
    return ms(seeds(df, a, mem, value) - seeds(df, b, mem, value))


def best_all(df, mem):
    """The ER weight with the highest mean final accuracy on all ten seeds (same-seed choice)."""
    return max(ER, key=lambda m: stat(df, m, mem)[0])


def gap_closed(df, m, mem, rng):
    """Share of the joint - fine-tuning gap closed, with a bootstrap interval over seeds."""
    num = (seeds(df, m, mem) - seeds(df, FT, mem)).to_numpy()
    den = (seeds(df, JOINT, mem) - seeds(df, FT, mem)).to_numpy()
    idx = rng.integers(0, len(num), size=(N_BOOT, len(num)))
    boot = num[idx].mean(1) / den[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return num.mean() / den.mean(), lo, hi


def share(x):
    return f'{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]'


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def tables(df):
    T = []
    add = lambda title, header, rows, note='': T.append(
        f'### T{sum(t.startswith("###") for t in T) + 1}. {title}\n\n' + md(header, rows) + note)
    head = [LABEL[m] for m in MEMORY]
    over = lambda fn, m: [fn(mem) if m in arms(mem) or m in (STAR, JOINT, FT) else '—' for mem in MEMORY]
    wname = lambda m: f'{float(m[5:]):g}'

    n = df.groupby(['method', 'memory']).size()
    T.append(f'# S2. Can memory repair the forgetting on the seed-antibody stream?\n\n'
             f'Generated by `python -m domainbed.scripts.s2_analysis` from the raw runs under `outputs/s2` '
             f'(archive: `results/runs_s2.tar.xz`). {len(df)} runs of {N_RUNS}; seeds per arm: {n.min()} to '
             f'{n.max()}. Stream `seed`, 1,000 steps per task, seeds 0 to 9. Columns are memory sizes; joint '
             f'training and fine-tuning have no memory (one set of ten runs each, repeated across the columns). '
             f'Staging pool: 1,000 at memory 200 and 1,000; 3,000 at memory 3,000; none at full memory. '
             f'Mean ± standard error over seeds; differences paired by seed; **bold** = beyond two standard '
             f'errors. ER* = ER at the split-seed best weight.\n')
    j, f = stat(df, JOINT, ''), stat(df, FT, '')
    gap = diff(df, JOINT, FT, '')
    T.append(f'Joint training {pm(*j)}; fine-tuning {pm(*f)}, forgetting {pm(*stat(df, FT, "", "forgetting"))} '
             f'(tasks 0 / 1 / 2: ' + ' / '.join(f"{stat(df, FT, '', f'forget_{k}')[0]:.1f}" for k in range(3))
             + f'), learned accuracy {pm(*stat(df, FT, "", "learned_acc"))}, newest task '
             f'{pm(*stat(df, FT, "", "last_acc"))}; joint − fine-tuning {spm(*gap)} (the gap to close); '
             f'joint training: newest task {pm(*stat(df, JOINT, "", "last_acc"))}.\n')

    stars = {mem: star_weights(df, mem) for mem in MEMORY}
    wrow = ['w picked on seeds 0–4 / 5–9 (all ten)'] + [
        f'{wname(stars[mem][0])} / {wname(stars[mem][1])} ({wname(best_all(df, mem))})' for mem in MEMORY]
    methods = [JOINT, FT] + ER + [STAR] + PDCL

    # ---- accuracy, forgetting -------------------------------------------
    for value, title in (('final_acc', 'Final accuracy (%)'), ('forgetting', 'Forgetting (points)'),
                         ('learned_acc', 'Learned accuracy: each task at the end of its own phase, mean (%)'),
                         ('last_acc', 'Accuracy on the newest task (task 3) at the last step (%)'),
                         ('earlier_acc', 'Mean accuracy on the earlier tasks (0 to 2) at the last step (%)')):
        rows = [[m] + over(lambda mem: pm(*stat(df, m, mem, value)), m) for m in methods]
        if value == 'final_acc':
            rows.append(wrow)
        add(title, ['Method'] + head, rows)

    # ---- main table -----------------------------------------------------
    main = [m for m in methods if m != FT]
    add('Main table: final accuracy minus fine-tuning (points, paired)', ['Method'] + head,
        [[m] + over(lambda mem: spm(*diff(df, m, FT, mem)), m) for m in main] + [wrow])

    rng = np.random.default_rng(0)
    closed = {(m, mem): gap_closed(df, m, mem, rng) for mem in MEMORY for m in arms(mem) + [STAR]}
    add('Share of the joint − fine-tuning gap closed, (method − fine-tuning) / (joint − fine-tuning), '
        'with a 95% bootstrap interval over seeds', ['Method'] + head,
        [[m] + over(lambda mem: share(closed[m, mem]), m) for m in ER + [STAR] + PDCL],
        f'\nGap: joint − fine-tuning = {gap[0]:.2f} ± {gap[1]:.2f} points. 1 = joint training, 0 = fine-tuning.\n')

    rows = []
    for m in PDCL:
        rows.append([f'{m} − ER* (split seeds)'] + over(lambda mem: spm(*diff(df, m, STAR, mem)), m))
        rows.append([f'{m} − ER at the best weight on all ten seeds (same seeds, favours replay)']
                    + over(lambda mem: spm(*diff(df, m, best_all(df, mem), mem)), m))
        rows.append([f'{m} − ER w=1'] + over(lambda mem: spm(*diff(df, m, 'ER w=1', mem)), m))
    rows.append([f'{ORACLE} − {DEFAULT}'] + over(lambda mem: spm(*diff(df, ORACLE, DEFAULT, mem)), ORACLE))
    rows.append([f'{SPLIT} − {DEFAULT}'] + over(lambda mem: spm(*diff(df, SPLIT, DEFAULT, mem)), SPLIT))
    rows.append([f'{ORACLE} − {SPLIT}'] + over(lambda mem: spm(*diff(df, ORACLE, SPLIT, mem)), ORACLE))
    rows.append([f'Joint − ER*'] + [spm(*diff(df, JOINT, STAR, mem)) for mem in MEMORY])
    rows.append([f'Joint − {DEFAULT}'] + [spm(*diff(df, JOINT, DEFAULT, mem)) for mem in MEMORY])
    add('PDCL against ER, and the PDCL arms against each other (final accuracy, points, paired)',
        ['Difference'] + head, rows)

    add('Default PDCL (no weight to tune) minus ER at every fixed weight (final accuracy, points, paired)',
        ['Difference'] + head,
        [[f'{DEFAULT} − {m}'] + [spm(*diff(df, DEFAULT, m, mem)) for mem in MEMORY] for m in ER]
        + [['Rank of PDCL among the six weights and itself (1 = best mean)']
           + [str(1 + sum(stat(df, m, mem)[0] > stat(df, DEFAULT, mem)[0] for m in ER)) for mem in MEMORY]])

    rows = []
    for a, b in zip(MEMORY[:-1], MEMORY[1:]):
        rows.append([f'{LABEL[a]} → {LABEL[b]}'] + [
            spm(*ms(seeds(df, m, b) - seeds(df, m, a))) if m in arms(b) or m == STAR else '—'
            for m in [STAR, 'ER w=1', DEFAULT, SPLIT, ORACLE]])
    rows.append(['200 → full'] + [spm(*ms(seeds(df, m, 'full') - seeds(df, m, '200')))
                                  for m in [STAR, 'ER w=1', DEFAULT]] + ['—', '—'])
    add('Gain in final accuracy from more memory (points, paired by seed)',
        ['Memory', STAR, 'ER w=1', DEFAULT, SPLIT, ORACLE], rows)

    # ---- where replay pays and costs --------------------------------------
    for value, title in (('last_acc', 'Accuracy on the newest task (task 3) minus fine-tuning (points, paired)'),
                         ('learned_acc', 'Learned accuracy minus fine-tuning (points, paired)'),
                         ('forgetting', 'Forgetting minus fine-tuning (points, paired; negative = forgets less)'),
                         ('earlier_acc', 'Mean final accuracy on the earlier tasks minus fine-tuning (points, paired)')):
        add(title, ['Method'] + head,
            [[m] + over(lambda mem: spm(*diff(df, m, FT, mem, value)), m) for m in main])
    rows = []
    for m in ['ER w=1', STAR]:
        for a, b in (('200', '1000'), ('1000', 'full'), ('200', 'full')):
            d = ms(seeds(df, m, b, 'last_acc') - seeds(df, m, a, 'last_acc'))
            rows.append([m, f'{LABEL[a]} → {LABEL[b]}', spm(*d)])
    add('Change of the newest-task accuracy with memory (points, paired; positive = the loss shrinks)',
        ['Method', 'Memory', 'Change'], rows)

    # ---- PDCL's inner state ---------------------------------------------
    rows = []
    for m in PDCL:
        for value, name, nd in (('dual_mean', 'dual, mean after the phase', 4), ('dual_final', 'dual, last step', 4),
                                ('dual_max', 'dual, largest at any checkpoint', 4), ('eps', 'constraint level ε', 3),
                                ('mem_loss', 'loss on the replayed stored examples', 3),
                                ('held_loss', 'loss on the held-back half', 3),
                                ('val_loss', 'validation loss of the earlier tasks', 3)):
            if value == 'held_loss' and m != SPLIT:
                continue
            rows.append([f'{m}: {name}'] + over(lambda mem: pm(*stat(df, m, mem, value), nd), m))
        rows.append([f'{m}: measured loss ({MEASURED[m]}) − ε'] + over(lambda mem: spm(*stat(df, m, mem, 'excess'), 3), m))
        rows.append([f'{m}: validation − stored loss'] + over(
            lambda mem: spm(*ms(seeds(df, m, mem, 'val_loss') - seeds(df, m, mem, 'mem_loss')), 3), m))
    rows.append([f'{FT}: validation loss of the earlier tasks'] + [pm(*stat(df, FT, '', 'val_loss'), 3)] * 4)
    for m in ('ER w=1', STAR):
        rows.append([f'{m}: loss on the stored examples'] + [pm(*stat(df, m, mem, 'mem_loss'), 3) for mem in MEMORY])
        rows.append([f'{m}: validation loss of the earlier tasks'] + [pm(*stat(df, m, mem, 'val_loss'), 3) for mem in MEMORY])
    add('PDCL: dual variables, constraint level, stored-example loss and validation loss (means over the '
        'checkpoints after each earlier task\'s phase and over the three earlier tasks)', ['Quantity'] + head, rows,
        '\nAt full memory the "stored examples" are the whole training split of the earlier tasks.\n')
    rows = []
    for m in PDCL:
        rows.append([f'{m}: dual, mean after the phase'] + over(
            lambda mem: ' / '.join(f"{stat(df, m, mem, f'dual_mean_{k}')[0]:.4f}" for k in range(3)), m))
        rows.append([f'{m}: dual, last step'] + over(
            lambda mem: ' / '.join(f"{stat(df, m, mem, f'dual_{k}')[0]:.4f}" for k in range(3)), m))
        rows.append([f'{m}: ε'] + over(
            lambda mem: ' / '.join(f"{stat(df, m, mem, f'eps_{k}')[0]:.3f}" for k in range(3)), m))
        rows.append([f'{m}: stored loss'] + over(
            lambda mem: ' / '.join(f"{stat(df, m, mem, f'mem_loss_{k}')[0]:.3f}" for k in range(3)), m))
        rows.append([f'{m}: validation loss'] + over(
            lambda mem: ' / '.join(f"{stat(df, m, mem, f'val_loss_{k}')[0]:.3f}" for k in range(3)), m))
    add('The same by earlier task (tasks 0 / 1 / 2)', ['Quantity'] + head, rows)
    rows = []
    for m in ['ER w=1'] + PDCL:
        rows.append([f'{m}, stored'] + over(
            lambda mem: ' / '.join(f"{stat(df, m, mem, f'buf_{k}')[0]:.0f}" for k in range(3)), m))
        rows.append([f'{m}, distinct'] + over(
            lambda mem: ' / '.join(f"{stat(df, m, mem, f'buf_unique_{k}')[0]:.0f}" for k in range(3)), m))
    add('Replayed stored examples of tasks 0 / 1 / 2 at the last step (split: the replayed half)',
        ['Method'] + head, rows)

    # ---- registered predictions -----------------------------------------
    verdict = lambda ok: '**held**' if ok else '**failed**'
    P = []
    at200 = {m: closed[m, '200'] for m in ER + [STAR] + PDCL}
    top = max(at200, key=lambda m: at200[m][0])
    P.append(['(a)', 'At memory 200 no method closes more than a quarter of the gap', verdict(at200[top][0] <= 0.25),
              f'largest share: {top}, {share(at200[top])}; ER* {share(at200[STAR])}; PDCL {share(at200[DEFAULT])}; '
              f'split {share(at200[SPLIT])}; oracle {share(at200[ORACLE])}; intervals reaching above 0.25: '
              + (', '.join(m for m in at200 if at200[m][2] > 0.25) or 'none')])
    s = [closed[STAR, mem] for mem in MEMORY]
    grows = all(a[0] < b[0] for a, b in zip(s[:-1], s[1:]))
    P.append(['(b)', 'ER*\'s share grows with memory and exceeds one half at full memory',
              verdict(grows and s[-1][0] > 0.5),
              'shares ' + ', '.join(f'{LABEL[mem]}: {share(x)}' for mem, x in zip(MEMORY, s))
              + f'; strictly growing: {"yes" if grows else "no"}; above 0.5 at full: '
              f'{"yes" if s[-1][0] > 0.5 else "no"} (interval {"above" if s[-1][1] > 0.5 else "not above"} 0.5)'])
    c = {mem: diff(df, DEFAULT, STAR, mem) for mem in MEMORY}
    P.append(['(c)', 'Default PDCL is below ER* from memory 1,000 on, beyond two standard errors at full memory',
              verdict(all(c[mem][0] < 0 for mem in MEMORY[1:]) and c['full'][0] < -2 * c['full'][1]),
              'PDCL − ER*: ' + ', '.join(f'{LABEL[mem]}: {spm(*c[mem])}' for mem in MEMORY)])
    o, sp = diff(df, ORACLE, DEFAULT, '200'), diff(df, SPLIT, DEFAULT, '200')
    P.append(['(d)', 'At memory 200 the oracle is above default PDCL beyond two standard errors; split is not',
              verdict(o[0] > 2 * o[1] and not sp[0] > 2 * sp[1]),
              f'oracle − PDCL {spm(*o)} ({"real" if o[0] > 2 * o[1] else "not a real gain"}); split − PDCL {spm(*sp)} '
              f'({"real" if sp[0] > 2 * sp[1] else "not a real gain"})'])
    e = {mem: diff(df, 'ER w=1', FT, mem, 'last_acc') for mem in MEMORY}
    es = {mem: diff(df, STAR, FT, mem, 'last_acc') for mem in MEMORY}
    P.append(['(e)', 'ER\'s loss on the newest task against fine-tuning persists at memory 1,000 and is smaller at '
                     'full memory', verdict(e['1000'][0] < -2 * e['1000'][1] and abs(e['full'][0]) < abs(e['1000'][0])),
              'ER w=1 − fine-tuning on task 3: ' + ', '.join(f'{LABEL[mem]}: {spm(*e[mem])}' for mem in MEMORY)
              + '; at ER*: ' + ', '.join(f'{LABEL[mem]}: {spm(*es[mem])}' for mem in MEMORY)])
    add('Registered predictions (findings/findings.md, section 0g, S2)', ['#', 'Prediction', 'Outcome', 'Numbers'], P)

    # ---- cross-check against A7 and the repeat ---------------------------
    a7_path = Path('results/a7_runs.csv')
    rep = {}
    for done in sorted(REPEAT.rglob('done')):
        recs = [json.loads(l) for l in open(done.parent / 'results.jsonl')]
        rep.setdefault(method_of(recs), []).append(run_row(recs))
    rep = {k: pd.DataFrame(v).set_index('seed').sort_index() for k, v in rep.items()}
    if a7_path.exists():
        a7 = pd.read_csv(a7_path)
        a7 = a7[a7.group == 'seed']
        rows = []
        for old, m, mem in (('ERM', JOINT, ''), ('Finetune', FT, ''), ('ER', 'ER w=1', '200'), ('PDCL_RS', DEFAULT, '200')):
            for value in ('final_acc', 'forgetting'):
                a, b = seeds(df, m, mem, value), a7[a7.method == old].set_index('seed')[value].sort_index()
                r = [m, value, pm(*ms(a)), pm(*ms(b)), spm(*ms(a - b)), f'{(a - b).abs().max():.2f}']
                if (m, mem) in rep:
                    c = rep[m, mem][value]
                    r += [pm(*ms(c)), spm(*ms(a - c)), spm(*ms(c - b))]
                else:
                    r += ['—', '—', '—']
                rows.append(r)
        add('Cross-check: the four arms A7 also ran, and a third run of the two memory arms '
            '(`results/s2_repeat_sweeps.json`: the same 20 runs trained alone in one batch). Same seeds and '
            'settings; only the composition of the training batch, and with it the random draws of replayed '
            'examples, differs',
            ['Method', 'Value', 'S2', 'A7', 'S2 − A7 (paired)', 'max abs difference', 'Repeat', 'S2 − repeat',
             'Repeat − A7'], rows)
        if rep:
            ft = seeds(df, FT, '')
            rows = [[name] + [spm(*ms(src[m] - ft)) for m in ('ER w=1', DEFAULT)]
                    for name, src in (('S2', {m: seeds(df, m, '200') for m in ('ER w=1', DEFAULT)}),
                                      ('A7', {'ER w=1': a7[a7.method == 'ER'].set_index('seed').final_acc.sort_index(),
                                              DEFAULT: a7[a7.method == 'PDCL_RS'].set_index('seed').final_acc.sort_index()}),
                                      ('Repeat', {m: rep[m, '200'].final_acc for m in ('ER w=1', DEFAULT)}))]
            pooled = {m: (seeds(df, m, '200') + rep[m, '200'].final_acc
                          + a7[a7.method == o].set_index('seed').final_acc.sort_index()) / 3
                      for m, o in (('ER w=1', 'ER'), (DEFAULT, 'PDCL_RS'))}
            rows.append(['Mean of the three runs per seed'] + [spm(*ms(pooled[m] - ft)) for m in ('ER w=1', DEFAULT)])
            add('Memory 200: method minus fine-tuning in each of the three replicates (points, paired by seed)',
                ['Replicate', 'ER w=1 − FT', 'PDCL − FT'], rows)
    return '\n'.join(T)


def main():
    if '--cached' in sys.argv:
        df = pd.read_csv('results/s2_runs.csv', dtype={'memory': str}, keep_default_na=False,
                         na_values={c: [''] for c in pd.read_csv('results/s2_runs.csv', nrows=0).columns
                                    if c not in ('memory', 'method', 'group', 'stream')})
    else:
        df = load()
        df.to_csv('results/s2_runs.csv', index=False)
    text = tables(df)
    Path('results/s2_tables.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
