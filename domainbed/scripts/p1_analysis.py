"""P1, "Held-out constraints at larger memory": per-run table and tables from the raw runs.

    python -m domainbed.scripts.p1_analysis

Reads outputs/p1/<stream>/<method>/env-1_seed<s>/results.jsonl (spec: results/p1_sweeps.json;
raw logs archived in results/runs_p1.tar.xz, `tar xJf results/runs_p1.tar.xz`); writes
results/p1_runs.csv (one row per run) and results/p1_tables.md. With --cached the per-run
table is read back instead of the raw runs. The size of the held-back half, which the
sweep's logs do not contain, is read from outputs/p1_heldn (the split arm rerun with one
extra log field, see findings/findings_p1.md).

Conventions are those of F1 (f1_analysis.py). Methods: fine-tuning; ER with a fixed replay
weight w; PDCL (PDCL_RS, default: constraints measured on the replayed stored examples);
PDCL oracle (dual_source=val: measured on the validation set); PDCL split (dual_source=split:
half of the memory is replayed, the other half is held back and only measured on).
All differences are paired by seed; "a ± b" is mean ± standard error over the ten seeds
(std/sqrt(n), ddof=1); bold = larger than two standard errors ("real").
"ER at the split-seed best weight" is V3's procedure (v3_analysis.compare): the weight with
the highest mean final accuracy on seeds 0-4 is scored on seeds 5-9 and the reverse.

Per-run columns beyond those of stream_analysis.run_row (k = earlier task, 0..2):
    mem_loss, val_loss, held_loss   loss on the replayed stored examples, on the validation
                 set and (split) on the held-back stored half, averaged over the checkpoints
                 after task k's phase (the first of them, at the phase boundary, included)
                 and over k
    *_end        the same at the checkpoint on the phase boundary (step 1000 (k+1)), where
                 the memory has just been filled and the constraint level set
    *_rise       mean over the later checkpoints minus the value at the boundary
    *_final      at the last step
    measured     the loss the run's dual update is driven by (mem / val / held loss by arm)
    excess       measured - epsilon_k, averaged over the checkpoints after the boundary
    eps          constraint level, mean over k
    dual_mean    dual variable, mean over the checkpoints after the phase and over k
    dual_final   dual variable at the last step, mean over k
    viol_val, viol_meas   share of (task, later checkpoint) pairs at which the validation
                 loss / the measured loss is above 1.1 x its value at the boundary
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts.f1_analysis import diff, md, ms, pm, seeds, spm, stat
from domainbed.scripts.stream_analysis import run_row
from domainbed.scripts.v3_analysis import HALVES, compare, pick

ROOT = Path('outputs/p1')
HELDN = Path('outputs/p1_heldn')
STREAMS = ['skew0.9', 'skew0.95', 'agrate', 'aglen']
FORGETTING = STREAMS[:3]            # "the three streams with forgetting" of the registration
NAME = {g: g.replace('skew', 'skew:') for g in STREAMS}
BUFFERS = [1000, 3000]
WEIGHTS = [0.01, 0.03, 0.1, 0.3, 1, 3]
ER = [f'ER w={w}' for w in WEIGHTS]
ER_NAMES = dict(zip(WEIGHTS, ER))
DEFAULT, ORACLE, SPLIT = 'PDCL', 'PDCL oracle', 'PDCL split'
PDCL = [DEFAULT, SPLIT, ORACLE]
METHODS = ['Fine-tuning'] + ER + PDCL
SOURCE = {'memory': DEFAULT, 'val': ORACLE, 'split': SPLIT}
MEASURED = {DEFAULT: 'mem', ORACLE: 'val', SPLIT: 'held'}
SCALE = 1.1
CELLS = [(g, b) for g in STREAMS for b in BUFFERS]
N_RUNS = len(STREAMS) * 10 * (1 + len(BUFFERS) * (len(ER) + len(PDCL)))


# --------------------------------------------------------------------------
# raw runs -> one row per run
# --------------------------------------------------------------------------
def method_of(recs):
    hp, alg = recs[-1]['hparams'], recs[-1]['args']['algorithm']
    if alg == 'Finetune':
        return 'Fine-tuning', 0
    if alg == 'ER':
        return f"ER w={hp['replay_weight']:g}", hp['buffer_size']
    return SOURCE[hp.get('dual_source', 'memory')], hp['buffer_size']


def load():
    rows = []
    for done in sorted(ROOT.rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        method, buffer = method_of(recs)
        hp = recs[-1]['hparams']
        assert hp['epsilon_scale'] == SCALE and hp['dual_lr'] == 0.01
        row = {'group': d.parent.parent.name, 'method': method, 'buffer': buffer,
               'pool_size': hp['pool_size'] if buffer else 0} | run_row(recs)
        assert row['steps'] == 4000 and row['n_tasks'] == 4, d
        n, steps = row['n_tasks'], np.array([r['step'] for r in recs])
        phase = row['steps'] // n
        acc = {}
        put = lambda key, v: acc.setdefault(key, []).append(float(v))
        viol = {'val': [], 'meas': []}
        for k in range(n - 1):
            after = steps >= (k + 1) * phase
            assert steps[after][0] == (k + 1) * phase
            series = {}
            for key in ('mem', 'val', 'held'):
                v = np.array([r.get(f'{key}_loss_{k}', np.nan) for r in recs])[after]
                series[key] = v
                put(f'{key}_loss', v.mean())
                put(f'{key}_loss_end', v[0])
                put(f'{key}_loss_rise', v[1:].mean() - v[0])
                put(f'{key}_loss_final', v[-1])
                row[f'{key}_loss_{k}'] = float(v[-1])
                row[f'{key}_loss_end_{k}'] = float(v[0])
            viol['val'] += list(series['val'][1:] > SCALE * series['val'][0])
            put('dual_mean', row[f'dual_mean_{k}'])
            put('dual_final', row[f'dual_{k}'])
            put('eps', row[f'eps_{k}'])
            row[f'buf_unique_{k}'] = recs[-1][f'buf_unique_{k}']
            if method in MEASURED:
                m = series[MEASURED[method]]
                put('measured', m.mean())
                put('excess', m[1:].mean() - row[f'eps_{k}'])
                viol['meas'] += list(m[1:] > SCALE * m[0])
        row |= {key: float(np.mean(v)) for key, v in acc.items()}
        row['viol_val'] = float(np.mean(viol['val']))
        row['viol_meas'] = float(np.mean(viol['meas'])) if viol['meas'] else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def held_sizes():
    """Stored examples of each half in the split arm, from the diagnostic rerun (None if absent).
    Returns one row per run: replayed / held-back count per earlier task at the last step and
    at the first checkpoint after each task was stored, and the rerun's final accuracy."""
    rows = []
    for done in sorted(HELDN.rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        method, buffer = method_of(recs)
        assert method == SPLIT
        row = {'group': d.parent.parent.name, 'buffer': buffer} | run_row(recs)
        steps = np.array([r['step'] for r in recs])
        for k in range(3):
            first = recs[int(np.argmax(steps >= (k + 1) * 1000))]
            for key in ('buf', 'buf_unique', 'held_n', 'held_unique'):
                row[f'{key}_first_{k}'] = first[f'{key}_{k}']
                row[f'{key}_last_{k}'] = recs[-1][f'{key}_{k}']
        rows.append(row)
    return pd.DataFrame(rows) if rows else None


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def cell(df, g, b):
    """The runs of one stream and memory size, fine-tuning included."""
    return df[(df.group == g) & ((df.buffer == b) | (df.method == 'Fine-tuning'))]


def er_split_seed(df, g, b):
    """Per seed: final accuracy of ER at the weight picked on the other half of the seeds."""
    er = cell(df, g, b).pivot(index='seed', columns='method', values='final_acc')[ER]
    w = [pick(er, h) for h in HALVES]
    return pd.concat([er.loc[HALVES[1], w[0]], er.loc[HALVES[0], w[1]]]).sort_index(), w


def vs_er(df, g, b, m):
    return compare(cell(df, g, b), m, ER_NAMES)


def label(g, b):
    return f'{NAME[g]}, {b}'


def tables(df, held):
    T = []
    add = lambda title, header, rows, note='': T.append(f'### T{sum(t.startswith("###") for t in T) + 1}. {title}\n\n' + md(header, rows) + note)
    head = [label(g, b) for g, b in CELLS]

    n = df.groupby(['group', 'method', 'buffer']).size()
    T.append(f'{len(df)} runs of {N_RUNS}; seeds per stream, method and memory: {n.min()} to {n.max()}. '
             f'Columns are "stream, memory". Fine-tuning has no memory: one set of ten runs per stream, '
             f'shown under both memory sizes.\n')

    # ---- accuracy --------------------------------------------------------
    rows = [[m] + [pm(*stat(df, g, m, b)) for g, b in CELLS] for m in METHODS]
    ers = {c: er_split_seed(df, *c) for c in CELLS}
    rows.append(['ER, split-seed best w'] + [pm(*ms(ers[c][0])) for c in CELLS])
    rows.append(['w picked on seeds 0–4 / 5–9'] + [' / '.join(f'{float(x[5:]):g}' for x in ers[c][1]) for c in CELLS])
    add('Final accuracy (%)', ['Method'] + head, rows)
    add('Forgetting (points)', ['Method'] + head,
        [[m] + [pm(*stat(df, g, m, b, 'forgetting')) for g, b in CELLS] for m in METHODS])

    # ---- main table ------------------------------------------------------
    rows = []
    for g, b in CELLS:
        r = [NAME[g], b]
        r += [spm(*diff(df, g, m, 'Fine-tuning', b)) for m in PDCL]
        r += [spm(*diff(df, g, ORACLE, DEFAULT, b)), spm(*diff(df, g, SPLIT, DEFAULT, b))]
        cmp = {m: vs_er(df, g, b, m) for m in PDCL}
        r += [spm(*cmp[m]['split']) for m in PDCL]
        r.append(f"{cmp[DEFAULT]['w_a']} / {cmp[DEFAULT]['w_b']}")
        rows.append(r)
    add('Main table: paired differences in final accuracy (points)',
        ['Stream', 'Memory', 'PDCL − FT', 'split − FT', 'oracle − FT', 'oracle − PDCL', 'split − PDCL',
         'PDCL − ER*', 'split − ER*', 'oracle − ER*', 'w* (0–4 / 5–9)'], rows,
        '\nER* = ER at the split-seed best weight (picked on one half of the seeds, scored on the other).\n')

    rows = []
    for g, b in CELLS:
        for m in PDCL:
            c = vs_er(df, g, b, m)
            rows.append([NAME[g], b, m, spm(*c['old']), c['w_old'], spm(*c['split']), c['w_a'], c['w_b'],
                         f"{c['on_b']:+.2f}", f"{c['on_a']:+.2f}"])
    add('PDCL arms minus ER at the best fixed weight: same-seed (old, biased towards replay) and split-seed',
        ['Stream', 'Memory', 'Method', 'Same seeds', 'w (all ten)', 'Split seeds', 'w on 0–4', 'w on 5–9',
         'scored on 5–9', 'scored on 0–4'], rows)
    rows = []
    for g, b in CELLS:
        e, _ = ers[g, b]
        rows.append([NAME[g], b, spm(*ms(e - seeds(df, g, 'Fine-tuning', b)))]
                    + [spm(*diff(df, g, m, 'Fine-tuning', b)) for m in ER])
    add('ER minus fine-tuning (paired), at the split-seed best weight and at every weight',
        ['Stream', 'Memory', 'ER* − FT'] + [m[3:] for m in ER], rows)

    # ---- registered prediction -------------------------------------------
    rows, verdicts = [], []
    for g in FORGETTING:
        for b in BUFFERS:
            gain, part = diff(df, g, ORACLE, DEFAULT, b), diff(df, g, SPLIT, DEFAULT, b)
            half = ms(seeds(df, g, SPLIT, b) - 0.5 * (seeds(df, g, DEFAULT, b) + seeds(df, g, ORACLE, b)))
            if gain[0] > 2 * gain[1]:
                share = part[0] / gain[0]
                v = 'held' if share >= 0.5 else 'failed'
                shown = f'{share:.0%}'
            else:
                v = 'no gain to close'
                shown = '—'
            verdicts.append((NAME[g], b, v))
            rows.append([NAME[g], b, spm(*gain), 'yes' if gain[0] > 2 * gain[1] else 'no', spm(*part), shown,
                         spm(*half), f'**{v}**'])
    add('Registered prediction, part 1: split closes at least half of the oracle\'s gain over default PDCL',
        ['Stream', 'Memory', 'oracle − PDCL', 'gain beyond 2 SE', 'split − PDCL', 'share closed',
         'split − halfway point', 'Outcome'], rows,
        '\n"Share closed" = mean(split − PDCL) / mean(oracle − PDCL), defined only where the oracle\'s gain is '
        'beyond two standard errors. "Split − halfway point" = split − (PDCL + oracle)/2 per seed; the criterion '
        'is met at the point estimate when it is ≥ 0.\n')
    rows, safety = [], []
    for b in BUFFERS:
        d = diff(df, 'aglen', SPLIT, 'Fine-tuning', b)
        v = 'failed' if d[0] < -2 * d[1] else 'held'
        safety.append(('aglen', b, v))
        rows.append(['aglen', b, spm(*d), f'{d[0] / d[1]:+.1f}', f'**{v}**',
                     spm(*diff(df, 'aglen', DEFAULT, 'Fine-tuning', b)),
                     spm(*diff(df, 'aglen', ORACLE, 'Fine-tuning', b)),
                     spm(*diff(df, 'aglen', 'ER w=1', 'Fine-tuning', b))])
    add('Registered prediction, part 2: on `aglen` split is not more than two standard errors below fine-tuning',
        ['Stream', 'Memory', 'split − FT', 'in SE', 'Outcome', 'PDCL − FT', 'oracle − FT', 'ER w=1 − FT'], rows)
    count = lambda vs, v: sum(x[2] == v for x in vs)
    T.append(f'Part 1: held in {count(verdicts, "held")}, failed in {count(verdicts, "failed")}, no gain to close in '
             f'{count(verdicts, "no gain to close")} of {len(verdicts)} cells. Part 2: held in '
             f'{count(safety, "held")} of {len(safety)} cells.\n')

    # ---- dual variables --------------------------------------------------
    for value, title in (('dual_mean', 'mean over the checkpoints after each task\'s phase and over earlier tasks'),
                         ('dual_final', 'at the last step, mean over earlier tasks')):
        add(f'Dual variables ({title})', ['Method'] + head,
            [[m] + [pm(*stat(df, g, m, b, value), 3) for g, b in CELLS] for m in PDCL])
    add('Dual variables of tasks 0 / 1 / 2 at the last step', ['Method'] + head,
        [[m] + [' / '.join(f"{stat(df, g, m, b, f'dual_{k}')[0]:.2f}" for k in range(3)) for g, b in CELLS]
         for m in PDCL])
    add('Constraint levels epsilon of tasks 0 / 1 / 2', ['Method'] + head,
        [[m] + [' / '.join(f"{stat(df, g, m, b, f'eps_{k}')[0]:.3f}" for k in range(3)) for g, b in CELLS]
         for m in PDCL])
    add('The loss the dual update is driven by, minus the constraint level (mean over the checkpoints after the '
        'phase boundary and over earlier tasks; positive = the run sees its constraints as violated)',
        ['Method (measured on)'] + head,
        [[f'{m} ({MEASURED[m]})'] + [spm(*stat(df, g, m, b, 'excess'), 3) for g, b in CELLS] for m in PDCL])

    # ---- losses ----------------------------------------------------------
    rows = []
    for m in PDCL:
        for key in ('mem', 'held', 'val'):
            if key == 'held' and m != SPLIT:
                continue
            rows.append([f'{m}, {key} loss'] + [pm(*stat(df, g, m, b, f'{key}_loss'), 3) for g, b in CELLS])
    rows.append(['Fine-tuning, val loss'] + [pm(*stat(df, g, 'Fine-tuning', b, 'val_loss'), 3) for g, b in CELLS])
    add('Loss of earlier tasks on the replayed stored examples (mem), on the held-back half (held, split only) '
        'and on the validation set (val), averaged over the checkpoints after each task\'s phase',
        ['Quantity'] + head, rows)
    rows = []
    for m in PDCL:
        rows.append([f'{m}: val − mem'] + [spm(*ms(seeds(df, g, m, b, 'val_loss') - seeds(df, g, m, b, 'mem_loss')), 3)
                                           for g, b in CELLS])
    rows.append([f'{SPLIT}: val − held'] + [spm(*ms(seeds(df, g, SPLIT, b, 'val_loss')
                                                     - seeds(df, g, SPLIT, b, 'held_loss')), 3) for g, b in CELLS])
    rows.append([f'{SPLIT}: held − mem'] + [spm(*ms(seeds(df, g, SPLIT, b, 'held_loss')
                                                     - seeds(df, g, SPLIT, b, 'mem_loss')), 3) for g, b in CELLS])
    add('Gaps between the three losses (paired within run, mean ± SE over seeds)', ['Gap'] + head, rows)
    rows = []
    for key, name in (('mem', 'replayed half'), ('held', 'held-back half'), ('val', 'validation')):
        rows.append([f'{name}, at the phase boundary'] + [pm(*stat(df, g, SPLIT, b, f'{key}_loss_end'), 3) for g, b in CELLS])
        rows.append([f'{name}, rise afterwards'] + [spm(*stat(df, g, SPLIT, b, f'{key}_loss_rise'), 3) for g, b in CELLS])
    rows.append(['held-back rise − validation rise'] + [
        spm(*ms(seeds(df, g, SPLIT, b, 'held_loss_rise') - seeds(df, g, SPLIT, b, 'val_loss_rise')), 3) for g, b in CELLS])
    rows.append(['validation − held-back, at the boundary'] + [
        spm(*ms(seeds(df, g, SPLIT, b, 'val_loss_end') - seeds(df, g, SPLIT, b, 'held_loss_end')), 3) for g, b in CELLS])
    rows.append(['validation rise, oracle'] + [spm(*stat(df, g, ORACLE, b, 'val_loss_rise'), 3) for g, b in CELLS])
    rows.append(['validation rise, default PDCL'] + [spm(*stat(df, g, DEFAULT, b, 'val_loss_rise'), 3) for g, b in CELLS])
    rows.append(['validation rise, fine-tuning'] + [spm(*stat(df, g, 'Fine-tuning', b, 'val_loss_rise'), 3) for g, b in CELLS])
    add('Split arm: loss of an earlier task at the checkpoint on its phase boundary (memory just filled, constraint '
        'level just set) and its mean rise over the later checkpoints', ['Quantity'] + head, rows,
        '\nIf the held-back half measured the task, its loss would start at the validation level and rise with it.\n')
    rows = []
    for m in PDCL:
        rows.append([f'{m}, validation'] + [f"{stat(df, g, m, b, 'viol_val')[0]:.0%}" for g, b in CELLS])
        rows.append([f'{m}, measured ({MEASURED[m]})'] + [f"{stat(df, g, m, b, 'viol_meas')[0]:.0%}" for g, b in CELLS])
    rows.append(['Fine-tuning, validation'] + [f"{stat(df, g, 'Fine-tuning', b, 'viol_val')[0]:.0%}" for g, b in CELLS])
    add('Share of (task, later checkpoint) pairs at which the loss is above 1.1 x its value at the phase boundary '
        '(exploratory)', ['Method, loss'] + head, rows)
    rows = []
    for m in PDCL:
        rows.append([m] + [spm(*diff(df, g, m, 'Fine-tuning', b, 'learned_acc')) for g, b in CELLS])
    add('Accuracy of each task at the end of its own phase, minus fine-tuning (paired; exploratory)',
        ['Method'] + head, rows)
    rows = []
    for m in PDCL:
        rows.append([m] + [spm(*diff(df, g, m, 'Fine-tuning', b, 'forgetting')) for g, b in CELLS])
    add('Forgetting minus fine-tuning (paired; exploratory)', ['Method'] + head, rows)

    # ---- memory actually held --------------------------------------------
    rows = []
    for m in ['ER w=1'] + PDCL:
        rows.append([f'{m}, stored'] + [' / '.join(f"{stat(df, g, m, b, f'buf_{k}')[0]:.0f}" for k in range(3)) for g, b in CELLS])
        rows.append([f'{m}, distinct'] + [' / '.join(f"{stat(df, g, m, b, f'buf_unique_{k}')[0]:.0f}" for k in range(3)) for g, b in CELLS])
    add('Replayed stored examples of tasks 0 / 1 / 2 at the last step (for split: the replayed half)',
        ['Method'] + head, rows)
    if held is not None:
        hs = lambda g, b, col: held[(held.group == g) & (held.buffer == b)].set_index('seed')[col].sort_index()
        rows = []
        for when, name in (('first', 'when first stored'), ('last', 'at the last step')):
            for key, what in (('buf', 'replayed, stored'), ('buf_unique', 'replayed, distinct'),
                              ('held_n', 'held back, stored'), ('held_unique', 'held back, distinct')):
                rows.append([f'{what}, {name}'] + [' / '.join(f"{hs(g, b, f'{key}_{when}_{k}').mean():.0f}" for k in range(3))
                                                  for g, b in CELLS])
        same = max(float((hs(g, b, 'final_acc') - seeds(df, g, SPLIT, b)).abs().max()) for g, b in CELLS)
        add('Split arm: size of the two halves for tasks 0 / 1 / 2 (diagnostic rerun of the split arm with the '
            'extra log fields `held_n_k`, `held_unique_k`)', ['Quantity'] + head, rows,
            f'\n{len(held)} diagnostic runs; largest difference in final accuracy between a diagnostic run and the '
            f'sweep\'s run of the same stream, memory and seed: {same:.4f} points.\n')

    # ---- cross-check against F1 ------------------------------------------
    f1_path = Path('results/f1_runs.csv')
    if f1_path.exists():
        f1 = pd.read_csv(f1_path)
        rows = []
        for g in ('skew0.9', 'skew0.95', 'aglen'):
            for m in PDCL + ['ER w=0.03', 'ER w=0.3', 'ER w=1', 'ER w=3', 'Fine-tuning']:
                a, o = seeds(df, g, m, 1000), seeds(f1, g, m, 1000)
                rows.append([NAME[g], m, pm(*ms(a)), pm(*ms(o)), spm(*ms(a - o)), f'{(a - o).abs().max():.2f}'])
        add('Cross-check: the memory-1,000 cells that F1 also ran (same seeds, same settings; batches composed '
            'differently)', ['Stream', 'Method', 'P1', 'F1', 'P1 − F1 (paired)', 'max abs difference'], rows)
    return '\n'.join(T)


def main():
    if '--cached' in sys.argv:
        df = pd.read_csv('results/p1_runs.csv')
    else:
        df = load()
        df.to_csv('results/p1_runs.csv', index=False)
    text = tables(df, held_sizes())
    Path('results/p1_tables.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
