"""S1, why the seed-antibody stream forgets: every number of findings/findings_s1.md.

    python -m domainbed.scripts.s1_analysis --train    # once, GPU: joint ERM (seed 0), saves its features
    python -m domainbed.scripts.s1_analysis            # CPU only: all tables

Registered in findings/findings.md, section 0g, item S1. Definitions (the registered ones; choices
the registration left open are marked "ours" and were fixed before any number was seen):

    distance     model-free: mean of (i) the fraction of differing positions of the aligned
                 heavy chains (fv_heavy_aho, 149 positions, gaps are symbols), (ii) the same
                 for the light chains (fv_light_aho, 148 positions), (iii) one minus the
                 Jaccard overlap of the two antigens' sets of distinct 4-mers.
                 model-based (secondary): Euclidean distance (ours) between the penultimate
                 features (the 256 inputs of the classifier) of one joint ERM model, seed 0,
                 trained for 4,000 steps on the stream 'rounds' (ours: joint training sees
                 all tasks at once, so the grouping only fixes the train/validation split).
    close        at or below the 90th percentile of the within-task nearest-neighbour
                 distances of the stream (every example, its nearest other example of its
                 own task; all four tasks pooled).
    later nearest neighbour   for every example of tasks 0 to 2, the nearest example among
                 all later tasks. Ties (ours): when several later examples are equally near,
                 the example counts with the share of them that carry the opposite label
                 (the expectation of a random tie-break). The first-index tie-break is
                 reported as a check.
    conflict share   share of the examples of tasks 0-2 whose later nearest neighbour is
                 close and has the opposite label; agreement share: close and same label.
    bootstrap    over the 943 seed antibodies, 2,000 replicates, the same draws for every
                 stream (so differences between streams are paired); 95% percentile
                 intervals. Main version: each example keeps its neighbour and the stream
                 its threshold, the examples are resampled by seed antibody. Check ("refit",
                 100 replicates): neighbours and threshold are recomputed inside each
                 replicate among the drawn seed antibodies only.

Fine-tuning's forgetting is read from the per-run tables of E1, A7 and P2.
Writes results/s1_tables.md, results/s1_shares.csv, results/s1_examples.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from domainbed import streams

DATA_DIR = 'data'
FEATURES = Path('results/s1_features.npz')
NATURAL = ['seed', 'aglen', 'family', 'target', 'rounds', 'active']
CONTROLS = ['skew:0.9', 'agrate']
STREAMS = NATURAL + CONTROLS
FORGET_SRC = {'seed': ('a7_runs', 'seed'), 'family': ('a7_runs', 'family'), 'active': ('p2_runs', 'active'),
              'aglen': ('e1_runs_main', 'aglen'), 'target': ('e1_runs_main', 'target'),
              'rounds': ('e1_runs_main', 'rounds'), 'skew:0.9': ('e1_runs_main', 'skew0.9'),
              'agrate': ('e1_runs_main', 'agrate')}
T, Q, B, B_REFIT, TOL = 4, 0.9, 2000, 100, 1e-6
VERSIONS = [('model-free', 'Model-free (sequence distance)'), ('features', 'Model-based (joint ERM features)')]


def md(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
                     + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]) + '\n'


# --------------------------------------------------------------------------
# distances
# --------------------------------------------------------------------------
def hamming(seqs):
    """Fraction of differing positions between every pair of equally long strings."""
    a = np.frombuffer(''.join(seqs).encode(), dtype=np.uint8).reshape(len(seqs), -1)
    codes = np.unique(a, return_inverse=True)[1].reshape(a.shape)
    onehot = torch.zeros(a.shape[0], a.shape[1] * (codes.max() + 1))
    onehot[torch.arange(a.shape[0])[:, None], torch.as_tensor(codes + np.arange(a.shape[1]) * (codes.max() + 1))] = 1
    return 1 - onehot @ onehot.T / a.shape[1]


def antigen_distance(ag, k=4):
    """One minus the Jaccard overlap of the antigens' distinct k-mers, for every pair of examples."""
    uniq, inv = np.unique(ag, return_inverse=True)
    kmers = [{a[i:i + k] for i in range(len(a) - k + 1)} for a in uniq]
    d = np.array([[1 - len(x & y) / len(x | y) for y in kmers] for x in kmers], dtype=np.float32)
    inv = torch.as_tensor(inv)
    return torch.as_tensor(d)[inv][:, inv]


def model_free(df):
    assert df['fv_heavy_aho'].str.len().eq(149).all() and df['fv_light_aho'].str.len().eq(148).all()
    return (hamming(df['fv_heavy_aho'].tolist()) + hamming(df['fv_light_aho'].tolist())
            + antigen_distance(df['ag'].values)) / 3


def train_joint(seed=0, steps=4000, device='cuda'):
    """Joint ERM as train_batched trains it (same initial weights, splits, batches, optimizer),
    for one run on the stream 'rounds'; saves the features of every example."""
    from domainbed.scripts import train_batched as tb
    torch.backends.cudnn.deterministic = True
    data = tb.load_data(DATA_DIR, device)
    job = tb.Job('ERM', -1, seed, steps, 250, None, 'outputs/s1/ERM/env-1_seed0', DATA_DIR)
    P = {k: v.detach()[None].to(device).requires_grad_() for k, v in job.initial_weights(data['input_shape']).items()}
    opt = tb.Adam(P, torch.tensor([job.hparams['lr']], device=device), torch.tensor([0.], device=device))
    gen = torch.Generator(device=device).manual_seed(seed)
    keys = [tb.split_keys(n, seed, e) for e, n in enumerate(data['sizes'])]
    ins = [torch.as_tensor(k[0], device=device) + int(o) for k, o in zip(keys, data['offsets'])]
    bs = job.hparams['batch_size']
    for step in range(steps):
        rows = torch.cat([i[torch.randint(len(i), (bs,), device=device, generator=gen)] for i in ins])[None]
        logits = tb.forward(P, data, rows)[1]
        loss = -(torch.log_softmax(logits, dim=2) * data['y'][rows]).sum(2).mean()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(step, float(loss), flush=True)
    with torch.no_grad():
        out = [tb.forward(P, data, c[None]) for c in torch.arange(data['y'].size(0), device=device).split(512)]
        feats = torch.cat([o[0][0] for o in out]).cpu().numpy()
        correct = (torch.cat([o[1][0] for o in out]).argmax(1) == data['y'].argmax(1)).cpu().numpy()
    val = np.concatenate([np.array(k[1]) + int(o) for k, o in zip(keys, data['offsets'])])
    acc = {'train_acc': float(np.delete(correct, val).mean()), 'val_acc': float(correct[val].mean())}
    print(acc)
    np.savez_compressed(FEATURES, features=feats.astype(np.float32), **acc, seed=seed, steps=steps)


def feature_distance():
    f = torch.as_tensor(np.load(FEATURES)['features'])
    return torch.cdist(f, f)


# --------------------------------------------------------------------------
# the measurement
# --------------------------------------------------------------------------
def measure(D, task, y, w=None):
    """Per example of tasks 0-2: distance to the later nearest neighbour and the share of the
    (tied) nearest neighbours with the opposite label; and the stream's threshold.
    w: how often each example is present (bootstrap multiplicities); None = once."""
    N = len(task)
    w = np.ones(N, dtype=np.int64) if w is None else w
    task_t, on = torch.as_tensor(task), torch.as_tensor(w > 0)
    yt, wt = torch.as_tensor(y, dtype=torch.float32), torch.as_tensor(w, dtype=torch.float32)
    within, d_later, opp, first = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
    for k in range(T):
        rows = torch.nonzero((task_t == k) & on).squeeze(1)
        sub = D[rows][:, rows].clone()
        sub.fill_diagonal_(float('inf'))                # copies of the example itself are not neighbours
        within[rows.numpy()] = sub.min(1).values.numpy()
        if k == T - 1:
            break
        cols = torch.nonzero((task_t > k) & on).squeeze(1)
        sub = D[rows][:, cols]
        dmin, arg = sub.min(1)
        tie = (sub <= dmin[:, None] + TOL).float() * wt[cols]
        y_opp = tie @ yt[cols] / tie.sum(1)             # share of tied neighbours that are binders
        y_row = yt[rows]
        d_later[rows.numpy()] = dmin.numpy()
        opp[rows.numpy()] = (y_row * (1 - y_opp) + (1 - y_row) * y_opp).numpy()
        first[rows.numpy()] = (yt[cols][arg] != y_row).float().numpy()
    present = w > 0
    thr = np.quantile(np.repeat(within[present], w[present]), Q)
    return thr, d_later, opp, first


def per_example(D, task, y):
    thr, d, opp, first = measure(D, task, y)
    q = task < T - 1
    close = (d <= thr) & q
    return {'thr': thr, 'query': q, 'close': close.astype(float), 'd': d,
            'conflict': np.where(q, close * opp, 0.0), 'agree': np.where(q, close * (1 - opp), 0.0),
            'conflict_first': np.where(q, close * first, 0.0)}


def bootstrap_draws(groups, n, rng):
    """Multiplicity of every example in each of n resamples of the seed antibodies."""
    codes, G = pd.factorize(groups)[0], pd.Series(groups).nunique()
    mult = rng.multinomial(G, np.ones(G) / G, size=n)
    return mult[:, codes]                                # [n, N]


def interval(v):
    return np.percentile(v, [2.5, 97.5])


def analyse(D, tasks, y, groups, label):
    """Point estimates and bootstrap replicates of the shares of every stream."""
    ex = {s: per_example(D, tasks[s], y) for s in STREAMS}
    W = bootstrap_draws(groups, B, np.random.RandomState(0)).astype(np.float64)
    point, reps = {}, {}
    for s in STREAMS:
        e, q = ex[s], ex[s]['query'].astype(float)
        n = W @ q
        point[s] = {k: e[k].sum() / q.sum() for k in ('conflict', 'agree', 'close', 'conflict_first')}
        reps[s] = {k: W @ e[k] / n for k in ('conflict', 'agree', 'close')}
        point[s] |= {'thr': e['thr'], 'median_d': float(np.nanmedian(e['d'][e['query']])), 'n_query': int(q.sum())}
        print(label, s, {k: round(float(v), 4) for k, v in point[s].items()}, flush=True)
    Wr = bootstrap_draws(groups, B_REFIT, np.random.RandomState(1))
    refit = {s: {'conflict': [], 'agree': []} for s in STREAMS}
    for b in range(B_REFIT):
        w = Wr[b]
        for s in STREAMS:
            thr, d, opp, _ = measure(D, tasks[s], y, w)
            q = (tasks[s] < T - 1) & (w > 0)
            close = d[q] <= thr
            refit[s]['conflict'].append((w[q] * close * opp[q]).sum() / w[q].sum())
            refit[s]['agree'].append((w[q] * close * (1 - opp[q])).sum() / w[q].sum())
        if b % 20 == 0:
            print(label, 'refit replicate', b, flush=True)
    refit = {s: {k: np.array(v) for k, v in r.items()} for s, r in refit.items()}
    return ex, point, reps, refit


# --------------------------------------------------------------------------
# tables and verdicts
# --------------------------------------------------------------------------
def forgetting():
    out = {}
    for s, (f, g) in FORGET_SRC.items():
        d = pd.read_csv(f'results/{f}.csv')
        v = d[(d['group'] == g) & (d['method'] == 'Finetune') & (d['steps'] == 4000)]['forgetting']
        assert len(v) == 10, (s, len(v))
        out[s] = (v.mean(), v.std(ddof=1) / np.sqrt(len(v)))
    return out


def ci(p, r, nd=3):
    lo, hi = interval(r)
    return f'{p:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]'


def spearman(a, b):
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def report(label, title, point, reps, refit, forget):
    c = {s: point[s]['conflict'] for s in STREAMS}
    out = [f'# {title}\n']
    out.append('## Shares per stream\n\n' + md(
        ['Stream', 'Fine-tuning forgets (points)', 'Conflict share [95%]', 'Agreement share [95%]',
         'Agreement − conflict [95%]', 'Close (either label)', 'Conflict among close', '"Close" threshold',
         'Median distance to the later nearest neighbour', 'Conflict share, first-index tie-break',
         'Conflict share, refit bootstrap [95%]'],
        [[f'`{s}`' + (' (control)' if s in CONTROLS else ''), f'{forget[s][0]:.2f} ± {forget[s][1]:.2f}',
          ci(c[s], reps[s]['conflict']), ci(point[s]['agree'], reps[s]['agree']),
          ci(point[s]['agree'] - c[s], reps[s]['agree'] - reps[s]['conflict']), f"{point[s]['close']:.3f}",
          f"{c[s] / point[s]['close']:.3f}" if point[s]['close'] > 0 else 'n/a', f"{point[s]['thr']:.4f}",
          f"{point[s]['median_d']:.4f}", f"{point[s]['conflict_first']:.3f}",
          '[' + ', '.join(f'{v:.3f}' for v in interval(refit[s]['conflict'])) + ']'] for s in STREAMS]))
    dif = lambda a, b, r=reps: (c[a] - c[b], interval(r[a]['conflict'] - r[b]['conflict']))
    rows, above = [], {}
    for s in STREAMS[1:]:
        d, (lo, hi) = dif('seed', s)
        rlo, rhi = dif('seed', s, refit)[1]
        above[s] = lo > 0
        rows.append([f'`seed` − `{s}`', f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]', 'yes' if lo > 0 else 'no',
                     f'[{rlo:+.3f}, {rhi:+.3f}]', f'{c["seed"] / c[s]:.2f}' if c[s] > 0 else 'inf'])
    out.append('## Conflict share of `seed` against every other stream (paired bootstrap)\n\n' + md(
        ['Difference', 'Conflict share difference [95%]', 'Above zero beyond the interval',
         'Refit bootstrap [95%]', 'Ratio'], rows))
    order = sorted(NATURAL, key=lambda s: -c[s])
    by_forget = sorted(NATURAL, key=lambda s: -forget[s][0])
    rho = spearman([c[s] for s in NATURAL], [forget[s][0] for s in NATURAL])
    out.append('## Rank order of the six natural streams\n\nBy conflict share: '
               + ', '.join(f'`{s}` ({c[s]:.3f})' for s in order) + '.\n\nBy fine-tuning\'s forgetting: '
               + ', '.join(f'`{s}` ({forget[s][0]:.1f})' for s in by_forget)
               + f'.\n\nSpearman rank correlation of conflict share and forgetting over the six: {rho:+.2f} '
               f'(over all eight streams: '
               f'{spearman([c[s] for s in STREAMS], [forget[s][0] for s in STREAMS]):+.2f}).\n')
    gap = lambda s, r=None: (point[s]['agree'] - c[s]) if r is None else (r[s]['agree'] - r[s]['conflict'])
    g = gap('rounds') - gap('seed')
    glo, ghi = interval(gap('rounds', reps) - gap('seed', reps))
    P = {'highest': order[0] == 'seed',
         'twice': c['seed'] >= 2 * c['aglen'] and c['seed'] >= 2 * c['family'],
         'above': c['seed'] > c['rounds'] and c['seed'] > c['active'],
         'rounds_gap': g > 0}
    held = lambda ok: 'held' if ok else '**failed**'
    out.append('## The registered prediction, part by part\n\n' + md(['Part', 'Observed', 'Outcome'], [
        ['`seed` has the highest conflict share of the six natural streams',
         f'highest: `{order[0]}` ({c[order[0]]:.3f}); `seed` {c["seed"]:.3f}, rank {order.index("seed") + 1}',
         held(P['highest'])],
        ['at least twice that of `aglen` and of `family`',
         f'`seed` {c["seed"]:.3f}; `aglen` {c["aglen"]:.3f}; `family` {c["family"]:.3f}', held(P['twice'])],
        ['above that of `rounds` and `active`',
         f'`seed` {c["seed"]:.3f}; `rounds` {c["rounds"]:.3f}; `active` {c["active"]:.3f}', held(P['above'])],
        ['on `rounds` the agreement share exceeds the conflict share by more than on `seed`',
         f'`rounds` {gap("rounds"):+.3f}; `seed` {gap("seed"):+.3f}; difference {g:+.3f} [{glo:+.3f}, {ghi:+.3f}]',
         held(P['rounds_gap'])]]))
    C = {'c1': above['aglen'] and above['family'], 'c2': above['rounds'] and above['active'],
         'c3': by_forget[0] == order[0]}
    ok = lambda v: 'not met (explanation stands)' if v else '**met (explanation refuted)**'
    out.append('## The registered refutation criteria\n\n' + md(['Criterion (what refutes)', 'Observed', 'Verdict'], [
        ['`seed`\'s conflict share is not above `aglen`\'s and `family`\'s beyond the bootstrap interval',
         '; '.join(f'`seed` − `{s}` {dif("seed", s)[0]:+.3f} [{dif("seed", s)[1][0]:+.3f}, {dif("seed", s)[1][1]:+.3f}]'
                   for s in ('aglen', 'family')), ok(C['c1'])],
        ['`rounds` or `active` have a conflict share as high as `seed`\'s',
         '; '.join(f'`seed` − `{s}` {dif("seed", s)[0]:+.3f} [{dif("seed", s)[1][0]:+.3f}, {dif("seed", s)[1][1]:+.3f}]'
                   for s in ('rounds', 'active')), ok(C['c2'])],
        ['the rank order by conflict share does not put the stream with the most forgetting first',
         f'most forgetting: `{by_forget[0]}`; highest conflict share: `{order[0]}`', ok(C['c3'])]]))
    verdict = 'supported' if all(C.values()) else 'refuted'
    out.append(f'**This version alone: the explanation is {verdict}** '
               f'({sum(not v for v in C.values())} of 3 refutation criteria met; '
               f'{sum(P.values())} of 4 parts of the prediction held).\n')
    return '\n'.join(out), P, C, verdict


def main():
    if '--train' in sys.argv:
        return train_joint()
    torch.set_num_threads(8)
    df = streams.frame(DATA_DIR)
    y = df['is_binder'].values.astype(np.float32)
    groups = streams.seed_antibody(df).values
    tasks = {s: streams.task_ids(DATA_DIR, s) for s in STREAMS}
    forget = forgetting()
    parts, verdicts, shares, examples = [], {}, [], {'seed_antibody': pd.factorize(groups)[0], 'binder': y.astype(int)}
    for label, title in VERSIONS:
        D = model_free(df) if label == 'model-free' else feature_distance()
        ex, point, reps, refit = analyse(D, tasks, y, groups, label)
        del D
        text, P, C, verdicts[label] = report(label, title, point, reps, refit, forget)
        parts.append(text)
        for s in STREAMS:
            lo, hi = interval(reps[s]['conflict'])
            alo, ahi = interval(reps[s]['agree'])
            shares.append({'version': label, 'stream': s, 'forgetting': forget[s][0], 'forgetting_se': forget[s][1],
                           'conflict': point[s]['conflict'], 'conflict_lo': lo, 'conflict_hi': hi,
                           'agree': point[s]['agree'], 'agree_lo': alo, 'agree_hi': ahi,
                           'close': point[s]['close'], 'threshold': point[s]['thr'],
                           'conflict_first_index': point[s]['conflict_first'],
                           'refit_lo': interval(refit[s]['conflict'])[0], 'refit_hi': interval(refit[s]['conflict'])[1]})
            tag = f"{s.replace(':', '')}_{'mf' if label == 'model-free' else 'ft'}"
            examples[f'task_{s.replace(":", "")}'] = tasks[s]
            examples[f'd_{tag}'] = np.round(ex[s]['d'], 5)
            examples[f'conflict_{tag}'] = np.round(ex[s]['conflict'], 4)
            examples[f'agree_{tag}'] = np.round(ex[s]['agree'], 4)
    pd.DataFrame(shares).round(5).to_csv('results/s1_shares.csv', index=False)
    pd.DataFrame(examples).to_csv('results/s1_examples.csv', index=False)
    a, b = verdicts['model-free'], verdicts['features']
    overall = a if a == b else 'unsupported'
    f = np.load(FEATURES)
    head = ('# S1 tables\n\nWritten by `python -m domainbed.scripts.s1_analysis` from the dataset, '
            '`domainbed/streams.py`, the features of one joint ERM model (`results/s1_features.npz`: seed 0, '
            f'{int(f["steps"])} steps on `rounds`, accuracy {100 * float(f["train_acc"]):.1f}% on its training and '
            f'{100 * float(f["val_acc"]):.1f}% on its validation examples) and fine-tuning\'s forgetting in '
            '`results/e1_runs_main.csv`, `results/a7_runs.csv`, `results/p2_runs.csv` (ten seeds, mean ± standard '
            f'error). Definitions: the docstring of the script. Intervals: 95% percentile bootstrap over the '
            f'{pd.Series(groups).nunique()} seed antibodies, {B} replicates, paired across streams; "refit": '
            f'{B_REFIT} replicates with neighbours and threshold recomputed.\n\n'
            f'## Overall verdict\n\nModel-free version: **{a}**. Model-based version: **{b}**. '
            + ('The two versions agree' if a == b else 'The two versions disagree')
            + f', so by the registered rule the explanation is **{overall}**.\n')
    text = head + '\n' + '\n'.join(parts)
    Path('results/s1_tables.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
