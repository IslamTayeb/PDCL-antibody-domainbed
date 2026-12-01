"""T5: task order and a fixed replay budget on the real rounds. All numbers of
findings/findings_t5.md, recomputed from the raw runs.

    python -m domainbed.scripts.t5_analysis outputs/t5 results/t5_runs.csv results/t5_tables.md

writes results/t5_runs.csv (one row per run), results/t5_loo.csv (the
leave-one-round-out score per method, order-set and seed) and results/t5_tables.md.

The design is registered in `findings/findings.md`, section 0o, and was fixed before any T5
run existed. The sweeps are built by domainbed/scripts/t5_specs.py (see its
docstring for every arm, step count and checkpoint frequency). Ten seeds (0-9).

    outputs/t5/whole/<alg>__o<perm>/env-1_seed<s>        T5a whole stream, 24 orders,
                                                         4,000 steps, memory 200
    outputs/t5/loo/<alg>__o<abc>/env<k>_seed<s>          T5a leave-one-round-out,
                                                         held-out k, training order abc,
                                                         3,000 steps
    outputs/t5/budget{3000,15000}/<arm>/env<k>_seed<s>   T5b, the paper's order;
                                                         arms Finetune, ER, ER__budget

The order of a run is its hparam `train_order` (phase d trains on round
train_order[d]); runs without it (T5b) train in index order. Per-task quantities
logged with an index k (dual_k, mem_loss_k, ...) refer to phase k.

PER-RUN METRICS. Whole stream (as stream_analysis.run_row, with the tasks taken in
the run's own order): final_acc = validation accuracy at the last step averaged
over the four rounds; forgetting = for each round but the last trained, its best
validation accuracy at the end of a phase (its own or a later one) minus its final
one, averaged; learned_acc. Leave-one-round-out: test_acc = held-out accuracy (all
of the held-out round) of the checkpoint picked by paper_assets.pick(recs, alg,
'vloss'), i.e. the lowest aggregate validation loss among the checkpoints inside
the final phase (paper_assets.eligible). mem_loss_end = loss on the stored examples
at the LAST checkpoint (end of training), averaged over the earlier phases (k = 0,
1). All accuracies in percent.

THE LEAVE-ONE-ROUND-OUT SCORE of a method, per (order-set, seed) = the mean over the
four held-out rounds k of test_acc, as in the paper. A seed enters only if all four
held-out runs exist.

ORDER-SETS (fixed here before any result). For held-out round k let s = (s0, s1, s2)
be the other three rounds in increasing index. Order-set j (j = 0..5) trains, for
every k, in the order (s[p0], s[p1], s[p2]) where (p0, p1, p2) is the j-th
permutation of (0, 1, 2) in lexicographic order:
    j = 0: (0,1,2)   the paper's index order
    j = 1: (0,2,1)
    j = 2: (1,0,2)
    j = 3: (1,2,0)
    j = 4: (2,0,1)
    j = 5: (2,1,0)   reversed index order
So an order-set applies the same permutation pattern to the three training rounds of
every held-out round. (The 24 held-out-round x order cells are also printed, as
description.)

HOW EACH REGISTERED PREDICTION IS READ (fixed in this file before any T5 result was
read). Every comparison is a difference paired by run seed (for the
leave-one-round-out score, the per-seed difference of the two methods' scores, each
already averaged over the four held-out rounds). "Real" means the mean is beyond two
standard errors of zero (|mean| > 2 SE). EVERY "+-" printed by this script, in every
table, is TWO standard errors.

(a) "Leave-one-round-out: PDCL - fine-tuning (averaged over the four held-out
    rounds, per order) is within two standard errors of zero in at least 5 of the 6
    order-sets, and its absolute mean is at most 0.5 in all of them."
    For each order-set j: d_j = score(PDCL_RS) - score(Finetune), paired by seed.
    Clause 1: d_j is NOT real in at least 5 of the 6 order-sets. Clause 2: |mean
    d_j| <= 0.5 (points) in all 6. (a) HELD iff both clauses hold.
(b) "ER is below fine-tuning (point estimate) in at least 5 of the 6 order-sets on
    that metric."
    For each j: mean over seeds of score(ER) - score(Finetune) < 0. (b) HELD iff that
    is so in at least 5 of the 6 order-sets.
(c) "Whole stream: PDCL - fine-tuning is never really negative in any of the 24
    orders, and fine-tuning's forgetting is below 6 points in at least 20 of them."
    For each of the 24 orders: final_acc(PDCL_RS) - final_acc(Finetune), paired by
    seed; clause 1 holds iff in no order is this negative AND real. Clause 2: the
    mean over seeds of Finetune's forgetting is < 6.0 points in at least 20 of the 24
    orders. (c) HELD iff both clauses hold.
(d) "At 3,000 steps budget-matched ER is still below fine-tuning (point estimate),
    and less than half of default ER's loss against fine-tuning is recovered:
    (ER_budget - ER) / (FT - ER) < 0.5."
    T5b runs at 3,000 steps (outputs/t5/budget3000), leave-one-round-out score.
    Clause 1: mean over seeds of score(ER__budget) - score(Finetune) < 0. Clause 2:
    numerator = mean of the paired score(ER__budget) - score(ER); denominator = mean
    of the paired score(Finetune) - score(ER); fraction recovered = their ratio, and
    the clause holds iff it is < 0.5. Following T3 (c) and T4 (e), if the
    denominator is not positive and real there is no loss to recover: clause 2 does
    not hold and (d) FAILS, and the report says that this is "no real harm of
    default ER at 3,000 steps", not "the harm is a budget artefact". (d) HELD iff
    both clauses hold. The same numbers at 15,000 steps are printed as description.
(e) "Its loss on stored examples at the end of training stays below 0.1
    (memorised)."
    Budget-matched ER's mem_loss_end, averaged per seed over the four held-out runs,
    then over seeds. "Stays" is read at both lengths: (e) HELD iff the mean is below
    0.1 at 3,000 AND at 15,000 steps (point estimates; two standard errors printed).
    Default ER's value is printed beside it.

If (a) fails, the paper's central rounds claim depends on the order. If (d) fails
with a real denominator, ER's harm on the rounds is (at least half) a budget
artefact.

Description (no verdict): per-order whole-stream ER - FT, PDCL - ER, forgetting of
each method; per held-out round x order cells of the leave-one-round-out metric;
T5a order-set 0 against T5b's 3,000-step Finetune and ER (the same configuration,
run twice; training on these GPUs is not bit-reproducible).
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts.paper_assets import pick as paper_pick

METHODS = ['Finetune', 'ER', 'PDCL_RS']
PATTERNS = list(itertools.permutations(range(3)))          # order-set j -> pattern
PERMS4 = [''.join(map(str, p)) for p in itertools.permutations(range(4))]


def order_of(k, j):
    """Training order (tuple of rounds) of order-set j for held-out round k."""
    s = [e for e in range(4) if e != k]
    return tuple(s[p] for p in PATTERNS[j])


def order_set(k, order):
    for j in range(6):
        if order_of(k, j) == tuple(order):
            return j
    raise ValueError((k, order))


# --------------------------------------------------------------------------
# the raw runs
# --------------------------------------------------------------------------
def run_row(recs, alg):
    last = recs[-1]
    args = last['args']
    test = args['test_envs']
    T = sum(1 for k in last if k.startswith('env') and k.endswith('_out_acc'))
    default = [e for e in range(T) if e not in test]
    train = [int(e) for e in (last['hparams'].get('train_order') or default)]
    assert sorted(train) == default
    n = len(train)
    steps = np.array([r['step'] for r in recs])
    phase = (steps[-1] + 1) // n
    row = {'seed': args['seed'], 'env': test[0] if test else -1, 'steps': int(steps[-1] + 1),
           'order': ''.join(map(str, train)), 'n_tasks': n}
    acc = [100 * np.array([r[f'env{e}_out_acc'] for r in recs]) for e in train]
    at = lambda k, step: acc[k][np.argmin(np.abs(steps - step))]
    if test:
        chosen = paper_pick(recs, alg, 'vloss')
        row['test_acc'] = 100 * chosen['agg_test_acc']
        row['test_step'] = chosen['step']
        row['test_acc_last'] = 100 * last['agg_test_acc']
    forget = [max(at(k, l * phase) for l in range(k + 1, n)) - acc[k][-1] for k in range(n - 1)]
    row['final_acc'] = float(np.mean([a[-1] for a in acc]))
    row['forgetting'] = float(np.mean(forget))
    row['learned_acc'] = float(np.mean([at(k, (k + 1) * phase) for k in range(n - 1)] + [acc[-1][-1]]))
    for k in range(n):
        row[f'acc_{k}'] = float(acc[k][-1])
    for k in range(n - 1):
        row[f'forget_{k}'] = float(forget[k])
    ml = [last[f'mem_loss_{k}'] for k in range(n - 1) if f'mem_loss_{k}' in last]
    ml = [v for v in ml if v == v]
    row['mem_loss_end'] = float(np.mean(ml)) if ml else np.nan
    du = [last[f'dual_{k}'] for k in range(n - 1) if f'dual_{k}' in last]
    row['dual_end'] = float(np.mean(du)) if du else np.nan
    return row


def table(root):
    rows = []
    for done in sorted(Path(root).rglob('done')):
        d = done.parent
        arm = d.parent.name
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        method, _, tag = arm.partition('__')
        row = {'block': d.parent.parent.name, 'arm': arm, 'method': method}
        row |= run_row(recs, arm)
        row['arm_kind'] = 'budget' if tag == 'budget' else method
        rows.append(row)
    df = pd.DataFrame(rows)
    loo = df['block'] == 'loo'
    df.loc[loo, 'order_set'] = [order_set(int(k), tuple(int(c) for c in o))
                                for k, o in zip(df.loc[loo, 'env'], df.loc[loo, 'order'])]
    return df.sort_values(['block', 'arm', 'env', 'seed']).reset_index(drop=True)


def loo_scores(df):
    """Leave-one-round-out score per (block, arm, order_set, seed): mean over the four
    held-out rounds, only where all four exist."""
    out = []
    t5a = df[df['block'] == 'loo']
    for (m, j, s), g in t5a.groupby(['method', 'order_set', 'seed']):
        if sorted(g['env']) == [0, 1, 2, 3]:
            out.append({'block': 'loo', 'arm': m, 'order_set': int(j), 'seed': s,
                        'score': g['test_acc'].mean(), 'mem_loss_end': g['mem_loss_end'].mean()})
    for b in ('budget3000', 'budget15000'):
        for (a, s), g in df[df['block'] == b].groupby(['arm', 'seed']):
            if sorted(g['env']) == [0, 1, 2, 3]:
                out.append({'block': b, 'arm': a, 'order_set': 0, 'seed': s,
                            'score': g['test_acc'].mean(), 'mem_loss_end': g['mem_loss_end'].mean()})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def stat(d):
    """(mean, standard error, n, real) of a paired difference or of a sample."""
    d = pd.Series(d).dropna()
    m = float(d.mean()) if len(d) else np.nan
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan
    return {'diff': m, 'mean': m, 'se': se, 'n': int(len(d)), 'real': bool(abs(m) > 2 * se)}


def fmt(s, p=2):
    if s is None or s['n'] == 0 or s['diff'] != s['diff']:
        return 'n/a'
    return f"{s['diff']:+.{p}f} ± {2 * s['se']:.{p}f}{' *' if s['real'] else ''}"


def fmtm(s, p=2):
    if s is None or s['n'] == 0 or s['mean'] != s['mean']:
        return 'n/a'
    return f"{s['mean']:.{p}f} ± {2 * s['se']:.{p}f}"


def series(sc, block, arm, j=0, value='score'):
    g = sc[(sc['block'] == block) & (sc['arm'] == arm) & (sc['order_set'] == j)]
    return g.set_index('seed')[value]


def ldiff(sc, block, a, b, j=0):
    return stat(series(sc, block, a, j) - series(sc, block, b, j))


def wseries(df, method, order, value='final_acc'):
    g = df[(df['block'] == 'whole') & (df['method'] == method) & (df['order'] == order)]
    return g.set_index('seed')[value]


def wdiff(df, a, b, order, value='final_acc'):
    return stat(wseries(df, a, order, value) - wseries(df, b, order, value))


def cseries(df, method, k, order, value='test_acc'):
    g = df[(df['block'] == 'loo') & (df['method'] == method) & (df['env'] == k)
           & (df['order'] == order)]
    return g.set_index('seed')[value]


# --------------------------------------------------------------------------
# the predictions
# --------------------------------------------------------------------------
def predictions(df, sc):
    out = []

    # (a)
    ds = [ldiff(sc, 'loo', 'PDCL_RS', 'Finetune', j) for j in range(6)]
    n_null = sum(not d['real'] for d in ds)
    small = all(abs(d['diff']) <= 0.5 for d in ds)
    out.append(('a', n_null >= 5 and small,
                "PDCL - FT per order-set: " + "; ".join(f"j{j} {fmt(d)}" for j, d in enumerate(ds))
                + f". Within 2 SE in {n_null} of 6 (need >= 5); |mean| <= 0.5 in "
                f"{sum(abs(d['diff']) <= 0.5 for d in ds)} of 6 (need 6)."))

    # (b)
    ds = [ldiff(sc, 'loo', 'ER', 'Finetune', j) for j in range(6)]
    below = sum(d['diff'] < 0 for d in ds)
    out.append(('b', below >= 5,
                "ER - FT per order-set: " + "; ".join(f"j{j} {fmt(d)}" for j, d in enumerate(ds))
                + f". Below zero (point estimate) in {below} of 6 (need >= 5)."))

    # (c)
    neg = [o for o in PERMS4 if (lambda d: d['real'] and d['diff'] < 0)(wdiff(df, 'PDCL_RS', 'Finetune', o))]
    fgt = {o: wseries(df, 'Finetune', o, 'forgetting').mean() for o in PERMS4}
    n_low = sum(v < 6.0 for v in fgt.values())
    pd_ = [wdiff(df, 'PDCL_RS', 'Finetune', o)['diff'] for o in PERMS4]
    out.append(('c', not neg and n_low >= 20,
                f"Whole stream PDCL - FT really negative in {len(neg)} of 24 orders"
                f"{' (' + ', '.join(neg) + ')' if neg else ''}; PDCL - FT ranges "
                f"{min(pd_):+.2f} to {max(pd_):+.2f}. Fine-tuning forgetting < 6 in {n_low} of 24 "
                f"(need >= 20; range {min(fgt.values()):.2f} to {max(fgt.values()):.2f})."))

    # (d)
    c1 = ldiff(sc, 'budget3000', 'ER__budget', 'Finetune')
    num = ldiff(sc, 'budget3000', 'ER__budget', 'ER')
    den = ldiff(sc, 'budget3000', 'Finetune', 'ER')
    ok1 = c1['diff'] < 0
    if not (den['real'] and den['diff'] > 0):
        out.append(('d', False,
                    f"3,000 steps: ER_budget - FT = {fmt(c1)} ({'below' if ok1 else 'not below'} zero); "
                    f"FT - ER = {fmt(den)}: not positive and real, so there is no real harm of default "
                    f"ER at 3,000 steps to recover (ER_budget - ER = {fmt(num)})."))
    else:
        ratio = num['diff'] / den['diff']
        out.append(('d', ok1 and ratio < 0.5,
                    f"3,000 steps: ER_budget - FT = {fmt(c1)} ({'below' if ok1 else 'not below'} zero); "
                    f"ER_budget - ER = {fmt(num)}, FT - ER = {fmt(den)}, fraction recovered "
                    f"{ratio:.2f} ({'<' if ratio < 0.5 else '>='} 0.5)."))

    # (e)
    texts, ok = [], True
    for b in ('budget3000', 'budget15000'):
        m = stat(series(sc, b, 'ER__budget', 0, 'mem_loss_end'))
        e = stat(series(sc, b, 'ER', 0, 'mem_loss_end'))
        ok &= m['mean'] < 0.1
        texts.append(f"{b[6:]} steps: ER_budget {fmtm(m, 4)} ({'below' if m['mean'] < 0.1 else 'not below'} 0.1; "
                     f"default ER {fmtm(e, 4)})")
    out.append(('e', bool(ok), '; '.join(texts) + '.'))
    return out


# --------------------------------------------------------------------------
def report(df, sc):
    L = []
    w = L.append
    w("# T5: task order and a fixed replay budget on the real rounds")
    w("")
    w("Recomputed from the raw runs by `domainbed/scripts/t5_analysis.py`. **Every `±` in this")
    w("file is two standard errors** (of the mean, or of the paired difference, paired by")
    w("seed); `*` marks a difference beyond two standard errors. Accuracies in percent.")
    w("")
    cnt = df.groupby('block').size().to_dict()
    w(f"Runs read: {len(df)} ({', '.join(f'{k} {v}' for k, v in sorted(cnt.items()))}).")
    w("")

    w("## T5a, leave-one-round-out (the paper's metric), per order-set")
    w("")
    w("Score = held-out accuracy of the checkpoint with the lowest validation loss in the final")
    w("phase, averaged over the four held-out rounds. Order-set j applies permutation pattern")
    w(f"j of {[''.join(map(str, p)) for p in PATTERNS]} to the three training rounds in index")
    w("order (j = 0 is the paper's order).")
    w("")
    w("| order-set | orders (held-out 0/1/2/3) | Finetune | ER | PDCL | PDCL - FT | ER - FT | PDCL - ER |")
    w("|---|---|---|---|---|---|---|---|")
    for j in range(6):
        orders = '/'.join(''.join(map(str, order_of(k, j))) for k in range(4))
        means = [fmtm(stat(series(sc, 'loo', m, j))) for m in METHODS]
        w(f"| {j} | {orders} | " + " | ".join(means) + " | "
          + " | ".join(fmt(ldiff(sc, 'loo', a, b, j)) for a, b in
                       [('PDCL_RS', 'Finetune'), ('ER', 'Finetune'), ('PDCL_RS', 'ER')]) + " |")
    w("")

    w("## T5a, leave-one-round-out, every held-out round x order (description)")
    w("")
    w("| held out | order | Finetune | ER | PDCL | PDCL - FT | ER - FT |")
    w("|---|---|---|---|---|---|---|")
    for k in range(4):
        for j in range(6):
            o = ''.join(map(str, order_of(k, j)))
            means = [fmtm(stat(cseries(df, m, k, o))) for m in METHODS]
            d1 = stat(cseries(df, 'PDCL_RS', k, o) - cseries(df, 'Finetune', k, o))
            d2 = stat(cseries(df, 'ER', k, o) - cseries(df, 'Finetune', k, o))
            w(f"| {k} | {o} | " + " | ".join(means) + f" | {fmt(d1)} | {fmt(d2)} |")
    w("")

    w("## T5a, whole stream, every order (4,000 steps, memory 200)")
    w("")
    w("| order | FT final | ER final | PDCL final | PDCL - FT | ER - FT | PDCL - ER |"
      " FT forgetting | ER forgetting | PDCL forgetting |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for o in PERMS4:
        fin = [fmtm(stat(wseries(df, m, o))) for m in METHODS]
        dif = [fmt(wdiff(df, a, b, o)) for a, b in
               [('PDCL_RS', 'Finetune'), ('ER', 'Finetune'), ('PDCL_RS', 'ER')]]
        fg = [fmtm(stat(wseries(df, m, o, 'forgetting'))) for m in METHODS]
        w(f"| {o} | " + " | ".join(fin + dif + fg) + " |")
    w("")
    wh = df[df['block'] == 'whole']
    if not wh.empty:
        w("Averaged over the 24 orders (per seed, then over seeds):")
        w("")
        avg = wh.groupby(['method', 'seed'])[['final_acc', 'forgetting']].mean()
        for m in METHODS:
            if m in avg.index.get_level_values(0):
                w(f"- {m}: final {fmtm(stat(avg.loc[m]['final_acc']))}, forgetting "
                  f"{fmtm(stat(avg.loc[m]['forgetting']))}")
        for a, b in [('PDCL_RS', 'Finetune'), ('ER', 'Finetune'), ('PDCL_RS', 'ER')]:
            if a in avg.index.get_level_values(0) and b in avg.index.get_level_values(0):
                w(f"- {a} - {b}: final {fmt(stat(avg.loc[a]['final_acc'] - avg.loc[b]['final_acc']))}, "
                  f"forgetting {fmt(stat(avg.loc[a]['forgetting'] - avg.loc[b]['forgetting']))}")
        w("")

    w("## T5b, fixed replay budget (leave-one-round-out, the paper's order)")
    w("")
    w("ER_budget: batch_size 16 for the current round, replay_batch 8 per earlier round.")
    w("mem loss = loss on the stored examples at the last checkpoint, mean over the earlier rounds.")
    w("")
    w("| steps | arm | score | mem loss (end) |")
    w("|---|---|---|---|")
    for b in ('budget3000', 'budget15000'):
        for a in ('Finetune', 'ER', 'ER__budget'):
            w(f"| {b[6:]} | {a} | {fmtm(stat(series(sc, b, a)))} | "
              f"{fmtm(stat(series(sc, b, a, 0, 'mem_loss_end')), 4) if a != 'Finetune' else '-'} |")
    w("")
    w("| steps | ER_budget - FT | ER - FT | ER_budget - ER | fraction of ER's loss recovered |")
    w("|---|---|---|---|---|")
    for b in ('budget3000', 'budget15000'):
        num = ldiff(sc, b, 'ER__budget', 'ER')
        den = ldiff(sc, b, 'Finetune', 'ER')
        ratio = num['diff'] / den['diff'] if den['n'] else np.nan
        w(f"| {b[6:]} | {fmt(ldiff(sc, b, 'ER__budget', 'Finetune'))} | {fmt(ldiff(sc, b, 'ER', 'Finetune'))} | "
          f"{fmt(num)} | {ratio:.2f}{'' if den['real'] and den['diff'] > 0 else ' (FT - ER not positive and real)'} |")
    w("")
    w("Per held-out round (description):")
    w("")
    w("| steps | held out | Finetune | ER | ER_budget |")
    w("|---|---|---|---|---|")
    for b in ('budget3000', 'budget15000'):
        for k in range(4):
            cells = []
            for a in ('Finetune', 'ER', 'ER__budget'):
                g = df[(df['block'] == b) & (df['arm'] == a) & (df['env'] == k)]
                cells.append(fmtm(stat(g['test_acc'])))
            w(f"| {b[6:]} | {k} | " + " | ".join(cells) + " |")
    w("")

    w("## Same configuration run twice (description)")
    w("")
    w("T5a order-set 0 and T5b at 3,000 steps are the same runs (the paper's order, default")
    w("hparams); they differ only by batch composition and GPU non-determinism.")
    w("")
    for m in ('Finetune', 'ER'):
        w(f"- {m}: T5a j=0 {fmtm(stat(series(sc, 'loo', m, 0)))}, T5b {fmtm(stat(series(sc, 'budget3000', m)))}, "
          f"paired difference {fmt(stat(series(sc, 'loo', m, 0) - series(sc, 'budget3000', m)))}")
    w(f"- ER - FT: T5a j=0 {fmt(ldiff(sc, 'loo', 'ER', 'Finetune', 0))}, "
      f"T5b {fmt(ldiff(sc, 'budget3000', 'ER', 'Finetune'))}")
    w("")

    w("## The registered predictions")
    w("")
    for key, held, text in predictions(df, sc):
        w(f"**({key}) {'HELD' if held else 'FAILED'}.** {text}")
        w("")
    return '\n'.join(L)


if __name__ == '__main__':
    root, csv, md = sys.argv[1], sys.argv[2], sys.argv[3]
    df = table(root)
    df.to_csv(csv, index=False)
    sc = loo_scores(df)
    sc.to_csv(Path(csv).with_name('t5_loo.csv'), index=False)
    text = report(df, sc)
    Path(md).write_text(text + '\n')
    print(text)
