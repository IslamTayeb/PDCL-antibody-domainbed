"""T1: how many tasks? All numbers of findings/findings_t1.md, recomputed from the raw runs.

    python -m domainbed.scripts.t1_analysis outputs/t1 results/t1_runs.csv results/t1_tables.md

The stream is `seed:random` cut into T = 2, 4, 8, 16 tasks (`seed:random:T`), with
1,000 steps per task, so a longer stream trains longer in total. Arms per T:

    ERM                joint training over all T tasks (no memory)
    Finetune           the stream, no memory
    ER__m{200,1000}    replay, weight 1
    PDCL_RS__m{M}      PDCL with the default alpha (0.5): the memory partition
                       follows the dual variables
    PDCL_RS__a0_m{M}   the same with alpha = 0: a uniform memory partition

Per-run metrics are those of stream_analysis (final accuracy = validation accuracy
at the last step averaged over the tasks; forgetting as defined there), plus, for
the sequential arms, the state of the earlier tasks at the last step: the dual
variable, the loss on the stored examples and the validation loss of the same task.

HOW EACH REGISTERED PREDICTION IS READ (fixed before any result was read; see
findings/findings.md section 0k). Every comparison is a difference paired by seed; the two
sides of a difference across T use the same seed index on the two streams. "Real"
means the mean is beyond two standard errors of zero, as everywhere in this study.

(a) "Fine-tuning's forgetting grows with T."
    HELD iff forgetting(Finetune, T=16) - forgetting(Finetune, T=2) is positive and
    real. Whether the four values rise monotonically is reported as well, but a
    non-monotone middle does not by itself fail the prediction.
(b) "The gap joint - fine-tuning grows with T."
    Let g(T) = final_acc(ERM) - final_acc(Finetune) at T, paired by seed.
    HELD iff g(16) - g(2) is positive and real.
(c) "ER - fine-tuning at memory 200 falls as T grows and is negative at T = 16."
    Let r(T) = final_acc(ER, m200) - final_acc(Finetune) at T, paired by seed.
    HELD iff BOTH r(16) - r(2) is negative and real AND r(16) is negative and real.
    If only one part holds, the prediction FAILED and the part that held is said.
(d) "PDCL - fine-tuning stays at or above zero at every T, and PDCL - ER rises with T."
    PDCL is PDCL_RS at the default alpha. Let p(T, M) = final_acc(PDCL) -
    final_acc(Finetune) and q(T, M) = final_acc(PDCL) - final_acc(ER) at memory M.
    Part 1 HELD iff no cell p(T, M), over the four T and the two memories, is
    negative and real. Part 2 HELD iff q(16, M) - q(2, M) is positive and real at
    both memories. (d) HELD iff both parts hold; each part is reported separately.
(e) "Allocation becomes real: PDCL with the default alpha beats PDCL with alpha 0
    beyond two standard errors at T = 8 or T = 16 at memory 200."
    Let a(T) = final_acc(PDCL_RS default alpha) - final_acc(PDCL_RS alpha 0) at
    memory 200. HELD iff a(8) or a(16) is positive and real. A difference that is
    real in the other direction is said as plainly as a win.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed import streams
from domainbed.scripts.stream_analysis import run_row

TS = [2, 4, 8, 16]
MEMS = [200, 1000]
PDCL, PDCL0, ER, FT, JOINT = 'PDCL_RS', 'PDCL_RS__a0', 'ER', 'Finetune', 'ERM'


# --------------------------------------------------------------------------
# the raw runs
# --------------------------------------------------------------------------
def table(root):
    """One row per run, from <root>/T<T>/<method>/env-1_seed<s>/results.jsonl."""
    rows = []
    for done in sorted(Path(root).rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        row = {'T': int(d.parent.parent.name[1:])} | run_row(recs)
        method, _, tag = d.parent.name.partition('__')
        row['arm'] = d.parent.name
        row['method'] = method
        row['mem'] = int(tag.split('m')[-1]) if tag else 0
        row['alpha0'] = tag.startswith('a0')
        # Where the sequential arms stand on the earlier tasks at the last step:
        # the dual variable, the loss on the examples they store, and the
        # validation loss of the same task.
        last, n = recs[-1], row['n_tasks']
        for key in ('dual', 'mem_loss', 'val_loss', 'buf', 'buf_unique', 'eps', 'mem_acc'):
            vals = [v for k in range(n - 1) if f'{key}_{k}' in last
                    for v in [last[f'{key}_{k}']] if v == v]      # drop NaN (empty memory)
            if vals:
                row[f'{key}_mean'] = float(np.mean(vals))
        if 'dual_mean' in row:
            duals = np.array([last[f'dual_{k}'] for k in range(n - 1)])
            # How uneven the allocation is: the dual share of the largest task
            # against a uniform 1/(n-1).
            row['dual_max_share'] = float(duals.max() / duals.sum()) if duals.sum() > 0 else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    if 'mem_loss_mean' in df and 'val_loss_mean' in df:
        df['mem_minus_val_loss'] = df['mem_loss_mean'] - df['val_loss_mean']
    return df.sort_values(['T', 'arm', 'seed']).reset_index(drop=True)


# --------------------------------------------------------------------------
# paired differences
# --------------------------------------------------------------------------
def pick(df, T, arm, value):
    """value of one arm at one T, indexed by seed."""
    s = df[(df['T'] == T) & (df['arm'] == arm)].set_index('seed')[value]
    return s[~s.index.duplicated()]


def stat(d):
    """(mean, standard error, n, real) of a paired difference."""
    d = d.dropna()
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan
    return {'diff': m, 'se': se, 'n': int(len(d)), 'real': bool(abs(m) > 2 * se)}


def diff(df, T, a, b, value='final_acc'):
    """arm a minus arm b at one T, paired by seed."""
    return stat(pick(df, T, a, value) - pick(df, T, b, value))


def diff_of_diff(df, Ta, Tb, a, b, value='final_acc'):
    """(a - b) at Ta minus (a - b) at Tb, paired by seed index."""
    da = pick(df, Ta, a, value) - pick(df, Ta, b, value)
    db = pick(df, Tb, a, value) - pick(df, Tb, b, value)
    return stat(da - db)


def arm(method, mem, alpha0=False):
    if method in (FT, JOINT):
        return method
    return f"{method}__{'a0_' if alpha0 else ''}m{mem}"


def fmt(s):
    if s['n'] == 0:
        return 'n/a'
    star = ' *' if s['real'] else '  '
    return f"{s['diff']:+6.2f} ± {2 * s['se']:5.2f}{star}"


# --------------------------------------------------------------------------
# the predictions
# --------------------------------------------------------------------------
def predictions(df):
    """Each registered prediction, read by the rule fixed in this file's docstring."""
    out = []

    # (a) fine-tuning's forgetting grows with T
    s = stat(pick(df, 16, FT, 'forgetting') - pick(df, 2, FT, 'forgetting'))
    vals = [float(pick(df, T, FT, 'forgetting').mean()) for T in TS]
    mono = all(x <= y + 1e-9 for x, y in zip(vals, vals[1:]))
    held = s['real'] and s['diff'] > 0
    out.append(('a', held, f"forgetting(Finetune) by T: " +
                ', '.join(f'T={T}: {v:.2f}' for T, v in zip(TS, vals)) +
                f"; T=16 - T=2 = {fmt(s)}; monotone in T: {mono}", s))

    # (b) joint - fine-tuning grows with T
    s = diff_of_diff(df, 16, 2, JOINT, FT)
    vals = [diff(df, T, JOINT, FT) for T in TS]
    held = s['real'] and s['diff'] > 0
    out.append(('b', held, "joint - fine-tuning by T: " +
                ', '.join(f'T={T}: {v["diff"]:+.2f}' for T, v in zip(TS, vals)) +
                f"; T=16 - T=2 = {fmt(s)}", s))

    # (c) ER - fine-tuning at memory 200 falls with T and is negative at T = 16
    a200 = arm(ER, 200)
    slope = diff_of_diff(df, 16, 2, a200, FT)
    at16 = diff(df, 16, a200, FT)
    p1 = slope['real'] and slope['diff'] < 0
    p2 = at16['real'] and at16['diff'] < 0
    vals = [diff(df, T, a200, FT) for T in TS]
    out.append(('c', p1 and p2, "ER(m200) - fine-tuning by T: " +
                ', '.join(f'T={T}: {v["diff"]:+.2f}' for T, v in zip(TS, vals)) +
                f"; slope T=16 - T=2 = {fmt(slope)} (falls: {p1});"
                f" at T=16 = {fmt(at16)} (negative: {p2})", {'slope': slope, 'at16': at16}))

    # (d) PDCL - fine-tuning at or above zero everywhere; PDCL - ER rises with T
    below = []
    cells = []
    for T in TS:
        for M in MEMS:
            p = diff(df, T, arm(PDCL, M), FT)
            cells.append(f"T={T},m{M}: {p['diff']:+.2f}{'*' if p['real'] else ''}")
            if p['real'] and p['diff'] < 0:
                below.append(f"T={T}, m{M} ({p['diff']:+.2f})")
    p1 = not below
    slopes = {M: diff_of_diff(df, 16, 2, arm(PDCL, M), arm(ER, M)) for M in MEMS}
    p2 = all(s['real'] and s['diff'] > 0 for s in slopes.values())
    q = {M: [diff(df, T, arm(PDCL, M), arm(ER, M)) for T in TS] for M in MEMS}
    text = ("PDCL - fine-tuning: " + ', '.join(cells) +
            ("; below zero in: " + ', '.join(below) if below else "; nowhere below zero") +
            ". PDCL - ER: " + '; '.join(
                f"m{M}: " + ', '.join(f'T={T}: {v["diff"]:+.2f}' for T, v in zip(TS, q[M])) +
                f" (slope {fmt(slopes[M])})" for M in MEMS))
    out.append(('d', p1 and p2, text, {'part1_ok': p1, 'slopes': slopes}))

    # (e) allocation: default alpha beats alpha 0 at T = 8 or 16, memory 200
    cells = {T: diff(df, T, arm(PDCL, 200), arm(PDCL, 200, alpha0=True)) for T in TS}
    held = any(cells[T]['real'] and cells[T]['diff'] > 0 for T in (8, 16))
    against = [T for T in TS if cells[T]['real'] and cells[T]['diff'] < 0]
    out.append(('e', held, "PDCL(default alpha) - PDCL(alpha 0) at memory 200: " +
                ', '.join(f'T={T}: {fmt(cells[T]).strip()}' for T in TS) +
                (f"; real in the other direction at T = {against}" if against else ""),
                cells))
    return out


# --------------------------------------------------------------------------
def report(df):
    L = []
    w = L.append

    w("# T1: how many tasks? `seed:random` cut into T = 2, 4, 8, 16")
    w("")
    w("Recomputed from the raw runs by `domainbed/scripts/t1_analysis.py`.")
    w("1,000 steps per task; ten seeds; `*` marks a difference beyond two standard")
    w("errors (the `+-` column is two standard errors of the paired difference).")
    w("")

    # ---- stream properties ----------------------------------------------
    w("## Stream properties (no run involved)")
    w("")
    w("| T | task size min-max | binder rate min-max | swing | seed antibodies per task min-max | total |")
    w("|---|---|---|---|---|---|")
    frame = streams.frame('data')
    lab = frame['is_binder'].values.astype(bool)
    ab = streams.seed_antibody(frame)
    for T in TS:
        t = streams.task_ids('data', 'seed:random' if T == 4 else f'seed:random:{T}')
        g = pd.DataFrame({'t': t, 'y': lab, 'ab': ab.values})
        sz, rate, nab = g.groupby('t').size(), g.groupby('t')['y'].mean(), g.groupby('t')['ab'].nunique()
        w(f"| {T} | {sz.min()}-{sz.max()} | {rate.min():.3f}-{rate.max():.3f} | "
          f"{rate.max() - rate.min():.3f} | {nab.min()}-{nab.max()} | {nab.sum()} |")
    w("")

    # ---- per T and memory: every arm ------------------------------------
    w("## Final accuracy and forgetting of every arm (mean +- standard error over ten seeds)")
    w("")
    for T in TS:
        w(f"### T = {T}")
        w("")
        w("| memory | arm | final accuracy | forgetting | learned accuracy |")
        w("|---|---|---|---|---|")
        for M in [0] + MEMS:
            names = [(JOINT, 'joint ERM'), (FT, 'fine-tuning')] if M == 0 else [
                (arm(ER, M), 'ER (weight 1)'), (arm(PDCL, M), 'PDCL_RS (alpha 0.5)'),
                (arm(PDCL, M, True), 'PDCL_RS (alpha 0)')]
            for a, label in names:
                r = df[(df['T'] == T) & (df['arm'] == a)]
                if r.empty:
                    continue
                f = lambda c: f"{r[c].mean():.2f} ± {r[c].std(ddof=1) / np.sqrt(len(r)):.2f}"
                w(f"| {'-' if M == 0 else M} | {label} | {f('final_acc')} | "
                  f"{f('forgetting')} | {f('learned_acc')} |")
        w("")

    # ---- the registered differences --------------------------------------
    w("## The registered differences (paired by seed, final accuracy)")
    w("")
    w("| memory | difference | " + " | ".join(f"T = {T}" for T in TS) + " |")
    w("|---|---|" + "---|" * len(TS))
    row = lambda M, name, a, b: w(f"| {M} | {name} | " + " | ".join(
        fmt(diff(df, T, a, b)) for T in TS) + " |")
    row('-', 'joint - fine-tuning', JOINT, FT)
    for M in MEMS:
        row(M, 'ER - fine-tuning', arm(ER, M), FT)
        row(M, 'PDCL - fine-tuning', arm(PDCL, M), FT)
        row(M, 'PDCL - ER', arm(PDCL, M), arm(ER, M))
        row(M, 'PDCL(alpha .5) - PDCL(alpha 0)', arm(PDCL, M), arm(PDCL, M, True))
    w("")
    w("The same differences in forgetting:")
    w("")
    w("| memory | difference | " + " | ".join(f"T = {T}" for T in TS) + " |")
    w("|---|---|" + "---|" * len(TS))
    rowf = lambda M, name, a, b: w(f"| {M} | {name} | " + " | ".join(
        fmt(diff(df, T, a, b, 'forgetting')) for T in TS) + " |")
    for M in MEMS:
        rowf(M, 'ER - fine-tuning', arm(ER, M), FT)
        rowf(M, 'PDCL - fine-tuning', arm(PDCL, M), FT)
        rowf(M, 'PDCL - ER', arm(PDCL, M), arm(ER, M))
        rowf(M, 'PDCL(alpha .5) - PDCL(alpha 0)', arm(PDCL, M), arm(PDCL, M, True))
    w("")

    # ---- duals and the loss on stored examples ---------------------------
    w("## PDCL's dual variables and the loss on stored examples (last step, mean over the earlier tasks)")
    w("")
    w("| T | memory | arm | dual | epsilon | loss on stored | validation loss | stored - validation |"
      " largest dual's share | stored per task |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for T in TS:
        for M in MEMS:
            for a, label in ((arm(ER, M), 'ER'), (arm(PDCL, M), 'PDCL alpha 0.5'),
                             (arm(PDCL, M, True), 'PDCL alpha 0')):
                r = df[(df['T'] == T) & (df['arm'] == a)]
                if r.empty:
                    continue
                m = lambda c: f"{r[c].mean():.3f}" if c in r else 'n/a'
                share = f"{r['dual_max_share'].mean():.3f}" if a.startswith(PDCL) else '-'
                uni = 1.0 / (T - 1)
                w(f"| {T} | {M} | {label} | {m('dual_mean')} | {m('eps_mean')} | {m('mem_loss_mean')} | "
                  f"{m('val_loss_mean')} | {m('mem_minus_val_loss')} | "
                  f"{share}{f' (uniform {uni:.3f})' if a.startswith(PDCL) else ''} | {m('buf_mean')} |")
    w("")

    # ---- predictions ------------------------------------------------------
    w("## The registered predictions")
    w("")
    for key, held, text, _ in predictions(df):
        w(f"**({key}) {'HELD' if held else 'FAILED'}.** {text}")
        w("")
    return '\n'.join(L)


if __name__ == '__main__':
    root, csv, md = sys.argv[1], sys.argv[2], sys.argv[3]
    df = table(root)
    df.to_csv(csv, index=False)
    text = report(df)
    Path(md).write_text(text + '\n')
    print(text)
