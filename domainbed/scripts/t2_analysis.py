"""T2: constraints measured off the memory on a long stream. All numbers of
findings/findings_t2.md, recomputed from the raw runs.

    python -m domainbed.scripts.t2_analysis outputs/t2 results/t2_runs.csv results/t2_tables.md

The design is registered in `findings/findings.md`, section 0l, and was fixed before any T2
run existed. Streams `seed:random:4` and `seed:random:16` (T1's streams, 1,000
steps per task, so a stream of T tasks trains for T x 1,000 steps), memory 200 and
1,000, ten seeds (0-9), `envs: [-1]` (the whole stream), default hyperparameters.
Arms per T and memory M:

    Finetune                  the stream, no memory (one run per T, no memory size)
    ER__m{M}                  replay, weight 1
    PDCL_RS__m{M}             default PDCL: the constraints of an earlier task are
                              measured on the stored examples it replays
    PDCL_RS__split_m{M}       `dual_source: split`: two disjoint memories of half
                              the size, one replayed and one only measured on; the
                              constraint level of a task is set on the half that is
                              measured on. The honest variant of F1/P1.
    PDCL_RS__val_m{M}         `dual_source: val`: the constraints are measured on
                              the task's validation examples. An oracle, not a
                              method.

Per-run metrics are those of stream_analysis (final accuracy = validation accuracy
at the last step averaged over the tasks; forgetting and learned accuracy as
defined there; per-task `acc_k`, `forget_k`, `dual_k`, `eps_k`, `buf_k`,
`replay_loss_k`, `dual_mean_k`), plus, at the last step and averaged over the
earlier tasks: `dual_mean`, `eps_mean`, `mem_loss_mean` (loss on the replayed
stored examples), `held_loss_mean` (loss on the half that is only measured on;
split only), `val_loss_mean` (validation loss of the same tasks), `buf_mean`,
`buf_unique_mean`, `mem_acc_mean`, and `dual_max_share` (the largest task's share
of the dual mass, against a uniform 1/(T-1)).

HOW EACH REGISTERED PREDICTION IS READ (fixed in this file before any T2 result was
read). Every comparison is a difference paired by run seed; the two sides of a
difference across T use the same seed on the two streams. "Real" means the mean is
beyond two standard errors of zero, as everywhere in this study. EVERY "+-" printed
by this script, in every table, is TWO standard errors.

(a) "The default's epsilon and loss on stored examples fall from T = 4 to T = 16 as
    T1 found, while the split variant's epsilon falls by less than half as much."
    At one memory M let d_eps(M) = eps_mean(default, T=4) - eps_mean(default, T=16),
    d_mem(M) = mem_loss_mean(default, T=4) - mem_loss_mean(default, T=16) and
    s_eps(M) = eps_mean(split, T=4) - eps_mean(split, T=16), each paired by seed.
    The cell at memory M holds iff d_eps(M) and d_mem(M) are both positive and real
    AND s_eps(M) < 0.5 * d_eps(M) at the point estimate. (a) HELD iff the cell holds
    at BOTH memory sizes; each cell is reported separately. (Note for the reader:
    nothing here is a free parameter of the reading - the trainer sets a split run's
    constraint level on the examples it measures on, so s_eps is the fall of the
    loss on the held-back half, not of the default's level.)
(b) "The split variant's final duals are at least three times the default's at
    T = 16."
    At T = 16 and memory M let the ratio be mean(dual_mean, split) /
    mean(dual_mean, default) over the ten seeds (last step, averaged over the
    earlier tasks). The cell holds iff the ratio is at least 3. (b) HELD iff both
    memory cells hold; each is reported, with the paired difference split - default.
(c) "The split variant beats default PDCL at T = 16 and memory 200 beyond two
    standard errors."
    One cell. HELD iff final_acc(split) - final_acc(default) at T = 16, memory 200
    is positive and real. A real difference the other way is said as plainly as a
    win.
(d) "It closes at least half of PDCL's deficit against ER at T = 16 at both memory
    sizes."
    At T = 16 and memory M let the deficit be D(M) = final_acc(ER) -
    final_acc(default PDCL), paired by seed, and the share closed be
    (split - default) / D(M) at the point estimates. The cell holds iff D(M) is
    positive and real AND split - default is at least 0.5 * D(M) at the point
    estimate. Following P1, a cell where D(M) is not positive beyond two standard
    errors is reported as "no deficit to close", not as a pass, and the cell does
    not hold. (d) HELD iff both memory cells hold. `split - halfway` (split minus
    (default + ER)/2, paired by seed) is reported with its two standard errors.
(e) "The oracle is at or above the split variant in every cell, and neither is
    below fine-tuning in any cell."
    The four cells are the two T x the two memories. Part 1 HELD iff no cell has
    final_acc(oracle) - final_acc(split) negative and real. Part 2 HELD iff no cell
    has final_acc(split) - final_acc(Finetune) or final_acc(oracle) -
    final_acc(Finetune) negative and real. (e) HELD iff both parts hold; each part
    is reported separately.

If (c) and (d) both fail then, by the registration, PDCL's failure to beat replay on
a long stream is not caused by its constraints being measured on memorised data.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts.stream_analysis import run_row

TS = [4, 16]
MEMS = [200, 1000]
FT = 'Finetune'
# the four memory arms, in the order they are reported
ARMS = [('ER', 'ER (weight 1)'), ('PDCL_RS', 'PDCL (default)'),
        ('PDCL_RS__split', 'PDCL split'), ('PDCL_RS__val', 'PDCL oracle')]
PER_TASK = ('dual', 'mem_loss', 'held_loss', 'val_loss', 'buf', 'buf_unique', 'eps', 'mem_acc',
            'held_n', 'held_unique', 'replay_loss')


def arm(name, mem):
    """Directory name of one arm at one memory size."""
    if name == FT:
        return FT
    method, _, variant = name.partition('__')
    return f"{method}__{variant + '_' if variant else ''}m{mem}"


# --------------------------------------------------------------------------
# the raw runs
# --------------------------------------------------------------------------
def table(root):
    """One row per run, from <root>/T<T>/<arm>/env-1_seed<s>/results.jsonl."""
    rows = []
    for done in sorted(Path(root).rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        row = {'T': int(d.parent.parent.name[1:])} | run_row(recs)
        name = d.parent.name
        method, _, tag = name.partition('__')
        row['arm'] = name
        row['method'] = method
        row['mem'] = int(tag.split('m')[-1]) if tag else 0
        row['dual_source'] = ('split' if tag.startswith('split') else
                              'val' if tag.startswith('val') else
                              'memory' if method.startswith('PDCL') else '-')
        # Where the sequential arms stand on the earlier tasks at the last step:
        # the dual variable, the loss on the examples they replay, the loss on the
        # examples they only measure on, and the validation loss of the same task.
        last, n = recs[-1], row['n_tasks']
        for key in PER_TASK:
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
    for a, b in (('mem_loss', 'val_loss'), ('held_loss', 'val_loss')):
        if f'{a}_mean' in df and f'{b}_mean' in df:
            df[f'{a}_minus_val_loss'] = df[f'{a}_mean'] - df[f'{b}_mean']
    return df.sort_values(['T', 'arm', 'seed']).reset_index(drop=True)


# --------------------------------------------------------------------------
# paired differences
# --------------------------------------------------------------------------
def pick(df, T, a, value):
    """value of one arm at one T, indexed by seed."""
    s = df[(df['T'] == T) & (df['arm'] == a)].set_index('seed')[value]
    return s[~s.index.duplicated()]


def stat(d):
    """(mean, standard error, n, real) of a paired difference."""
    d = pd.Series(d).dropna()
    m = float(d.mean()) if len(d) else np.nan
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan
    return {'diff': m, 'se': se, 'n': int(len(d)), 'real': bool(abs(m) > 2 * se)}


def diff(df, T, a, b, value='final_acc'):
    """arm a minus arm b at one T, paired by seed."""
    return stat(pick(df, T, a, value) - pick(df, T, b, value))


def mean_se(df, T, a, value):
    r = pick(df, T, a, value)
    return stat(r) | {'mean': float(r.mean()) if len(r) else np.nan}


def fmt(s, w=6, p=2):
    if s is None or s['n'] == 0 or s['diff'] != s['diff']:
        return 'n/a'
    return f"{s['diff']:+{w}.{p}f} ± {2 * s['se']:5.{p}f}{' *' if s['real'] else '  '}"


def fmtm(s, p=2):
    """A mean with two standard errors (no sign, no star)."""
    if s is None or s['n'] == 0 or s['mean'] != s['mean']:
        return 'n/a'
    return f"{s['mean']:.{p}f} ± {2 * s['se']:.{p}f}"


# --------------------------------------------------------------------------
# the predictions
# --------------------------------------------------------------------------
def predictions(df):
    """Each registered prediction, read by the rule fixed in this file's docstring."""
    out = []
    DEF, SPL, VAL, ERA = 'PDCL_RS', 'PDCL_RS__split', 'PDCL_RS__val', 'ER'

    # (a) the default's eps and loss on stored examples fall from T = 4 to T = 16;
    #     split's eps falls by less than half as much
    cells, texts = {}, []
    for M in MEMS:
        d_eps = stat(pick(df, 4, arm(DEF, M), 'eps_mean') - pick(df, 16, arm(DEF, M), 'eps_mean'))
        d_mem = stat(pick(df, 4, arm(DEF, M), 'mem_loss_mean')
                     - pick(df, 16, arm(DEF, M), 'mem_loss_mean'))
        s_eps = stat(pick(df, 4, arm(SPL, M), 'eps_mean') - pick(df, 16, arm(SPL, M), 'eps_mean'))
        ok = (d_eps['real'] and d_eps['diff'] > 0 and d_mem['real'] and d_mem['diff'] > 0
              and s_eps['diff'] < 0.5 * d_eps['diff'])
        cells[M] = ok
        texts.append(
            f"m{M}: default eps falls {fmt(d_eps, p=3).strip()} and its loss on stored examples "
            f"{fmt(d_mem, p=3).strip()}; split's eps falls {fmt(s_eps, p=3).strip()}, "
            f"{s_eps['diff'] / d_eps['diff']:.0%} of the default's fall "
            f"(needed: under 50%) -> {'holds' if ok else 'fails'}")
    out.append(('a', all(cells.values()), '; '.join(texts), cells))

    # (b) split's final duals are at least three times the default's at T = 16
    cells, texts = {}, []
    for M in MEMS:
        sd = mean_se(df, 16, arm(SPL, M), 'dual_mean')
        dd = mean_se(df, 16, arm(DEF, M), 'dual_mean')
        ratio = sd['mean'] / dd['mean'] if dd['mean'] else np.inf
        ok = bool(ratio >= 3)
        cells[M] = ok
        texts.append(f"m{M}: split {fmtm(sd, 3)} against default {fmtm(dd, 3)}, "
                     f"ratio {ratio:.1f} (needed: >= 3), paired difference "
                     f"{fmt(diff(df, 16, arm(SPL, M), arm(DEF, M), 'dual_mean'), p=3).strip()}"
                     f" -> {'holds' if ok else 'fails'}")
    out.append(('b', all(cells.values()), '; '.join(texts), cells))

    # (c) split beats default PDCL at T = 16, memory 200, beyond two standard errors
    d = diff(df, 16, arm(SPL, 200), arm(DEF, 200))
    held = bool(d['real'] and d['diff'] > 0)
    against = d['real'] and d['diff'] < 0
    out.append(('c', held, f"split - default PDCL at T = 16, memory 200: {fmt(d).strip()}" +
                (" - real in the other direction" if against else ""), d))

    # (d) split closes at least half of PDCL's deficit against ER at T = 16
    cells, texts = {}, []
    for M in MEMS:
        D = diff(df, 16, arm(ERA, M), arm(DEF, M))
        s = diff(df, 16, arm(SPL, M), arm(DEF, M))
        half = stat(pick(df, 16, arm(SPL, M), 'final_acc')
                    - (pick(df, 16, arm(DEF, M), 'final_acc')
                       + pick(df, 16, arm(ERA, M), 'final_acc')) / 2)
        if not (D['real'] and D['diff'] > 0):
            cells[M] = False
            texts.append(f"m{M}: ER - default PDCL = {fmt(D).strip()}, no deficit to close "
                         f"(split - default {fmt(s).strip()})")
            continue
        ok = bool(s['diff'] >= 0.5 * D['diff'])
        cells[M] = ok
        texts.append(f"m{M}: deficit ER - default = {fmt(D).strip()}, split - default = "
                     f"{fmt(s).strip()}, {s['diff'] / D['diff']:.0%} of it closed "
                     f"(needed: >= 50%), split - halfway {fmt(half).strip()}"
                     f" -> {'holds' if ok else 'fails'}")
    out.append(('d', all(cells.values()), '; '.join(texts), cells))

    # (e) the oracle is at or above split everywhere; neither is below fine-tuning
    below1, below2, cells = [], [], []
    for T in TS:
        for M in MEMS:
            ov = diff(df, T, arm(VAL, M), arm(SPL, M))
            sf = diff(df, T, arm(SPL, M), FT)
            vf = diff(df, T, arm(VAL, M), FT)
            cells.append(f"T={T},m{M}: oracle - split {ov['diff']:+.2f}{'*' if ov['real'] else ''},"
                         f" split - FT {sf['diff']:+.2f}{'*' if sf['real'] else ''},"
                         f" oracle - FT {vf['diff']:+.2f}{'*' if vf['real'] else ''}")
            if ov['real'] and ov['diff'] < 0:
                below1.append(f"T={T}, m{M} ({ov['diff']:+.2f})")
            for label, s in (('split', sf), ('oracle', vf)):
                if s['real'] and s['diff'] < 0:
                    below2.append(f"{label} at T={T}, m{M} ({s['diff']:+.2f})")
    p1, p2 = not below1, not below2
    out.append(('e', p1 and p2, '; '.join(cells) +
                (". Oracle below split in: " + ', '.join(below1) if below1
                 else ". Oracle nowhere below split") +
                (". Below fine-tuning: " + ', '.join(below2) if below2
                 else ". Neither below fine-tuning anywhere"),
                {'part1_ok': p1, 'part2_ok': p2}))
    return out


# --------------------------------------------------------------------------
def report(df):
    L = []
    w = L.append
    w("# T2: constraints measured off the memory on a long stream")
    w("")
    w("Recomputed from the raw runs by `domainbed/scripts/t2_analysis.py`. Streams")
    w("`seed:random:4` and `seed:random:16`, 1,000 steps per task, ten seeds, memory 200")
    w("and 1,000. **Every `±` in this file is two standard errors** (of the mean, or of")
    w("the paired difference); `*` marks a difference beyond two standard errors.")
    w("")
    w(f"Runs read: {len(df)}.")
    w("")

    # ---- final accuracy, forgetting, learned accuracy --------------------
    w("## Final accuracy, forgetting and learned accuracy of every arm")
    w("")
    for T in TS:
        w(f"### T = {T}")
        w("")
        w("| memory | arm | final accuracy | forgetting | learned accuracy |")
        w("|---|---|---|---|---|")
        for M in [0] + MEMS:
            names = [(FT, 'fine-tuning')] if M == 0 else [(arm(a, M), lab) for a, lab in ARMS]
            for a, label in names:
                if df[(df['T'] == T) & (df['arm'] == a)].empty:
                    continue
                w(f"| {'-' if M == 0 else M} | {label} | " + " | ".join(
                    fmtm(mean_se(df, T, a, c))
                    for c in ('final_acc', 'forgetting', 'learned_acc')) + " |")
        w("")

    # ---- the registered differences --------------------------------------
    w("## Paired differences in final accuracy (paired by seed)")
    w("")
    w("| memory | difference | " + " | ".join(f"T = {T}" for T in TS) + " |")
    w("|---|---|" + "---|" * len(TS))
    pairs = [('PDCL default - fine-tuning', 'PDCL_RS', FT),
             ('split - fine-tuning', 'PDCL_RS__split', FT),
             ('oracle - fine-tuning', 'PDCL_RS__val', FT),
             ('ER - fine-tuning', 'ER', FT),
             ('split - PDCL default', 'PDCL_RS__split', 'PDCL_RS'),
             ('oracle - PDCL default', 'PDCL_RS__val', 'PDCL_RS'),
             ('oracle - split', 'PDCL_RS__val', 'PDCL_RS__split'),
             ('PDCL default - ER', 'PDCL_RS', 'ER'),
             ('split - ER', 'PDCL_RS__split', 'ER'),
             ('oracle - ER', 'PDCL_RS__val', 'ER')]
    for M in MEMS:
        for label, a, b in pairs:
            w(f"| {M} | {label} | " + " | ".join(
                fmt(diff(df, T, arm(a, M), arm(b, M))) for T in TS) + " |")
    w("")
    w("The same differences in forgetting (negative = forgets less):")
    w("")
    w("| memory | difference | " + " | ".join(f"T = {T}" for T in TS) + " |")
    w("|---|---|" + "---|" * len(TS))
    for M in MEMS:
        for label, a, b in pairs:
            w(f"| {M} | {label} | " + " | ".join(
                fmt(diff(df, T, arm(a, M), arm(b, M), 'forgetting')) for T in TS) + " |")
    w("")

    # ---- duals, constraint levels and the three losses -------------------
    w("## Dual variables, constraint levels and the three losses")
    w("")
    w("Last step, averaged over the earlier tasks. `loss on measured` is the loss on the")
    w("examples the constraints are measured on: the replayed memory for default PDCL, the")
    w("half held back for split, the validation split for the oracle (then the same as the")
    w("validation column by construction). `largest dual's share` is the dual mass of the")
    w("largest task against a uniform 1/(T-1).")
    w("")
    w("| T | memory | arm | dual | epsilon | loss on replayed | loss on measured |"
      " measured - epsilon | validation loss | replayed - validation |"
      " largest dual's share | replayed per task | measured per task |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for T in TS:
        for M in MEMS:
            for a, label in ARMS:
                name = arm(a, M)
                r = df[(df['T'] == T) & (df['arm'] == name)]
                if r.empty:
                    continue
                src = r['dual_source'].iloc[0]
                m = lambda c, p=3: f"{r[c].mean():.{p}f}" if c in r and r[c].notna().any() else 'n/a'
                measured = {'memory': 'mem_loss_mean', 'split': 'held_loss_mean',
                            'val': 'val_loss_mean'}.get(src)
                share = m('dual_max_share') if a.startswith('PDCL') else '-'
                uni = 1.0 / (T - 1)
                viol = (f"{r[measured].mean() - r['eps_mean'].mean():+.3f}"
                        if measured and measured in r else '-')
                w(f"| {T} | {M} | {label} | {m('dual_mean')} | {m('eps_mean')} | "
                  f"{m('mem_loss_mean')} | {m(measured) if measured else '-'} | {viol} | "
                  f"{m('val_loss_mean')} | {m('mem_loss_minus_val_loss')} | "
                  f"{share}{f' (uniform {uni:.3f})' if a.startswith('PDCL') else ''} | "
                  f"{m('buf_mean', 1)} | "
                  f"{m('held_n_mean', 1) if src == 'split' else m('buf_mean', 1) if src == 'memory' else 'all'} |")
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
