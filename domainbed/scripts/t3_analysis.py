"""T3: is PDCL just weak replay on a long stream? All numbers of findings/findings_t3.md,
recomputed from the raw runs.

    python -m domainbed.scripts.t3_analysis outputs/t3 results/t3_runs.csv results/t3_tables.md

The design is registered in `findings/findings.md`, section 0m, and was fixed before any T3
run existed. Streams `seed:random:16` and `seed:random:4` (the control), 1,000
steps per task (so a stream of T tasks trains for T x 1,000 steps), memory 200 and
1,000, ten seeds (0-9), `envs: [-1]` (the whole stream), default hyperparameters
otherwise, as T1 and T2 used them. Arms per T and memory M:

    Finetune                  the stream, no memory (one set of ten runs per T,
                              shared by the two memory columns)
    ER__w{w}_m{M}             replay at the fixed weight w, for w in 0.01, 0.03,
                              0.1, 0.3, 1 and 3
    PDCL_RS__m{M}             PDCL at the default

The question: PDCL's replay term is its dual variable, and on `seed:random:16` the
duals end at about 0.009 (memory 200) and 0.066 (memory 1,000) while ER replays at
weight 1. If PDCL is simply replay at a weight two orders of magnitude too small,
then ER at that same fixed weight should behave like it.

Per-run metrics are those of stream_analysis (final accuracy = validation accuracy
at the last step averaged over the tasks; forgetting and learned accuracy as
defined there; per-task `acc_k`, `forget_k`, `dual_k`, `eps_k`, `buf_k`,
`replay_loss_k`, `dual_mean_k`), plus, at the last step and averaged over the
earlier tasks: `dual_mean`, `eps_mean`, `mem_loss_mean` (loss on the replayed
stored examples), `val_loss_mean` (validation loss of the same tasks), `buf_mean`,
`buf_unique_mean`, `mem_acc_mean`, `replay_loss_mean`, and `dual_max_share` (the
largest task's share of the dual mass, against a uniform 1/(T-1)).

HOW EACH REGISTERED PREDICTION IS READ (fixed in this file before any T3 result was
read). Every comparison is a difference paired by run seed. "Real" means the mean is
beyond two standard errors of zero, as everywhere in this study. EVERY "+-" printed
by this script, in every table, is TWO standard errors.

The MATCHED WEIGHT of a cell (T, M) is the grid weight nearest default PDCL's own
mean final dual in that cell, nearest on the log scale the grid is laid out on:
the w in (0.01, 0.03, 0.1, 0.3, 1, 3) minimising |log10(w) - log10(d)|, where d is
the mean over the ten seeds of `dual_mean` (last step, averaged over the earlier
tasks). It is read off the runs, not fixed by hand; the registration's parenthetical
("0.01 at memory 200, 0.03 or 0.1 at 1,000") is its expectation of what that
computation will give, and the matched weight actually used is printed in every
table and in every prediction's text.

(a) "On the ER dial at T = 16 final accuracy rises with the weight up to 1 and the
    best weight is 1 or 3 at both memory sizes."
    At T = 16 and memory M, over the mean final accuracy of the six ER arms: the
    RISE clause holds iff every consecutive step of the point estimates from 0.01
    to 1 (0.01->0.03->0.1->0.3->1) is non-negative; the BEST clause holds iff the
    weight with the highest mean final accuracy among all six is 1 or 3. The cell
    holds iff both clauses hold. (a) HELD iff the cell holds at BOTH memory sizes;
    each cell and each clause is reported separately, with the paired difference
    ER(1) - ER(0.01) alongside as description.
(b) "PDCL's final accuracy is within two standard errors of the ER arm whose fixed
    weight is nearest its own mean final dual in all four stream-by-memory cells."
    The four cells are the two T x the two memories. The cell holds iff the paired
    difference final_acc(PDCL) - final_acc(ER at the matched weight) is NOT real,
    i.e. |mean| <= 2 SE. (b) HELD iff all four cells hold. A real difference, in
    either direction, fails the cell and is said as plainly as a pass.
(c) "The matched-weight ER arm reproduces PDCL's deficit against ER at weight 1 to
    within two standard errors at T = 16."
    At T = 16 and memory M let the deficit be D(M) = final_acc(ER at weight 1) -
    final_acc(PDCL), paired by seed, and the matched arm's deficit be E(M) =
    final_acc(ER at weight 1) - final_acc(ER at the matched weight), paired by
    seed. The cell holds iff D(M) is positive and real AND E(M) - D(M) is not real.
    Following P1 and T2, a cell where D(M) is not positive beyond two standard
    errors is reported as "no deficit to reproduce", not as a pass, and the cell
    does not hold. (c) HELD iff both memory cells hold.
    (Note for the reader, stated here before any number was seen: E - D is
    algebraically final_acc(PDCL) - final_acc(ER at the matched weight), so the
    second clause of a (c) cell is the same quantity as the T = 16 cell of (b).
    (c) adds the requirement that there be a real deficit to reproduce. This is a
    property of the registration as written and is not a change to it.)
(d) "PDCL still beats fine-tuning at every small weight where ER does not: PDCL -
    fine-tuning stays positive and real at T = 16, memory 200, while ER at weight
    0.01 is a null there."
    One cell. HELD iff final_acc(PDCL) - final_acc(Finetune) at T = 16, memory 200
    is positive and real AND final_acc(ER at weight 0.01) - final_acc(Finetune) at
    T = 16, memory 200 is not real. Both halves are reported.
(e) "The split-seed best fixed weight beats default PDCL at T = 16 at both memory
    sizes."
    V3's procedure, unchanged. At T = 16 and memory M: the weight with the highest
    mean final accuracy on seeds 0-4 (first on a tie) is scored on seeds 5-9, the
    weight picked the same way on seeds 5-9 is scored on seeds 0-4, and the ten
    paired differences ER(chosen w) - PDCL (one per seed) give the split-seed mean
    and standard error. The cell holds iff that mean is positive and real. (e)
    HELD iff both memory cells hold; the two picked weights, the two half means and
    the same-seed number (weight picked on all ten seeds) are reported beside it.

If (b) and (c) hold, the long-stream deficit is explained as weak replay. If they
fail, the duals' size is not the cause and the cause remains unknown.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts.stream_analysis import run_row

TS = [4, 16]
MEMS = [200, 1000]
WEIGHTS = [0.01, 0.03, 0.1, 0.3, 1, 3]
FT = 'Finetune'
HALVES = [list(range(0, 5)), list(range(5, 10))]
PER_TASK = ('dual', 'mem_loss', 'val_loss', 'buf', 'buf_unique', 'eps', 'mem_acc',
            'replay_loss')


def er(w, mem):
    return f'ER__w{w:g}_m{mem}'


def pdcl(mem):
    return f'PDCL_RS__m{mem}'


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
        row['replay_weight'] = (float(tag.split('_')[0][1:]) if tag.startswith('w')
                                else np.nan if method.startswith('PDCL')
                                else 0.0)
        last, n = recs[-1], row['n_tasks']
        for key in PER_TASK:
            vals = [v for k in range(n - 1) if f'{key}_{k}' in last
                    for v in [last[f'{key}_{k}']] if v == v]      # drop NaN (empty memory)
            if vals:
                row[f'{key}_mean'] = float(np.mean(vals))
        if 'dual_mean' in row:
            duals = np.array([last[f'dual_{k}'] for k in range(n - 1)])
            row['dual_max_share'] = float(duals.max() / duals.sum()) if duals.sum() > 0 else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    if 'mem_loss_mean' in df and 'val_loss_mean' in df:
        df['mem_loss_minus_val_loss'] = df['mem_loss_mean'] - df['val_loss_mean']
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


def matched_weight(df, T, M):
    """The grid weight nearest default PDCL's mean final dual, on the log scale."""
    d = mean_se(df, T, pdcl(M), 'dual_mean')['mean']
    if d != d or d <= 0:
        return np.nan, d
    return min(WEIGHTS, key=lambda w: abs(np.log10(w) - np.log10(d))), d


def best_weight(df, T, M, seeds):
    """Weight with the highest mean final accuracy on the given seeds (first on a tie)."""
    return max(WEIGHTS, key=lambda w: pick(df, T, er(w, M), 'final_acc').loc[seeds].mean())


# --------------------------------------------------------------------------
# the predictions
# --------------------------------------------------------------------------
def predictions(df):
    """Each registered prediction, read by the rule fixed in this file's docstring."""
    out = []

    # (a) the dial rises up to weight 1 at T = 16 and the best weight is 1 or 3
    cells, texts = {}, []
    for M in MEMS:
        means = [mean_se(df, 16, er(w, M), 'final_acc')['mean'] for w in WEIGHTS]
        steps = np.diff(means[:5])                       # 0.01 -> 0.03 -> 0.1 -> 0.3 -> 1
        rise = bool((steps >= 0).all())
        best = WEIGHTS[int(np.argmax(means))]
        bestok = best in (1, 3)
        ok = rise and bestok
        cells[M] = ok
        texts.append(
            f"m{M}: dial " + ", ".join(f"{w:g}: {m:.2f}" for w, m in zip(WEIGHTS, means))
            + f"; steps 0.01->1 " + ", ".join(f"{s:+.2f}" for s in steps)
            + f" ({'all non-negative' if rise else 'not monotone'}); best weight {best:g} "
            f"({'1 or 3' if bestok else 'neither 1 nor 3'}); ER(1) - ER(0.01) "
            f"{fmt(diff(df, 16, er(1, M), er(0.01, M))).strip()} -> {'holds' if ok else 'fails'}")
    out.append(('a', all(cells.values()), '; '.join(texts), cells))

    # (b) PDCL is within two standard errors of the matched-weight ER arm, all four cells
    cells, texts = {}, []
    for T in TS:
        for M in MEMS:
            w, d = matched_weight(df, T, M)
            s = diff(df, T, pdcl(M), er(w, M))
            ok = bool(not s['real'])
            cells[(T, M)] = ok
            texts.append(f"T={T}, m{M}: PDCL's mean final dual {d:.4f}, matched weight {w:g}; "
                         f"PDCL - ER({w:g}) = {fmt(s).strip()} -> {'holds' if ok else 'fails'}")
    out.append(('b', all(cells.values()), '; '.join(texts), cells))

    # (c) the matched-weight arm reproduces PDCL's deficit against ER at weight 1, T = 16
    cells, texts = {}, []
    for M in MEMS:
        w, _ = matched_weight(df, 16, M)
        D = diff(df, 16, er(1, M), pdcl(M))
        E = diff(df, 16, er(1, M), er(w, M))
        gap = stat(pick(df, 16, pdcl(M), 'final_acc') - pick(df, 16, er(w, M), 'final_acc'))
        if not (D['real'] and D['diff'] > 0):
            cells[M] = False
            texts.append(f"m{M}: ER(1) - PDCL = {fmt(D).strip()}, no deficit to reproduce "
                         f"(matched arm's deficit ER(1) - ER({w:g}) = {fmt(E).strip()})")
            continue
        ok = bool(not gap['real'])
        cells[M] = ok
        texts.append(f"m{M}: deficit ER(1) - PDCL = {fmt(D).strip()}, matched arm's deficit "
                     f"ER(1) - ER({w:g}) = {fmt(E).strip()}, their difference "
                     f"{fmt(gap).strip()} -> {'holds' if ok else 'fails'}")
    out.append(('c', all(cells.values()), '; '.join(texts), cells))

    # (d) PDCL beats fine-tuning at T = 16, memory 200, where ER at weight 0.01 is a null
    p = diff(df, 16, pdcl(200), FT)
    e = diff(df, 16, er(0.01, 200), FT)
    part1 = bool(p['real'] and p['diff'] > 0)
    part2 = bool(not e['real'])
    out.append(('d', part1 and part2,
                f"T=16, m200: PDCL - fine-tuning = {fmt(p).strip()} "
                f"({'positive and real' if part1 else 'not positive and real'}); "
                f"ER(0.01) - fine-tuning = {fmt(e).strip()} "
                f"({'a null' if part2 else 'real'})",
                {'pdcl_ft': p, 'er001_ft': e}))

    # (e) the split-seed best fixed weight beats default PDCL at T = 16
    cells, texts = {}, []
    for M in MEMS:
        wa, wb = best_weight(df, 16, M, HALVES[0]), best_weight(df, 16, M, HALVES[1])
        on_b = pick(df, 16, er(wa, M), 'final_acc') - pick(df, 16, pdcl(M), 'final_acc')
        on_a = pick(df, 16, er(wb, M), 'final_acc') - pick(df, 16, pdcl(M), 'final_acc')
        split = stat(pd.concat([on_b.loc[HALVES[1]], on_a.loc[HALVES[0]]]))
        w_all = best_weight(df, 16, M, HALVES[0] + HALVES[1])
        same = diff(df, 16, er(w_all, M), pdcl(M))
        ok = bool(split['real'] and split['diff'] > 0)
        cells[M] = ok
        texts.append(f"m{M}: weight picked on seeds 0-4 is {wa:g} (scored on 5-9: "
                     f"{on_b.loc[HALVES[1]].mean():+.2f}), picked on 5-9 is {wb:g} (scored on "
                     f"0-4: {on_a.loc[HALVES[0]].mean():+.2f}); split-seed best weight - PDCL = "
                     f"{fmt(split).strip()}; same-seed number (w = {w_all:g} on all ten) "
                     f"{fmt(same).strip()} -> {'holds' if ok else 'fails'}")
    out.append(('e', all(cells.values()), '; '.join(texts), cells))
    return out


# --------------------------------------------------------------------------
def report(df):
    L = []
    w_ = L.append
    w_("# T3: is PDCL just weak replay on a long stream?")
    w_("")
    w_("Recomputed from the raw runs by `domainbed/scripts/t3_analysis.py`. Streams")
    w_("`seed:random:16` and `seed:random:4`, 1,000 steps per task, ten seeds, memory 200")
    w_("and 1,000, ER at six fixed replay weights. **Every `±` in this file is two standard")
    w_("errors** (of the mean, or of the paired difference); `*` marks a difference beyond")
    w_("two standard errors.")
    w_("")
    w_(f"Runs read: {len(df)}.")
    w_("")

    # ---- the dial ---------------------------------------------------------
    w_("## The ER replay-weight dial")
    w_("")
    w_("Final accuracy of ER at each fixed weight, with fine-tuning (no memory) and default")
    w_("PDCL for reference. The matched weight of a cell is the grid weight nearest PDCL's")
    w_("own mean final dual on the log scale.")
    w_("")
    for T in TS:
        w_(f"### T = {T}")
        w_("")
        w_("| memory | arm | final accuracy | forgetting | learned accuracy |")
        w_("|---|---|---|---|---|")
        w_(f"| - | fine-tuning | " + " | ".join(
            fmtm(mean_se(df, T, FT, c))
            for c in ('final_acc', 'forgetting', 'learned_acc')) + " |")
        for M in MEMS:
            mw, d = matched_weight(df, T, M)
            for a, label in ([(er(x, M), f"ER w={x:g}" + (" (matched)" if x == mw else ""))
                              for x in WEIGHTS] + [(pdcl(M), 'PDCL (default)')]):
                if df[(df['T'] == T) & (df['arm'] == a)].empty:
                    continue
                w_(f"| {M} | {label} | " + " | ".join(
                    fmtm(mean_se(df, T, a, c))
                    for c in ('final_acc', 'forgetting', 'learned_acc')) + " |")
            w_(f"| {M} | *PDCL's mean final dual* | {d:.4f} | matched weight {mw:g} | |")
        w_("")

    # ---- paired differences ----------------------------------------------
    w_("## Paired differences in final accuracy (paired by seed)")
    w_("")
    w_("| memory | difference | " + " | ".join(f"T = {T}" for T in TS) + " |")
    w_("|---|---|" + "---|" * len(TS))
    for M in MEMS:
        for x in WEIGHTS:
            w_(f"| {M} | ER w={x:g} - fine-tuning | " + " | ".join(
                fmt(diff(df, T, er(x, M), FT)) for T in TS) + " |")
        w_(f"| {M} | PDCL - fine-tuning | " + " | ".join(
            fmt(diff(df, T, pdcl(M), FT)) for T in TS) + " |")
        for x in WEIGHTS:
            w_(f"| {M} | PDCL - ER w={x:g} | " + " | ".join(
                fmt(diff(df, T, pdcl(M), er(x, M))) for T in TS) + " |")
    w_("")
    w_("The same differences in forgetting (negative = forgets less):")
    w_("")
    w_("| memory | difference | " + " | ".join(f"T = {T}" for T in TS) + " |")
    w_("|---|---|" + "---|" * len(TS))
    for M in MEMS:
        for x in WEIGHTS:
            w_(f"| {M} | ER w={x:g} - fine-tuning | " + " | ".join(
                fmt(diff(df, T, er(x, M), FT, 'forgetting')) for T in TS) + " |")
        w_(f"| {M} | PDCL - fine-tuning | " + " | ".join(
            fmt(diff(df, T, pdcl(M), FT, 'forgetting')) for T in TS) + " |")
        for x in WEIGHTS:
            w_(f"| {M} | PDCL - ER w={x:g} | " + " | ".join(
                fmt(diff(df, T, pdcl(M), er(x, M), 'forgetting')) for T in TS) + " |")
    w_("")

    # ---- duals, constraint levels, losses --------------------------------
    w_("## Dual variables, constraint levels, buffers and the replay losses")
    w_("")
    w_("Last step, averaged over the earlier tasks. `largest dual's share` is the dual mass")
    w_("of the largest task against a uniform 1/(T-1).")
    w_("")
    w_("| T | memory | arm | dual | epsilon | loss on stored | replay loss | validation loss |"
       " stored - validation | largest dual's share | stored per task | distinct stored |")
    w_("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for T in TS:
        for M in MEMS:
            for a, label in ([(er(x, M), f"ER w={x:g}") for x in WEIGHTS]
                             + [(pdcl(M), 'PDCL (default)')]):
                r = df[(df['T'] == T) & (df['arm'] == a)]
                if r.empty:
                    continue
                m = lambda c, p=3: f"{r[c].mean():.{p}f}" if c in r and r[c].notna().any() else 'n/a'
                share = m('dual_max_share') if a.startswith('PDCL') else '-'
                uni = 1.0 / (T - 1)
                w_(f"| {T} | {M} | {label} | {m('dual_mean')} | {m('eps_mean')} | "
                   f"{m('mem_loss_mean')} | {m('replay_loss_mean')} | {m('val_loss_mean')} | "
                   f"{m('mem_loss_minus_val_loss')} | "
                   f"{share}{f' (uniform {uni:.3f})' if a.startswith('PDCL') else ''} | "
                   f"{m('buf_mean', 1)} | {m('buf_unique_mean', 1)} |")
    w_("")

    # ---- predictions ------------------------------------------------------
    w_("## The registered predictions")
    w_("")
    for key, held, text, _ in predictions(df):
        w_(f"**({key}) {'HELD' if held else 'FAILED'}.** {text}")
        w_("")
    return '\n'.join(L)


if __name__ == '__main__':
    root, csv, md = sys.argv[1], sys.argv[2], sys.argv[3]
    df = table(root)
    df.to_csv(csv, index=False)
    text = report(df)
    Path(md).write_text(text + '\n')
    print(text)
