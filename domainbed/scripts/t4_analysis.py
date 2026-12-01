"""T4: does PDCL's recency skew of the duals cause its long-stream deficit? All
numbers of findings/findings_t4.md, recomputed from the raw runs.

    python -m domainbed.scripts.t4_analysis outputs/t4 results/t4_runs.csv results/t4_tables.md

The design is registered in `findings/findings.md`, section 0n, and was fixed before any T4
run existed. Stream `seed:random:16`, 1,000 steps per task (16,000 steps), memory
200 and 1,000, ten seeds (0-9), `envs: [-1]`, default hyperparameters otherwise.
c_M is default PDCL's mean final dual in T3: c_200 = 0.0104, c_1000 = 0.0645.
Arms (directory names under outputs/t4) per memory M:

    Finetune                  no memory (one set of ten runs, shared)
    ER__w1_m{M}               ER at weight 1 (the reference)
    ER__wc_m{M}         R0    ER at the fixed weight c_M
    PDCL_RS__frozen_m{M} R1   PDCL, dual_lr 0, dual_init c_M (duals frozen, equal)
    PDCL_RS__warm_m{M}  R2    PDCL, dual_init c_M, default dual_lr (warm start)
    PDCL_RS__m{M}       R3    PDCL at the default
    PDCL_RS__a0_m{M}    R3a   PDCL, alpha 0 (uniform memory partition, duals free)

`dual_init` is applied in train_batched.end_of_domain: when task t's phase ends
(task t becomes an earlier task) its dual is set to dual_init, after the memory
partition of that boundary is computed (where task t's share uses the mean of the
earlier duals, so with every earlier dual at c_M the partition is uniform). With
dual_lr = 0 the dual-ascent step adds zero, so R1's duals stay at c_M (checked in a
smoke run before the launch: logged dual_k = 0.0104 on every earlier task and the
same per-task buffer sizes as R0).

Two things found in the smoke runs, before any T4 result, that make R1 and R0 not
bit-identical (stated as departures in findings/findings_t4.md):
  1. Memory partition rounding. ER partitions uniformly; PDCL_RS computes
     floor(|B| (alpha lambda_k/sum + (1 - alpha)/t)), which with equal duals is
     uniform up to float rounding: at memory 1,000 some tasks get 199 where ER
     gives 200 and the newest task takes the remainder (e.g. 204). At memory 200
     the smoke showed no difference. The size of this is printed (`buf_k` tables).
  2. GPU non-determinism. Two ER runs with identical configuration and seed in the
     same batch diverge at the fifth decimal of the loss within a task or two and
     end at different accuracies, so R1 - R0 also carries this run-to-run noise.
     It is noise of the kind a seed change brings, not a bias.

Per-run metrics are those of stream_analysis.run_row (final accuracy, forgetting,
learned accuracy, per-task acc_k, forget_k, dual_k, eps_k, buf_k, replay_loss_k,
dual_mean_k), plus the last-step means over the earlier tasks used in T3
(dual_mean, eps_mean, mem_loss_mean, val_loss_mean, buf_mean, buf_unique_mean,
mem_acc_mean, replay_loss_mean, dual_max_share), and two T4 quantities:
    forget_early = mean of forget_0 .. forget_7 of the run (tasks 0-7)
    dual_early   = mean of dual_0 .. dual_7 of the run at its last step

HOW EACH REGISTERED PREDICTION IS READ (fixed in this file before any T4 result was
read). Every comparison is a difference paired by run seed. "Real" means the mean is
beyond two standard errors of zero (|mean| > 2 SE). EVERY "+-" printed by this
script, in every table, is TWO standard errors.

(a) "R1 - R0 is within two standard errors at both memory sizes."
    At memory M the cell holds iff the paired difference final_acc(R1) -
    final_acc(R0) is NOT real. (a) HELD iff both memory cells hold. The same
    difference in forgetting is printed beside it as description.
(b) "R1 - R3 is positive and real at memory 1,000, and R1's mean forgetting on
    tasks 0-7 is below R3's by more than two standard errors."
    At memory 1,000 only. Clause 1: final_acc(R1) - final_acc(R3), paired, is
    positive and real. Clause 2: forget_early(R1) - forget_early(R3), paired, is
    negative and real. (b) HELD iff both clauses hold. Memory 200 is printed as
    description and does not enter the verdict.
(c) "R3a - R3 is within two standard errors at both memory sizes."
    At memory M the cell holds iff final_acc(R3a) - final_acc(R3), paired, is NOT
    real. (c) HELD iff both cells hold.
(d) "R2 - R3 is within two standard errors at both memory sizes, and R2's mean
    final dual on tasks 0-7 is below 0.01 at memory 1,000."
    Clause 1: at each memory, final_acc(R2) - final_acc(R3), paired, is NOT real
    (both memories required). Clause 2: the mean over the ten seeds of R2's
    dual_early at memory 1,000 is below 0.01 (the point estimate; its two
    standard errors are printed beside it). (d) HELD iff both clauses hold. R3's
    dual_early is printed beside R2's.
(e) "(R1 - R3) / (ER(1) - R3) >= 0.5 at memory 1,000."
    Numerator: mean over seeds of the paired difference final_acc(R1) -
    final_acc(R3); denominator: mean over seeds of the paired difference
    final_acc(ER(1)) - final_acc(R3); the ratio of these two means is the
    fraction of the deficit closed. Following T3 (c), if the denominator is not
    positive and real there is no deficit to close and (e) does not hold.
    Otherwise (e) HELD iff the ratio >= 0.5. R1 - ER(1) (paired) is printed
    beside it.

If (b) fails, the recency skew is not the cause either, and the deficit remains
unexplained after four accounts.

Description (no verdict): every arm minus fine-tuning; every arm minus ER(1); the
per-task final duals of R1, R2 and R3 at both memories; per-task forgetting.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts.stream_analysis import run_row

MEMS = [200, 1000]
C = {200: 0.0104, 1000: 0.0645}
FT = 'Finetune'
EARLY = range(0, 8)                     # tasks 0-7
PER_TASK = ('dual', 'mem_loss', 'val_loss', 'buf', 'buf_unique', 'eps', 'mem_acc',
            'replay_loss')


def ER1(M):
    return f'ER__w1_m{M}'


def R0(M):
    return f'ER__wc_m{M}'


def R1(M):
    return f'PDCL_RS__frozen_m{M}'


def R2(M):
    return f'PDCL_RS__warm_m{M}'


def R3(M):
    return f'PDCL_RS__m{M}'


def R3a(M):
    return f'PDCL_RS__a0_m{M}'


def arms(M):
    return [(ER1(M), 'ER(1)'), (R0(M), 'R0 ER(c)'), (R1(M), 'R1 frozen'),
            (R2(M), 'R2 warm'), (R3(M), 'R3 PDCL'), (R3a(M), 'R3a alpha 0')]


# --------------------------------------------------------------------------
# the raw runs
# --------------------------------------------------------------------------
def table(root):
    """One row per run, from <root>/<arm>/env-1_seed<s>/results.jsonl."""
    rows = []
    for done in sorted(Path(root).rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        row = run_row(recs)
        name = d.parent.name
        method, _, tag = name.partition('__')
        row['arm'] = name
        row['method'] = method
        row['mem'] = int(tag.split('m')[-1]) if tag else 0
        last, n = recs[-1], row['n_tasks']
        for key in PER_TASK:
            vals = [v for k in range(n - 1) if f'{key}_{k}' in last
                    for v in [last[f'{key}_{k}']] if v == v]      # drop NaN (empty memory)
            if vals:
                row[f'{key}_mean'] = float(np.mean(vals))
        if 'dual_mean' in row:
            duals = np.array([last[f'dual_{k}'] for k in range(n - 1)])
            row['dual_max_share'] = float(duals.max() / duals.sum()) if duals.sum() > 0 else np.nan
            row['dual_early'] = float(np.mean([last[f'dual_{k}'] for k in EARLY]))
        row['forget_early'] = float(np.mean([row[f'forget_{k}'] for k in EARLY]))
        rows.append(row)
    df = pd.DataFrame(rows)
    if 'mem_loss_mean' in df and 'val_loss_mean' in df:
        df['mem_loss_minus_val_loss'] = df['mem_loss_mean'] - df['val_loss_mean']
    return df.sort_values(['arm', 'seed']).reset_index(drop=True)


# --------------------------------------------------------------------------
# paired differences
# --------------------------------------------------------------------------
def pick(df, a, value):
    s = df[df['arm'] == a].set_index('seed')[value]
    return s[~s.index.duplicated()]


def stat(d):
    """(mean, standard error, n, real) of a paired difference."""
    d = pd.Series(d).dropna()
    m = float(d.mean()) if len(d) else np.nan
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan
    return {'diff': m, 'se': se, 'n': int(len(d)), 'real': bool(abs(m) > 2 * se)}


def diff(df, a, b, value='final_acc'):
    return stat(pick(df, a, value) - pick(df, b, value))


def mean_se(df, a, value):
    r = pick(df, a, value)
    return stat(r) | {'mean': float(r.mean()) if len(r) else np.nan}


def fmt(s, w=6, p=2):
    if s is None or s['n'] == 0 or s['diff'] != s['diff']:
        return 'n/a'
    return f"{s['diff']:+{w}.{p}f} ± {2 * s['se']:5.{p}f}{' *' if s['real'] else '  '}"


def fmtm(s, p=2):
    if s is None or s['n'] == 0 or s['mean'] != s['mean']:
        return 'n/a'
    return f"{s['mean']:.{p}f} ± {2 * s['se']:.{p}f}"


# --------------------------------------------------------------------------
# the predictions
# --------------------------------------------------------------------------
def predictions(df):
    out = []

    # (a) R1 - R0 not real at both memories
    cells, texts = {}, []
    for M in MEMS:
        s = diff(df, R1(M), R0(M))
        f = diff(df, R1(M), R0(M), 'forgetting')
        cells[M] = bool(not s['real'])
        texts.append(f"m{M}: R1 - R0 = {fmt(s).strip()} (forgetting {fmt(f).strip()}) "
                     f"-> {'holds' if cells[M] else 'fails'}")
    out.append(('a', all(cells.values()), '; '.join(texts)))

    # (b) at memory 1,000: R1 - R3 positive and real; forget_early(R1) - (R3) negative and real
    s = diff(df, R1(1000), R3(1000))
    f = diff(df, R1(1000), R3(1000), 'forget_early')
    c1 = bool(s['real'] and s['diff'] > 0)
    c2 = bool(f['real'] and f['diff'] < 0)
    s2 = diff(df, R1(200), R3(200))
    f2 = diff(df, R1(200), R3(200), 'forget_early')
    out.append(('b', c1 and c2,
                f"m1000: R1 - R3 = {fmt(s).strip()} ({'positive and real' if c1 else 'not positive and real'}); "
                f"forgetting on tasks 0-7, R1 - R3 = {fmt(f).strip()} "
                f"(R1 {fmtm(mean_se(df, R1(1000), 'forget_early'))}, R3 "
                f"{fmtm(mean_se(df, R3(1000), 'forget_early'))}; "
                f"{'below by more than 2 SE' if c2 else 'not below by more than 2 SE'}). "
                f"[description, m200: R1 - R3 = {fmt(s2).strip()}, forgetting 0-7 {fmt(f2).strip()}]"))

    # (c) R3a - R3 not real at both memories
    cells, texts = {}, []
    for M in MEMS:
        s = diff(df, R3a(M), R3(M))
        cells[M] = bool(not s['real'])
        texts.append(f"m{M}: R3a - R3 = {fmt(s).strip()} -> {'holds' if cells[M] else 'fails'}")
    out.append(('c', all(cells.values()), '; '.join(texts)))

    # (d) R2 - R3 not real at both memories; R2's dual_early < 0.01 at memory 1,000
    cells, texts = {}, []
    for M in MEMS:
        s = diff(df, R2(M), R3(M))
        cells[M] = bool(not s['real'])
        texts.append(f"m{M}: R2 - R3 = {fmt(s).strip()} -> {'holds' if cells[M] else 'fails'}")
    d2 = mean_se(df, R2(1000), 'dual_early')
    d3 = mean_se(df, R3(1000), 'dual_early')
    c2 = bool(d2['mean'] < 0.01)
    out.append(('d', all(cells.values()) and c2,
                '; '.join(texts) + f"; m1000: R2's mean final dual on tasks 0-7 = "
                f"{fmtm(d2, 4)} ({'below' if c2 else 'not below'} 0.01; R3's {fmtm(d3, 4)})"))

    # (e) (R1 - R3) / (ER(1) - R3) >= 0.5 at memory 1,000
    num = diff(df, R1(1000), R3(1000))
    den = diff(df, ER1(1000), R3(1000))
    gap = diff(df, R1(1000), ER1(1000))
    if not (den['real'] and den['diff'] > 0):
        out.append(('e', False, f"m1000: ER(1) - R3 = {fmt(den).strip()}, no deficit to close "
                    f"(R1 - R3 = {fmt(num).strip()})"))
    else:
        ratio = num['diff'] / den['diff']
        out.append(('e', bool(ratio >= 0.5),
                    f"m1000: R1 - R3 = {fmt(num).strip()}, ER(1) - R3 = {fmt(den).strip()}, "
                    f"fraction closed {ratio:.2f} ({'>=' if ratio >= 0.5 else '<'} 0.5); "
                    f"R1 - ER(1) = {fmt(gap).strip()}"))
    return out


# --------------------------------------------------------------------------
def report(df):
    L = []
    w_ = L.append
    w_("# T4: does PDCL's recency skew of the duals cause its long-stream deficit?")
    w_("")
    w_("Recomputed from the raw runs by `domainbed/scripts/t4_analysis.py`. Stream")
    w_("`seed:random:16`, 1,000 steps per task, ten seeds, memory 200 and 1,000.")
    w_(f"c_200 = {C[200]}, c_1000 = {C[1000]}. **Every `±` in this file is two standard")
    w_("errors** (of the mean, or of the paired difference); `*` marks a difference beyond")
    w_("two standard errors.")
    w_("")
    w_(f"Runs read: {len(df)}.")
    w_("")

    cols = ('final_acc', 'forgetting', 'forget_early', 'learned_acc')
    w_("## Per-arm means")
    w_("")
    w_("| memory | arm | final accuracy | forgetting | forgetting, tasks 0-7 | learned accuracy |")
    w_("|---|---|---|---|---|---|")
    w_("| - | fine-tuning | " + " | ".join(fmtm(mean_se(df, FT, c)) for c in cols) + " |")
    for M in MEMS:
        for a, label in arms(M):
            w_(f"| {M} | {label} | " + " | ".join(fmtm(mean_se(df, a, c)) for c in cols) + " |")
    w_("")

    w_("## Paired differences (paired by seed)")
    w_("")
    w_("| memory | difference | final accuracy | forgetting | forgetting, tasks 0-7 |")
    w_("|---|---|---|---|---|")
    for M in MEMS:
        lab = dict(arms(M))
        for a, label in arms(M):
            w_(f"| {M} | {label} - fine-tuning | " + " | ".join(
                fmt(diff(df, a, FT, c)) for c in cols[:3]) + " |")
        for a, label in arms(M)[1:]:
            w_(f"| {M} | {label} - ER(1) | " + " | ".join(
                fmt(diff(df, a, ER1(M), c)) for c in cols[:3]) + " |")
        for a, b in [(R1(M), R0(M)), (R1(M), R3(M)), (R2(M), R3(M)), (R3a(M), R3(M)),
                     (R0(M), R3(M))]:
            w_(f"| {M} | {lab[a]} - {lab[b]} | " + " | ".join(
                fmt(diff(df, a, b, c)) for c in cols[:3]) + " |")
    w_("")

    w_("## Final duals per task (mean over seeds, last step)")
    w_("")
    w_("| memory | arm | " + " | ".join(str(k) for k in range(15)) + " | tasks 0-7 |")
    w_("|---|---|" + "---|" * 16)
    for M in MEMS:
        for a, label in [(R1(M), 'R1 frozen'), (R2(M), 'R2 warm'), (R3(M), 'R3 PDCL'),
                         (R3a(M), 'R3a alpha 0')]:
            r = df[df['arm'] == a]
            if r.empty:
                continue
            w_(f"| {M} | {label} | " + " | ".join(f"{r[f'dual_{k}'].mean():.4f}" for k in range(15))
               + f" | {fmtm(mean_se(df, a, 'dual_early'), 4)} |")
    w_("")

    w_("## Forgetting per task (mean over seeds)")
    w_("")
    w_("| memory | arm | " + " | ".join(str(k) for k in range(15)) + " |")
    w_("|---|---|" + "---|" * 15)
    r = df[df['arm'] == FT]
    w_("| - | fine-tuning | " + " | ".join(f"{r[f'forget_{k}'].mean():.1f}" for k in range(15)) + " |")
    for M in MEMS:
        for a, label in arms(M):
            r = df[df['arm'] == a]
            if r.empty:
                continue
            w_(f"| {M} | {label} | " + " | ".join(f"{r[f'forget_{k}'].mean():.1f}" for k in range(15)) + " |")
    w_("")

    w_("## Duals, constraint levels, buffers and the replay losses")
    w_("")
    w_("Last step, averaged over the earlier tasks.")
    w_("")
    w_("| memory | arm | dual | epsilon | loss on stored | replay loss | validation loss |"
       " stored - validation | largest dual's share | stored per task | distinct stored |")
    w_("|---|---|---|---|---|---|---|---|---|---|---|")
    for M in MEMS:
        for a, label in arms(M):
            r = df[df['arm'] == a]
            if r.empty:
                continue
            m = lambda c, p=3: f"{r[c].mean():.{p}f}" if c in r and r[c].notna().any() else 'n/a'
            w_(f"| {M} | {label} | {m('dual_mean', 4)} | {m('eps_mean')} | {m('mem_loss_mean')} | "
               f"{m('replay_loss_mean')} | {m('val_loss_mean')} | {m('mem_loss_minus_val_loss')} | "
               f"{m('dual_max_share') if a.startswith('PDCL') else '-'} | {m('buf_mean', 1)} | "
               f"{m('buf_unique_mean', 1)} |")
    w_("")

    w_("## The registered predictions")
    w_("")
    for key, held, text in predictions(df):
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
