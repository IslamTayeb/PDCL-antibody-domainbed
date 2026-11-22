"""V4: reference trainer (train.py) against the batched trainer, from raw runs.

    python -m domainbed.scripts.v4_analysis [results/runs_v4.tar.xz] [results/runs_scope.tar.xz]

Reads results.jsonl of every run straight from the two archives (reference runs
under v4/<group>/<method>/env-1_seed<s>, batched runs under e1/...), computes
final accuracy with stream_analysis.run_row, and writes results/v4_runs.csv and
results/v4_tables.md. Differences are paired by seed; SE = sd / sqrt(n).
"""
import json
import sys
import tarfile

import numpy as np
import pandas as pd

from domainbed.scripts.stream_analysis import run_row

GROUPS, METHODS, SEEDS = ('aglen', 'skew0.9'), ('Finetune', 'ER', 'PDCL_RS'), range(5)
# (group, a, b, registered class of a - b)
HEADLINES = [('aglen', 'ER', 'Finetune', 'negative'), ('aglen', 'PDCL_RS', 'Finetune', 'null'),
             ('skew0.9', 'ER', 'Finetune', 'positive'), ('skew0.9', 'PDCL_RS', 'Finetune', 'positive'),
             ('skew0.9', 'ER', 'PDCL_RS', 'positive')]


def load(archive, prefix, trainer, groups=GROUPS, methods=METHODS, seeds=SEEDS, curves=None):
    GROUPS, METHODS, SEEDS = groups, methods, seeds
    rows = []
    with tarfile.open(archive) as tar:
        for m in tar:
            parts = m.name.split('/')
            if len(parts) != 5 or parts[0] != prefix or parts[4] != 'results.jsonl':
                continue
            _, group, method, run, _ = parts
            seed = int(run.split('seed')[1])
            if group in GROUPS and method in METHODS and seed in SEEDS and run.startswith('env-1_'):
                recs = [json.loads(l) for l in tar.extractfile(m).read().decode().splitlines()]
                row = run_row(recs)
                if curves is not None:
                    curves[trainer, group, method, seed] = recs
                assert row['steps'] == 4000 and row['n_tasks'] == 4 and row['seed'] == seed, m.name
                assert recs[-1]['hparams']['buffer_size'] == 200, m.name
                rows.append({'trainer': trainer, 'group': group, 'method': method} | row)
    return rows


def mean_se(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x)), len(x)


def sig_class(d, se):
    return 'null' if abs(d) <= 2 * se else ('positive' if d > 0 else 'negative')


def main(ref_archive='results/runs_v4.tar.xz', batched_archive='results/runs_scope.tar.xz'):
    curves = {}
    df = pd.DataFrame(load(ref_archive, 'v4', 'reference', curves=curves)
                      + load(batched_archive, 'e1', 'batched', curves=curves))
    assert len(df) == 60, len(df)
    df = df.sort_values(['trainer', 'group', 'method', 'seed'])
    df.to_csv('results/v4_runs.csv', index=False)
    wide = df.pivot_table(index=['group', 'method', 'seed'], columns='trainer', values='final_acc')
    fmt = lambda m, s: f"{m:.2f} ± {s:.2f}"

    out = ["# V4 tables (written by domainbed/scripts/v4_analysis.py)", "",
           "Final accuracy (%), seeds 0–4, mean ± SE. Difference = reference − batched, paired by seed.", "",
           "| stream | method | reference | batched | paired difference | within 2 SE | below 0.5 | agrees |",
           "|---|---|---|---|---|---|---|---|"]
    all_cells = True
    for g in GROUPS:
        for meth in METHODS:
            w = wide.loc[g, meth]
            d, se, n = mean_se(w['reference'] - w['batched'])
            assert n == 5
            in2, small = abs(d) <= 2 * se, abs(d) < 0.5
            all_cells &= bool(in2 or small)
            out.append(f"| {g} | {meth} | {fmt(*mean_se(w['reference'])[:2])} | {fmt(*mean_se(w['batched'])[:2])} "
                       f"| {d:+.2f} ± {se:.2f} | {'yes' if in2 else 'no'} | {'yes' if small else 'no'} "
                       f"| {'yes' if in2 or small else 'NO'} |")

    out += ["", "Headline differences (paired by seed, mean ± SE; class = sign if beyond 2 SE, else null).", "",
            "| stream | difference | registered | reference | class | batched (same 5 seeds) | class | same class | reference matches registered |",
            "|---|---|---|---|---|---|---|---|---|"]
    all_head, all_reg = True, True
    for g, a, b, reg in HEADLINES:
        res = {}
        for tr in ('reference', 'batched'):
            d, se, _ = mean_se(wide.loc[g, a][tr] - wide.loc[g, b][tr])
            res[tr] = (d, se, sig_class(d, se))
        same = res['reference'][2] == res['batched'][2]
        all_head &= same
        all_reg &= res['reference'][2] == reg
        out.append(f"| {g} | {a} − {b} | {reg} | {res['reference'][0]:+.2f} ± {res['reference'][1]:.2f} "
                   f"| {res['reference'][2]} | {res['batched'][0]:+.2f} ± {res['batched'][1]:.2f} "
                   f"| {res['batched'][2]} | {'yes' if same else 'NO'} "
                   f"| {'yes' if res['reference'][2] == reg else 'NO'} |")

    out += ["", "Per-seed final accuracy (%).", "", "| stream | method | trainer | " +
            " | ".join(f"seed {s}" for s in SEEDS) + " |", "|---|---|---|" + "---|" * len(SEEDS)]
    for g in GROUPS:
        for meth in METHODS:
            for tr in ('reference', 'batched'):
                out.append(f"| {g} | {meth} | {tr} | " +
                           " | ".join(f"{v:.2f}" for v in wide.loc[g, meth][tr].values) + " |")
    out += ["", f"All six cells agree: {all_cells}. Headline classes equal under both trainers: {all_head}. "
            f"Reference classes equal the registered ones: {all_reg}.", ""]

    # ---- diagnostics (not part of the registered criteria) -----------------
    out += ["## Diagnostics (not part of the registered criteria)", "",
            "Trainer effect on each headline difference: (a − b under reference) − (a − b under batched), "
            "paired by seed.", "", "| stream | difference | reference − batched | beyond 2 SE |", "|---|---|---|---|"]
    for g, a, b, _ in HEADLINES:
        d, se, _ = mean_se((wide.loc[g, a]['reference'] - wide.loc[g, b]['reference'])
                           - (wide.loc[g, a]['batched'] - wide.loc[g, b]['batched']))
        out.append(f"| {g} | {a} − {b} | {d:+.2f} ± {se:.2f} | {'yes' if abs(d) > 2 * se else 'no'} |")
    d = (wide['reference'] - wide['batched']).values
    out += ["", f"All 30 pairs pooled: reference − batched = {d.mean():+.2f} ± {d.std(ddof=1) / np.sqrt(len(d)):.2f}; "
            f"SD of the difference of one pair of runs = {d.std(ddof=1):.2f} points.", "",
            "Largest gap between the two trainers over the five seeds at a checkpoint: accuracy over the "
            "eight train/validation parts (points) / mean validation loss.", "",
            "| stream | method | step 0 | step 250 | step 500 | step 1000 | step 2000 | step 3999 |",
            "|---|---|---|---|---|---|---|---|"]
    for g in GROUPS:
        for meth in METHODS:
            cells = []
            for i in (0, 1, 2, 4, 8, 16):
                acc, loss = 0.0, 0.0
                for s in SEEDS:
                    a, b = curves['reference', g, meth, s][i], curves['batched', g, meth, s][i]
                    assert a['step'] == b['step']
                    acc = max([acc] + [100 * abs(a[k] - b[k]) for k in a if k.endswith(('_in_acc', '_out_acc'))])
                    loss = max(loss, abs(a['agg_val_loss'] - b['agg_val_loss']))
                cells.append(f"{acc:.2f} / {loss:.4f}")
            out.append(f"| {g} | {meth} | " + " | ".join(cells) + " |")

    # Follow-up, not registered: seeds 5-9 of the one difference that changed class.
    sel = dict(groups=('aglen',), methods=('Finetune', 'PDCL_RS'))
    more = pd.DataFrame(load(ref_archive, 'v4x', 'reference', seeds=range(5, 10), **sel)
                        + load(batched_archive, 'e1', 'batched', seeds=range(5, 10), **sel))
    if len(more):
        assert len(more) == 20, len(more)
        both = pd.concat([df[(df['group'] == 'aglen') & df['method'].isin(sel['methods'])], more])
        both.sort_values(['trainer', 'method', 'seed']).to_csv('results/v4_followup_runs.csv', index=False)
        w = both.pivot_table(index='seed', columns=['trainer', 'method'], values='final_acc')
        out += ["", "Follow-up (not registered): PDCL_RS − Finetune on aglen with five more seeds.", "",
                "| seeds | reference | class | batched | class | reference − batched |", "|---|---|---|---|---|---|"]
        for name, idx in (('0–4', range(5)), ('5–9', range(5, 10)), ('0–9', range(10))):
            r = (w['reference']['PDCL_RS'] - w['reference']['Finetune']).loc[list(idx)]
            b = (w['batched']['PDCL_RS'] - w['batched']['Finetune']).loc[list(idx)]
            (rd, rs, _), (bd, bs, _), (dd, ds, _) = mean_se(r), mean_se(b), mean_se(r - b)
            out.append(f"| {name} | {rd:+.2f} ± {rs:.2f} | {sig_class(rd, rs)} | {bd:+.2f} ± {bs:.2f} "
                       f"| {sig_class(bd, bs)} | {dd:+.2f} ± {ds:.2f} |")
        out.append("")
    text = "\n".join(out)
    open('results/v4_tables.md', 'w').write(text)
    print(text)


if __name__ == '__main__':
    main(*sys.argv[1:])
