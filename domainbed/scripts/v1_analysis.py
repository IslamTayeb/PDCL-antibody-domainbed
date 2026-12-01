"""Every number of findings/findings_v1.md, recomputed from the raw runs.

    python -m domainbed.scripts.v1_analysis outputs/v1 results/v1_runs.csv results/v1_tables.md

Runs are <root>/<arm>/<method>/env-1_seed<s>/results.jsonl, written by
train_batched.py with stream 'seqmnist' (spec: results/v1_sweeps.json). The
trainer evaluates after the last step of every task, so:

    final_acc    test accuracy after the last step, averaged over the five tasks
    forgetting   for each task but the last: its best accuracy at the end of a
                 phase (its own or a later one, before the last) minus its final
                 accuracy; averaged (the paper's Figure 6)
    learned_acc  accuracy of each task at the end of its own phase, averaged
    dual_k       dual variable of task k: mean over the checkpoints after its
                 phase (dual_mean_k), largest (dual_max_k) and last (dual_last_k)
    mem_loss_k   loss on the stored examples of task k, mean over the same
                 checkpoints; viol_k is the share of them with mem_loss_k > epsilon
    replay_loss_k  loss on the replayed batches of task k (what the dual update
                 sees), averaged over the steps after its phase
    val_loss_k   test loss of task k, mean over the same checkpoints
All accuracies are in percent. Differences are paired by seed; 'real' means
beyond two standard errors.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = {'PDCL': 57.8, 'PDCL0': 52.8, 'ER Reservoir': 48.8, 'ER Ring': 46.2, 'A-GEM': 24.3}
METHODS = ('Finetune', 'ER', 'PDCL_RS')


def run_row(recs):
    last, T = recs[-1], 5
    steps = np.array([r['step'] for r in recs])
    phase = (steps[-1] + 1) // T
    acc = 100 * np.array([[r[f'env{e}_out_acc'] for e in range(T)] for r in recs])   # [ckpt, task]
    end = [int(np.flatnonzero(steps == (p + 1) * phase - 1)[0]) for p in range(T)]
    forget = [acc[end[k:T - 1], k].max() - acc[-1, k] for k in range(T - 1)]
    row = {'seed': last['args']['seed'], 'steps': int(steps[-1] + 1), 'phase': int(phase),
           'final_acc': acc[-1].mean(), 'forgetting': float(np.mean(forget)),
           'learned_acc': float(np.mean([acc[end[k], k] for k in range(T)])),
           'epsilon': last['hparams']['epsilon']}
    for k in range(T):
        row[f'acc_{k}'] = acc[-1, k]
        row[f'own_acc_{k}'] = acc[end[k], k]
    for k in range(T - 1):
        after = [r for r in recs if r['step'] >= (k + 1) * phase]
        row[f'forget_{k}'] = forget[k]
        row[f'buf_{k}'] = last[f'buf_{k}']
        row[f'dual_last_{k}'] = last[f'dual_{k}']
        row[f'dual_mean_{k}'] = float(np.mean([r[f'dual_{k}'] for r in after]))
        row[f'dual_max_{k}'] = float(np.max([r[f'dual_{k}'] for r in after]))
        mem = np.array([r[f'mem_loss_{k}'] for r in after])
        if np.isfinite(mem).all():
            row[f'mem_loss_{k}'] = float(mem.mean())
            row[f'viol_{k}'] = float((mem > row['epsilon']).mean())
        row[f'val_loss_{k}'] = float(np.mean([r[f'val_loss_{k}'] for r in after]))
        # replay_loss_k is a mean over the steps since the previous checkpoint.
        gaps = np.diff(np.concatenate([[-1], steps]))
        sel = steps >= (k + 1) * phase + 1
        rl = np.array([r[f'replay_loss_{k}'] for r in recs])
        row[f'replay_loss_{k}'] = float((rl[sel] * gaps[sel]).sum() / max(gaps[sel].sum(), 1))
    return row


def table(root):
    rows = []
    for done in sorted(Path(root).rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        rows.append({'arm': d.parent.parent.name, 'method': d.parent.name} | run_row(recs))
    return pd.DataFrame(rows)


def mean_se(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def fmt(x, digits=1):
    m, s = mean_se(x)
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def report(df):
    out = []
    for arm, g in df.groupby('arm'):
        wide = {m: g[g.method == m].set_index('seed').sort_index() for m in METHODS}
        n = len(wide['ER'])
        out += [f"## Arm {arm} (batch {arm[1:]}, {int(g.steps.iloc[0])} steps, "
                f"{int(g.phase.iloc[0])} per task, {n} seeds)", "",
                "| Method | Final accuracy | Forgetting | Accuracy at end of own task |"
                + "".join(f" Task {k} final |" for k in range(5)),
                "|---|---|---|---|" + "---|" * 5]
        for m in METHODS:
            w = wide[m]
            out.append(f"| {m} | {fmt(w.final_acc)} | {fmt(w.forgetting)} | {fmt(w.learned_acc)} |"
                       + "".join(f" {fmt(w[f'acc_{k}'])} |" for k in range(5)))
        out += ["", "| Paired difference | Final accuracy | 2 SE | Reading | Forgetting |",
                "|---|---|---|---|---|"]
        diffs = {}
        for a, b in (('ER', 'Finetune'), ('PDCL_RS', 'Finetune'), ('PDCL_RS', 'ER')):
            d = wide[a].final_acc - wide[b].final_acc
            m, s = mean_se(d)
            diffs[a, b] = (m, s)
            reading = 'null' if abs(m) <= 2 * s else ('real, positive' if m > 0 else 'real, negative')
            out.append(f"| {a} − {b} | {m:+.1f} ± {s:.1f} | {2 * s:.1f} | {reading} | "
                       f"{fmt(wide[a].forgetting - wide[b].forgetting)} |")
        out += ["", "| Task k | λ_k mean after its phase | λ_k max | λ_k last | stored-example loss "
                "(PDCL_RS) | share of checkpoints above ε | replayed-batch loss (PDCL_RS) | "
                "test loss (PDCL_RS) | stored examples at the end (PDCL_RS) | stored-example loss (ER) "
                "| share above ε (ER) | test loss (ER) |", "|---|" + "---|" * 11]
        p, e = wide['PDCL_RS'], wide['ER']
        for k in range(4):
            out.append(f"| {k} | {fmt(p[f'dual_mean_{k}'], 2)} | {fmt(p[f'dual_max_{k}'], 2)} | "
                       f"{fmt(p[f'dual_last_{k}'], 2)} | {fmt(p[f'mem_loss_{k}'], 4)} | "
                       f"{fmt(p[f'viol_{k}'], 2)} | {fmt(p[f'replay_loss_{k}'], 4)} | "
                       f"{fmt(p[f'val_loss_{k}'], 2)} | {fmt(p[f'buf_{k}'], 1)} | "
                       f"{fmt(e[f'mem_loss_{k}'], 4)} | {fmt(e[f'viol_{k}'], 2)} | "
                       f"{fmt(e[f'val_loss_{k}'], 2)} |")
        ft, er, pd_ = (mean_se(wide[m].final_acc)[0] for m in METHODS)
        d_er, d_pf, d_pe = diffs['ER', 'Finetune'], diffs['PDCL_RS', 'Finetune'], diffs['PDCL_RS', 'ER']
        dual_all = np.mean([p[f'dual_mean_{k}'].mean() for k in range(4)])
        viol_all = np.mean([p[f'viol_{k}'].mean() for k in range(4)])
        crit = {
            '(i) fine-tuning between 15 and 25': 15 <= ft <= 25,
            '(ii) ER more than 20 points above fine-tuning': d_er[0] > 20,
            '(iii) PDCL_RS not more than 2 SE below ER': d_pe[0] >= -2 * d_pe[1],
            f"(iv-a) ER within 5 of {PAPER['ER Reservoir']}": abs(er - PAPER['ER Reservoir']) <= 5,
            f"(iv-b) PDCL_RS within 5 of {PAPER['PDCL']}": abs(pd_ - PAPER['PDCL']) <= 5,
            'PDCL_RS more than 5 points and 2 SE above fine-tuning': d_pf[0] > 5 and d_pf[0] > 2 * d_pf[1],
            'not: duals near zero (< 0.01) while constraints violated': not (dual_all < 0.01 and viol_all > 0.5),
        }
        out += ["", f"Fine-tuning {ft:.1f}, ER {er:.1f} (paper: ER Reservoir {PAPER['ER Reservoir']}, "
                f"ER Ring {PAPER['ER Ring']}), PDCL_RS {pd_:.1f} (paper: PDCL {PAPER['PDCL']}, "
                f"PDCL0 {PAPER['PDCL0']}). Mean λ after a task's phase {dual_all:.2f}; share of "
                f"checkpoints with stored-example loss above ε {viol_all:.2f}.", ""]
        out += [f"- {'PASS' if ok else 'FAIL'}: {name}" for name, ok in crit.items()]
        c = list(crit.values())
        if not c[5] or not c[6]:
            verdict = 'NOT REPRODUCED'
        elif all(c[:5]):
            verdict = 'REPRODUCED'
        elif c[0] and c[1]:
            verdict = 'PARTLY'
        else:
            verdict = 'OUTSIDE THE REGISTERED CASES (PDCL_RS well above fine-tuning, but (i) or (ii) fails)'
        out += ["", f"**Verdict by the registered criteria, arm {arm}: {verdict}**", ""]
    return "\n".join(out)


if __name__ == '__main__':
    df = table(sys.argv[1])
    df.to_csv(sys.argv[2], index=False)
    text = report(df)
    Path(sys.argv[3]).write_text(text + "\n")
    print(text)
