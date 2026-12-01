"""A3: a stronger model on the same data. Recomputes every number of findings/findings_a3.md.

    python -m domainbed.scripts.a3_analysis [outputs/a3]

Reads the raw runs (results/runs_a3.tar.xz unpacks to outputs/a3) and writes

    results/a3_search_curves.csv   search: validation accuracy and loss per checkpoint
    results/a3_search_runs.csv     leave-one-round-out and final-length joint runs
    results/a3_check_runs.csv      trainer check (SeqCNN in train_a3.py)
    results/a3_runs.csv            the continual runs with the chosen model
    results/a3_tables.md           all tables

Layout of outputs/a3:
    search/<model>/ERM__lr<lr>/env-1_seed<s>     joint ERM, whole stream 'rounds', seeds 0-4
    loo/<model>/ERM__lr<lr>/env<e>_seed<s>       joint ERM, round e held out
    final/<model>/ERM__lr<lr>/env-1_seed<s>      joint ERM at the selected length, seeds 0-9
    check/rounds/<method>/env-1_seed<s>          SeqCNN, the E1 cell 'rounds'
    main/<stream>/<method>/env-1_seed<s>         chosen model, four methods, three streams

Selection rule (fixed before any run): per model, the learning rate and the
checkpoint step S with the highest validation accuracy (mean over the four
rounds, mean over seeds 0-4) of joint ERM on the whole stream; the per-task
length of the continual runs is S / 4, as in E1 where joint training gets as
many steps as the sequential methods in total. Leave-one-round-out runs use
the selected learning rate and the checkpoint of lowest validation loss.
All accuracies in percent; differences are paired by seed; a difference is
called real when it is beyond two standard errors.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from domainbed.scripts import stream_analysis as sa

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / 'results'
MODELS = {'esm_mlp': 'Frozen ESM-2 650M, mean-pooled, MLP head',
          'esm_conv': 'Frozen ESM-2 650M, per residue, SeqCNN head',
          'esm_ft': 'Fine-tuned ESM-2 8M'}
CANDIDATE = {'esm_mlp': 1, 'esm_conv': 1, 'esm_ft': 2}
METHODS = {'ERM': 'Joint', 'Finetune': 'Fine-tuning', 'ER': 'Replay (ER)', 'PDCL_RS': 'PDCL'}
STREAMS = ('rounds', 'aglen', 'target')
SEQCNN_LOO = 66.5            # findings/findings.md (benchmark protocol, ten seeds)
SEQCNN_FORGET = 3.8          # findings/findings_e1.md, fine-tuning on 'rounds'
TARGET_LOO, TARGET_FINAL, PRED_FORGET = 70.0, 75.0, 6.0


def pm(x, digits=2):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return 'n/a'
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float('nan')
    return f"{x.mean():.{digits}f} ± {se:.{digits}f}"


def diff(a, b, digits=2):
    """Paired difference a - b of two series indexed by seed: text, mean, se."""
    d = (a - b).dropna()
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    text = f"{m:+.{digits}f} ± {se:.{digits}f}"
    return (f"**{text}**" if abs(m) > 2 * se else text), m, se


def md(df):
    cols = [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for row in df.itertuples(index=False):
        lines.append('| ' + ' | '.join('' if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + ' |')
    return '\n'.join(lines)


def read(root, sub):
    """(per-run table, per-checkpoint table) of the runs under root/sub."""
    rows, curves = [], []
    for done in sorted((Path(root) / sub).rglob('done')):
        d = done.parent
        recs = [json.loads(l) for l in open(d / 'results.jsonl')]
        row = {'group': d.parent.parent.name, 'method': d.parent.name} | sa.run_row(recs)
        last = recs[-1]
        row['lr'] = last['hparams']['lr' if row['method'].startswith('ERM') else 'primal_lr']
        row['model'] = last['args'].get('model', 'seqcnn')
        row['step_time'] = float(np.mean([r['step_time'] for r in recs[1:]]))
        n = row['n_tasks']
        for k in range(n - 1):
            for key in ('mem_loss', 'val_loss', 'mem_acc'):
                if f'{key}_{k}' in last:
                    row[f'{key}_{k}'] = last[f'{key}_{k}']
        rows.append(row)
        for r in recs:
            c = {'group': row['group'], 'method': row['method'], 'seed': row['seed'], 'env': row['env'],
                 'step': r['step'], 'val_acc': 100 * r['agg_val_acc'], 'val_loss': r['agg_val_loss']}
            for k in range(n - 1):
                for key in ('dual', 'mem_loss', 'val_loss', 'eps'):
                    if f'{key}_{k}' in r:
                        c[f'{key}_{k}'] = r[f'{key}_{k}']
            curves.append(c)
    return pd.DataFrame(rows), pd.DataFrame(curves)


# --------------------------------------------------------------------------
def search_tables(root, out):
    """Selection of learning rate and length per model; returns {model: (method dir, lr, S)}."""
    runs, curves = read(root, 'search')
    if runs.empty:
        return {}
    curves = curves.rename(columns={'group': 'model'})
    curves.to_csv(RESULTS / 'a3_search_curves.csv', index=False)
    chosen, rows = {}, []
    for model, g in curves.groupby('model'):
        mean = g.groupby(['method', 'step'])['val_acc'].mean()
        best_method, best_step = mean.idxmax()
        chosen[model] = (best_method, float(best_method.split('lr')[1]), int(best_step))
        for method, h in g.groupby('method'):
            by_step = h.groupby('step')['val_acc'].mean()
            loss = h.groupby('step')['val_loss'].mean()
            s = int(by_step.idxmax())
            last = int(h['step'].max())
            rows.append({
                'Model': MODELS[model], 'Learning rate': method.split('lr')[1], 'Seeds': h['seed'].nunique(),
                'Peak step S': s, 'Per-task length S/4': s // 4,
                'Validation accuracy at S': pm(h[h['step'] == s]['val_acc']),
                f'At the last step': pm(h[h['step'] == last]['val_acc']),
                'Step of lowest validation loss': int(loss.idxmin()),
                'Selected': 'yes' if (method, s) == (best_method, best_step) else ''})
    out.append("## 1. Search (joint ERM only, whole stream `rounds`, seeds 0–4)\n")
    out.append("Validation accuracy = mean over the four rounds of the accuracy on the 20% validation "
               "split, as `final_acc`. Checkpoints every 200 steps; frozen heads up to 8,000 steps, "
               "the fine-tuned model up to 4,000. The peak step is read off the same five seeds, so "
               "'accuracy at S' is optimistic; the ten-seed runs at the selected length are in section 2.\n")
    out.append(md(pd.DataFrame(rows)) + "\n")
    # the curve of the selected learning rate, thinned
    rows = []
    for model, (method, lr, s) in chosen.items():
        g = curves[(curves['model'] == model) & (curves['method'] == method)]
        by = g.groupby('step')['val_acc']
        mean, sem = by.mean(), by.sem()
        steps = [x for x in mean.index if x % 400 == 0 or x == s or x == mean.index[-1]]
        for x in steps:
            rows.append({'Model': MODELS[model], 'Step': x, 'Validation accuracy': f"{mean[x]:.2f} ± {sem[x]:.2f}"})
    wide = pd.DataFrame(rows).pivot(index='Step', columns='Model', values='Validation accuracy').fillna('')
    out.append("Curve of the selected learning rate (mean ± s.e. over seeds 0–4):\n")
    out.append(md(wide.reset_index()) + "\n")
    return chosen


def target_tables(root, chosen, out):
    """Target check: leave-one-round-out test accuracy and whole-stream final accuracy."""
    frames = [read(root, sub)[0] for sub in ('loo', 'final')]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return {}
    runs = pd.concat(frames, ignore_index=True)
    runs.to_csv(RESULTS / 'a3_search_runs.csv', index=False)
    if 'test_acc' not in runs:
        runs['test_acc'] = np.nan
    e1 = pd.read_csv(RESULTS / 'e1_runs_main.csv')
    cnn_final = e1[(e1['group'] == 'rounds') & (e1['method'] == 'ERM')]['final_acc']
    rows = [{'Model': 'SeqCNN (benchmark)', 'Candidate': '', 'Learning rate': '5e-05',
             'Leave-one-round-out test accuracy': f"{SEQCNN_LOO} (findings/findings.md)", 'Rounds held out 0 / 1 / 2 / 3': '',
             'Whole-stream final accuracy, `rounds`': pm(cnn_final), 'Joint steps': 4000,
             'Target reached': 'reference'}]
    summary = {}
    for model in MODELS:
        g = runs[runs['group'] == model]
        if g.empty:
            continue
        loo, fin = g[g['env'] >= 0], g[g['env'] < 0]
        loo = loo[loo.groupby('seed')['env'].transform('nunique') == 4]     # seeds with all four rounds
        loo_seed = loo.groupby('seed')['test_acc'].mean()
        per_env = ' / '.join(f"{v:.1f}" for v in loo.groupby('env')['test_acc'].mean())
        m_loo = loo_seed.mean() if len(loo_seed) else float('nan')
        m_fin = fin['final_acc'].mean() if len(fin) else float('nan')
        reached = (m_loo >= TARGET_LOO) or (m_fin >= TARGET_FINAL)
        summary[model] = {'loo': m_loo, 'final': m_fin, 'reached': reached,
                          'loo_text': pm(loo_seed), 'final_text': pm(fin['final_acc']),
                          'n_loo': len(loo_seed), 'n_final': len(fin)}
        rows.append({'Model': MODELS[model], 'Candidate': CANDIDATE[model],
                     'Learning rate': f"{chosen[model][1]:g}" if model in chosen else '',
                     'Leave-one-round-out test accuracy': f"{pm(loo_seed)} (n={len(loo_seed)})",
                     'Rounds held out 0 / 1 / 2 / 3': per_env,
                     'Whole-stream final accuracy, `rounds`': f"{pm(fin['final_acc'])} (n={len(fin)})",
                     'Joint steps': int(fin['steps'].iloc[0]) if len(fin) else '',
                     'Target reached': 'yes' if reached else 'no'})
    out.append("## 2. Target check\n")
    out.append(f"Target: joint ERM at least {TARGET_LOO:.0f}% leave-one-round-out test accuracy (checkpoint "
               f"of lowest validation loss), or at least {TARGET_FINAL:.0f}% whole-stream final accuracy on "
               "`rounds`. Leave-one-round-out: mean over the four held-out rounds per seed, then mean ± s.e. "
               "over seeds. Final accuracy: validation accuracy at the last step of a joint run of the "
               "selected length, mean over rounds.\n")
    out.append(md(pd.DataFrame(rows)) + "\n")
    return summary


def check_tables(root, out):
    runs, _ = read(root, 'check')
    if runs.empty:
        return
    runs.to_csv(RESULTS / 'a3_check_runs.csv', index=False)
    e1 = pd.read_csv(RESULTS / 'e1_runs_main.csv')
    e1 = e1[e1['group'] == 'rounds']
    rows = []
    for method, name in METHODS.items():
        a = runs[runs['method'] == method].set_index('seed')
        b = e1[e1['method'] == method].set_index('seed')
        if a.empty:
            continue
        row = {'Method': name, 'Seeds': len(a)}
        for key, label in (('final_acc', 'Final accuracy'), ('forgetting', 'Forgetting')):
            if method == 'ERM' and key == 'forgetting':
                row.update({f'{label}: train_a3': '', f'{label}: train_batched': '', f'{label}: difference': ''})
                continue
            row[f'{label}: train_a3'] = pm(a[key])
            row[f'{label}: train_batched'] = pm(b[key])
            row[f'{label}: difference'] = diff(a[key], b[key])[0]
        rows.append(row)
    out.append("## 6. Trainer check: the SeqCNN in `train_a3.py` against `train_batched.py`\n")
    out.append("Cell: `rounds`, 1,000 steps per task, memory 200, seeds 0–9 (E1's cell, "
               "`results/e1_runs_main.csv`). Same splits, initial weights and minibatch stream; the "
               "replay draws and floating-point arithmetic differ. Differences are paired by seed.\n")
    out.append(md(pd.DataFrame(rows)) + "\n")
    rows = []
    for method in ('ER', 'PDCL_RS'):
        a = runs[runs['method'] == method].set_index('seed')
        b = e1[e1['method'] == method].set_index('seed')
        if a.empty:
            continue
        for k in range(3):
            rows.append({'Method': METHODS[method], 'Task': k,
                         'ε: train_a3': pm(a[f'eps_{k}'], 3), 'ε: train_batched': pm(b[f'eps_{k}'], 3),
                         'Stored: train_a3': pm(a[f'buf_{k}'], 1), 'Stored: train_batched': pm(b[f'buf_{k}'], 1),
                         'Mean dual: train_a3': pm(a[f'dual_mean_{k}'], 3),
                         'Mean dual: train_batched': pm(b[f'dual_mean_{k}'], 3)})
    if rows:
        out.append(md(pd.DataFrame(rows)) + "\n")


def main_tables(root, out, model_name):
    runs, curves = read(root, 'main')
    if runs.empty:
        return None
    runs.to_csv(RESULTS / 'a3_runs.csv', index=False)
    e1 = pd.read_csv(RESULTS / 'e1_runs_main.csv')
    L = int(runs['steps'].iloc[0]) // 4
    out.append(f"## 3. Continual runs with the chosen model ({model_name})\n")
    out.append(f"{L} steps per task ({4 * L} joint steps), memory 200, whole stream, "
               f"seeds 0–{runs['seed'].max()}; mean ± s.e. over seeds. SeqCNN columns: E1 "
               "(`results/e1_runs_main.csv`, 1,000 steps per task).\n")
    rows = []
    for stream in STREAMS:
        for method, name in METHODS.items():
            g = runs[(runs['group'] == stream) & (runs['method'] == method)]
            c = e1[(e1['group'] == stream) & (e1['method'] == method)]
            if g.empty:
                continue
            seq = method != 'ERM'
            rows.append({'Stream': stream, 'Method': name, 'Seeds': len(g),
                         'Final accuracy': pm(g['final_acc']),
                         'Forgetting': pm(g['forgetting']) if seq else '',
                         'Learned accuracy': pm(g['learned_acc']) if seq else '',
                         'SeqCNN final accuracy': pm(c['final_acc']),
                         'SeqCNN forgetting': pm(c['forgetting']) if seq else ''})
    out.append(md(pd.DataFrame(rows)) + "\n")

    out.append("### Paired differences in final accuracy (points; **bold** = beyond two standard errors)\n")
    pairs = (('ER', 'Finetune'), ('PDCL_RS', 'Finetune'), ('PDCL_RS', 'ER'), ('ERM', 'Finetune'))
    rows, stats = [], {}
    for stream in STREAMS:
        g = runs[runs['group'] == stream]
        c = e1[e1['group'] == stream]
        if g.empty:
            continue
        row, ref = {'Stream': stream}, {'Stream': stream + ' (SeqCNN, E1)'}
        for a, b in pairs:
            wide = g.pivot(index='seed', columns='method', values='final_acc')
            if a in wide and b in wide:
                text, m, se = diff(wide[a], wide[b])
                row[f'{METHODS[a]} − {METHODS[b]}'] = text
                stats[stream, a, b] = (m, se)
            wide = c.pivot(index='seed', columns='method', values='final_acc')
            ref[f'{METHODS[a]} − {METHODS[b]}'] = diff(wide[a], wide[b])[0]
        rows += [row, ref]
    out.append(md(pd.DataFrame(rows).fillna('')) + "\n")

    out.append("### Paired differences in forgetting (points; negative = forgets less)\n")
    rows = []
    for stream in STREAMS:
        g = runs[runs['group'] == stream]
        wide = g.pivot(index='seed', columns='method', values='forgetting')
        row = {'Stream': stream}
        for a, b in pairs[:3]:
            if a in wide and b in wide:
                row[f'{METHODS[a]} − {METHODS[b]}'] = diff(wide[a], wide[b])[0]
        rows.append(row)
    out.append(md(pd.DataFrame(rows).fillna('')) + "\n")

    out.append("### Per-task final accuracy and forgetting\n")
    rows = []
    for stream in STREAMS:
        for method, name in METHODS.items():
            g = runs[(runs['group'] == stream) & (runs['method'] == method)]
            if g.empty:
                continue
            row = {'Stream': stream, 'Method': name}
            for k in range(4):
                row[f'Accuracy task {k}'] = pm(g[f'acc_{k}'], 1)
            for k in range(3):
                row[f'Forgetting task {k}'] = pm(g[f'forget_{k}'], 1) if method != 'ERM' else ''
            rows.append(row)
    out.append(md(pd.DataFrame(rows)) + "\n")

    out.append("## 4. Dual variables (PDCL)\n")
    out.append("Final = at the last step; mean = over the checkpoints after the task's own phase. "
               "ER's fixed weight is 1. ε_k = 1.1 × the training loss at the end of task k's phase.\n")
    rows = []
    for stream in STREAMS:
        g = runs[(runs['group'] == stream) & (runs['method'] == 'PDCL_RS')]
        c = e1[(e1['group'] == stream) & (e1['method'] == 'PDCL_RS')]
        if g.empty:
            continue
        cu = curves[(curves['group'] == stream) & (curves['method'] == 'PDCL_RS')]
        for k in range(3):
            peak = cu.groupby('seed')[f'dual_{k}'].max()
            rows.append({'Stream': stream, 'Task': k, 'Mean dual': pm(g[f'dual_mean_{k}'], 3),
                         'Final dual': pm(g[f'dual_{k}'], 3), 'Largest dual at a checkpoint': pm(peak, 3),
                         'ε': pm(g[f'eps_{k}'], 3), 'Stored examples': pm(g[f'buf_{k}'], 1),
                         'SeqCNN mean dual': pm(c[f'dual_mean_{k}'], 3), 'SeqCNN ε': pm(c[f'eps_{k}'], 3)})
    out.append(md(pd.DataFrame(rows)) + "\n")

    out.append("## 5. Loss on the stored examples against validation loss (last step)\n")
    out.append("Per earlier task: mean cross-entropy on the examples the run stores and replays, the "
               "validation loss of the same task, and the constraint level ε. A constraint is met when "
               "the stored-example loss is at or below ε.\n")
    rows = []
    for stream in STREAMS:
        for method in ('ER', 'PDCL_RS'):
            g = runs[(runs['group'] == stream) & (runs['method'] == method)]
            ft = runs[(runs['group'] == stream) & (runs['method'] == 'Finetune')]
            if g.empty:
                continue
            for k in range(3):
                rows.append({'Stream': stream, 'Method': METHODS[method], 'Task': k,
                             'Stored-example loss': pm(g[f'mem_loss_{k}'], 3),
                             'Validation loss': pm(g[f'val_loss_{k}'], 3),
                             'Gap (validation − stored)': pm(g[f'val_loss_{k}'] - g[f'mem_loss_{k}'], 3),
                             'ε': pm(g[f'eps_{k}'], 3),
                             'Stored accuracy': pm(100 * g[f'mem_acc_{k}'], 1),
                             'Fine-tuning validation loss': pm(ft[f'val_loss_{k}'], 3)})
    out.append(md(pd.DataFrame(rows)) + "\n")

    # registered prediction
    ft = runs[(runs['group'] == 'rounds') & (runs['method'] == 'Finetune')]['forgetting']
    out.append("## 7. Registered prediction\n")
    f_mean, f_se = ft.mean(), ft.std(ddof=1) / np.sqrt(len(ft))
    lines = [f"- Fine-tuning forgets less than {PRED_FORGET:.0f} points on `rounds`: measured "
             f"{f_mean:.2f} ± {f_se:.2f} (SeqCNN {SEQCNN_FORGET}) — "
             f"**{'held' if f_mean < PRED_FORGET else 'failed'}**."]
    for a in ('ER', 'PDCL_RS'):
        if ('rounds', a, 'Finetune') in stats:
            m, se = stats['rounds', a, 'Finetune']
            lines.append(f"- {METHODS[a]} within two standard errors of fine-tuning on `rounds`: "
                         f"{m:+.2f} ± {se:.2f} — **{'held' if abs(m) <= 2 * se else 'failed'}**.")
    out.append('\n'.join(lines) + "\n")
    return runs


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else REPO_ROOT / 'outputs' / 'a3')
    out = ["# A3 tables (written by domainbed/scripts/a3_analysis.py)\n"]
    chosen = search_tables(root, out)
    summary = target_tables(root, chosen, out)
    for model, (method, lr, s) in chosen.items():
        print(f"selected {model}: lr {lr:g}, peak step {s}, per-task length {s // 4}", summary.get(model, ''))
    name = ''
    main_dir = root / 'main'
    if main_dir.exists():
        first = next(main_dir.rglob('results.jsonl'), None)
        if first is not None:
            name = MODELS[json.loads(open(first).readline())['args']['model']]
    main_tables(root, out, name)
    check_tables(root, out)
    (RESULTS / 'a3_tables.md').write_text('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    main()
