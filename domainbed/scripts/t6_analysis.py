"""T6, ranking metrics: tables from outputs/t6 (design: findings/findings.md, section 0p).

    python -m domainbed.scripts.t6_analysis [--partial]

Runs (results/t6_sweeps_gpu{0,1}.json): the paper's leave-one-round-out comparison
rerun with hparam rank_metrics on. Joint ERM, fine-tuning (Finetune), ER and PDCL
(PDCL_RS), default hparams, held-out round 0-3, seeds 0-9, at 3,000 total steps
(checkpoint every 100 steps, as outputs/b1_short) and 15,000 total steps
(checkpoint every 500, as outputs/b1): 320 runs.

At every checkpoint the trainer logs, on the held-out round (all its examples, the
rows of agg_test_acc): test_auroc and test_auprc of the binder score (logit of class
1 minus logit of class 0; binders = class 1 are the positives), test_bacc (balanced
accuracy) and test_mcc of the argmax prediction, and test_acc_rm (accuracy of the
same prediction, equal to agg_test_acc up to float rounding: checked in the smoke
test). The same on the validation splits of the training rounds, pooled (val_*).

Selection (fixed before any result): per run, the checkpoint of lowest validation
loss (agg_val_loss) among the eligible ones, with paper_assets.pick(recs, alg,
"vloss") and paper_assets.eligible: sequential methods only inside the final phase,
joint ERM all checkpoints. All metrics of a run are read at that one checkpoint.
Per seed a metric is averaged over the four held-out rounds; differences between
methods are paired by seed (10 pairs). Everything is printed as mean ± TWO standard
errors (2 SE = 2 * sd / sqrt(n)); a difference is "real" when |mean| > 2 SE, and
is otherwise a null.

How each prediction of 0p is read (fixed before reading any T6 result):
 (a) For each length L in (3000, 15000): d_L = AUROC(PDCL) - AUROC(fine-tuning),
     paired by seed. (a) holds at L if |mean d_L| <= 2 SE. (a) holds if it holds at
     both lengths; if it fails at either, the sign of the real difference is
     reported (above or below fine-tuning).
 (b) d = AUROC(ER) - AUROC(fine-tuning) at 3,000 steps: (b) holds if mean d < 0
     (point estimate, as registered). Whether d is real is reported beside it.
 (c) At 15,000 steps, AUROC(joint ERM) - AUROC(X), paired, for X in fine-tuning,
     ER, PDCL: (c) holds if all three means are > 0 (point estimates, "above").
     Whether each is real is reported beside it.
 (d) Held-out accuracy (agg_test_acc at the same selected checkpoint), the six
     pairwise differences of the four methods (PDCL-FT, ER-FT, PDCL-ER, FT-ERM,
     ER-ERM, PDCL-ERM) at both lengths: 12 differences. The paper's values are
     recomputed from outputs/b1_short and outputs/b1 of the main checkout by
     paper_assets.seed_means(root, alg, "vloss") (the paper's tables and numbers
     use exactly this). (d) holds if every difference that is real in the paper
     has the same sign in the rerun (point estimate); differences that are nulls
     in the paper have no sign to agree with and are listed but not scored. The
     strict count (sign agreement of all 12 point estimates) is reported too.
     A check of the reruns, not a claim.

Class-majority baseline: per held-out round, predict the class that is the majority
among all examples of the three training rounds; its accuracy on the held-out round,
AUROC 0.5 (constant score), AUPRC = binder rate of the held-out round, balanced
accuracy 0.5, MCC 0; averaged over the four rounds.

Writes results/t6_runs.csv (one row per run, the selected checkpoint) and
results/t6_tables.md. If outputs/t6 is absent, results/t6_runs.csv is read back.
The paper's per-seed accuracies are cached in results/t6_paper_acc.csv.
--partial: use only the finished runs (a look while training).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from domainbed.scripts import paper_assets as pa

ROOT = Path(os.environ.get("T6_ROOT", "outputs/t6"))
MAIN = Path("/home/imt11/PDCL-antibody-domainbed/outputs")       # the paper's runs
DATA = Path("/home/imt11/PDCL-antibody-domainbed/.claude/worktrees/pdcl-scope/data")
LENGTHS = (3000, 15000)
PAPER = {3000: "b1_short", 15000: "b1"}
METHODS = ("ERM", "Finetune", "ER", "PDCL_RS")
LABEL = {"ERM": "Joint ERM", "Finetune": "Fine-tuning", "ER": "ER", "PDCL_RS": "PDCL"}
METRICS = ("auroc", "auprc", "bacc", "mcc", "acc")
MLABEL = {"auroc": "AUROC", "auprc": "AUPRC", "bacc": "Balanced acc.", "mcc": "MCC", "acc": "Accuracy"}
PAIRS = (("PDCL_RS", "Finetune"), ("ER", "Finetune"), ("PDCL_RS", "ER"),
         ("Finetune", "ERM"), ("ER", "ERM"), ("PDCL_RS", "ERM"))
RUNS_CSV, PAPER_CSV = Path("results/t6_runs.csv"), Path("results/t6_paper_acc.csv")


def collect(partial):
    rows = []
    for L in LENGTHS:
        for alg in METHODS:
            for env in range(4):
                for seed in range(10):
                    d = ROOT / f"b{L}" / alg / f"env{env}_seed{seed}"
                    if not (d / "done").exists():
                        if partial:
                            continue
                        raise SystemExit(f"missing {d}")
                    recs = [json.loads(l) for l in open(d / "results.jsonl")]
                    r = pa.pick(recs, alg, "vloss")
                    row = {"length": L, "method": alg, "env": env, "seed": seed, "step": r["step"],
                           "n_checkpoints": len(recs), "agg_val_loss": r["agg_val_loss"],
                           "agg_val_acc": r["agg_val_acc"], "acc": r["agg_test_acc"]}
                    for k in ("auroc", "auprc", "bacc", "mcc", "acc_rm", "n", "pos"):
                        row[k if k != "acc_rm" else "acc_rm"] = r[f"test_{k}"]
                        row[f"val_{k}"] = r.get(f"val_{k}", np.nan)
                    row["last_auroc"] = recs[-1]["test_auroc"]
                    row["last_acc"] = recs[-1]["agg_test_acc"]
                    rows.append(row)
    return pd.DataFrame(rows)


def paper_acc():
    if PAPER_CSV.exists():
        return pd.read_csv(PAPER_CSV)
    rows = []
    for L, sub in PAPER.items():
        for alg in METHODS:
            for s, v in pa.seed_means(str(MAIN / sub), alg, "vloss").items():
                rows.append({"length": L, "method": alg, "seed": s, "acc": v})
    df = pd.DataFrame(rows)
    df.to_csv(PAPER_CSV, index=False)
    return df


def majority():
    d = torch.load(DATA / "abrosetta_tokens.pt")
    y = d["y"].argmax(1).numpy()
    envs = np.split(y, np.cumsum(d["sizes"])[:-1])
    out = []
    for e in range(4):
        train = np.concatenate([envs[k] for k in range(4) if k != e])
        maj = int(train.mean() > 0.5)
        out.append({"env": e, "majority": maj, "acc": float((envs[e] == maj).mean()),
                    "auroc": 0.5, "auprc": float(envs[e].mean()), "bacc": 0.5, "mcc": 0.0})
    return pd.DataFrame(out)


def seed_table(df, L, alg, metric):
    sub = df[(df.length == L) & (df.method == alg)]
    g = sub.groupby("seed")
    n = g.size()
    return g[metric].mean()[n == int(os.environ.get("T6_MIN_ENVS", 4))]   # complete seeds only


def ms(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan), len(v)


def paired(a, b):
    k = sorted(set(a.index) & set(b.index))
    return ms([a[s] - b[s] for s in k])


def fmt(m, se, nd=3, sign=False, mark=False):
    t = f"{m:{'+' if sign else ''}.{nd}f} ± {2 * se:.{nd}f}"
    return f"**{t}**" if mark and abs(m) > 2 * se else t


def main():
    partial = "--partial" in sys.argv
    df = collect(partial) if ROOT.exists() else pd.read_csv(RUNS_CSV)
    if not partial:
        assert len(df) == 320, len(df)
        df.to_csv(RUNS_CSV, index=False)
    check = (df.acc_rm - df.acc).abs().max()
    pap = paper_acc()
    maj = majority()
    out = ["# T6: ranking metrics on the leave-one-round-out comparison", "",
           "Generated by `python -m domainbed.scripts.t6_analysis`. Checkpoint of lowest validation loss "
           "(final phase for sequential methods, all checkpoints for joint ERM); metrics on the held-out "
           "round, averaged over the four held-out rounds per seed; **mean ± 2 SE** over seeds "
           "(differences paired by seed); **bold** = real (|mean| > 2 SE).", "",
           f"Runs: {len(df)}. Max |accuracy from logged predictions − agg_test_acc| = {check:.1e}.", ""]

    # ---- levels
    out += ["## Levels (held-out round)", "",
            "| Steps | Method | n | " + " | ".join(MLABEL[m] for m in METRICS) + " |",
            "|---|---|---|" + "---|" * len(METRICS)]
    for L in LENGTHS:
        for alg in METHODS:
            cells, n = [], len(seed_table(df, L, alg, "acc"))
            for m in METRICS:
                v = seed_table(df, L, alg, m)
                if len(v) == 0:
                    cells.append("—"); continue
                mm, se, _ = ms(v)
                cells.append(fmt(*( (100 * mm, 100 * se) if m in ("acc", "bacc") else (mm, se)),
                                 nd=1 if m in ("acc", "bacc") else 3))
            out.append(f"| {L:,} | {LABEL[alg]} | {n} | " + " | ".join(cells) + " |")
    mj = maj[list(METRICS)].mean()
    out.append("| — | Class majority | — | " + " | ".join(
        f"{100 * mj[m]:.1f}" if m in ("acc", "bacc") else f"{mj[m]:.3f}" for m in METRICS) + " |")
    out += ["", "Accuracy and balanced accuracy in %. Class-majority baseline per held-out round: "
            + ", ".join(f"round {r.env}: class {r.majority}, acc {100 * r.acc:.1f}, binder rate {r.auprc:.3f}"
                        for r in maj.itertuples()) + ".", ""]

    # ---- differences
    D = {}
    out += ["## Paired differences (row − column method)", "",
            "| Steps | Difference | " + " | ".join(MLABEL[m] for m in METRICS) + " |",
            "|---|---|" + "---|" * len(METRICS)]
    for L in LENGTHS:
        for a, b in PAIRS:
            cells = []
            for m in METRICS:
                va, vb = seed_table(df, L, a, m), seed_table(df, L, b, m)
                if len(set(va.index) & set(vb.index)) < 2:
                    cells.append("—"); continue
                d, se, n = paired(va, vb)
                D[L, a, b, m] = (d, se, n)
                sc = 100 if m in ("acc", "bacc") else 1
                cells.append(fmt(sc * d, sc * se, nd=2 if sc == 100 else 4, sign=True, mark=True))
            out.append(f"| {L:,} | {LABEL[a]} − {LABEL[b]} | " + " | ".join(cells) + " |")
    out += ["", "Accuracy and balanced accuracy differences in points; AUROC, AUPRC, MCC in absolute units.", ""]

    # ---- predictions
    def real(t):
        return abs(t[0]) > 2 * t[1]
    verdict = []
    ok = True
    a_parts = []
    for L in LENGTHS:
        t = D.get((L, "PDCL_RS", "Finetune", "auroc"))
        if t is None:
            ok = None; break
        a_parts.append(f"{L:,}: {fmt(t[0], t[1], 4, True)} ({'real' if real(t) else 'null'})")
        ok = ok and not real(t)
    verdict.append(("(a) PDCL − FT within 2 SE of zero in AUROC at both lengths",
                    "; ".join(a_parts), {True: "holds", False: "fails", None: "pending"}[ok]))
    t = D.get((3000, "ER", "Finetune", "auroc"))
    if t:
        verdict.append(("(b) ER below FT in AUROC at 3,000 (point estimate)",
                        f"{fmt(t[0], t[1], 4, True)} ({'real' if real(t) else 'null'})",
                        "holds" if t[0] < 0 else "fails"))
    cs = [(b, D.get((15000, b, "ERM", "auroc"))) for b in ("Finetune", "ER", "PDCL_RS")]
    if all(t for _, t in cs):
        verdict.append(("(c) Joint ERM above every sequential method in AUROC at 15,000",
                        "; ".join(f"ERM − {LABEL[b]}: {fmt(-t[0], t[1], 4, True)} ({'real' if real(t) else 'null'})"
                                  for b, t in cs),
                        "holds" if all(-t[0] > 0 for _, t in cs) else "fails"))
    # (d)
    rows_d, scored, agree, strict = [], 0, 0, 0
    for L in LENGTHS:
        for a, b in PAIRS:
            pa_ = pap[(pap.length == L) & (pap.method == a)].set_index("seed").acc
            pb_ = pap[(pap.length == L) & (pap.method == b)].set_index("seed").acc
            p = paired(pa_, pb_)
            r = D.get((L, a, b, "acc"))
            if r is None:
                continue
            same = np.sign(p[0]) == np.sign(r[0])
            strict += same
            if real(p):
                scored += 1
                agree += same
            rows_d.append(f"| {L:,} | {LABEL[a]} − {LABEL[b]} | {fmt(p[0], p[1], 2, True, True)} | "
                          f"{fmt(100 * r[0], 100 * r[1], 2, True, True)} | {'yes' if same else 'no'} | "
                          f"{'scored' if real(p) else 'null in paper'} |")
    if rows_d:
        verdict.append(("(d) Accuracy differences agree in sign with the paper",
                        f"{agree} of {scored} paper-real differences keep sign; strict: {strict} of {len(rows_d)}",
                        "holds" if agree == scored and len(rows_d) == 12 else ("fails" if agree < scored else "pending")))
    out += ["## Predictions (readings fixed in the docstring)", "",
            "| Prediction | Numbers (mean ± 2 SE) | Verdict |", "|---|---|---|"]
    out += [f"| {p} | {n} | {v} |" for p, n, v in verdict]
    out += ["", "### (d) in detail: held-out accuracy differences, paper vs rerun (points, mean ± 2 SE)", "",
            "| Steps | Difference | Paper (outputs/b1*) | Rerun (T6) | Same sign | Status |",
            "|---|---|---|---|---|---|"] + rows_d
    out += ["", "### Paper vs rerun accuracy levels (points, mean ± 2 SE)", "",
            "| Steps | Method | Paper | Rerun |", "|---|---|---|---|"]
    for L in LENGTHS:
        for alg in METHODS:
            p = ms(pap[(pap.length == L) & (pap.method == alg)].acc)
            v = seed_table(df, L, alg, "acc")
            r = ms(100 * v) if len(v) else (np.nan, np.nan, 0)
            out.append(f"| {L:,} | {LABEL[alg]} | {fmt(p[0], p[1], 1)} | {fmt(r[0], r[1], 1)} |")

    # ---- validation-split metrics and per-round AUROC (secondary)
    out += ["", "## Secondary: validation splits (pooled over training rounds) at the selected checkpoint", "",
            "| Steps | Method | val AUROC | val AUPRC | val MCC |", "|---|---|---|---|---|"]
    for L in LENGTHS:
        for alg in METHODS:
            cells = []
            for m in ("val_auroc", "val_auprc", "val_mcc"):
                v = seed_table(df, L, alg, m)
                cells.append(fmt(*ms(v)[:2], 3) if len(v) else "—")
            out.append(f"| {L:,} | {LABEL[alg]} | " + " | ".join(cells) + " |")
    out += ["", "## Secondary: held-out AUROC per round (mean ± 2 SE over seeds)", "",
            "| Steps | Method | round 0 | round 1 | round 2 | round 3 |", "|---|---|---|---|---|---|"]
    for L in LENGTHS:
        for alg in METHODS:
            cells = []
            for e in range(4):
                v = df[(df.length == L) & (df.method == alg) & (df.env == e)].auroc
                cells.append(fmt(*ms(v)[:2], 3) if len(v) > 1 else "—")
            out.append(f"| {L:,} | {LABEL[alg]} | " + " | ".join(cells) + " |")
    text = "\n".join(out) + "\n"
    if not partial:
        Path("results/t6_tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
