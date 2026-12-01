"""T7, the selection rule elsewhere: tables from outputs/t7.

    python -m domainbed.scripts.t7_analysis [--partial]

Design: findings/findings.md section 0p (T7), registered before any T7 run. Two settings,
joint ERM for 15,000 steps, checkpoints every 500 steps (0, 500, ..., 14,500 and
the last step 14,999: 31 checkpoints), seeds 0-9, every task held out once:

  esm     frozen ESM-2 650M, mean-pooled per chain, MLP head (A3's chosen model,
          lr 1e-05, batch 32 per training task), stream 'rounds', leave-one-round-out;
          trainer train_a3.py, spec results/t7_spec_esm.json, outputs/t7/esm
  seqcnn  the benchmark's SeqCNN (default hparams, lr 5e-05, batch 32 per training
          task), stream 'target' (task 0 HIV-1, tasks 1-3 the SARS-CoV-2 antigens
          in three groups by length), leave-one-task-out; trainer train_batched.py,
          spec results/t7_spec_seqcnn.json, outputs/t7/seqcnn

Quantities per checkpoint (the trainers' own fields):
  held-out accuracy   agg_test_acc: accuracy on every example (both splits) of the
                      held-out task
  validation accuracy agg_val_acc: mean over the three training tasks of the
                      accuracy on their 20% validation split
  validation loss     agg_val_loss: mean over the three training tasks of the
                      cross-entropy on their validation split

Selection, per run (as paper_assets.pick): 'vacc' = the checkpoint of highest
validation accuracy, 'vloss' = the checkpoint of lowest validation loss, both over
all 31 checkpoints, ties to the earliest; 'last' = step 14,999; 'oracle' = the
checkpoint of highest held-out accuracy (reported, never used for a verdict).
A seed's value under a rule is the mean over the four held-out tasks of the
held-out accuracy at the checkpoint that rule picks in that seed's four runs.

HOW THE PREDICTIONS ARE READ (fixed before any result of the 80 runs was read):

(e) "held-out accuracy peaks and then falls by at least 1 point by the end, while
    validation accuracy moves by less than that fall". In each setting:
      - the mean held-out curve: at each checkpoint, the mean over seeds of the
        seed's mean over the four held-out tasks;
      - peak = its maximum over the 31 checkpoints, at step p; end = its value at
        step 14,999; fall = peak - end;
      - validation-accuracy range = max - min, over the checkpoints at steps >= p,
        of the mean validation-accuracy curve (averaged the same way);
      - (e) HOLDS if fall >= 1.0 point AND validation-accuracy range < fall;
        otherwise it FAILS (a point-estimate criterion, as registered). The seed
        spread of the fall (each seed's value at step p minus its value at the end,
        mean +- 2 SE) is reported alongside but does not enter the verdict.
(f) "validation-loss selection beats validation-accuracy selection by more than two
    standard errors at 15,000 steps". In each setting, paired by seed:
      d_s = (seed s's held-out accuracy under 'vloss') - (under 'vacc');
      (f) HOLDS if mean(d) > 2 SE(d), SE = sd(d, ddof=1) / sqrt(10); FAILS
      otherwise, and is called a reversal if mean(d) < -2 SE(d).

Every '±' in the output is TWO standard errors over seeds (SE = sd / sqrt(n),
ddof=1), not one; bold marks a paired difference whose ± interval excludes zero.
Also reported: the mean step each rule picks (mean over the 40 runs), per-task
breakdowns, and the vloss-last and vacc-last differences.

Writes results/t7_runs.csv (one row per run and rule), results/t7_curves.csv
(every checkpoint of every run), results/t7_tables.md. If outputs/t7 is absent the
curves are read back from results/t7_curves.csv. --partial accepts unfinished sets
(for a look while training); without it the script refuses fewer than 40 runs per
setting.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("outputs/t7")
RES = Path("results")
SETTINGS = {"esm": "Frozen ESM-2 650M + MLP, rounds, leave-one-round-out",
            "seqcnn": "SeqCNN, target grouping, leave-one-task-out"}
TASKS = {"esm": ["round 0", "round 1", "round 2", "round 3"],
         "seqcnn": ["HIV-1", "SARS-CoV-2 short", "SARS-CoV-2 middle", "SARS-CoV-2 long"]}
RULES = ["vacc", "vloss", "last", "oracle"]
RULE_LABEL = {"vacc": "Highest validation accuracy", "vloss": "Lowest validation loss",
              "last": "Last checkpoint", "oracle": "Oracle (best held-out; not a rule)"}
N_RUNS = 40
FALL_MIN = 1.0


# --------------------------------------------------------------------------
def load_curves():
    if not ROOT.exists():
        return pd.read_csv(RES / "t7_curves.csv")
    rows = []
    for setting in SETTINGS:
        for done in sorted((ROOT / setting).rglob("done")):
            d = done.parent
            env, seed = (int(x[len(p):]) for x, p in zip(d.name.split("_"), ("env", "seed")))
            for line in open(d / "results.jsonl"):
                r = json.loads(line)
                assert r["args"]["test_envs"] == [env] and r["args"]["seed"] == seed, d
                train = [e for e in range(4) if e != env]
                rows.append({"setting": setting, "env": env, "seed": seed, "step": r["step"],
                             "test_acc": 100 * r["agg_test_acc"], "val_acc": 100 * r["agg_val_acc"],
                             "val_loss": r["agg_val_loss"],
                             "train_acc": 100 * np.mean([r[f"env{e}_in_acc"] for e in train]),
                             "test_loss": np.mean([r[f"env{env}_in_loss"], r[f"env{env}_out_loss"]]),
                             "code_hash": r["args"].get("code_hash", "")})
    return pd.DataFrame(rows)


def select(cv):
    """One row per run and rule: the selected step and the run's values there."""
    out = []
    for (setting, env, seed), g in cv.groupby(["setting", "env", "seed"]):
        g = g.sort_values("step").reset_index(drop=True)
        idx = {"vacc": int(g["val_acc"].values.argmax()),      # argmax/argmin: earliest on ties
               "vloss": int(g["val_loss"].values.argmin()),
               "last": len(g) - 1,
               "oracle": int(g["test_acc"].values.argmax())}
        for rule, i in idx.items():
            r = g.iloc[i]
            out.append({"setting": setting, "env": env, "task": TASKS[setting][env], "seed": seed,
                        "rule": rule, "step": int(r["step"]), "test_acc": r["test_acc"],
                        "val_acc": r["val_acc"], "val_loss": r["val_loss"], "train_acc": r["train_acc"],
                        "n_checkpoints": len(g), "last_step": int(g["step"].iloc[-1])})
    return pd.DataFrame(out)


def ms2(v):
    """mean, two standard errors, n."""
    v = np.asarray(v, dtype=float)
    return v.mean(), 2 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan"), len(v)


def pm(m, s2, nd=2, sign=False):
    return f"{m:{'+' if sign else ''}.{nd}f} ± {s2:.{nd}f}"


def dpm(v, nd=2):
    m, s2, _ = ms2(v)
    text = pm(m, s2, nd, True)
    return f"**{text}**" if abs(m) > s2 else text


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def seed_values(sel, setting, rule, col="test_acc"):
    """Per seed, the mean over held-out tasks (only seeds with all four tasks)."""
    s = sel[(sel.setting == setting) & (sel.rule == rule)]
    full = s.groupby("seed")["env"].nunique()
    s = s[s.seed.isin(full[full == 4].index)]
    return s.groupby("seed")[col].mean()


def mean_curves(cv, setting):
    """Mean over seeds of the per-seed mean over tasks, at each step (complete seeds only)."""
    c = cv[cv.setting == setting]
    full = c.groupby("seed")["env"].nunique()
    c = c[c.seed.isin(full[full == 4].index)]
    per_seed = c.groupby(["seed", "step"])[["test_acc", "val_acc", "val_loss", "train_acc"]].mean()
    return per_seed, per_seed.groupby("step").mean()


def verdict_e(cv, setting):
    per_seed, m = mean_curves(cv, setting)
    p = int(m["test_acc"].idxmax())
    end_step = int(m.index.max())
    peak, end = m.loc[p, "test_acc"], m.loc[end_step, "test_acc"]
    fall = peak - end
    after = m.loc[m.index >= p, "val_acc"]
    vrange = after.max() - after.min()
    t = per_seed["test_acc"].unstack("step")
    seed_fall = t[p] - t[end_step]
    holds = fall >= FALL_MIN and vrange < fall
    return dict(peak_step=p, peak=peak, end=end, fall=fall, vrange=vrange, seed_fall=seed_fall,
                val_at_peak=m.loc[p, "val_acc"], val_end=m.loc[end_step, "val_acc"],
                vloss_min_step=int(m["val_loss"].idxmin()), vloss_min=m["val_loss"].min(),
                vloss_end=m.loc[end_step, "val_loss"], train_end=m.loc[end_step, "train_acc"],
                holds=holds, n=len(t))


def verdict_f(sel, setting):
    d = seed_values(sel, setting, "vloss") - seed_values(sel, setting, "vacc")
    m, s2, n = ms2(d)
    word = "HOLDS" if m > s2 else ("FAILS (reversal: vacc beats vloss)" if m < -s2 else "FAILS (null)")
    return d, word


# --------------------------------------------------------------------------
def main():
    partial = "--partial" in sys.argv
    cv = load_curves()
    counts = cv.drop_duplicates(["setting", "env", "seed"]).groupby("setting").size()
    for s in SETTINGS:
        n = int(counts.get(s, 0))
        if n < N_RUNS and not partial:
            sys.exit(f"{s}: {n} of {N_RUNS} runs finished; rerun with --partial for a look")
    sel = select(cv)
    if not partial:
        cv.to_csv(RES / "t7_curves.csv", index=False, float_format="%.6g")
        sel.to_csv(RES / "t7_runs.csv", index=False, float_format="%.6g")

    out = ["# T7 tables: the selection rule elsewhere\n\n",
           "Generated by `python -m domainbed.scripts.t7_analysis`. Design: findings/findings.md 0p (T7). "
           "Joint ERM, 15,000 steps, 31 checkpoints (every 500 steps and the last), seeds 0-9, "
           "every task held out once. Held-out accuracy in percent on every example of the held-out "
           "task; a seed's value is the mean over the four held-out tasks.\n\n",
           "**Every ± below is two standard errors over seeds (SE = sd / sqrt(n), ddof = 1), not one.** "
           "Bold: a paired difference whose ± interval excludes zero.\n\n"]
    if partial:
        out.append("**PARTIAL: not every run is finished.**\n\n")
    hashes = cv.groupby("setting")["code_hash"].unique()
    out.append("Runs per setting: " + ", ".join(f"{s} {int(counts.get(s, 0))}" for s in SETTINGS)
               + "; code hashes: " + "; ".join(f"{s} {', '.join(map(str, hashes.get(s, [])))}"
                                              for s in SETTINGS) + ".\n\n")
    head = len(out)

    verdicts = []
    for k, setting in enumerate(SETTINGS, 1):
        if setting not in counts.index:
            continue
        e, (d, fword) = verdict_e(cv, setting), verdict_f(sel, setting)
        n = e["n"]
        out.append(f"\n## {k}. {SETTINGS[setting]} ({n} complete seeds)\n")

        out.append(f"\n### {k}a. Held-out accuracy by selection rule\n\n")
        rows = []
        for rule in RULES:
            v = seed_values(sel, setting, rule)
            st = seed_values(sel, setting, rule, "step")
            s = sel[(sel.setting == setting) & (sel.rule == rule)]
            rows.append([RULE_LABEL[rule], pm(*ms2(v)[:2]), pm(*ms2(st)[:2], 0),
                         f"{s.step.min()}-{s.step.max()}",
                         pm(*ms2(seed_values(sel, setting, rule, 'val_acc'))[:2]),
                         pm(*ms2(seed_values(sel, setting, rule, 'val_loss'))[:2], 3)])
        out.append(md(["Rule", "Held-out accuracy", "Mean step picked", "Range of steps (40 runs)",
                       "Validation accuracy there", "Validation loss there"], rows))

        out.append(f"\n### {k}b. Paired differences in held-out accuracy (by seed)\n\n")
        sv = {r: seed_values(sel, setting, r) for r in RULES}
        pairs = [("vloss", "vacc"), ("vloss", "last"), ("vacc", "last"), ("oracle", "vloss"), ("oracle", "vacc")]
        out.append(md(["Difference", "Mean ± 2 SE"],
                      [[f"{a} − {b}", dpm(sv[a] - sv[b])] for a, b in pairs]))

        out.append(f"\n### {k}c. Per held-out task (mean ± 2 SE over seeds)\n\n")
        rows = []
        for env, task in enumerate(TASKS[setting]):
            s = sel[(sel.setting == setting) & (sel.env == env)].pivot(index="seed", columns="rule")
            if s.empty:
                continue
            ta = s["test_acc"]
            rows.append([f"{env} ({task})"] + [pm(*ms2(ta[r])[:2]) for r in RULES]
                        + [dpm(ta["vloss"] - ta["vacc"])]
                        + [f"{s['step'][r].mean():.0f}" for r in ("vacc", "vloss", "oracle")])
        out.append(md(["Held-out task", "vacc", "vloss", "last", "oracle", "vloss − vacc",
                       "step vacc", "step vloss", "step oracle"], rows))

        out.append(f"\n### {k}d. Prediction (e): the shape of the mean curves\n\n")
        out.append(md(["Quantity", "Value"], [
            ["Peak of the mean held-out curve", f"{e['peak']:.2f} at step {e['peak_step']}"],
            ["Mean held-out accuracy at step 14,999", f"{e['end']:.2f}"],
            ["Fall = peak − end", f"{e['fall']:.2f}"],
            ["Fall by seed at the same steps (mean ± 2 SE)", dpm(e["seed_fall"])],
            ["Validation-accuracy range, steps ≥ peak step", f"{e['vrange']:.2f}"],
            ["Mean validation accuracy at the peak step / at the end",
             f"{e['val_at_peak']:.2f} / {e['val_end']:.2f}"],
            ["Mean validation loss: minimum (step) / at the end",
             f"{e['vloss_min']:.3f} (step {e['vloss_min_step']}) / {e['vloss_end']:.3f}"],
            ["Mean training accuracy at the end", f"{e['train_end']:.2f}"],
            ["(e): fall ≥ 1 and validation range < fall", "HOLDS" if e["holds"] else "FAILS"]]))
        # per task: the same reading, descriptive only
        rows = []
        c = cv[cv.setting == setting]
        for env, task in enumerate(TASKS[setting]):
            m = c[c.env == env].groupby("step")[["test_acc", "val_acc"]].mean()
            if m.empty:
                continue
            p = int(m["test_acc"].idxmax())
            after = m.loc[m.index >= p, "val_acc"]
            rows.append([f"{env} ({task})", f"{m.loc[p, 'test_acc']:.2f} at {p}",
                         f"{m['test_acc'].iloc[-1]:.2f}", f"{m.loc[p, 'test_acc'] - m['test_acc'].iloc[-1]:.2f}",
                         f"{after.max() - after.min():.2f}"])
        out.append("\nPer held-out task (descriptive; the verdict uses the mean over tasks):\n\n")
        out.append(md(["Held-out task", "Peak (step)", "End", "Fall", "Validation range after peak"], rows))

        out.append(f"\n### {k}e. Prediction (f)\n\n")
        out.append(f"vloss − vacc, paired by seed: {dpm(d)} (n = {len(d)}). (f): **{fword}**.\n")

        out.append(f"\n### {k}f. Mean curves (every checkpoint)\n\n")
        _, m = mean_curves(cv, setting)
        out.append(md(["Step", "Held-out acc", "Validation acc", "Validation loss", "Training acc"],
                      [[int(st), f"{r.test_acc:.2f}", f"{r.val_acc:.2f}", f"{r.val_loss:.3f}",
                        f"{r.train_acc:.2f}"] for st, r in m.iterrows()]))
        verdicts.append([SETTINGS[setting], f"{e['peak']:.2f} @ {e['peak_step']}", f"{e['fall']:.2f}",
                         f"{e['vrange']:.2f}", "holds" if e["holds"] else "fails", dpm(d),
                         fword.split(" ")[0].lower() + (" (reversal)" if "reversal" in fword else "")])

    out.insert(head, "\n## 0. Verdicts\n\n" + md(
        ["Setting", "Peak (step)", "Fall to 14,999", "Val-acc range after peak", "(e)",
         "vloss − vacc (± 2 SE)", "(f)"], verdicts))
    text = "".join(out)
    if not partial:
        (RES / "t7_tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
