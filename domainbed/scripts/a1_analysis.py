"""A1, chance count: how many of the tested paired differences should cross two standard errors by chance?

    python -m domainbed.scripts.a1_analysis

Re-analysis only. Reads the per-run tables results/<exp>_runs*.csv and writes
results/a1_tables.md. Registered in findings/findings.md, section 0f, item A1.

A cell is one paired difference in final accuracy (paired by seed) that the
analysis script of an experiment prints against the two-standard-error rule
(bold or starred when |mean| > 2 SE). The families below were read off those
scripts (e1_retention.py, e2_analysis.py, ..., v2_analysis.py); differences in
forgetting, learned accuracy, per-task accuracy, losses and held-out accuracy,
differences of differences and stream-pooled rows are not final-accuracy cells
and are left out.

Expected by chance: under no effect a paired mean over n seeds divided by its
standard error follows Student's t with n - 1 degrees of freedom, so a cell
crosses with probability p_n = P(|t_{n-1}| > 2) (7.7% at n = 10, 11.6% at
n = 5). Expected count = sum of p_n over the cells. Tail probability =
P(at least the observed count) when every cell crosses independently with its
p_n (binomial; Poisson-binomial where a family mixes 5 and 10 seeds). Cells
that share a baseline, a stream or runs are not independent, so the tail
probability is a rough guide only.

Flags of a family:
    sel      one side of the difference was picked on the same seeds (best
             replay weight, best candidate); the nominal chance rate is too low
    context  the family re-prints cells of an earlier experiment for context;
             listed, not counted in the experiment's total
"""
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("results/a1_tables.md")
FILES = {"e1": "results/e1_runs.csv", "e1_long": "results/e1_long_runs.csv", "e2": "results/e2_runs_stream.csv",
         "e3": "results/e3_runs.csv", "f1": "results/f1_runs.csv", "f2": "results/f2_runs.csv",
         "f3": "results/f3_runs.csv", "h1": "results/h1_runs.csv", "h2": "results/h2_runs.csv",
         "h3": "results/h3_runs.csv", "h4": "results/h4_runs.csv", "r1": "results/r1_runs.csv",
         "v2": "results/v2_runs.csv"}
_DF = {}


# --------------------------------------------------------------------------
# series and cells
# --------------------------------------------------------------------------
def frame(key):
    if key not in _DF:
        _DF[key] = pd.read_csv(FILES[key], dtype={"memory": str} if key == "r1" else None)
    return _DF[key]


def S(key, group, method, **where):
    """A series specification: file, stream group, method and extra column filters. Hashable; it is
    also the identity of the runs, so that the same difference printed twice is counted once."""
    return (key, group, method, tuple(sorted(where.items())))


def values(spec):
    key, group, method, where = spec
    df = frame(key)
    col = "stream" if key == "e3" else "group"          # E3's fine-tuning sits in its own *_ref group
    d = df[(df[col] == group) & (df["method"] == method)]
    for c, v in where:
        d = d[d[c] == v]
    v = d.set_index("seed")["final_acc"].sort_index()
    assert len(v) and v.index.is_unique, spec
    return v


def cell(a, b, label):
    d = (values(a) - values(b)).dropna()
    n = len(d)
    assert n >= 5, (a, b, n)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    return {"label": label, "key": frozenset((a, b)), "mean": m, "se": se, "n": n,
            "sign": 0 if abs(m) <= 2 * se else int(np.sign(m))}


def p_cross(n):
    return 2 * stats.t.sf(2, n - 1)


def tail(ps, k):
    """P(X >= k) for a sum of independent Bernoulli(p_i)."""
    dist = np.array([1.0])
    for p in ps:
        dist = np.convolve(dist, [1 - p, p])
    return float(min(1.0, dist[k:].sum()))


def summary(cells, one_sided=None):
    """Counts of a list of cells. one_sided = -1 or +1 also gives the chance count of that sign alone."""
    ps = [p_cross(c["n"]) for c in cells]
    pos, neg = sum(c["sign"] > 0 for c in cells), sum(c["sign"] < 0 for c in cells)
    out = {"cells": len(cells), "seeds": "/".join(str(n) for n in sorted({c["n"] for c in cells})),
           "expected": sum(ps), "real": pos + neg, "pos": pos, "neg": neg, "tail": tail(ps, pos + neg)}
    if one_sided:
        k = neg if one_sided < 0 else pos
        out["expected_1"], out["tail_1"] = sum(ps) / 2, tail([p / 2 for p in ps], k)
    return out


def unique(cells):
    seen = OrderedDict()
    for c in cells:
        seen.setdefault(c["key"], c)
    return list(seen.values())


# --------------------------------------------------------------------------
# the families, as read off each analysis script
# --------------------------------------------------------------------------
FAMILIES = []            # dicts: exp, name, cells, flags


def fam(exp, name, cells, flags=""):
    FAMILIES.append({"exp": exp, "name": name, "cells": cells, "flags": flags})


def best(candidates):
    """The candidate series with the highest mean final accuracy (picked on the same seeds)."""
    return max(candidates, key=lambda s: values(s).mean())


def e1():
    # e1_retention.table_paired: PAIRS on GROUPS, at both lengths.
    groups = ["rounds", "rounds3210", "aglen", "target", "agrate"] + [f"skew{q}" for q in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)]
    pairs = [("PDCL_RS", "Finetune", "PDCL − FT"), ("ER", "Finetune", "ER − FT"), ("PDCL_RS", "ER", "PDCL − ER"),
             ("ERM", "Finetune", "Joint − FT")]
    for key, length in (("e1", "1,000 steps/task"), ("e1_long", "5,000 steps/task")):
        for a, b, name in pairs:
            fam("E1", f"{name}, {length}", [cell(S(key, g, a), S(key, g, b), f"{g}, {length}") for g in groups])


def e2():
    streams = ["rounds", "skew0.6", "skew0.8", "skew0.95", "aglen"]
    weights = [0.01, 0.03, 0.1, 0.3, 1, 3]
    s = lambda g, m: S("e2", g, m)
    er = lambda w: f"ER__w{w}"
    variants = ["PDCL_RS__dlr0.001", "PDCL_RS__dlr0.1", "PDCL_RS__es1.0", "PDCL_RS__es1.5", "PDCL_RS__es2.0"]
    buf = {"ER": {50: "ER__buf50", 200: "ER__w1", 1000: "ER__buf1000"},
           "PDCL_RS": {50: "PDCL_RS__buf50", 200: "PDCL_RS", 1000: "PDCL_RS__buf1000"}}
    fam("E2", "ER(w) − PDCL, six weights (T4)",
        [cell(s(g, er(w)), s(g, "PDCL_RS"), f"{g}, w={w}") for w in weights for g in streams])
    fam("E2", "ER(w) − FT, six weights (T5)",
        [cell(s(g, er(w)), s(g, "Finetune"), f"{g}, w={w}") for w in weights for g in streams])
    fam("E2", "PDCL − FT (T5)", [cell(s(g, "PDCL_RS"), s(g, "Finetune"), g) for g in streams])
    fam("E2", "Joint − FT (T5)", [cell(s(g, "ERM"), s(g, "Finetune"), g) for g in streams])
    fam("E2", "PDCL variant − default PDCL: dual step, epsilon (T10)",
        [cell(s(g, v), s(g, "PDCL_RS"), f"{g}, {v}") for v in variants for g in streams])
    fam("E2", "PDCL variant − FT: dual step, epsilon (T10)",
        [cell(s(g, v), s(g, "Finetune"), f"{g}, {v}") for v in variants for g in streams])
    fam("E2", "ER w=1 − FT, memory 50 and 1,000 (T11)",
        [cell(s(g, buf["ER"][b]), s(g, "Finetune"), f"{g}, memory {b}") for b in (50, 1000) for g in streams])
    fam("E2", "PDCL − FT, memory 50 and 1,000 (T11)",
        [cell(s(g, buf["PDCL_RS"][b]), s(g, "Finetune"), f"{g}, {buf['PDCL_RS'][b]}") for b in (50, 1000) for g in streams])
    fam("E2", "PDCL − ER w=1, memory 50, 200, 1,000 (T11; 200 repeats T4)",
        [cell(s(g, buf["PDCL_RS"][b]), s(g, buf["ER"][b]), f"{g}, memory {b}") for b in (50, 200, 1000) for g in streams])
    fam("E2", "Same method, memory 50 or 1,000 − memory 200 (T11)",
        [cell(s(g, buf[a][b]), s(g, buf[a][200]), f"{g}, {a}, memory {b}")
         for a in ("ER", "PDCL_RS") for b in (50, 1000) for g in streams])
    top = {g: best([s(g, er(w)) for w in weights]) for g in streams}
    fam("E2", "ER(best w) − PDCL and − FT (T8; repeats T4, T5)",
        [cell(top[g], s(g, ref), f"{g}, {top[g][2]} − {ref}") for ref in ("PDCL_RS", "Finetune") for g in streams], "sel")
    cand = ["Finetune"] + [er(w) for w in weights] + ["PDCL_RS"]
    top = {g: best([s(g, m) for m in cand]) for g in streams}
    fam("E2", "Each of FT, six weights, PDCL − best of the eight (T16, exploratory)",
        [cell(s(g, m), top[g], f"{g}, {m} − {top[g][2]}") for m in cand for g in streams if s(g, m) != top[g]], "sel")


def e3():
    # e3_analysis.allocation, table 1b, final-accuracy column.
    s = lambda g, m, mem: S("e3", g, m, memory=float(mem))
    cells = [(g, mem) for g in ("hetero", "skew:0.9:8", "agrate", "rounds") for mem in (40, 200)]
    pd_ = lambda a: f"PDCL_RS__a{a}"
    fam("E3", "Allocation: PDCL alpha 0.5 − alpha 0 (pre-registered)",
        [cell(s(g, pd_("0.5"), m), s(g, pd_("0"), m), f"{g}, memory {m}") for g, m in cells])
    fam("E3", "Allocation: PDCL alpha 1 − alpha 0",
        [cell(s(g, pd_("1"), m), s(g, pd_("0"), m), f"{g}, memory {m}") for g, m in cells])
    fam("E3", "PDCL alpha 0.5 − ER",
        [cell(s(g, pd_("0.5"), m), s(g, "ER", m), f"{g}, memory {m}") for g, m in cells])
    fam("E3", "PDCL alpha 0.5 − FT",
        [cell(s(g, pd_("0.5"), m), S("e3", g, "Finetune"), f"{g}, PDCL_RS__a0.5, memory {m}") for g, m in cells])


def f1():
    streams = ["skew0.7", "skew0.8", "skew0.9", "skew0.95", "aglen", "rounds"]
    ers = [f"ER w={w}" for w in (0.03, 0.3, 1, 3)]
    ft = lambda g: S("f1", g, "Fine-tuning")
    s = lambda g, m, b: S("f1", g, m, buffer=b)
    cells = [(g, b) for b in (200, 1000) for g in streams]
    top = {(g, b): best([s(g, m, b) for m in ers]) for g, b in cells}
    lab = lambda g, b, extra="": f"{g}, memory {b}{extra}"
    fam("F1", "PDCL − FT", [cell(s(g, "PDCL", b), ft(g), lab(g, b)) for g, b in cells])
    fam("F1", "Oracle − FT and split − FT",
        [cell(s(g, m, b), ft(g), lab(g, b, f", {m}")) for m in ("PDCL oracle", "PDCL split") for g, b in cells])
    fam("F1", "ER(w) − FT, four weights", [cell(s(g, m, b), ft(g), lab(g, b, f", {m}")) for m in ers for g, b in cells])
    fam("F1", "Oracle − default PDCL", [cell(s(g, "PDCL oracle", b), s(g, "PDCL", b), lab(g, b)) for g, b in cells])
    fam("F1", "Split − default PDCL", [cell(s(g, "PDCL split", b), s(g, "PDCL", b), lab(g, b)) for g, b in cells])
    fam("F1", "Oracle − split, skewed streams",
        [cell(s(g, "PDCL oracle", b), s(g, "PDCL split", b), lab(g, b)) for g, b in cells if g.startswith("skew")])
    fam("F1", "PDCL, oracle, split − ER w=1 (exploratory)",
        [cell(s(g, m, b), s(g, "ER w=1", b), lab(g, b, f", {m}")) for m in ("PDCL", "PDCL oracle", "PDCL split")
         for g, b in cells])
    for m in ("PDCL", "PDCL oracle", "PDCL split"):
        fam("F1", f"{m} − ER(best w)", [cell(s(g, m, b), top[g, b], lab(g, b, f", best {top[g, b][2]}")) for g, b in cells],
            "sel")
    fam("F1", "ER(best w) − FT (repeats ER(w) − FT)",
        [cell(top[g, b], ft(g), lab(g, b, f", {top[g, b][2]}")) for g, b in cells], "sel")


def f2():
    streams = ["aglen", "rounds", "skew0.9"]
    s = lambda g, m: S("f2", g, m)
    ftm = {0: "Finetune", 0.01: "Finetune__wd0.01", 0.1: "Finetune__wd0.1"}
    rb = lambda m, r: f"ER__m{m}_rb{r}"
    wd = lambda m, w: rb(m, 32) if w == 0 else f"ER__m{m}_wd{w}"
    settings = [(rb(m, r), ftm[0]) for m in (50, 200) for r in (32, 8, 2)] + \
               [(wd(m, w), ftm[w]) for m in (50, 200) for w in (0.01, 0.1)]
    fam("F2", "ER − FT with the same weight decay, ten settings (T4)",
        [cell(s(g, a), s(g, b), f"{g}, {a}") for a, b in settings for g in streams])
    fam("F2", "ER replay batch 8 or 2 − replay batch 32 (T7)",
        [cell(s(g, rb(m, r)), s(g, rb(m, 32)), f"{g}, memory {m}, batch {r}") for g in streams for m in (50, 200)
         for r in (8, 2)])
    fam("F2", "FT: weight decay − none (T8)",
        [cell(s(g, ftm[w]), s(g, ftm[0]), f"{g}, decay {w}") for g in streams for w in (0.01, 0.1)])
    fam("F2", "ER: weight decay − none (T8)",
        [cell(s(g, wd(m, w)), s(g, wd(m, 0)), f"{g}, memory {m}, decay {w}") for g in streams for w in (0.01, 0.1)
         for m in (50, 200)])


def f3():
    # f3_analysis.table_main: 5 new streams (f3_runs.csv) and 7 of the first round (e1_runs_main.csv = e1_runs.csv).
    new = ["skew0.75", "skew0.85", "drift0.4", "drift0.6", "drift0.8"]
    old = ["skew0.5", "skew0.6", "skew0.7", "skew0.8", "skew0.9", "skew0.95", "rounds"]
    s = lambda g, m: S("f3" if g in new else "e1", g, m)
    for a, b, name in (("ER", "Finetune", "ER − FT"), ("PDCL_RS", "Finetune", "PDCL − FT"), ("PDCL_RS", "ER", "PDCL − ER")):
        fam("F3", f"{name}, five new streams", [cell(s(g, a), s(g, b), g) for g in new])
        fam("F3", f"{name}, seven streams of E1 (same runs as E1)", [cell(s(g, a), s(g, b), g) for g in old], "context")
    fam("F3", "FT: gradual − alternating stream at equal swing",
        [cell(s(f"drift{d}", "Finetune"), s(f"skew{round((1 + d) / 2, 2)}", "Finetune"), f"swing {d}")
         for d in (0.4, 0.6, 0.8)])


def h1():
    groups = ["rounds", "rounds3210", "aglen", "target"]
    ers = ["ER__w0.03", "ER__w0.3", "ER__w1"]
    s = lambda g, m: S("h1", g, m)

    def old(g, m):
        """The 1,000-steps-per-task runs h1_analysis.first_round uses, or None if never run."""
        if m in ("ER__w0.03", "ER__w0.3"):
            return S("e2", g, m) if g in ("rounds", "aglen") else None
        return S("e1", g, "ER" if m == "ER__w1" else m)

    fam("H1", "ER(w) − FT, three weights, 5,000 steps/task",
        [cell(s(g, m), s(g, "Finetune"), f"{g}, {m}") for g in groups for m in ers])
    fam("H1", "PDCL − FT, 5,000 steps/task", [cell(s(g, "PDCL_RS"), s(g, "Finetune"), g) for g in groups])
    fam("H1", "Joint − FT, 5,000 steps/task", [cell(s(g, "ERM"), s(g, "Finetune"), g) for g in groups])
    fam("H1", "PDCL − ER(w), three weights, 5,000 steps/task",
        [cell(s(g, "PDCL_RS"), s(g, m), f"{g}, {m}") for g in groups for m in ers])
    fam("H1", "PDCL − ER(best w) (repeats PDCL − ER(w))",
        [cell(s(g, "PDCL_RS"), best([s(g, m) for m in ers]), g) for g in groups], "sel")
    fam("H1", "Same method, 5,000 − 1,000 steps/task",
        [cell(s(g, m), old(g, m), f"{g}, {m}") for g in groups
         for m in ["ERM", "Finetune"] + ers + ["PDCL_RS"] if old(g, m)])
    fam("H1", "ER w=0.03, 0.3 (E2 runs) − FT (E1 runs), 1,000 steps/task",
        [cell(old(g, m), old(g, "Finetune"), f"{g}, {m}") for g in ("rounds", "aglen") for m in ers[:2]])
    fam("H1", "ER w=1 − FT and PDCL − FT at 1,000 steps/task (same runs as E1)",
        [cell(old(g, m), old(g, "Finetune"), f"{g}, {m}") for g in groups for m in ("ER__w1", "PDCL_RS")], "context")


def h2():
    streams = ["skew0.7", "skew0.8", "skew0.9", "skew0.95", "drift0.4", "drift0.6", "drift0.8", "agrate", "rounds", "aglen"]
    s = lambda g, m: S("h2", g, m)
    for a, b, name in (("Finetune__bal", "Finetune", "Balanced FT − FT"), ("ER", "Finetune", "ER − FT"),
                       ("PDCL_RS", "Finetune", "PDCL − FT"), ("Finetune__bal", "ER", "Balanced FT − ER")):
        fam("H2", name, [cell(s(g, a), s(g, b), g) for g in streams])


def h3():
    streams = ["skew0.7", "skew0.8", "skew0.9", "skew0.95", "aglen", "rounds"]
    cells = [(g, b) for b in (200, 1000) for g in streams]

    def s(g, m, b, key="h3"):
        return S(key, g, m) if m == "Fine-tuning" else S(key, g, m, buffer=b)

    lab = lambda g, b: f"{g}, memory {b}"
    for a, b_, name in (("PDCL init 1", "PDCL", "Init 1 − default PDCL"), ("PDCL init 1", "ER w=1", "Init 1 − ER w=1"),
                        ("PDCL init 1", "Fine-tuning", "Init 1 − FT"), ("ER w=1", "PDCL", "ER w=1 − PDCL"),
                        ("PDCL", "Fine-tuning", "PDCL − FT"), ("ER w=1", "Fine-tuning", "ER w=1 − FT")):
        fam("H3", name, [cell(s(g, a, b), s(g, b_, b), lab(g, b)) for g, b in cells])
    fam("H3", "Rerun check: ER w=1 and PDCL in H3 − same configuration and seeds in F1 (T9)",
        [cell(s(g, m, b), s(g, m, b, "f1"), f"{lab(g, b)}, {m}") for m in ("ER w=1", "PDCL") for g, b in cells])
    fam("H3", "Context: F1's oracle − PDCL, ER w=1 − PDCL, oracle − FT (same runs as F1)",
        [cell(s(g, a, b, "f1"), s(g, b_, b, "f1"), f"{lab(g, b)}, {a} − {b_}")
         for a, b_ in (("PDCL oracle", "PDCL"), ("ER w=1", "PDCL"), ("PDCL oracle", "Fine-tuning")) for g, b in cells],
        "context")


def h4_v2():
    streams, mems, algs = ["skew0.9", "agrate", "aglen", "rounds"], [50, 200], ["PDCL_RS", "ER"]
    cells = [(g, m, a) for g in streams for m in mems for a in algs]
    me = lambda a, m, arm: f"{a}__m{m}_{arm}"
    lab = lambda g, m, a: f"{g}, memory {m}, {a}"
    h = lambda g, m: S("h4", g, m)
    v = lambda g, m: S("v2", g, m)
    fam("H4", "Selection by duals (our variant) − random (pre-registered)",
        [cell(h(g, me(a, m, "dual")), h(g, me(a, m, "random")), lab(g, m, a)) for g, m, a in cells])
    fam("H4", "Random-selection arms − FT",
        [cell(h(g, me(a, m, "random")), h(g, "Finetune"), f"{g}, {me(a, m, 'random')}") for g, m, a in cells])
    fam("H4", "Dual-selection arms − FT",
        [cell(h(g, me(a, m, "dual")), h(g, "Finetune"), lab(g, m, a)) for g, m, a in cells])
    fam("V2", "Selection only (paper's rule) − random (pre-registered)",
        [cell(v(g, me(a, m, "stored")), v(g, me(a, m, "random")), lab(g, m, a)) for g, m, a in cells])
    pc = [(g, m) for g in streams for m in mems]
    fam("V2", "PDCL-S − random",
        [cell(v(g, me("PDCL_RS", m, "pdcls")), v(g, me("PDCL_RS", m, "random")), f"{g}, memory {m}") for g, m in pc])
    fam("V2", "PDCL-S − selection only",
        [cell(v(g, me("PDCL_RS", m, "pdcls")), v(g, me("PDCL_RS", m, "stored")), f"{g}, memory {m}") for g, m in pc])
    fam("V2", "Random-selection arms − FT",
        [cell(v(g, me(a, m, "random")), v(g, "Finetune"), f"{g}, {me(a, m, 'random')}") for g, m, a in cells])
    fam("V2", "Selection-only arms − FT",
        [cell(v(g, me(a, m, "stored")), v(g, "Finetune"), lab(g, m, a)) for g, m, a in cells])
    fam("V2", "PDCL-S − FT",
        [cell(v(g, me("PDCL_RS", m, "pdcls")), v(g, "Finetune"), f"{g}, memory {m}") for g, m in pc])
    fam("V2", "Rerun check: random arm in V2 − random arm in H4, same seeds",
        [cell(v(g, me(a, m, "random")), h(g, me(a, m, "random")), lab(g, m, a)) for g, m, a in cells])
    fam("V2", "Context: H4's dual − random (same runs as H4)",
        [cell(h(g, me(a, m, "dual")), h(g, me(a, m, "random")), lab(g, m, a)) for g, m, a in cells], "context")


def r1():
    s = lambda g, m, mem: S("r1", g, m) if m == "Fine-tuning" else S("r1", g, m, memory=mem)
    cells = [(g, mem) for g in ("aglen", "target", "rounds") for mem in ("200", "1000", "3000", "full")]
    for a, b, name in (("ER", "Fine-tuning", "ER − FT"), ("PDCL", "Fine-tuning", "PDCL − FT"), ("PDCL", "ER", "PDCL − ER")):
        fam("R1", f"{name}, four memory sizes", [cell(s(g, a, m), s(g, b, m), f"{g}, memory {m}") for g, m in cells])


# --------------------------------------------------------------------------
# (a) default PDCL minus fine-tuning, every setting
# --------------------------------------------------------------------------
def pdcl_vs_ft():
    """Every setting of PDCL with the published rule and uniform (random) storage against fine-tuning of the
    same experiment, stream, length and seeds. Scope "E1 to F3" follows results/free_analyses.md, section C
    (source of the 101 in findings/findings.md): every PDCL_RS method of E1, E1 long, E2 (default, dual step, epsilon,
    memory), E3 (three alphas x two memories), F1 (default only) and F3's five new streams. "Later" adds
    H1, H2, H3 (default only), R1 and the random-storage PDCL arms of H4 and V2."""
    rows = []                                           # (root, scope, cell)

    def add(root, scope, c):
        rows.append({"root": root, "scope": scope} | c)

    for key, root in (("e1", "E1"), ("e1_long", "E1 long"), ("e2", "E2"), ("f3", "F3"), ("h1", "H1"), ("h2", "H2")):
        df = frame(key)
        for (g, m), _ in df[df.method.str.startswith("PDCL_RS")].groupby(["group", "method"], sort=True):
            add(root, "E1 to F3" if root[0] in "EF" else "later", cell(S(key, g, m), S(key, g, "Finetune"), f"{g}, {m}"))
    df = frame("e3")
    for (g, m, mem), _ in df[df.method.str.startswith("PDCL_RS")].groupby(["stream", "method", "memory"], sort=True):
        add("E3", "E1 to F3", cell(S("e3", g, m, memory=mem), S("e3", g, "Finetune"), f"{g}, {m}, memory {mem:.0f}"))
    for key, root, scope in (("f1", "F1", "E1 to F3"), ("h3", "H3", "later")):
        df = frame(key)
        for (g, b), _ in df[df.method == "PDCL"].groupby(["group", "buffer"], sort=True):
            add(root, scope, cell(S(key, g, "PDCL", buffer=b), S(key, g, "Fine-tuning"), f"{g}, memory {b}"))
    df = frame("r1")
    for (g, mem), _ in df[df.method == "PDCL"].groupby(["group", "memory"], sort=True):
        add("R1", "later", cell(S("r1", g, "PDCL", memory=mem), S("r1", g, "Fine-tuning"), f"{g}, memory {mem}"))
    for key, root in (("h4", "H4"), ("v2", "V2")):
        df = frame(key)
        for (g, m), _ in df[df.method.str.match(r"PDCL_RS__m\d+_random")].groupby(["group", "method"], sort=True):
            add(root, "later", cell(S(key, g, m), S(key, g, "Finetune"), f"{g}, {m}"))
    return rows


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def fp(p):
    return "1" if p > 0.9995 else f"{p:.3f}" if p >= 0.001 else f"{p:.0e}"


def level(s):
    return "far above chance" if s["tail"] < 0.001 else "above chance" if s["tail"] < 0.05 else "at chance level"


def row(s):
    return [s["cells"], s["seeds"], f"{s['expected']:.1f}", s["real"], s["pos"], s["neg"], fp(s["tail"]), level(s)]


def dpm(c):
    t = f"{c['mean']:+.2f} ± {c['se']:.2f}"
    return f"**{t}**" if c["sign"] else t


def cell_table(cells, first="Cell"):
    return md([first, "Difference", "Seeds", "mean / SE"],
              [[c["label"], dpm(c), c["n"], f"{c['mean'] / c['se']:+.2f}"] for c in cells])


HEAD = ["Cells", "Seeds", "Expected by chance", "Observed real", "Positive", "Negative", "Tail probability", "Reading"]
EXPS = ["E1", "E2", "E3", "F1", "F2", "F3", "H1", "H2", "H3", "H4", "R1", "V2"]


def stated(what, where, said, got):
    return [what, where, said, got, "agrees" if str(said) == str(got) else "**differs**"]


def main():
    for build in (e1, e2, e3, f1, f2, f3, h1, h2, h3, h4_v2, r1):
        build()
    order = {e: i for i, e in enumerate(EXPS)}
    FAMILIES.sort(key=lambda f: order[f["exp"]])
    T = ["# A1, chance count\n",
         "Written by `python -m domainbed.scripts.a1_analysis` from the per-run tables `results/<exp>_runs*.csv` "
         "(re-analysis; no run was made). Registered in `findings/findings.md`, section 0f, item A1.\n",
         "A cell is one paired difference in final accuracy (paired by seed) that the analysis script of an "
         "experiment prints against the two-standard-error rule. \"Real\" = |mean| > 2 standard errors. "
         f"Expected by chance = cells × P(|t| > 2) with n − 1 degrees of freedom: {100 * p_cross(10):.1f}% at ten "
         f"seeds, {100 * p_cross(5):.1f}% at five (scipy). Tail probability = probability of at least the observed "
         "number of real cells if every cell crossed independently at that rate. **Cells that share a baseline "
         "(the same fine-tuning or PDCL runs), a stream or a seed set are not independent, so the tail probability "
         "is a rough guide, not a test.** Reading: tail below 0.001 = far above chance; 0.001 to 0.05 = above "
         "chance; otherwise at chance level.\n",
         "Left out because they are not final-accuracy differences between two sets of runs: differences in "
         "forgetting, learned accuracy, per-task accuracy and losses; held-out test accuracy (E2 T13, T14); "
         "differences of differences (F1 shortfall at 200 − 1,000, F2 change with decay, F3 FT − joint); rows "
         "pooled over streams or cells (F1, H4, V2); H1's last − highest checkpoint; E1's \"within 0.5 points\" "
         "column (a fixed margin, not two standard errors).\n",
         "Flags: `sel` = one side was picked on the same seeds (best weight, best candidate), so the nominal "
         "chance rate is too low for that family; `context` = the script re-prints cells whose runs belong to an "
         "earlier experiment (listed, not counted in the experiment's total).\n"]

    # 1. per experiment
    rows, exp_sum = [], {}
    for e in EXPS:
        own = unique([c for f in FAMILIES if f["exp"] == e and "context" not in f["flags"] for c in f["cells"]])
        exp_sum[e] = summary(own)
        rows.append([e, "all tested cells, each counted once"] + row(exp_sum[e]))
    allc = unique([c for f in FAMILIES for c in f["cells"]])
    total = summary(allc)
    rows.append(["All", "every cell of the twelve experiments, each counted once"] + row(total))
    T.append("## 1. Per experiment\n\nEach distinct difference is counted once, also when a script prints it in "
             "two tables or under a `sel` family.\n\n" + md(["Experiment", "Family"] + HEAD, rows))

    # 2. per family
    rows = []
    for f in FAMILIES:
        rows.append([f["exp"], f["name"] + (f" `{f['flags']}`" if f["flags"] else "")] + row(summary(f["cells"])))
    T.append("## 2. Per family\n\n" + md(["Experiment", "Family"] + HEAD, rows))

    # 3a. PDCL - FT
    pf = pdcl_vs_ft()
    scopes = [("E1 to F3 (the scope of the claim in findings/findings.md, section 3)", [c for c in pf if c["scope"] == "E1 to F3"]),
              ("Later: H1, H2, H3, R1, random-storage arms of H4 and V2", [c for c in pf if c["scope"] == "later"]),
              ("All experiments", pf)]
    rows, s3 = [], {}
    for name, cells in scopes:
        s = summary(cells, one_sided=-1)
        s3[name] = s
        rows.append([name] + row(s)[:-1] + [f"{s['expected_1']:.1f}", fp(s["tail_1"])])
    T.append("## 3a. Default PDCL minus fine-tuning, every setting\n\n"
             "PDCL with the published rule (dual variables read the loss of the replayed memory; stored examples "
             "chosen at random) against the fine-tuning runs of the same experiment, stream, length and seeds. "
             "Settings that only change memory size, allocation alpha, dual step or epsilon count; the oracle, "
             "split, init-1, dual-selection and PDCL-S variants do not. Same rule as `results/free_analyses.md`, "
             "section C, applied to the per-run tables. The last two columns treat \"below fine-tuning\" alone: "
             "expected = cells × P(t < −2), tail = probability of at least the observed number of negative cells.\n\n"
             + md(["Scope"] + HEAD[:-1] + ["Expected below by chance", "Tail, below only"], rows))
    rows = []
    for root in ("E1", "E1 long", "E2", "E3", "F1", "F3", "H1", "H2", "H3", "R1", "H4", "V2"):
        s = summary([c for c in pf if c["root"] == root], one_sided=-1)
        rows.append([root] + row(s)[:-1])
    T.append("By experiment:\n\n" + md(["Experiment"] + HEAD[:-1], rows))
    T.append("Cells below fine-tuning by more than two standard errors:\n\n"
             + cell_table([c | {"label": f"{c['root']}: {c['label']}"} for c in pf if c["sign"] < 0]))
    T.append("All cells:\n\n" + cell_table([c | {"label": f"{c['root']}: {c['label']}"} for c in pf]))

    # 3b, 3c
    get = lambda exp, start: next(f for f in FAMILIES if f["exp"] == exp and f["name"].startswith(start))
    T.append("## 3b. E3, allocation\n")
    for start in ("Allocation: PDCL alpha 0.5", "Allocation: PDCL alpha 1"):
        f = get("E3", start)
        s = summary(f["cells"])
        T.append(f"{f['name']}: {s['real']} of {s['cells']} real ({s['pos']} positive, {s['neg']} negative); expected "
                 f"by chance {s['expected']:.1f}; tail {fp(s['tail'])}.\n\n" + cell_table(f["cells"]))
    both = summary(get("E3", "Allocation: PDCL alpha 0.5")["cells"] + get("E3", "Allocation: PDCL alpha 1")["cells"])
    T.append(f"Both allocation families together: {both['real']} of {both['cells']} real, expected {both['expected']:.1f}, "
             f"tail {fp(both['tail'])}.\n")
    T.append("## 3c. H4 and V2, selection minus random\n")
    sel = {}
    for exp, start in (("H4", "Selection by duals"), ("V2", "Selection only"), ("V2", "PDCL-S − random")):
        f = get(exp, start)
        s = sel[exp, start] = summary(f["cells"])
        T.append(f"{exp}, {f['name']}: {s['real']} of {s['cells']} real ({s['pos']} positive, {s['neg']} negative); "
                 f"expected by chance {s['expected']:.1f}; tail {fp(s['tail'])}.\n\n" + cell_table(f["cells"]))

    # 4. stated counts
    e1to3 = s3[scopes[0][0]]
    later = [c for c in pf if c["root"] in ("H1", "H3", "R1")]
    f1c = lambda start: get("F1", start)["cells"]
    h4 = get("H4", "Selection by duals")["cells"]
    v2 = sel["V2", "Selection only"]
    e3a = summary(get("E3", "Allocation: PDCL alpha 0.5")["cells"])
    rr = summary(get("H3", "Rerun check")["cells"])
    rows = [
        stated("PDCL − FT: settings in E1 to F3", "findings/findings.md §3", 101, e1to3["cells"]),
        stated("PDCL − FT: more than 2 SE below", "findings/findings.md §3", 2, e1to3["neg"]),
        stated("PDCL − FT: more than 2 SE above", "findings/findings.md §3", 51, e1to3["pos"]),
        stated("PDCL below FT in H1, H3, R1", "findings/findings.md §3", 0, sum(c["sign"] < 0 for c in later)),
        stated("E3 allocation 0.5 − 0: nulls of 8", "findings/findings.md §3, findings/findings_e3.md", 8, e3a["cells"] - e3a["real"]),
        stated("H4 dual − random: worse of 16", "findings/findings.md §3", 16, sum(c["sign"] < 0 for c in h4)),
        stated("H4 dual − random: range of the loss", "findings/findings.md §3", "1.6 to 15.7",
               f"{-max(c['mean'] for c in h4):.1f} to {-min(c['mean'] for c in h4):.1f}"),
        stated("V2 selection − random: nulls of 16", "findings/findings_v2.md", 13, v2["cells"] - v2["real"]),
        stated("F1 split above default PDCL: cells of 12", "findings/findings.md §4, findings/findings_f1.md", 1,
               sum(c["sign"] > 0 for c in f1c("Split − default"))),
        stated("F1 split below ER(best w): cells of 12", "findings/findings_f1.md", 11,
               sum(c["sign"] < 0 for c in f1c("PDCL split − ER(best"))),
        stated("H3 rerun − F1 (ER w=1, PDCL): real of 24", "findings/findings_h3.md", 4, rr["real"]),
    ]
    T.append("## 4. Counts stated in the reports against the recount\n\n"
             + md(["Count", "Stated in", "Stated", "Recomputed from the CSVs", ""], rows))
    long_n = sum(c["root"] == "E1 long" for c in pf)
    extra = [c for c in pf if c["root"] == "E1 long" and c["label"].split(",")[0] in ("skew0.9", "skew0.95")]
    T.append(f"The two differences have one cause. `results/e1_long_runs.csv` holds {long_n} streams of long runs; "
             "`results/free_analyses.md`, section C (the source of the 101), read the raw run folders when 9 "
             "E1-long streams were finished and lists no long `skew:0.9` or `skew:0.95`. In the per-run table "
             "these two are " + " and ".join(f"{c['label'].split(',')[0]} {dpm(c)}" for c in extra)
             + ", both above fine-tuning. The count below fine-tuning is unchanged.\n")
    T.append("Scope of the E3 line: \"allocation is a null in 8 of 8 cells\" holds for the pre-registered "
             "alpha 0.5 − alpha 0. The same table of `e3_analysis.py` also tests alpha 1 − alpha 0, where "
             f"{summary(get('E3', 'Allocation: PDCL alpha 1')['cells'])['real']} of 8 cells are real, in both "
             "directions (section 3b; `findings/findings_e3.md` says so, the five-line summary of `findings/findings.md` does not).\n")

    # 5. registered expectation
    exp_rows = [[e, f"{exp_sum[e]['real']} of {exp_sum[e]['cells']}", f"{exp_sum[e]['expected']:.1f}",
                 fp(exp_sum[e]["tail"]), level(exp_sum[e])] for e in EXPS]
    T.append("## 5. The registered expectation\n\n"
             "\"E1, F3, H2, H4 and R1 are far above chance; E3 and the count of 'PDCL below fine-tuning' are at "
             "chance.\"\n\n" + md(["Experiment", "Real of cells", "Expected", "Tail", "Reading"], exp_rows)
             + f"\nE3 allocation (0.5 − 0 and 1 − 0): {both['real']} of {both['cells']} real, expected "
               f"{both['expected']:.1f}, tail {fp(both['tail'])}. PDCL below fine-tuning, E1 to F3: {e1to3['neg']} of "
               f"{e1to3['cells']}, expected below by chance {e1to3['expected_1']:.1f}, tail {fp(e1to3['tail_1'])}; all "
               f"experiments: {s3['All experiments']['neg']} of {s3['All experiments']['cells']}, expected "
               f"{s3['All experiments']['expected_1']:.1f}, tail {fp(s3['All experiments']['tail_1'])}.\n")
    OUT.write_text("\n".join(T))
    print("\n".join(T))


if __name__ == "__main__":
    main()
