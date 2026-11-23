"""Figures for the paper section "How far does the idea go?".

    python -m domainbed.scripts.scope_figures

Every panel shows the same quantity, final accuracy minus fine-tuning on the whole
stream, paired by seed and averaged over seeds, so 0 is "no better than no memory".
Means only: the paper's text gives the standard error of every claim.
Replay is cyan, PDCL red, throughout.

Reads results/{e1_runs_main,f3_runs,e2_runs_stream,r1_runs,t1_runs,t3_runs}.csv and
writes paper/figures/fig_scope_{dial,replay,length}.pdf (and .png previews).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from domainbed.scripts import paper_assets as pa

# make-plots palette: cyan vs red for the two memory methods, yellow and polar night for context
ER_C, PD_C, FT_C, J_C, ZERO_C = "#8FBBBA", "#BE616A", "#EBCB8B", "#4c566a", "#434c5e"
ORDER = ["Replay", "PDCL"]
MS = dict(capsize=2.5, capthick=0.8, elinewidth=0.8, markersize=4.5, linewidth=1.4)
SIDE = {"Replay": -1, "PDCL": 1}


def two_se(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return x.mean(), 2 * x.std(ddof=1) / np.sqrt(len(x))


def gain(df, key, a, b, col="final_acc", by="method"):
    """Paired difference a - b of `col` over seeds, within the rows selected by key."""
    g = df
    for k, v in key.items():
        g = g[g[k] == v]
    w = g.pivot_table(index="seed", columns=by, values=col)
    return two_se(w[a] - w[b])


def fig(n, h=52):
    f, axes = plt.subplots(1, n, figsize=(165 * pa.MM, h * pa.MM), squeeze=False)
    axes = axes[0]
    for ax, letter in zip(axes, "abc"):
        ax.grid(color="gray", alpha=0.7, linewidth=0.4, zorder=0)
        ax.text(-0.03, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right")
    return f, axes


def zero(ax):
    # the zero line is drawn at save time, and only where the data cross zero
    ax._zero = True


def series(ax, x, pts, color, label, shift=None, **kw):
    # means only; the text gives the uncertainty of every claim
    style = {k: v for k, v in {**MS, **kw}.items() if not k.startswith(("cap", "elin"))}
    ax.plot(np.asarray(x, dtype=float), [p[0] for p in pts], color=color, marker="o", label=label,
            zorder=3, **style)


def band(ax, p, color, label):
    ax.axhline(p[0], color=color, linewidth=1.2, linestyle="--", zorder=2, label=label)


def legend(f, axes, ncol=4):
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    order = sorted(range(len(l)), key=lambda i: ORDER.index(l[i]) if l[i] in ORDER else len(ORDER))
    h, l = [h[i] for i in order], [l[i] for i in order]
    f.legend(h, l, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 1.02), handlelength=1.8,
             columnspacing=1.6)


def save(f, name):
    for ax in f.axes:
        if getattr(ax, "_zero", False) and ax.dataLim.y0 < 0 < ax.dataLim.y1:
            ax.axhline(0, color="0.35", linewidth=0.7, zorder=1)
    f.tight_layout(pad=0.4, w_pad=2.2, rect=(0.015, 0, 1, 0.9))
    f.savefig(pa.FIG / f"{name}.pdf", dpi=600)
    f.savefig(pa.FIG / f"{name}.png", dpi=250)
    plt.close(f)


def fig_dial():
    """a: how much fine-tuning forgets against the binder-rate swing; b: what a memory buys."""
    d = pd.concat([pd.read_csv("results/e1_runs_main.csv"), pd.read_csv("results/f3_runs.csv")])
    qs = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    groups = [f"skew{q}" for q in qs]
    groups = [g for g in groups if (d.group == g).any()]
    x = [round(2 * float(g[4:]) - 1, 2) for g in groups]
    f, (a, b) = fig(2)

    ft = [two_se(d[(d.group == g) & (d.method == "Finetune")].forgetting) for g in groups]
    series(a, x, ft, FT_C, "Fine-Tuning", markeredgecolor=J_C, markeredgewidth=0.5)
    a.set_ylabel("Forgetting of Fine-Tuning (Points)")

    zero(b)
    series(b, x, [gain(d, {"group": g}, "ER", "Finetune") for g in groups], ER_C, "Replay", shift=("add", 0.012))
    series(b, x, [gain(d, {"group": g}, "PDCL_RS", "Finetune") for g in groups], PD_C, "PDCL", shift=("add", 0.012))
    b.set_ylabel("Gain Over Fine-Tuning (Points)")
    for ax in (a, b):
        ax.set_xlabel("Binder-Rate Swing Between Tasks")
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.axvline(0.2, color=J_C, linewidth=0.8, linestyle=":", zorder=1)
    a.text(0.22, 0.95, "Design Rounds", transform=a.get_xaxis_transform(), fontsize=7, color=J_C, va="top")
    legend(f, [b], ncol=2)
    save(f, "fig_scope_dial")


def fig_replay():
    """a, b: no fixed replay weight is safe on both kinds of stream; c: memory size."""
    d = pd.read_csv("results/e2_runs_stream.csv")
    ws = [0.01, 0.03, 0.1, 0.3, 1, 3]
    f, axes = fig(3)
    for ax, g, title in ((axes[0], "skew0.95", "Label Skew (skew:0.95)"), (axes[1], "aglen", "New Antigens (aglen)")):
        zero(ax)
        series(ax, ws, [gain(d, {"group": g}, f"ER__w{w:g}", "Finetune") for w in ws], ER_C, "Replay")
        band(ax, gain(d, {"group": g}, "PDCL_RS", "Finetune"), PD_C, "PDCL")
        ax.set_xscale("log")
        ax.set_xticks([0.01, 0.1, 1])
        ax.set_xticklabels(["0.01", "0.1", "1"])
        ax.minorticks_off()
        ax.set_xlabel("Fixed Replay Weight")
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("Gain Over Fine-Tuning (Points)")

    r = pd.read_csv("results/r1_runs.csv", dtype={"memory": str})
    r = r[r.group == "aglen"]
    mems = ["200", "1000", "3000", "full"]
    c = axes[2]
    zero(c)
    for m, col, lab in (("ER", ER_C, "Replay"), ("PDCL", PD_C, "PDCL")):
        pts = []
        for mem in mems:
            g = r[(r.memory == mem) & (r.method == m)].set_index("seed").final_acc
            ft = r[r.method == "Fine-tuning"].set_index("seed").final_acc
            pts.append(two_se((g - ft).dropna()))
        series(c, np.arange(4), pts, col, lab, shift=("add", 0.08))
    c.set_xticks(np.arange(4))
    c.set_xticklabels(["200", "1,000", "3,000", "All"])
    c.set_xlabel("Memory Size (Stored Examples)")
    c.set_title("New Antigens (aglen)", fontsize=8)
    legend(f, [axes[0]], ncol=2)
    save(f, "fig_scope_replay")


def fig_length():
    """a: a longer stream forgets more; b: what a memory of 1,000 buys; c: the weight dial at 16 tasks."""
    t1 = pd.read_csv("results/t1_runs.csv")
    t3 = pd.read_csv("results/t3_runs.csv")
    Ts = [2, 4, 8, 16]
    x = Ts
    f, (a, b, c) = fig(3)

    series(a, x, [two_se(t1[(t1["T"] == T) & (t1.arm == "Finetune")].forgetting) for T in Ts], FT_C,
           "Forgetting", markeredgecolor=J_C, markeredgewidth=0.5)
    series(a, x, [gain(t1, {"T": T}, "ERM", "Finetune", by="arm") for T in Ts], J_C,
           "Gap to Joint Training", linestyle="--")
    a.set_ylabel("Points")
    a.set_title("Fine-Tuning", fontsize=8)
    a.set_ylim(0, None)
    a.legend(loc="center right", fontsize=7, handlelength=1.6)

    zero(b)
    series(b, x, [gain(t1, {"T": T}, "ER__m1000", "Finetune", by="arm") for T in Ts], ER_C, "Replay", shift=("mul", 1.06))
    series(b, x, [gain(t1, {"T": T}, "PDCL_RS__m1000", "Finetune", by="arm") for T in Ts], PD_C, "PDCL", shift=("mul", 1.06))
    b.set_ylabel("Gain Over Fine-Tuning (Points)")
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ts)
        ax.set_xticklabels([str(T) for T in Ts])
        ax.minorticks_off()
        ax.set_xlabel("Tasks in the Stream")

    ws = ["0.01", "0.03", "0.1", "0.3", "1", "3"]
    t = t3[t3["T"] == 16]
    zero(c)
    series(c, [float(w) for w in ws], [gain(t, {}, f"ER__w{w}_m1000", "Finetune", by="arm") for w in ws], ER_C, "Replay")
    band(c, gain(t, {}, "PDCL_RS__m1000", "Finetune", by="arm"), PD_C, "PDCL")
    c.set_xscale("log")
    c.set_xticks([0.01, 0.1, 1])
    c.set_xticklabels(["0.01", "0.1", "1"])
    c.minorticks_off()
    c.set_xlabel("Fixed Replay Weight")
    c.set_title("16 Tasks, Memory 1,000", fontsize=8)
    b.set_title("Memory 1,000", fontsize=8)
    # one scale for b and c, so the spread across replay weights is read at its true size
    for ax in (b, c):
        ax.set_ylim(1.0, 3.6)
    legend(f, [b], ncol=2)
    save(f, "fig_scope_length")


def fig_safety():
    """Every default-PDCL setting against fine-tuning: paired mean over seeds / its standard error."""
    from scipy.stats import t as student
    c = pd.read_csv("results/safety_cells.csv")
    z = c["mean"] / c["se"]
    f, axes = plt.subplots(1, 1, figsize=(85 * pa.MM, 55 * pa.MM))
    ax = axes
    ax.grid(color="gray", alpha=0.7, linewidth=0.4, zorder=0)
    bins = np.arange(-4, 16.5, 1)
    ax.hist(z.clip(upper=16), bins=bins, color=PD_C, edgecolor="black", linewidth=0.5, zorder=3,
            label=f"PDCL − fine-tuning ({len(z)} settings)")
    xs = np.linspace(-4, 16, 400)
    ax.plot(xs, len(z) * student.pdf(xs, 9), color=J_C, linewidth=1.2, linestyle="--", zorder=4,
            label="Expected with no effect")
    for v in (-2, 2):
        ax.axvline(v, color="0.35", linewidth=0.7, linestyle=":", zorder=2)
    ax.set_xticks([-2, 0, 2, 5, 10, 15.5])
    ax.set_xticklabels(["−2", "0", "2", "5", "10", "≥15"])
    ax.set_xlabel("Paired Difference / Standard Error")
    ax.set_ylabel("Settings")
    ax.legend(loc="upper right", fontsize=7)
    f.tight_layout(pad=0.4)
    f.savefig(pa.FIG / "fig_scope_safety.pdf", dpi=600)
    f.savefig(pa.FIG / "fig_scope_safety.png", dpi=250)
    plt.close(f)


def main():
    pa.style()
    fig_dial()
    fig_replay()
    fig_length()
    fig_safety()
    print("wrote fig_scope_dial, fig_scope_replay and fig_scope_length in paper/figures")


if __name__ == "__main__":
    main()
