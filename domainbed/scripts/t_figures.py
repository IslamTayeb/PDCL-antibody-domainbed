"""Figures for T1 (stream length) and T2 (constraints measured off the memory).

    python -m domainbed.scripts.t_figures

Reads results/t1_runs.csv and results/t2_runs.csv and writes
paper/figures/fig_t1_tasks.pdf and paper/figures/fig_t2_constraints.pdf.
Error bars are two standard errors over seeds, the pass criterion of both
experiments, so a bar or point that excludes zero is a real difference.
"""

import numpy as np
import pandas as pd

from domainbed.scripts import paper_assets as pa

TS = (2, 4, 8, 16)
PURPLE = "#8d7ca6"


def paired(d, a, b, T, value="final_acc"):
    g = d[(d["T"] == T) & d["arm"].isin([a, b])]
    w = g.pivot_table(index="seed", columns="arm", values=value)
    x = (w[a] - w[b]).dropna()
    return x.mean(), 2 * x.std(ddof=1) / np.sqrt(len(x))


def mean2se(d, arm, T, value="final_acc"):
    x = d[(d["T"] == T) & (d["arm"] == arm)][value]
    return x.mean(), 2 * x.std(ddof=1) / np.sqrt(len(x))


def tag(ax, text):
    ax.text(0.03, 0.95, text, transform=ax.transAxes, va="top", fontsize=8)


def line(ax, xs, pairs, color, label, **kw):
    m = [p[0] for p in pairs]
    e = [p[1] for p in pairs]
    ax.errorbar(xs, m, yerr=e, color=color, marker="o", capsize=2, label=label, **kw)


def fig_t1(d):
    fig, (a, b, c) = pa.panels(3, h=62)
    x = np.arange(len(TS))

    line(a, x, [mean2se(d, "Finetune", T, "forgetting") for T in TS], pa.ORANGE, "Fine-tuning")
    line(a, x, [paired(d, "ERM", "Finetune", T) for T in TS], pa.NIGHT, "Joint − fine-tuning", linestyle="--")
    a.axhline(0, color=pa.GREY, linewidth=0.6)
    a.set_ylabel("Points")

    for ax, mem in ((b, 200), (c, 1000)):
        line(ax, x, [paired(d, f"ER__m{mem}", "Finetune", T) for T in TS], pa.CYAN, "Replay − fine-tuning")
        line(ax, x, [paired(d, f"PDCL_RS__m{mem}", "Finetune", T) for T in TS], pa.RED, "PDCL − fine-tuning")
        line(ax, x, [paired(d, f"PDCL_RS__m{mem}", f"ER__m{mem}", T) for T in TS], PURPLE,
             "PDCL − replay", linestyle=":")
        ax.axhline(0, color=pa.GREY, linewidth=0.6)
        ax.set_ylabel("Final Accuracy (points)")
        tag(ax, f"Memory {mem:,}")
    lo = min(ax.get_ylim()[0] for ax in (b, c))
    hi = max(ax.get_ylim()[1] for ax in (b, c))
    for ax in (b, c):
        ax.set_ylim(lo, hi)
    for ax in (a, b, c):
        ax.set_xticks(x)
        ax.set_xticklabels([str(T) for T in TS])
        ax.set_xlabel("Tasks in the Stream")
    pa.top_legend(a, ncol=1)
    b.legend(loc="lower left", fontsize=6.5, handlelength=1.6)
    pa.save(fig, "fig_t1_tasks")


def fig_t2(d):
    fig, (a, b) = pa.panels(2, h=62)
    arms = [("ER__m{m}", "Replay (w = 1)", pa.CYAN),
            ("PDCL_RS__m{m}", "PDCL", pa.RED), ("PDCL_RS__split_m{m}", "PDCL, held-out", PURPLE),
            ("PDCL_RS__val_m{m}", "PDCL, oracle", pa.NIGHT)]
    width = 0.16
    for ax, mem in ((a, 200), (b, 1000)):
        for i, (pat, label, color) in enumerate(arms):
            arm = pat.format(m=mem)
            ms = [paired(d, arm, "Finetune", T) for T in (4, 16)]
            ax.bar(np.arange(2) + (i - 1.5) * width, [p[0] for p in ms], width,
                   yerr=[p[1] for p in ms], color=color, edgecolor="black", linewidth=0.4,
                   capsize=2, label=label, zorder=3)
        ax.axhline(0, color=pa.GREY, linewidth=0.6)
        ax.set_xticks(np.arange(2))
        ax.set_xticklabels(["4 Tasks", "16 Tasks"])
        ax.set_ylabel("Final Accuracy − Fine-tuning (points)")
        tag(ax, f"Memory {mem:,}")
    lo = min(ax.get_ylim()[0] for ax in (a, b))
    hi = max(ax.get_ylim()[1] for ax in (a, b))
    for ax in (a, b):
        ax.set_ylim(lo, hi * 1.25)
    pa.top_legend(a, ncol=4)
    pa.save(fig, "fig_t2_constraints")


def main():
    pa.style()
    fig_t1(pd.read_csv("results/t1_runs.csv"))
    fig_t2(pd.read_csv("results/t2_runs.csv"))
    print("wrote paper/figures/fig_t1_tasks.pdf and paper/figures/fig_t2_constraints.pdf")


if __name__ == "__main__":
    main()
