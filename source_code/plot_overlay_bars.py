#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import matplotlib.pyplot as plt
import pandas as pd

X     = [0.1376, 1.0976, 2.5776, 5.7176, 15.0376, 19.7176]
TOTAL = [507.5, 510.06, 503.16, 516.47, 514.88, 549.1]    
SUB   = [97.91, 116.02, 108.12, 89.57, 111.92, 126.36]    

TITLE         = "Demand Heterogeneity vs Total Time"
XLABEL        = "Demand Variance"
YLABEL        = "Total Time"
TOTAL_LABEL   = "Total Time"
SUB_LABEL     = "Reloading Time"

OUT_PNG       = "overlay_bars.png"   # saved next to this script
SHOW_VALUES   = False                # set True to print values on bars

COLOR_TOTAL = "#1f77b4"   # blue
COLOR_SUB   = "#ff7f0e"   # orange
WIDTH_TOTAL = 0.80
WIDTH_SUB   = 0.35


def _render(X, TOTAL, SUB, title=TITLE, xlabel=XLABEL, ylabel=YLABEL,
            total_label=TOTAL_LABEL, sub_label=SUB_LABEL,
            out_png=OUT_PNG, show_values=SHOW_VALUES, show=True):
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 11,
    })

    pos = range(len(X))
    fig, ax = plt.subplots(figsize=(12, 7))

    bars_total = ax.bar(pos, TOTAL, width=WIDTH_TOTAL,
                        color=COLOR_TOTAL, label=total_label, zorder=2)
    bars_sub = ax.bar(pos, SUB, width=WIDTH_SUB,
                      color=COLOR_SUB, label=sub_label, zorder=3)

    ax.set_xticks(list(pos))
    ax.set_xticklabels([str(x) for x in X])
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=15, pad=15)

    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(TOTAL) * 1.10)

    ax.legend(loc="upper right", fontsize=12, frameon=True)

    if show_values:
        for b in list(bars_total) + list(bars_sub):
            h = b.get_height()
            ax.annotate(f"{h:.0f}", (b.get_x() + b.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        print(f"Saved: {out_png}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_from_csv(csv_path, out_png=None, show=True):
    df = pd.read_csv(csv_path).sort_values("avg_sigma2").reset_index(drop=True)
    x     = [round(v, 2) for v in df["avg_sigma2"].tolist()]
    total = df["avg_objective"].tolist()
    sub   = df["avg_depot_revisit_time"].tolist()
    if out_png is None:
        out_png = os.path.join(os.path.dirname(csv_path) or ".", "overlay_bars.png")
    _render(x, total, sub, out_png=out_png, show=show)


def main():
    _render(X, TOTAL, SUB)


if __name__ == "__main__":
    main()
