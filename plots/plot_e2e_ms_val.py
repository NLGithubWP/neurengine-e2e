"""Experiment 2 of the end-to-end evaluation (thesis, NeurRT chapter): the user names no model
(TRAIN ON *), and the system selects one within a search budget.

  e2e_ms_val.pdf  validation MAE (after final training) of the best model found so far vs the
                  search budget, for NeurMO and two baselines: training-based selection (train
                  models one by one to completion, keep the best) and EA-NAS (3-epoch evaluation).

Data: results/thesis/e2e_ms_val.json (or the folder in $E2E_DATA), written by e2e/exp2_curves.py:
a pool of 35 models trained once per query (arch_pool.py, seed 42), searches simulated by table
lookup (sim_search.py), median over 100 seeds; NeurMO with M/K = 30, U = 2, eta = 3.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType fonts
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6,
})

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("E2E_DATA", HERE.parent / "results/thesis"))  # e2e_ms_val.json
TEXT, GRID = "#000000", "#e6e6e6"
TITLES = {"avito_1": "Avito\n1-day CTR", "avito_3": "Avito\n3-day CTR", "avito_7": "Avito\n7-day CTR",
          "event": "Event\nuser attendance", "hm": "H&M\nitem sales"}
SERIES = [  # key, label, color, marker, line style
    ("b1", "Baseline 1: training-based selection", "#8c8c8c", "o", "-"),
    ("b2", "Baseline 2: EA-NAS", "#bdbdbd", "^", "--"),
    ("nm", "NeurEngine (NeurMO)", "#1b64be", "s", "-"),
]


def main() -> None:
    d = json.loads((DATA / "e2e_ms_val.json").read_text())
    budgets = d["budgets"]
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.4), gridspec_kw=dict(wspace=0.6))
    for ax, (q, title) in zip(axes, TITLES.items()):
        x = d["queries"][q]
        for key, label, color, marker, ls in SERIES:
            pts = [(b, y) for b, y in zip(budgets, x[key]["val"]) if y is not None]
            ax.plot([b for b, _ in pts], [y for _, y in pts], color=color, ls=ls, lw=1.4, marker=marker,
                    ms=3.2, label=label, zorder=4 if key == "nm" else 3, clip_on=False)
        ax.axhline(x["pool"]["median_val"], color="#9a9a9a", ls=":", lw=0.9, label="Median model in the pool")
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.8, 100)
        ax.set_xticks([1, 5, 20, 80])
        ax.set_xticklabels(["1", "5", "20", "80"])
        ax.set_xticks([2, 10, 40], minor=True)
        ax.tick_params(which="minor", labelbottom=False, length=1.5, width=0.5)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(title, pad=4)
        ax.set_xlabel("Search budget (s)")
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT, length=2.5, width=0.6, pad=1.5)
    axes[0].set_ylabel("Validation MAE of the\nbest model so far")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.01), handlelength=2.0, columnspacing=1.0)
    fig.subplots_adjust(left=0.105, right=0.99, top=0.73, bottom=0.17)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"e2e_ms_val.{ext}", dpi=200)


if __name__ == "__main__":
    main()
