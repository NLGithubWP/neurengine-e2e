"""End-to-end experiments of NeurEngine (thesis, NeurRT chapter, integration section).

Five AI x DB queries = a SELECT stage (feature table built from the base tables) + a PREDICT
stage: Avito ad CTR over the next 1 / 3 / 7 days, Event user attendance, H&M item sales.

  e2e_fm.pdf     Exp 1, the query names the foundation model (TRAIN tabpfn ON ...) and asks for
                 candidate rows only: end-to-end time per query, PostgreSQL defaults vs NeurEngine
                 (NeurQO + feature cache + PREDICT pushdown), split into SELECT and PREDICT stage.
  e2e_ms.pdf     Exp 2, the query names no model (TRAIN ON ...): NeurEngine runs model selection.
                 Test MAE vs measured end-to-end time when the search budget grows 5 -> 80 s;
                 baseline = PostgreSQL defaults + training-based NAS (EA-NAS), same final training.
  e2e_exp_table.tex  the numbers of both figures.

Data: results/thesis/{prep,fm}.csv (or the folder in $E2E_DATA), written by e2e/run_all.sh
(seed 42, TabPFN median output). The thesis uses only e2e_fm.pdf and e2e_exp_table.tex; Exp 2 of
the thesis is plotted by plot_e2e_ms_val.py.
SELECT stage = mean of measured reps 1-2 (rep 0 warms caches); Exp 1 PREDICT = mean of reps 1-2.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType fonts
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.6,
})

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("E2E_DATA", HERE.parent / "results/thesis"))  # fm.csv, prep.csv

QUERIES = [("avito_1", "1-day CTR"), ("avito_3", "3-day CTR"), ("avito_7", "7-day CTR"),
           ("event", "User attendance"), ("hm", "Item sales")]
PANELS = [("Avito (ads)", ["avito_1", "avito_3", "avito_7"]),
          ("Event (social)", ["event"]),
          ("H&M (retail)", ["hm"])]
NAME = dict(QUERIES)
DATASET = {"avito_1": "Avito", "avito_3": "Avito", "avito_7": "Avito", "event": "Event", "hm": "H&M"}

# system colors, shared by both figures: baseline neutral gray, NeurEngine blue
SYS = {"base": ("Baseline", "#9a9a9a"), "ne": ("NeurEngine", "#1b64be")}
TEXT, TEXT2, GRID = "#000000", "#555555", "#e6e6e6"


def style(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT)
    ax.tick_params(colors=TEXT, length=2.5, width=0.6)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def select_stage() -> dict:
    """(cfg, query) -> SELECT-stage seconds, mean over measured reps."""
    p = pd.read_csv(DATA / "prep.csv")
    p = p[p["rep"] > 0]
    per_rep = p.groupby(["cfg", "query", "rep"])["ms"].sum() / 1000
    return per_rep.groupby(["cfg", "query"]).mean().to_dict()


def predict_stage() -> pd.DataFrame:
    f = pd.read_csv(DATA / "fm.csv")
    f = f[f["rep"] > 0]
    return f.groupby(["cfg", "query"]).agg(predict_s=("predict_ms", lambda s: s.mean() / 1000),
                                          mae=("mae", "mean"), n_fed=("n_fed", "first"),
                                          n_test=("n_test_cand", "first"))


# ---------------------------------------------------------------- Exp 1 figure

# NeurQO-paper bar style: pastel fill, black edge, one hatch per system (NeurEngine yellow //);
# the darker shade is data retrieval and the lighter shade model serving
BAR = {"base": dict(dark="#6ab7ff", light="#d2e9ff", hatch="oo"),
       "ne": dict(dark="#f4e66a", light="#fbf6cf", hatch="//")}
EDGE = dict(edgecolor="black", linewidth=1.0)


def style_bars(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("black")
    ax.tick_params(axis="both", length=0, colors=TEXT)
    ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.8, zorder=1)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)


def fig_fm() -> None:
    sel, pred = select_stage(), predict_stage()
    ratios = [len(qs) for _, qs in PANELS]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), gridspec_kw=dict(width_ratios=ratios, wspace=0.22))
    w, gap = 0.34, 0.06
    plt.rcParams["hatch.linewidth"] = 0.8
    for ax, (title, qs) in zip(axes, PANELS):
        top = 0.0
        ticks, ticklabels = [], []
        for i, q in enumerate(qs):
            tot = {}
            for k, cfg in enumerate(("base", "ne")):
                x = i + (k - 0.5) * (w + gap)
                s, p = sel[(cfg, q)], pred.loc[(cfg, q), "predict_s"]
                st = BAR[cfg]
                ax.bar(x, s, w, color=st["dark"], hatch=st["hatch"], zorder=3, **EDGE)
                ax.bar(x, p, w, bottom=s, color=st["light"], hatch=st["hatch"], zorder=3, **EDGE)
                tot[cfg] = s + p
                top = max(top, s + p)
                ticks.append(x)
                ticklabels.append(SYS[cfg][0])
            ax.annotate(f"{tot['base'] / tot['ne']:.1f}×", (i + 0.5 * (w + gap), tot["ne"]),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.8, fontweight="bold", color=TEXT)
            # workload name under the pair of system names
            ax.annotate(NAME[q], (i, 0), xycoords=("data", "axes fraction"), xytext=(0, -30),
                        textcoords="offset points", ha="center", va="top", fontsize=7.8, color=TEXT)
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticklabels, color=TEXT, fontsize=6.4, rotation=28, ha="right",
                           rotation_mode="anchor")
        ax.set_xlim(-0.6, len(qs) - 0.4)
        ax.set_ylim(0, top * 1.12)
        ax.set_title(title, color=TEXT, fontsize=8.5)
        style_bars(ax)
    axes[0].set_ylabel("End-to-end time (s)", color=TEXT, fontsize=8.5)
    handles = [Patch(facecolor=BAR["base"]["dark"], hatch=BAR["base"]["hatch"], label="Baseline", **EDGE),
               Patch(facecolor=BAR["ne"]["dark"], hatch=BAR["ne"]["hatch"], label="NeurEngine", **EDGE),
               Patch(facecolor="#9a9a9a", label="Data retrieval (darker)", **EDGE),
               Patch(facecolor="#e4e4e4", label="Model serving (lighter)", **EDGE)]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.14),
               handlelength=1.5, handletextpad=0.5, columnspacing=1.4, fontsize=7.6)
    fig.savefig(HERE / "e2e_fm.pdf", bbox_inches="tight")
    fig.savefig(HERE / "e2e_fm.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Exp 2 figure

def sweep_points() -> pd.DataFrame:
    sel = select_stage()
    s = pd.read_csv(DATA / "sweep.csv")
    s["cfg"] = s["strategy"].map({"eanas": "base", "ptnas": "ne"})
    s["select_s"] = [sel[(c, q)] for c, q in zip(s["cfg"], s["query"])]
    # time of the query without training the selected architecture: the search budget
    # covers only the search, and the selected architecture is trained afterwards
    s["total_s"] = s["select_s"] + s["predict_ms"] / 1000 - s["final_s"]
    return s.sort_values(["query", "cfg", "budget"])


BUDGETS = [5, 10, 20, 40, 80]
SIZE = dict(zip(BUDGETS, [9, 17, 27, 40, 56]))  # marker area (pt^2) grows with the search budget


def fig_ms() -> None:
    s = sweep_points()
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.0), gridspec_kw=dict(wspace=0.5))
    label = {"base": "Baseline (training-based NAS)", "ne": "NeurEngine (NeurMO)"}
    marker = {"base": "o", "ne": "s"}
    for ax, (q, qname) in zip(axes, QUERIES):
        d = s[s["query"] == q]
        for cfg in ("base", "ne"):
            c = d[d["cfg"] == cfg]
            ax.scatter(c["total_s"], c["mae"], s=[SIZE[int(b)] for b in c["budget"]], color=SYS[cfg][1],
                       marker=marker[cfg], edgecolors="white", linewidths=0.5, zorder=3)
        # y axis starts at zero: the MAE differences between the systems (within a few
        # percent) are shown at their true scale rather than magnified
        hi = d["mae"].max()
        ax.set_ylim(0, hi * 1.45)
        decimals = max(2, -int(math.floor(math.log10(hi))) + 1)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter(f"%.{decimals}f"))
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        # time saved: mean end-to-end time over the budgets, baseline -> NeurEngine
        tb = d.loc[d["cfg"] == "base", "total_s"].mean()
        tn = d.loc[d["cfg"] == "ne", "total_s"].mean()
        y = ax.get_ylim()[1] - 0.1 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        ax.annotate("", xy=(tn, y), xytext=(tb, y),
                    arrowprops=dict(arrowstyle="-|>", color=TEXT, linewidth=0.8, mutation_scale=7))
        txt = f"{tb / tn:.1f}× faster" if tb / tn >= 1.05 else "same time"
        ax.annotate(txt, ((tb + tn) / 2, y), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.6, color=TEXT, fontweight="bold")
        xmin, xmax = d["total_s"].min(), d["total_s"].max()
        pad = 0.08 * (xmax - xmin)
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_title(f"{DATASET[q]}\n{qname}", color=TEXT, fontsize=7.6, linespacing=1.15)
        ax.tick_params(labelsize=6.8)
        style(ax, grid_axis="both")
    axes[0].set_ylabel("Test MAE (lower is better)", color=TEXT)
    fig.supxlabel("Time of the query (s): data retrieval + model search + model serving",
                  fontsize=7.4, color=TEXT, y=-0.1)
    handles = [Line2D([], [], color=SYS[c][1], marker=marker[c], markersize=4.5, linestyle="none",
                      markeredgecolor="white", label=label[c]) for c in ("base", "ne")]
    handles.append(Line2D([], [], linestyle="none", label="     Search budget (s):"))
    handles += [Line2D([], [], color="#777777", marker="o", markersize=math.sqrt(SIZE[b]), linestyle="none",
                       markeredgecolor="white", label=f"{b}") for b in BUDGETS]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.16), columnspacing=0.7, handletextpad=0.2, handlelength=1.0)
    fig.savefig(HERE / "e2e_ms.pdf", bbox_inches="tight")
    fig.savefig(HERE / "e2e_ms.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_ms_bar() -> None:
    """Exp 2 in the style of Exp 1: per-stage time averaged over the five search budgets
    (data retrieval, model search, model serving; training the selected architecture
    after the search is excluded, since the budget bounds only the search)."""
    s = sweep_points()
    s["serve_s"] = s["predict_ms"] / 1000 - s["search_s"] - s["final_s"]
    m = s.groupby(["cfg", "query"])[["select_s", "search_s", "serve_s", "total_s"]].mean()
    ratios = [len(qs) for _, qs in PANELS]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw=dict(width_ratios=ratios, wspace=0.28))
    w, gap = 0.36, 0.08
    for ax, (title, qs) in zip(axes, PANELS):
        top = 0.0
        ticks, ticklabels = [], []
        for i, q in enumerate(qs):
            tot = {}
            for k, cfg in enumerate(("base", "ne")):
                x = i + (k - 0.5) * (w + gap)
                r = m.loc[(cfg, q)]
                color = SYS[cfg][1]
                ax.bar(x, r.select_s, w, color=color, edgecolor=color, linewidth=0.6, zorder=2)
                ax.bar(x, r.search_s, w, bottom=r.select_s, color="white", edgecolor=color,
                       hatch="....", linewidth=0.6, zorder=2)
                ax.bar(x, r.serve_s, w, bottom=r.select_s + r.search_s, color="white", edgecolor=color,
                       hatch="//////", linewidth=0.6, zorder=2)
                tot[cfg] = r.total_s
                top = max(top, r.total_s)
                ticks.append(x)
                ticklabels.append(SYS[cfg][0])
            ratio = tot["base"] / tot["ne"]
            ax.annotate(f"{ratio:.1f}×" if ratio >= 1.05 else "same", (i + 0.5 * (w + gap), tot["ne"]),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.5, fontweight="bold", color=TEXT)
            ax.annotate(NAME[q], (i, 0), xycoords=("data", "axes fraction"), xytext=(0, -31),
                        textcoords="offset points", ha="center", va="top", fontsize=7.6, color=TEXT)
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticklabels, color=TEXT, fontsize=6.2, rotation=28, ha="right",
                           rotation_mode="anchor")
        ax.set_xlim(-0.6, len(qs) - 0.4)
        ax.set_ylim(0, top * 1.1)
        ax.set_title(title, color=TEXT)
        style(ax)
    axes[0].set_ylabel("End-to-end time (s)", color=TEXT)
    handles = [Patch(facecolor="#555555", edgecolor="#555555", label="Data retrieval"),
               Patch(facecolor="white", edgecolor="#555555", hatch="....", label="Model search"),
               Patch(facecolor="white", edgecolor="#555555", hatch="//////", label="Model serving")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07),
               handlelength=1.8, columnspacing=2.0)
    fig.savefig(HERE / "e2e_ms_bar.pdf", bbox_inches="tight")
    fig.savefig(HERE / "e2e_ms_bar.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(m.round(1))


# ---------------------------------------------------------------- table

def table() -> None:
    """Per-stage time of Exp 1.  Both systems return the same predictions (MAE equal up to
    GPU mixed-precision rounding), so the table reports time only."""
    sel, pred = select_stage(), predict_stage()
    rows = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
            r"& & \multicolumn{3}{c}{Baseline} & \multicolumn{3}{c}{NeurEngine} & \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            r"Dataset & Query & Retrieval (s) & Serving (s) & Total (s) & Retrieval (s) & Serving (s) & Total (s) & Speedup \\",
            r"\midrule"]
    for q, qname in QUERIES:
        b = (sel[("base", q)], pred.loc[("base", q), "predict_s"])
        n = (sel[("ne", q)], pred.loc[("ne", q), "predict_s"])
        ds = DATASET[q].replace("&", "\\&")
        rows.append(f"{ds} & {qname} & {b[0]:.1f} & {b[1]:.1f} & {sum(b):.1f} & "
                    f"{n[0]:.1f} & {n[1]:.1f} & {sum(n):.1f} & {sum(b) / sum(n):.1f}$\\times$ \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "e2e_exp_table.tex").write_text("\n".join(rows) + "\n")


def report() -> None:
    sel, pred = select_stage(), predict_stage()
    print("Exp 1 (FM, candidate rows)")
    for q, qname in QUERIES:
        b, n = pred.loc[("base", q)], pred.loc[("ne", q)]
        tb, tn = sel[("base", q)] + b.predict_s, sel[("ne", q)] + n.predict_s
        print(f"  {q:8s} SELECT {sel[('base', q)]:7.1f} -> {sel[('ne', q)]:7.1f}  PREDICT {b.predict_s:6.1f} -> "
              f"{n.predict_s:6.1f}  total {tb:7.1f} -> {tn:7.1f} ({tb / tn:.1f}x)  "
              f"MAE {b.mae:.4f} -> {n.mae:.4f}  rows fed {b.n_fed} -> {n.n_fed}")
    if (DATA / "sweep.csv").exists():
        s = sweep_points()
        print("Exp 2 (model selection)")
        print(s[["query", "cfg", "budget", "select_s", "search_s", "final_s", "total_s", "mae"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}" if v < 1 else f"{v:.1f}"))


if __name__ == "__main__":
    report()
    fig_fm()
    table()
    if (DATA / "sweep.csv").exists():
        fig_ms()
        fig_ms_bar()
