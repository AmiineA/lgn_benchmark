#!/usr/bin/env python3
"""Figure fig:tradeoff of report/content: robustness against audit
time, one panel per dataset, ten seeds. Reads only data.json.

    python figures/tradeoff/plot.py

Each model is one point: x = mean over seeds of the per-seed median audit time
(log scale), y = mean over seeds of the per-seed mean r* over exact points. The
dashed staircase is the Pareto front (computed here from the plotted points).
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
COPY_TO = [HERE.parents[1] / "report" / "draft" / "figs",
           HERE.parents[1] / "report" / "content" / "fig"]

# ---- appearance: edit here ------------------------------------------------
DATASETS = [("adult", "Adult"), ("credit_card", "Credit Card"), ("compas", "COMPAS"),
            ("german_credit", "German Credit"), ("phishing", "Phishing")]
COLOR = {"LGN": "#2a78d6", "ReLU": "#eb6834", "Trees": "#1baf7a"}
XMAX = 250.0          # seconds; the time limit, 60 s, must stay inside
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
# ---------------------------------------------------------------------------


def pareto(points):
    """Indices of points not dominated (higher r*, lower time)."""
    keep = []
    for i, (t, r) in enumerate(points):
        if not any((t2 <= t and r2 >= r) and (t2 < t or r2 > r)
                   for j, (t2, r2) in enumerate(points) if j != i):
            keep.append(i)
    return sorted(keep, key=lambda i: points[i][0])


def main():
    D = json.loads((HERE / "data.json").read_text())["datasets"]
    plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.4))
    axes = axes.ravel()
    for ax, (ds, title) in zip(axes, DATASETS):
        rows = [(m["family"], m["model"], m["marker"], m["r_mean"], m["r_std"],
                 m["time_s"], m["certified"]) for m in D[ds]["models"]]
        front = pareto([(row[5], row[3]) for row in rows])
        ft = [rows[i][5] for i in front] + [XMAX]
        fr = [rows[i][3] for i in front] + [rows[front[-1]][3]]
        ax.plot(ft, fr, drawstyle="steps-post", ls=(0, (3, 2)), lw=0.6, color=MUTED, alpha=0.5, zorder=1)
        for fam, short, mk, rm, rs, tm, cert in rows:
            ax.scatter(tm, rm, s=26, marker=mk, color=COLOR[fam], edgecolor="#fcfcfb",
                       linewidth=1.2, zorder=3)
        # One label per cluster of same-family points that sit on top of each
        # other ("S/M/L"), so labels never overprint.
        lo, hi = ax.get_ylim()
        span = hi - lo
        groups = []
        for row in rows:
            for g in groups:
                if g[0][0] == row[0] and all(abs(np.log10(row[5] / o[5])) < 0.17 and
                                             abs(row[3] - o[3]) < 0.07 * span for o in g):
                    g.append(row)
                    break
            else:
                groups.append([row])
        for g in groups:
            top = max(g, key=lambda o: o[3])
            label = "/".join(o[1] for o in sorted(g, key=lambda o: "SML".find(o[1])))
            if top[6] < 0.999:
                label += "$^\\dagger$"
            ax.annotate(label, (top[5], top[3]), xytext=(4, 3), textcoords="offset points",
                        fontsize=6.3, color=INK2, zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(4e-4, XMAX)
        ax.set_xticks([1e-3, 1e-1, 10])
        ax.set_xticklabels(["1 ms", "0.1 s", "10 s"])
        ax.minorticks_off()
        ax.set_title(title, fontsize=8.5, color=INK, loc="left", pad=4)
        ax.grid(True, which="major", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[3:5]:
        ax.set_xlabel("audit time per point (log scale)")
    for ax in (axes[0], axes[3]):
        ax.set_ylabel(r"robustness $r^\star$ (mean)")

    leg = axes[5]
    leg.axis("off")
    handles = [Line2D([], [], marker="o", ls="", color=COLOR["LGN"], ms=5, label="LGN (S / M / L)"),
               Line2D([], [], marker="o", ls="", color=COLOR["ReLU"], ms=5, label="ReLU (S / M / L)"),
               Line2D([], [], marker="^", ls="", color=COLOR["Trees"], ms=5, label="Decision tree (DT)"),
               Line2D([], [], marker="s", ls="", color=COLOR["Trees"], ms=5, label="Random forest (RF)"),
               Line2D([], [], marker="D", ls="", color=COLOR["Trees"], ms=4.5, label="XGBoost (XGB)"),
               Line2D([], [], ls=(0, (3, 2)), color=MUTED, lw=0.6, alpha=0.5, label="Pareto front")]
    leg.legend(handles=handles, loc="center left", frameon=False, fontsize=7.2,
               labelcolor=INK, handletextpad=0.6, borderaxespad=0)
    leg.text(0.0, 0.08, "$^\\dagger$ time limit reached\non some points",
             transform=leg.transAxes, fontsize=6.5, color=INK2)
    fig.tight_layout(w_pad=1.2, h_pad=1.6)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 200})):
        f = HERE / f"tradeoff.{ext}"
        fig.savefig(f, bbox_inches="tight", **kw)
        for d in COPY_TO:
            if d.is_dir():                   # the report is not part of the code release
                shutil.copy(f, d / f.name)
    print("wrote", HERE / "tradeoff.pdf")


if __name__ == "__main__":
    main()
