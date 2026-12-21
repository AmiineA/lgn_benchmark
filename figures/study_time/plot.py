#!/usr/bin/env python3
"""Figure fig:time of report/content (and report/study): solver time and share solved, depth and
width sweeps. Reads only data.json (made by figures/export_data.py).

    python figures/study_time/plot.py
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COPY_TO = [HERE.parents[1] / "report" / "study" / "fig",
           HERE.parents[1] / "report" / "content" / "fig"]   # where the report reads it

# ---- appearance: edit here ------------------------------------------------
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
SERIES = {"milp": ("LGN (our MILP)", "#257de0", "o"),
          "omlt": ("Trained ReLU, valid inputs (OMLT)", "#f47230", "s"),
          "omlt_relaxed": ("Trained ReLU, relaxed inputs (OMLT)", "#00b894", "^"),
          "mipverify": ("MIPVerify", "#8a1c5c", "D")}
DATASETS = {"adult": "Adult", "credit_card": "Credit Card"}
FIGSIZE = (7.0, 3.8)
LINE_W, MARKER_SIZE, BAND_ALPHA = 1.6, 4.5, 0.15
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
# ---------------------------------------------------------------------------


def style(ax, axis, xs):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if axis == "width":
        ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.minorticks_off()


def main():
    D = json.loads((HERE / "data.json").read_text())
    limit = D["limit_s"]
    fig, axs = plt.subplots(2, 4, figsize=FIGSIZE, sharex="col", sharey="row")
    for col, P in enumerate(D["panels"]):
        a, b = axs[:, col]
        xs_all = set()
        for m, (label, color, mk) in SERIES.items():
            s = P["series"].get(m)
            if not s or not s["x"]:
                continue
            xs_all |= set(s["x"])
            a.fill_between(s["x"], s["q25"], s["q75"], color=color, alpha=BAND_ALPHA, lw=0)
            a.plot(s["x"], s["median"], color=color, lw=LINE_W, marker=mk, ms=MARKER_SIZE,
                   mec="white", mew=0.6, label=label)
            b.plot(s["x"], s["solved_pct"], color=color, lw=LINE_W, marker=mk,
                   ms=MARKER_SIZE, mec="white", mew=0.6)
        a.set_yscale("log")
        a.axhline(limit, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        for ax in (a, b):
            style(ax, P["axis"], sorted(xs_all))
        b.tick_params(axis="x", labelsize=6 if P["axis"] == "width" else 8)
        b.set_ylim(-4, 106)
        b.set_xlabel("Hidden layers" if P["axis"] == "depth" else "Units or gates per layer")
        a.set_title(f"{DATASETS[P['dataset']]}, {P['axis']}", fontsize=8.5)
    axs[0, 0].set_ylabel("Time (s)")
    axs[1, 0].set_ylabel(f"Solved in {limit:g} s (%)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2,
               frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=0.6)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 170})):
        f = HERE / f"study_time.{ext}"
        fig.savefig(f, **kw)
        for d in COPY_TO:
            if d.is_dir():                   # the report is not part of the code release
                shutil.copy(f, d / f.name)
    print("wrote", HERE / "study_time.pdf")


if __name__ == "__main__":
    main()
