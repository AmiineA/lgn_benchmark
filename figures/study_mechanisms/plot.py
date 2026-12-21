#!/usr/bin/env python3
"""Figure 2 of report/study (fig:mech): big-M, unstable units, nonzeros and
root gap against depth and width. Reads only data.json.

    python figures/study_mechanisms/plot.py
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, ScalarFormatter

HERE = Path(__file__).resolve().parent
COPY_TO = [HERE.parents[1] / "report" / "study" / "fig",
           HERE.parents[1] / "report" / "content" / "fig"]

# ---- appearance: edit here ------------------------------------------------
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
SERIES = {"milp": ("LGN (our MILP)", "#257de0", "o"),
          "omlt": ("Trained ReLU, valid inputs (OMLT)", "#f47230", "s"),
          # same LGNs as "milp", encoded as their ReLU embedding (E3, depth only)
          "omlt_embed": ("LGN as ReLU embedding (OMLT)", "#d63f8c", "v")}
LINESTYLE = {"adult": ("Adult", "-"), "credit_card": ("Credit Card", (0, (3, 2)))}
PANELS = (("bigm", "Median big-M, last layer", "log"), ("unstable_pct", "Unstable units (%)", None),
          ("nonzeros", "Nonzeros", "log"), ("root_gap_pct", "Root gap (%)", None))
FIGSIZE = (7.0, 3.8)
LINE_W, MARKER_SIZE = 1.6, 4.5
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
# ---------------------------------------------------------------------------


def main():
    D = json.loads((HERE / "data.json").read_text())["panels"]
    fig, axs = plt.subplots(2, 4, figsize=FIGSIZE)
    for row, axis in enumerate(("depth", "width")):
        for col, (key, title, scale) in enumerate(PANELS):
            ax, xs_all = axs[row, col], set()
            for m, (_, color, mk) in SERIES.items():
                for ds, (_, ls) in LINESTYLE.items():
                    pts = D[axis][key].get(m, {}).get(ds)
                    if not pts:
                        continue
                    xs_all |= {x for x, _ in pts}
                    ax.plot(*zip(*pts), color=color, ls=ls, lw=LINE_W, marker=mk,
                            ms=MARKER_SIZE, mec="white", mew=0.6)
            if scale:
                ax.set_yscale(scale)
                lo, hi = ax.get_ylim()
                if hi / lo < 30:      # under two decades: label 1-2-5 steps
                    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                    ax.yaxis.set_major_formatter(ScalarFormatter())
            else:
                ax.set_ylim(0, 106)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            xs = sorted(xs_all)
            if axis == "width":
                ax.set_xscale("log", base=2)
                ax.tick_params(axis="x", labelsize=6)
            ax.set_xticks(xs, [str(x) for x in xs])
            ax.minorticks_off()
            if row == 0:
                ax.set_title(title, fontsize=8.5)
            ax.set_xlabel("Hidden layers" if axis == "depth" else "Units or gates per layer")
    keys = [Line2D([], [], color=c, marker=mk, lw=LINE_W, ms=MARKER_SIZE, mec="white",
                   mew=0.6, label=label) for label, c, mk in SERIES.values()]
    ds_keys = [Line2D([], [], color=INK, ls=ls, lw=1.4, label=name)
               for name, ls in LINESTYLE.values()]
    # the legend fills column by column: series on the first row, datasets below
    keys = [keys[0], ds_keys[0], keys[1], ds_keys[1], keys[2]]
    fig.legend(handles=keys, loc="upper center", ncol=3, frameon=False, handlelength=3.2,
               columnspacing=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.90), w_pad=0.6)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 170})):
        f = HERE / f"study_mechanisms.{ext}"
        fig.savefig(f, **kw)
        for d in COPY_TO:
            if d.is_dir():                   # the report is not part of the code release
                shutil.copy(f, d / f.name)
    print("wrote", HERE / "study_mechanisms.pdf")


if __name__ == "__main__":
    main()
