#!/usr/bin/env python3
"""
Robustness against audit time, one panel per dataset, over the ten seeds.

    python scripts/plot_tradeoff.py --out report/draft/figs/tradeoff.pdf

Each model is one point: x = audit time per point (mean over seeds of the
per-seed median, log scale), y = r* (mean over seeds of the per-seed mean over
the points solved exactly). LGN times are ClearLGN's. The dashed staircase is the Pareto
front: the models no other model beats on both axes.

Colour carries the family (LGN, ReLU, trees) and marker shape plus a text
label carry the model, so no identity rests on colour alone.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
R, S = REPO / "results" / "robustness", REPO / "results" / "selected_models"
DATASETS = [("adult", "Adult"), ("credit_card", "Credit Card"), ("compas", "COMPAS"),
            ("german_credit", "German Credit"), ("phishing", "Phishing")]
SEEDS = range(10)

# Reference palette, light mode, categorical slots 1-3 (validated all-pairs).
COLOR = {"LGN": "#2a78d6", "ReLU": "#eb6834", "Trees": "#1baf7a"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"


def tag(s):
    return "" if s == 0 else f"__seed{s}"


def exact(p):
    return p.get("exact", p.get("status", "optimal") == "optimal")


def per_seed(path_of):
    """Per-seed (mean r* over exact points, median time, certified fraction)."""
    r, t, c = [], [], []
    for s in SEEDS:
        f = Path(path_of(s))
        if not f.is_file():
            continue
        pts = json.loads(f.read_text())["points"]
        r.append(np.mean([p["distance"] for p in pts if exact(p)]))
        t.append(np.median([p.get("pipeline_s", p.get("t_total_wall")) for p in pts]))
        c.append(np.mean([exact(p) for p in pts]))
    return np.array(r), np.array(t), np.array(c)


def models(ds):
    sl = json.loads((REPO / "results" / "selected_lgn.json").read_text())
    out = []
    for rung, short in (("small", "S"), ("mid", "M"), ("large", "L")):
        if rung in sl[ds]:
            out.append(("LGN", short, "o", lambda s, r=rung: R / "lgn" / f"{ds}__{r}__clearlgn{tag(s)}.json"))
            out.append(("ReLU", short, "o", lambda s, r=rung: R / "relu" / f"{ds}__{r}__omlt{tag(s)}.json"))
    for m, short, mk in (("decision_tree", "DT", "^"), ("random_forest", "RF", "s"), ("xgboost", "XGB", "D")):
        out.append(("Trees", short, mk, lambda s, m=m: R / "trees" / f"{ds}__{m}{tag(s)}.json"))
    return out


def pareto(points):
    """Indices of points not dominated (higher r*, lower time)."""
    keep = []
    for i, (t, r) in enumerate(points):
        if not any((t2 <= t and r2 >= r) and (t2 < t or r2 > r)
                   for j, (t2, r2) in enumerate(points) if j != i):
            keep.append(i)
    return sorted(keep, key=lambda i: points[i][0])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(REPO / "report" / "draft" / "figs" / "tradeoff.pdf"))
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.4))
    axes = axes.ravel()
    for ax, (ds, title) in zip(axes, DATASETS):
        rows = []
        for fam, short, mk, path_of in models(ds):
            r, t, c = per_seed(path_of)
            rows.append((fam, short, mk, r.mean(), r.std(ddof=1), t.mean(), c.mean()))
        front = pareto([(row[5], row[3]) for row in rows])
        ft = [rows[i][5] for i in front] + [40.0]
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
                label += f" ({100 * (1 - top[6]):.0f}% time-outs)"
            ax.annotate(label, (top[5], top[3]), xytext=(4, 3), textcoords="offset points",
                        fontsize=6.3, color=INK2, zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(4e-4, 40)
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
    leg.text(0.0, 0.08, "Means over 10 seeds.\nLGN times: ClearLGN.",
             transform=leg.transAxes, fontsize=6.5, color=INK2)
    fig.tight_layout(w_pad=1.2, h_pad=1.6)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
