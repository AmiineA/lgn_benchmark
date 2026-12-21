#!/usr/bin/env python3
"""The per-dataset benchmark tables (tab:res-<dataset>) and the ClearLGN table
(tab:clearlgn) of report/content, rows only. Reads only data.json (made by
figures/export_data.py); the report wraps each .tex in its own tabular.

    python figures/bench_tables/plot.py
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
COPY_TO = [HERE.parents[1] / "report" / "content" / "fig"]

# ---- appearance: edit here ------------------------------------------------
GROUPS = (("LGN small", "LGN mid", "LGN large"), ("ReLU small", "ReLU mid", "ReLU large"),
          ("Decision tree", "Random forest", "XGBoost"))
DATASET_NAMES = {"adult": "Adult", "credit_card": "Credit Card", "compas": "COMPAS",
                 "german_credit": "German Credit", "phishing": "Phishing"}
# ---------------------------------------------------------------------------


def sig2(x):
    """Two significant digits, no scientific notation, thousands separated."""
    if x >= 10:
        return f"{x:,.0f}".replace(",", "{,}")
    d = max(1, 1 - int(f"{x:e}".split("e")[1]))
    return f"{x:.{d}f}"


def dagger(s, on):
    return s + r"$^\dagger$" if on else s


def main():
    D = json.loads((HERE / "data.json").read_text())
    written = []
    for ds, T in D["datasets"].items():
        by = {r["model"]: r for r in T["rows"]}
        lines = []
        for g, group in enumerate(GROUPS):
            if g:
                lines.append(r"\midrule")
            for name in group:
                r = by[name]
                to = r["n_timeout"] > 0
                lines.append(" & ".join([
                    name, sig2(r["footprint_kb"]), f"{r['acc_pct']:.1f}", sig2(r["train_s"]),
                    sig2(r["infer_ns"]), dagger(r["r_star"], to), dagger(r["audit_mean"], to),
                    dagger(r["audit_median"], to),
                    dagger(r["audit_p90"], to)]) + r" \\")
        f = HERE / f"res_{ds}.tex"
        f.write_text("\n".join(lines) + "\n")
        written.append(f)

    lines = []
    for i, (ds, T) in enumerate(D["datasets"].items()):
        if i:
            lines.append(r"\midrule")
        for j, c in enumerate(T["clearlgn"]):
            head = rf"\multirow{{3}}{{*}}{{{DATASET_NAMES[ds]}}}" if j == 0 else ""
            lines.append(" & ".join([head, c["rung"], f"{c['gates']:,}".replace(",", "{,}"),
                                     c["r_median"], c["milp_ms"], c["clearlgn_ms"],
                                     f"{c['speedup_median']:.2f}",
                                     f"{c['speedup_mean']:.2f}"]) + r" \\")
    f = HERE / "clearlgn.tex"
    f.write_text("\n".join(lines) + "\n")
    written.append(f)

    for f in written:
        for d in COPY_TO:
            if d.is_dir():                   # the report is not part of the code release
                shutil.copy(f, d / f.name)
    print("wrote", ", ".join(f.name for f in written))


if __name__ == "__main__":
    main()
