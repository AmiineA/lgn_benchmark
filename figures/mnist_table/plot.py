#!/usr/bin/env python3
"""The MNIST benchmark table (tab:mnist) of report/content, rows only. Reads
only data.json (made by figures/export_data.py).

    python figures/mnist_table/plot.py

Inference time and footprint come from results/benchmark_mnist.json; until
that file exists they print as "--".
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
COPY_TO = [HERE.parents[1] / "report" / "content" / "fig"]

# ---- appearance: edit here ------------------------------------------------
MISSING = "--"
# ---------------------------------------------------------------------------


def num(x, fmt):
    return MISSING if x is None else format(x, fmt).replace(",", "{,}")


def main():
    D = json.loads((HERE / "data.json").read_text())
    lines = []
    for i, r in enumerate(D["rows"]):
        if i == 3:
            lines.append(r"\midrule")
        a = r.get("milp") or r["omlt"]
        size = (f"{r['config']['gates']:,} gates" if "gates" in r["config"]
                else f"{r['config']['params']:,} weights").replace(",", "{,}")
        lines.append(" & ".join([
            r["model"], size, num(r["footprint_kb"], ",.0f"),
            f"{r['acc_pct']:.1f}", num(r["train_s"], ",.0f"), num(r["infer_ns"], ",.0f"),
            f"{100 * a['solved'] / a['n']:.0f}",
            num(a["r_mean_solved"], ".1f"),
            *(num(a[k], ".1f" if a[k] < 100 else ",.0f")
              for k in ("time_median_s", "time_p90_s"))]) + r" \\")
    f = HERE / "mnist_table.tex"
    f.write_text("\n".join(lines) + "\n")
    for d in COPY_TO:
        if d.is_dir():                   # the report is not part of the code release
            shutil.copy(f, d / f.name)
    print("wrote", f)


if __name__ == "__main__":
    main()
