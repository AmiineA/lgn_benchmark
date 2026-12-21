#!/usr/bin/env python3
"""Rows of tab:train in report/content: the same wiring, two training lengths.
Reads only data.json.

    python figures/train_table/plot.py
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
COPY_TO = [HERE.parents[1] / "report" / "content" / "fig"]

# ---- appearance: edit here ------------------------------------------------
SUBSETS = (("all", "all points"), ("farther", r"$r^\star$ larger"),
           ("same", r"$r^\star$ unchanged"), ("closer", r"$r^\star$ smaller"))
# ---------------------------------------------------------------------------


def main():
    D = json.loads((HERE / "data.json").read_text())
    a, b = D["models"]["2000"], D["models"]["20000"]
    row = lambda name, f: f"{name} & {f(a)} & {f(b)} \\\\"          # noqa: E731
    lines = [
        row("test accuracy", lambda m: rf"${m['accuracy_pct']:.1f}\%$"),
        row(r"affine / \textsc{and}-type / \textsc{xor}-type gates", lambda m:
            rf"${m['affine_pct']:.0f}\% / {m['and_pct']:.0f}\% / {m['xor_pct']:.0f}\%$"),
        row(r"\textsc{xor}-type gates in the last layer",
            lambda m: rf"${m['xor_last_layer_pct']:.0f}\%$"),
        row(r"mean $r^\star$", lambda m: f"${m['r_mean']:.3f}$"),
        row(r"median audit time, $\PL$", lambda m: rf"${m['milp_median_ms']:.0f}$\,ms"),
        row(r"median audit time, \textsc{ClearLGN}",
            lambda m: rf"${m['clearlgn_median_ms']:.0f}$\,ms"),
        r"\midrule",
        r"median slowdown per point & $\PL$ & \textsc{ClearLGN} \\",
        r"\midrule"]
    for key, label in SUBSETS:
        s = D["slowdowns"][key]
        lines.append(rf"{label} ({s['n']}) & ${s['milp']:.1f}\times$ & "
                     rf"${s['clearlgn']:.1f}\times$ \\")
    f = HERE / "train_table.tex"
    f.write_text("\n".join(lines) + "\n")
    for d in COPY_TO:
        if d.is_dir():                   # the report is not part of the code release
            shutil.copy(f, d / f.name)
    print("wrote", f)


if __name__ == "__main__":
    main()
