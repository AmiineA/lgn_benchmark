#!/usr/bin/env python3
"""Table 4 of report/study (tab:e3), the rows only: one LGN, two encodings.
Reads only data.json; the report includes e3_table.tex inside its tabular.

    python figures/e3_table/plot.py
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
COPY_TO = [HERE.parents[1] / "report" / "study" / "fig",
           HERE.parents[1] / "report" / "content" / "fig"]
DATASETS = {"adult": "Adult", "credit_card": "Credit Card"}


def main():
    D = json.loads((HERE / "data.json").read_text())
    limit, lines, prev = D["limit_s"], [], None
    for r in D["rows"]:
        if r["dataset"] != prev:
            lines.append((r"\midrule" + "\n" if lines else "") +
                         rf"\multicolumn{{8}}{{l}}{{\emph{{{DATASETS[r['dataset']]}}}}} \\")
            prev = r["dataset"]
        row = [str(r["layers"])]
        for m in ("milp", "omlt_embed"):
            c = r[m]
            t = c["median_time_s"]
            row += [f"{c['solved_pct']:.0f}", "$>" + f"{limit:g}$" if t >= limit else f"{t:.2f}",
                    f"{c['median_nodes']:,.0f}".replace(",", r"\,")]
        a, b = r["milp"]["median_time_s"], r["omlt_embed"]["median_time_s"]
        row.append("$" + (r"\geq" if b >= limit else "") + rf"{b / a:.0f}\times$")
        lines.append(" & ".join(row) + r" \\")
    f = HERE / "e3_table.tex"
    f.write_text("\n".join(lines) + "\n")
    for d in COPY_TO:
        if d.is_dir():                   # the report is not part of the code release
            shutil.copy(f, d / f.name)
    print("wrote", f)


if __name__ == "__main__":
    main()
