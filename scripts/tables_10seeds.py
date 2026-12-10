#!/usr/bin/env python3
"""
Rewrite the robustness and auditability columns of the per-dataset tables and
the ClearLGN table of report/draft/section5.tex with values over the ten seeds.

    python scripts/tables_10seeds.py            # rewrite the tables in place
    python scripts/tables_10seeds.py --dry-run  # print the new rows only

Per-dataset tables, per model:
  r*         mean over seeds of the per-seed mean over the points solved
             exactly, (standard deviation across seeds)
  mean       mean over seeds of the per-seed mean audit time, (std)
  p25, p75   over the points of all ten seeds pooled
ClearLGN table, per LGN size:
  r~*        median over the points of all seeds (MILP, exact points)
  MILP, ClearLGN (ms)  mean over seeds of the per-seed median, (std)
  speedup    median and mean of the per-point ratio MILP / ClearLGN, pooled

Params, accuracy, training and inference time are left as they are (they are
already means over ten seeds).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
R = REPO / "results" / "robustness"
TEX = REPO / "report" / "draft" / "section5.tex"
SEEDS = range(10)
TABLES = {"tab:res-adult": "adult", "tab:res-creditcard": "credit_card",
          "tab:res-compas": "compas", "tab:res-germancredit": "german_credit",
          "tab:res-phishing": "phishing"}
CLEAR_ROWS = {"Adult": "adult", "Credit Card": "credit_card", "COMPAS": "compas",
              "German Credit": "german_credit", "Phishing": "phishing"}


def tag(s):
    return "" if s == 0 else f"__seed{s}"


def exact(p):
    return p.get("exact", p.get("status", "optimal") == "optimal")


def ptime(p):
    return p.get("pipeline_s", p.get("t_total_wall"))


def load(path_of):
    return [json.loads(Path(path_of(s)).read_text())["points"] for s in SEEDS]


def decimals(x):
    """Decimals that give two significant digits, matching the existing tables."""
    return 0 if x >= 10 else max(1, 1 - int(np.floor(np.log10(x))))


def fmt(x):
    return f"{x:,.{decimals(x)}f}"


def fmt_sd(mean, sd):
    """mean (sd), the sd rounded to the mean's decimals."""
    d = decimals(mean)
    return f"{mean:,.{d}f} ({sd:,.{d}f})"


def row_path(ds, name):
    m = re.match(r"(LGN|ReLU) (small|mid|large)$", name)
    if m:
        fam, rung = m.groups()
        if fam == "LGN":
            return lambda s: R / "lgn" / f"{ds}__{rung}__clearlgn{tag(s)}.json"
        return lambda s: R / "relu" / f"{ds}__{rung}__omlt{tag(s)}.json"
    tree = {"Decision tree": "decision_tree", "Random forest": "random_forest",
            "XGBoost": "xgboost"}[name]
    return lambda s: R / "trees" / f"{ds}__{tree}{tag(s)}.json"


def model_cells(ds, name):
    seeds = load(row_path(ds, name))
    r = np.array([np.mean([p["distance"] for p in P if exact(p)]) for P in seeds])
    tm = np.array([np.mean([ptime(p) for p in P]) for P in seeds])
    pooled = np.concatenate([[ptime(p) for p in P] for P in seeds])
    n_to = sum(not exact(p) for P in seeds for p in P)
    n = sum(len(P) for P in seeds)
    return (f"{r.mean():.3f} ({r.std(ddof=1):.3f})", fmt_sd(tm.mean(), tm.std(ddof=1)),
            fmt(np.percentile(pooled, 25)), fmt(np.percentile(pooled, 75)), n_to, n)


def clear_cells(ds, rung):
    M = load(lambda s: R / "lgn" / f"{ds}__{rung}__milp{tag(s)}.json")
    C = load(lambda s: R / "lgn" / f"{ds}__{rung}__clearlgn{tag(s)}.json")
    rstar, ratio, mmed, cmed = [], [], [], []
    for Pm, Pc in zip(M, C):
        cm = {p["test_index"]: p for p in Pc}
        rstar += [p["distance"] for p in Pm if exact(p)]
        ratio += [ptime(p) / ptime(cm[p["test_index"]]) for p in Pm]
        mmed.append(1000 * np.median([ptime(p) for p in Pm]))
        cmed.append(1000 * np.median([ptime(p) for p in Pc]))
    mmed, cmed = np.array(mmed), np.array(cmed)
    return (f"{np.median(rstar):.3f}", fmt_sd(mmed.mean(), mmed.std(ddof=1)),
            fmt_sd(cmed.mean(), cmed.std(ddof=1)),
            float(np.median(ratio)), float(np.mean(ratio)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    lines = TEX.read_text().split("\n")
    out, ds, clear_ds, timeouts, speedups = [], None, None, {}, []
    # A table's rows precede its \label, so find each table's dataset first.
    owner, current = {}, None
    for i in range(len(lines) - 1, -1, -1):
        m = re.search(r"\\label\{(tab:res-[a-z]+)\}", lines[i])
        if m:
            current = TABLES.get(m.group(1))
        if lines[i].startswith("\\begin{table}"):
            owner[i] = current
            current = None
    for i, line in enumerate(lines):
        if i in owner:
            ds = owner[i]
        m = re.match(r"^(LGN small|LGN mid|LGN large|ReLU small|ReLU mid|ReLU large|"
                     r"Decision tree|Random forest|XGBoost) & (.*)\\\\$", line)
        if ds and m:
            name, cols = m.group(1), [c.strip() for c in m.group(2).split("&")]
            r, mean, p25, p75, n_to, n = model_cells(ds, name)
            if n_to:
                r, mean = r + "$^\\dagger$", mean + "$^\\dagger$"
                timeouts[(ds, name)] = (n_to, n)
            line = f"{name} & " + " & ".join(cols[:4] + [r, mean, p25, p75]) + " \\\\"
        m = re.match(r"^(\\multirow\{3\}\{\*\}\{([A-Za-z ]+)\}|\s*)\s*& (small|mid|large) & ([\d,]+) & .*\\\\$", line)
        if m:
            if m.group(2):
                clear_ds = CLEAR_ROWS[m.group(2)]
            rung, G = m.group(3), m.group(4)
            rt, mm, cm, smed, smean = clear_cells(clear_ds, rung)
            speedups.append((clear_ds, rung, smed))
            line = f"{m.group(1) or ' '} & {rung} & {G} & {rt} & {mm} & {cm} & {smed:.2f} & {smean:.2f} \\\\"
        if line.startswith("\\label{tab:res"):
            ds = None
        out.append(line)
    text = "\n".join(out)
    for (d, name), (n_to, n) in timeouts.items():
        print(f"time-outs {d} {name}: {n_to} of {n}")
    med = sorted(s for _, _, s in speedups)
    print("speedups:", [(d, r, round(s, 2)) for d, r, s in speedups])
    print(f"median of per-configuration medians {np.median(med):.2f}, max {max(med):.2f}")
    if args.dry_run:
        print("\n".join(l for l in out if " & " in l and "\\\\" in l))
    else:
        TEX.write_text(text)
        print(f"rewrote {TEX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
