"""
Summary of the mechanism-study audits (results/robustness/study/*.json).

One row per (dataset, group, architecture, method), pooled over seeds
(3 seeds x 50 points = 150 points per row). Written to
results/analysis/study_summary.csv and printed as text tables.

Per point:
  solved   the solver proved optimality within its budget. For MIPVerify,
           also within the 600 s total cap per point (bound tightening
           included); older points past the cap count as not solved.
  solver_s time inside the solver: Gurobi for the LGN MILP / ClearLGN and
           OMLT, the main MIP for MIPVerify (its bound tightening is not
           included here, see total_s).
  total_s  the method's whole pipeline for the point: build + solve for
           LGN and OMLT, tightening + solve for MIPVerify.
Medians are over all points of the row, unsolved ones included at the time
they used, so a median at the limit means at least half did not finish.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "results" / "robustness" / "study"
OUT = REPO / "results" / "analysis"
POINT_CAP = 600.0      # for records that do not carry their own point_cap_s
METHODS = ("milp", "clearlgn", "omlt_embed", "omlt", "omlt_relaxed", "mipverify")


def point_fields(method, p):
    status = str(p.get("status", "")).lower()
    if method in ("milp", "clearlgn"):
        solver, total = p.get("solve_s"), p.get("pipeline_s")
        if solver is None and p.get("n_outer_iterations") == 0:
            solver = 0.0   # ClearLGN proved r* before any MILP (exact initializer)
    elif method == "mipverify":
        solver, total = p.get("solve_s"), p.get("pipeline_s")
    else:
        solver, total = p.get("t_solver"), p.get("pipeline_s")
    solved = status == "optimal"
    if method == "mipverify" and (total is None or total > (p.get("point_cap_s") or POINT_CAP)):
        solved = False
    return solved, solver, total, p.get("node_count"), p.get("root_gap")


def arch_key(cell):
    if cell["family"] == "lgn":
        return f"l{cell['l']}_k{cell['k']}", cell["l"], cell["k"]
    widths = [int(w) for w in cell["arch"].split("x")]
    return cell["arch"], len(widths), widths[0]


def load_cells(tag=None):
    """Result files of one protocol. Untagged = 60 s, FeasibilityTol 1e-9;
    "e3" = the two encodings of experiment E3 at 1e-6; "long" / "e3long" =
    600 s on 10 points; "t600" / "e3t600" = 600 s on 50 points. Untagged omlt_embed files are invalid (false optima
    at 1e-9) and are skipped."""
    for f in sorted(glob.glob(str(SRC / "*.json"))):
        last = Path(f).stem.split("__")[-1]
        if (None if last in METHODS else last) != tag:
            continue
        d = json.load(open(f))
        if d["method"] == "omlt_embed" and d.get("feasibility_tol", 1e-9) < 1e-6:
            continue
        yield d


def drop_false_optima(cells):
    """E3: an omlt_embed "optimum" above the MILP's verified r* on the same
    function is false (Gurobi numerics), so the point counts as not solved."""
    truth = {(d["model"], p["test_index"]): p["distance"]
             for d in load_cells("e3") if d["method"] == "milp" for p in d["points"]}
    n = 0
    for d in cells:
        if d["method"] == "omlt_embed":
            for p in d["points"]:
                t = truth.get((d["model"], p["test_index"]))
                if p["status"] == "optimal" and t is not None and abs(p["distance"] - t) > 1e-6:
                    p["status"], p["exact"], n = "false_optimum", False, n + 1
    return cells, n


def check_e3(tag):
    """Both encodings compute the same r*: count the points where they do not.
    The 600 s runs (e3long) are checked against the 60 s MILP answers (e3)."""
    P = defaultdict(dict)
    cells = list(load_cells(tag))
    if tag == "e3long":
        cells += [d for d in load_cells("e3") if d["method"] == "milp"]
    for d in cells:
        for p in d["points"]:
            if str(p["status"]).lower() == "optimal":
                P[(d["model"], p["test_index"])][d["method"]] = p["distance"]
    both = [v for v in P.values() if {"milp", "omlt_embed"} <= set(v)]
    bad = sum(abs(v["milp"] - v["omlt_embed"]) > 1e-6 for v in both)
    print(f"E3 check: {len(both)} points solved by both encodings, {bad} disagree")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="e3, long, e3long, t600 or e3t600; default: main 60 s runs")
    args = ap.parse_args()
    rows = defaultdict(lambda: defaultdict(list))
    meta = {}
    cells, n_false = drop_false_optima(list(load_cells(args.tag)))
    if n_false:
        print(f"{n_false} false optima counted as not solved")
    for d in cells:
        c = d["cell"]
        method = d["method"]
        name, depth, width = arch_key(c)
        key = (c["dataset"], c["group"], c["family"], name, method)
        meta[key] = dict(depth=depth, width=width)
        r = rows[key]
        r["acc"].append(d["test_accuracy"])
        for p in d["points"]:
            solved, solver, total, nodes, gap = point_fields(method, p)
            r["solved"].append(solved)
            if solver is not None:
                r["solver"].append(solver)
            if total is not None:
                r["total"].append(total)
            if nodes is not None:
                r["nodes"].append(nodes)
            if gap is not None:
                r["gap"].append(gap)

    med = lambda v: st.median(v) if v else None
    if not rows:
        raise SystemExit(f"no results with tag {args.tag}")
    out = []
    for key, r in rows.items():
        ds, group, fam, name, method = key
        out.append(dict(dataset=ds, group=group, family=fam, arch=name, method=method,
                        depth=meta[key]["depth"], width=meta[key]["width"],
                        n_points=len(r["solved"]), solved=sum(r["solved"]) / len(r["solved"]),
                        median_solver_s=med(r["solver"]), median_total_s=med(r["total"]),
                        median_nodes=med(r["nodes"]), median_root_gap=med(r["gap"]),
                        mean_test_acc=st.mean(r["acc"])))
    order = {m: i for i, m in enumerate(METHODS)}
    out.sort(key=lambda x: (x["dataset"], x["group"], x["family"], x["depth"], x["width"],
                            order[x["method"]]))
    OUT.mkdir(parents=True, exist_ok=True)
    name = "study_summary" + (f"_{args.tag}" if args.tag else "") + ".csv"
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    fmt = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"
    cur = None
    for r in out:
        hdr = (r["dataset"], r["group"], r["family"])
        if hdr != cur:
            cur = hdr
            print(f"\n== {r['dataset']} | {r['group']} | {r['family']}")
            print(f"{'arch':22s} {'method':13s} {'acc':>5s} {'solved':>6s} "
                  f"{'solver_s':>9s} {'total_s':>8s} {'nodes':>7s} {'rootgap':>7s}")
        print(f"{r['arch']:22s} {r['method']:13s} {r['mean_test_acc']:5.3f} "
              f"{r['solved']:6.0%} {fmt(r['median_solver_s']):>9s} "
              f"{fmt(r['median_total_s']):>8s} {fmt(r['median_nodes'], 0):>7s} "
              f"{fmt(r['median_root_gap']):>7s}")
    print(f"\nwrote {OUT / name}")
    if args.tag and args.tag.startswith("e3"):
        check_e3(args.tag)


if __name__ == "__main__":
    main()
