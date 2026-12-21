#!/usr/bin/env python3
"""
Robustness and auditability, aggregated per dataset -- one comparison block per
dataset, since the report carries one table per dataset.

    python scripts/aggregate_robustness.py                 # every family
    python scripts/aggregate_robustness.py --family lgn
    python scripts/aggregate_robustness.py --csv           # also write per-dataset CSVs
    LGNROB_ROBUSTNESS_DIR=results/robustness_final python scripts/aggregate_robustness.py

Every seed's file is read, and each model's points are pooled over its seeds
(the `seeds` column says how many). For the paper's per-seed means use
tables_10seeds.py; this script is the quick per-dataset overview and the
correctness check.

THREE FAMILIES, ONE UNIT. LGN (two exact methods, three sizes), ReLU (three
sizes) and the tree learners (decision tree, random forest, XGBoost) all report:

  ROBUSTNESS    r*, the exact minimal weighted distance to a decision flip.
                Bigger is better. Shared unit: a full-range traversal of one
                numeric feature costs 1.0, a categorical switch 0.5 -- so r*
                means the same thing for every family.

  AUDITABILITY  the wall-clock cost of CERTIFYING one point (`pipeline_s`:
                attack/build/solve, measurement scaffolding excluded). Smaller
                is better. The backends differ (ClearLGN or the plain MILP for
                LGN, OMLT's MILP for ReLU, OCEAN's MILP for the ensembles, leaf-box
                enumeration for a single tree), so this column is "what it costs
                to certify one point with the method that fits that model", not a
                like-for-like solver race.

mean / median / p25 / p75 for both. Median and quartiles rather than a standard
deviation because both distributions are bounded below and long-tailed to the
right; the mean is still reported because a campaign's total cost divides down
to it.

SIZE, NOT "RUNG". LGN and ReLU each contribute a small/mid/large size ladder;
the trees contribute one model per learner. The per-dataset CONFIG block prints
the knobs behind each size -- the LGN tau/k/l/gate counts and the fixed tree
hyperparameters -- so the report captions can quote them without digging into
the raw files.

AGREEMENT IS CHECKED, NOT ASSUMED. The two LGN methods solve the same problem
exactly, so on every point both solved exactly (same seed, same test index)
they must return the same r*. This is verified
before any speedup is printed, and the speedup is suppressed for a size where it
fails: a ClearLGN that is faster because it answered a different question is not
faster.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bench_results import ROOT, exact

REPO = Path(__file__).resolve().parent.parent
SEL = REPO / "results" / "selected_models" / "trees"

# Display order within a dataset block. LGN/ReLU sizes first (small->large),
# then the three learners; trees carry their learner name in the `size` slot.
SIZE_ORDER = ("small", "mid", "large",
              "decision_tree", "random_forest", "xgboost")
FAMILY_ORDER = ("lgn", "relu", "trees")

LABELS = {
    "decision_tree": "DecisionTree", "random_forest": "RandomForest",
    "xgboost": "XGBoost",
}


def quantiles(values) -> dict:
    v = [x for x in values if x is not None]
    if not v:
        return {"n": 0}
    a = np.asarray(v, dtype=np.float64)
    return {
        "n": len(v),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)),
        "min": float(a.min()), "max": float(a.max()),
    }


def _normalise(d: dict, fam: str) -> dict:
    """Map every family onto one shape: (dataset, family, size, method), with a
    readable `disp` label and a `size_key` that sorts the block. LGN/ReLU carry
    an explicit `rung` field in their files (the old name for size); the trees
    carry the learner in `model` and the method per point."""
    if fam == "trees":
        size = d["model"]
        method = d["points"][0]["method"] if d["points"] else "?"
        disp = LABELS.get(size, size)
    else:
        size = d["rung"]
        method = d["method"]
        disp = f"{'LGN' if fam == 'lgn' else 'ReLU'}-{size}"
    d["family"], d["size"], d["method_"], d["disp"] = fam, size, method, disp
    return d


def load(family: str) -> dict:
    """(dataset, family, size, method) -> the first seed's file header, with
    `seeds` = {seed: points} over every seed found."""
    # Only the known families, never "every directory found here": an archived
    # or scratch copy dropped under the results root would otherwise be
    # loaded as if it were a family and fail on the first key it lacks.
    families = ([p.name for p in sorted(ROOT.iterdir())
                 if p.is_dir() and p.name in FAMILY_ORDER]
                if family == "all" else [family])
    out = {}
    for fam in families:
        for f in sorted((ROOT / fam).glob("*.json")):
            if f.name.startswith("summary"):
                continue
            d = _normalise(json.loads(f.read_text()), fam)
            seed = d.get("model_seed", d.get("seed", 0))
            g = out.setdefault((d["dataset"], fam, d["size"], d["method_"]),
                               {**{k: v for k, v in d.items() if k != "points"},
                                "seeds": {}})
            g["seeds"][seed] = d["points"]
    return out


def tree_hparams(dataset: str, model: str, seed: int) -> dict:
    """The fixed tree hyperparameters actually used, read from the training
    record so the report caption quotes what ran, not what a constant says."""
    p = SEL / model / dataset / f"{model}_seed{seed}.json"
    if not p.is_file():
        return {}
    r = json.loads(p.read_text())
    return {k: r.get(k) for k in
            ("n_estimators", "max_depth", "dt_max_leaf_nodes", "n_train", "n_nodes")}


def dataset_config(rows_data: list) -> dict:
    """Per-dataset knobs for the report caption: LGN size -> (tau,k,l,gates),
    ReLU size -> arch, and the fixed tree hyperparameters."""
    cfg = {"lgn": {}, "relu": {}, "trees": {}}
    for d in rows_data:
        fam, size = d["family"], d["size"]
        if fam == "lgn" and size not in cfg["lgn"]:
            cfg["lgn"][size] = {"tau": d.get("tau"), "k": d.get("k"),
                                "l": d.get("l"), "n_gates": d.get("n_gates")}
        elif fam == "relu" and size not in cfg["relu"]:
            cfg["relu"][size] = {"arch": d.get("arch"), "label": d.get("label")}
        elif fam == "trees" and size not in cfg["trees"]:
            cfg["trees"][size] = tree_hparams(d["dataset"], size,
                                              d.get("seed", 0))
    return cfg


def summarise(d: dict) -> dict:
    """Quantiles over the points of every seed. r* is taken over the points
    solved exactly and not robust outright."""
    pts = [p for P in d["seeds"].values() for p in P]
    dist = [p["distance"] for p in pts if exact(p) and not p.get("robust")]
    return {
        "dataset": d["dataset"], "family": d["family"], "size": d["size"],
        "method": d["method_"], "disp": d["disp"],
        "n_gates": d.get("n_gates") or d.get("n_nodes"),
        "n_seeds": len(d["seeds"]),
        "n_points": len(pts),
        "n_robust": sum(1 for p in pts if p.get("robust")),
        "n_timeout": sum(1 for p in pts if not exact(p)),
        "robustness": quantiles(dist),
        "auditability_s": quantiles([p.get("pipeline_s") for p in pts]),
    }


def _by_point(d: dict, field: str) -> dict:
    """(seed, test_index) -> field, over every seed of a model."""
    return {(s, p["test_index"]): p.get(field)
            for s, P in d["seeds"].items() for p in P}


def check_agreement(data) -> tuple[dict, int]:
    """Exact r* must match between the two LGN methods on every point both
    solved exactly. Returns ({(dataset, size): n disagreeing}, n compared)."""
    bad, n_compared = {}, 0
    for (ds, fam, size, m), d in data.items():
        if fam != "lgn" or m != "milp" or (ds, fam, size, "clearlgn") not in data:
            continue
        other = data[(ds, fam, size, "clearlgn")]
        ex_a, ex_b = _by_point(d, "exact"), _by_point(other, "exact")
        a, b = _by_point(d, "r_star"), _by_point(other, "r_star")
        shared = [k for k in set(a) & set(b) if ex_a[k] and ex_b[k]]
        n_compared += len(shared)
        n = sum(a[k] != b[k] for k in shared)
        if n:
            bad[(ds, size)] = n
    return bad, n_compared


def _sort_key(r: dict):
    fam = r["family"] if isinstance(r, dict) else r.family
    size = r["size"]
    fi = FAMILY_ORDER.index(fam) if fam in FAMILY_ORDER else 9
    si = SIZE_ORDER.index(size) if size in SIZE_ORDER else 9
    return (fi, si, r["method"])


def print_config(cfg: dict) -> None:
    print("  config:")
    if cfg["lgn"]:
        for i, (sz, c) in enumerate(sorted(cfg["lgn"].items(),
                                    key=lambda kv: SIZE_ORDER.index(kv[0]))):
            head = "    LGN   " if i == 0 else "          "
            print(f"{head}{sz:<6} tau={c['tau']:<6} k={c['k']:<5} "
                  f"l={c['l']:<3} gates={c['n_gates']}")
    if cfg["relu"]:
        parts = "   ".join(f"{sz}: arch={cfg['relu'][sz]['arch']}"
                           for sz in sorted(cfg["relu"],
                                            key=lambda s: SIZE_ORDER.index(s)))
        print(f"    ReLU  {parts}")
    if cfg["trees"]:
        rf = cfg["trees"].get("random_forest", {})
        dt = cfg["trees"].get("decision_tree", {})
        print(f"    Trees RF/XGB: n_estimators={rf.get('n_estimators')}, "
              f"max_depth={rf.get('max_depth')}   "
              f"DT: max_leaf_nodes={dt.get('dt_max_leaf_nodes')} "
              f"(n_train={dt.get('n_train')})")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="all", help="lgn | relu | trees | all")
    p.add_argument("--csv", action="store_true",
                   help="also write one CSV per dataset under results/robustness/")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    data = load(args.family)
    if not data:
        print(f"no results under {ROOT}")
        return 1

    bad, n_compared = check_agreement(data)
    if bad:
        print("EXACT r* DISAGREEMENT -- speedups suppressed for:")
        for k, v in bad.items():
            print(f"   {k[0]} / {k[1]}: {v} points")
        print()
    else:
        print(f"MILP and ClearLGN agree on all {n_compared} points both solved exactly")

    by_ds = {}
    for d in data.values():
        by_ds.setdefault(d["dataset"], []).append(d)

    export = {}
    for ds in sorted(by_ds):
        recs = by_ds[ds]
        cfg = dataset_config(recs)
        rows = sorted((summarise(d) for d in recs), key=_sort_key)
        n = rows[0]["n_points"]

        print(f"\n=== {ds}  ({n} points attacked over {rows[0]['n_seeds']} seeds) ===")
        print_config(cfg)
        print(f"  {'model':<16}{'method':<10}{'seeds':>6}{'robust':>7}{'t/o':>5}"
              f"{'  r* mean':>10}{'median':>9}{'p25':>9}{'p75':>9}"
              f"{'  audit(s) mean':>16}{'median':>9}{'p25':>9}{'p75':>9}")
        for r in rows:
            rb, a = r["robustness"], r["auditability_s"]
            if not rb.get("n"):
                print(f"  {r['disp']:<16}{r['method']:<10}{r['n_seeds']:>6}"
                      f"{r['n_robust']:>7}{r['n_timeout']:>5}  (no exact r*)")
                continue
            print(f"  {r['disp']:<16}{r['method']:<10}{r['n_seeds']:>6}"
                  f"{r['n_robust']:>7}{r['n_timeout']:>5}"
                  f"{rb['mean']:>10.4f}{rb['median']:>9.4f}"
                  f"{rb['p25']:>9.4f}{rb['p75']:>9.4f}"
                  f"{a['mean']:>16.4f}{a['median']:>9.4f}"
                  f"{a['p25']:>9.4f}{a['p75']:>9.4f}")

        # ClearLGN speedup, per size: median of PER-POINT ratios (not the ratio
        # of medians, which a few easy points would carry).
        for sz in ("small", "mid", "large"):
            m = data.get((ds, "lgn", sz, "milp"))
            c = data.get((ds, "lgn", sz, "clearlgn"))
            if not (m and c) or (ds, sz) in bad:
                continue
            am, ac = _by_point(m, "pipeline_s"), _by_point(c, "pipeline_s")
            ratios = [am[i] / ac[i] for i in set(am) & set(ac) if am[i] and ac[i]]
            if ratios:
                q = quantiles(ratios)
                print(f"  ClearLGN speedup [{sz}]  median {q['median']:.2f}x"
                      f"   p25 {q['p25']:.2f}x   p75 {q['p75']:.2f}x"
                      f"   (per-point, n={q['n']})")

        export[ds] = {"n_points": n, "config": cfg, "rows": rows}

        if args.csv:
            cp = ROOT / f"summary_{ds}.csv"
            with cp.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["model", "method", "n_seeds", "n_points", "n_robust", "n_timeout",
                            "r_mean", "r_median", "r_p25", "r_p75",
                            "audit_mean", "audit_median", "audit_p25", "audit_p75",
                            "n_gates_or_nodes"])
                for r in rows:
                    rb, a = r["robustness"], r["auditability_s"]
                    w.writerow([r["disp"], r["method"], r["n_seeds"], r["n_points"],
                                r["n_robust"], r["n_timeout"],
                                rb.get("mean"), rb.get("median"), rb.get("p25"), rb.get("p75"),
                                a.get("mean"), a.get("median"), a.get("p25"), a.get("p75"),
                                r["n_gates"]])
            print(f"  wrote {cp}")

    out = Path(args.out or ROOT / f"summary_{args.family}.json")
    out.write_text(json.dumps(
        {"by_dataset": export,
         "agreement_failures": {f"{k[0]}/{k[1]}": v for k, v in bad.items()}},
        indent=1))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
