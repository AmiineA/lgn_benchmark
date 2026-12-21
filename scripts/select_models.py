#!/usr/bin/env python3
"""
Turn grid results into the three models each family contributes to the paper.

    python scripts/select.py --family lgn
    python scripts/select.py --family relu

LGN -- tau only. The sizes are fixed by rule (`scripts/sizes.py`), so nothing
about the architecture is chosen from the data. For each (dataset, rung) the
runs are grouped by tau, accuracy is averaged over the seeds, and the tau with
the highest mean wins. The spread is reported next to it: where the best two
taus are within one standard error of each other the choice is arbitrary and
should be read that way, so the numbers that would show it are printed rather
than collapsed into a single winner.

RELU -- fixed structure, searched scale. Mirrors the LGN side: small/mid/large
are a FIXED relationship (k, 2k, (2k,2k) -- see select_relu's docstring), and
only the base width k is searched, over relu_grid_config.K_GRID, for the k
whose triple attains the best max(acc_small, acc_mid, acc_large) on that
dataset. "small" therefore means the same SHAPE of network on every dataset;
only the scale k differs.

Both selections rest on seed-averaged accuracy, so neither family is picked on
a single lucky run.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from sizes import lgn_name, relu_name


def load_records(root: Path, family: str) -> list[dict]:
    out = []
    for f in sorted(root.rglob("*.json")):
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if r.get("family") == family:
            out.append(r)
    return out


def _agg(runs: list[dict], metric: str = "test_accuracy") -> dict:
    accs = [r[metric] for r in runs]
    times = [r.get("train_time_s", 0.0) for r in runs]
    n = len(accs)
    sd = statistics.pstdev(accs) if n > 1 else 0.0
    return {
        "n_runs": n,
        "mean_accuracy": statistics.fmean(accs),
        "std_accuracy": sd,
        "sem_accuracy": sd / math.sqrt(n) if n else 0.0,
        "min_accuracy": min(accs), "max_accuracy": max(accs),
        "mean_train_time_s": statistics.fmean(times) if times else 0.0,
        "seeds": sorted(r.get("seed") for r in runs),
    }


# ---------------------------------------------------------------------------
# LGN: pick tau per (dataset, rung)
# ---------------------------------------------------------------------------

def select_lgn(records, verbose=True, metric="test_accuracy"):
    by = defaultdict(lambda: defaultdict(list))
    for r in records:
        rung = r.get("rung")
        if rung is None:
            continue
        by[r["dataset"]][(rung, r["k"], r["l"])].append(r)

    chosen = {}
    for ds, groups in sorted(by.items()):
        chosen[ds] = {}
        for (rung, k, l), runs in sorted(groups.items(), key=lambda kv: kv[0][1]):
            per_tau = defaultdict(list)
            for r in runs:
                per_tau[r["tau"]].append(r)
            stats = {tau: _agg(rs, metric) for tau, rs in sorted(per_tau.items())}
            best_tau = max(stats, key=lambda t: stats[t]["mean_accuracy"])
            best = stats[best_tau]

            # Runners-up within one standard error: where these exist the
            # argmax is not meaningful on its own.
            ties = [t for t, s in stats.items()
                    if t != best_tau
                    and s["mean_accuracy"] >= best["mean_accuracy"] - best["sem_accuracy"]]

            chosen[ds][rung] = {
                "k": k, "l": l, "tau": best_tau,
                "label": lgn_name(l, k, best_tau),
                "within_1_sem_of_best": sorted(ties),
                **best,
                "per_tau": {str(t): s for t, s in stats.items()},
            }
            if verbose:
                tie_note = f"   ~ties: {sorted(ties)}" if ties else ""
                print(f"{ds:<15}{rung:<7}k={k:<5}tau={best_tau:<6g}"
                      f"acc {best['mean_accuracy']:.4f} +/- {best['std_accuracy']:.4f}"
                      f"  (n={best['n_runs']}){tie_note}")
    return chosen


# ---------------------------------------------------------------------------
# ReLU: pick small/mid/large by a fixed structural rule (see select_relu)
# ---------------------------------------------------------------------------


def select_relu(records, tolerance=None, verbose=True, metric="test_accuracy",
                one_se=False):
    """small / mid / large from a FIXED structural rule, mirroring the LGN
    side: the relationship between rungs never changes, only a base scale
    parameter does.

    The rule (`relu_grid_config.triple_for`):

        small = (k,)          k hidden units
        mid   = (2k,)         2k hidden units
        large = (2k, 2k)      4k hidden units, i.e. mid PLUS one extra layer
                              of the same width -- isolates depth as the
                              tested axis rather than conflating "deeper"
                              with "also wider"

    k itself IS searched, over `relu_grid_config.K_GRID`, per dataset: the k
    whose triple attains the best max(acc_small, acc_mid, acc_large) wins.
    With `one_se`, the smallest k whose best accuracy is within one standard
    error (over seeds) of that maximum wins instead: the one-standard-error
    rule of Breiman et al. (1984).

    This replaced an earlier rule that picked mid as the single best-scoring
    architecture out of the whole ladder and small/large as its parameter-
    count neighbours. That rule let "small" mean a different architecture
    SHAPE on every dataset (a plain width-4 net here, a three-layer net
    there), which made the rungs impossible to compare across datasets even
    though each was individually well-motivated. Fixing the relation and
    searching only the scale is what the LGN side already does (l=5 fixed;
    k=in_dim,2x,6x), and doing the same here is a deliberate homogeneity
    choice, not a modelling one: total units strictly double at each step
    (k -> 2k -> 4k) for every k, so the parameter-count monotonicity check
    below can never fail by construction, unlike the previous rule where it
    needed an explicit assertion and an edge-case carve-out for when the
    best architecture had no smaller or larger neighbour to pair with.
    """
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from relu_grid_config import K_GRID, triple_for  # noqa: E402

    by = defaultdict(lambda: defaultdict(list))
    for r in records:
        by[r["dataset"]][r["arch"]].append(r)

    chosen = {}
    for ds, per_arch in sorted(by.items()):
        stats = {}
        for arch, runs in per_arch.items():
            st = _agg(runs, metric)
            st["arch"] = arch
            st["n_parameters"] = runs[0]["n_parameters"]
            stats[arch] = st

        # Evaluate every k whose full triple is actually on disk; a k missing
        # even one rung is skipped rather than guessed at.
        candidates = []
        for k in K_GRID:
            t = triple_for(k)
            if not all(t[rung] in stats for rung in ("small", "mid", "large")):
                continue
            triple = tuple(stats[t[rung]] for rung in ("small", "mid", "large"))
            candidates.append((k, triple, max(s["mean_accuracy"] for s in triple)))
        if not candidates:
            continue

        best_k, triple, best_of_triple = max(candidates, key=lambda c: c[2])
        rule = f"k={best_k} maximises max-of-triple accuracy"
        if one_se:
            sem = max(triple, key=lambda s: s["mean_accuracy"])["sem_accuracy"]
            top_k = best_k
            best_k, triple, _ = min(c for c in candidates
                                    if c[2] >= best_of_triple - sem)
            rule = (f"k={best_k} is the smallest within one standard error of "
                    f"the max-of-triple accuracy, attained at k={top_k},")
        params = [t["n_parameters"] for t in triple]
        if not (params[0] < params[1] < params[2]):
            raise AssertionError(
                f"{ds}: k={best_k} gives rung parameter counts {params}, not "
                f"strictly increasing -- triple_for()'s own construction "
                f"guarantees k<2k<4k units, so this means the recorded "
                f"n_parameters disagrees with the architecture name")

        overall_best_acc = max(s["mean_accuracy"] for s in stats.values())
        chosen[ds] = {
            "best_accuracy": overall_best_acc,
            "selection_rule": f"fixed structure (k, 2k, (2k,2k)); "
                              f"{rule} over K_GRID={K_GRID} ({metric})",
            "k": best_k, "n_k_candidates": len(candidates),
        }
        for rung, st in zip(("small", "mid", "large"), triple):
            chosen[ds][rung] = {"label": relu_name(st['arch']), **st}
            if verbose:
                delta = st["mean_accuracy"] - overall_best_acc
                note = ("  <- best in whole ladder" if abs(delta) < 1e-12
                        else f"  ({delta:+.4f} vs best-in-ladder)")
                print(f"{ds:<15}{rung:<7}{st['arch']:<10}"
                      f"params={st['n_parameters']:<7}"
                      f"acc {st['mean_accuracy']:.4f} +/- {st['std_accuracy']:.4f}"
                      f"  (n={st['n_runs']}){note}")
        if verbose:
            print(f"{'':<15}  chosen k={best_k} "
                  f"({len(candidates)}/{len(K_GRID)} k values had all 3 rungs on disk)\n")
    return chosen


def compare_lgn(records, reference: dict, n_seeds: int = 10) -> int:
    """Does selecting tau on validation accuracy give the taus of `reference`
    (the selection in use)? Prints one line per cell; returns the number of
    cells whose tau changes. Refuses an incomplete grid."""
    from sizes import ALPHA_GRID
    records = [r for r in records if "val_accuracy" in r]
    chosen = select_lgn(records, verbose=False, metric="val_accuracy")
    missing = [f"{ds}/{rung}" for ds in {r["dataset"] for r in records}
               for rung in ("small", "mid", "large")
               if rung not in chosen[ds]
               or len(chosen[ds][rung]["per_tau"]) != len(ALPHA_GRID)
               or any(s["n_runs"] != n_seeds
                      for s in chosen[ds][rung]["per_tau"].values())]
    if missing or not records:
        raise SystemExit(f"grid incomplete: {sorted(missing) or 'no runs'}")

    changed = 0
    print(f"{'dataset':<15}{'size':<7}{'tau now':>8}{'tau val':>8}"
          f"{'val acc, now/val':>19}{'test acc, now/val':>19}")
    for ds, rungs in chosen.items():
        for rung, c in rungs.items():
            old, new = float(reference[ds][rung]["tau"]), c["tau"]
            test = {t: statistics.fmean(r["test_accuracy"] for r in records
                                        if (r["dataset"], r["rung"], r["tau"])
                                        == (ds, rung, t)) for t in (old, new)}
            val = {t: c["per_tau"][str(t)]["mean_accuracy"] for t in (old, new)}
            changed += old != new
            print(f"{ds:<15}{rung:<7}{old:>8g}{new:>8g}"
                  f"{100 * val[old]:>12.2f}/{100 * val[new]:.2f}"
                  f"{100 * test[old]:>13.2f}/{100 * test[new]:.2f}"
                  + ("" if old == new else "   CHANGED"))
    print(f"\n{changed} of {sum(map(len, chosen.values()))} cells change tau")
    return changed


def compare_relu(records, reference: dict, n_seeds: int = 10,
                 one_se: bool = False) -> int:
    """Base widths selected on val_accuracy against those of `reference`.
    Prints every candidate width, so near-ties are visible; returns the number
    of datasets whose width changes. Refuses an incomplete grid."""
    from relu_grid_config import K_GRID, triple_for
    runs = defaultdict(list)
    for r in records:
        if "val_accuracy" in r:
            runs[r["dataset"], r["arch"]].append(r)
    datasets = sorted({ds for ds, _ in runs})
    missing = sorted({f"{ds}/{a}" for ds in datasets for k in K_GRID
                      for a in triple_for(k).values()
                      if len(runs.get((ds, a), ())) != n_seeds})
    if missing or not datasets:
        raise SystemExit(f"grid incomplete: {missing or 'no runs'}")

    chosen = select_relu([r for rs in runs.values() for r in rs],
                         verbose=False, metric="val_accuracy", one_se=one_se)
    mean = lambda ds, a, m: 100 * statistics.fmean(r[m] for r in runs[ds, a])  # noqa: E731
    changed = 0
    print("accuracy as validation/test, mean over seeds; chosen: "
          + ("the smallest width whose row reaches the best validation accuracy "
             "minus one standard error" if one_se else
             "the width with the best validation accuracy in its row"))
    for ds in datasets:
        old, new = reference[ds]["k"], chosen[ds]["k"]
        changed += old != new
        print(f"\n{ds}: width now {old}, on validation {new}"
              + ("" if old == new else "   CHANGED"))
        for k in K_GRID:
            print(f"  {k:>3}  " + "   ".join(
                f"{a:>7} {mean(ds, a, 'val_accuracy'):.2f}/"
                f"{mean(ds, a, 'test_accuracy'):.2f}"
                for a in triple_for(k).values()) + ("  <-" if k == new else ""))
    print(f"\n{changed} of {len(datasets)} datasets change width")
    return changed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=("lgn", "relu"), required=True)
    p.add_argument("--results", default=None)
    p.add_argument("--tolerance", type=float, default=None,
                   help="unused; kept so older invocations do not break. ReLU "
                        "rungs are chosen by parameter count, not accuracy.")
    p.add_argument("--out", default=None)
    p.add_argument("--metric", choices=("test_accuracy", "val_accuracy"),
                   default="test_accuracy", help="accuracy the selection maximises")
    p.add_argument("--compare", default=None, metavar="SELECTED_JSON",
                   help="select on val_accuracy and compare with "
                        "this selection; writes nothing")
    p.add_argument("--one-se", action="store_true",
                   help="relu: smallest width within one standard error of the best")
    args = p.parse_args(argv)
    if args.one_se and args.family != "relu":
        p.error("--one-se applies to --family relu only")

    root = Path(args.results or f"results/{args.family}")
    if not root.is_dir():
        print(f"no results under {root} -- run the grid first")
        return 1
    records = load_records(root, args.family)
    if not records:
        print(f"no {args.family} records under {root}")
        return 1

    print(f"{args.family}: {len(records)} runs\n")
    if args.compare:
        reference = json.loads(Path(args.compare).read_text())
        if args.family == "lgn":
            compare_lgn(records, reference)
        else:
            compare_relu(records, reference, one_se=args.one_se)
        return 0
    chosen = (select_lgn(records, metric=args.metric) if args.family == "lgn"
              else select_relu(records, args.tolerance, metric=args.metric,
                               one_se=args.one_se))

    out = Path(args.out or f"results/selected_{args.family}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(chosen, indent=1))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
