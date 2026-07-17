"""
Aggregate the LGN grid search (slurm/lgn_grid_search.sh) into mean +/- std
test_acc per (dataset, l, k, tau) combo across the 10 seeds. Since datasets
are typically submitted/run one or two at a time (not all 4500 runs at
once -- see slurm/lgn_grid_search.sh), --dataset lets you aggregate just
the ones that have actually finished.

Imports the same DATASET_GRIDS from lgn_grid_config.py that generated the
runs, so this can never look in the wrong place or drift from what was
actually swept.

Directory layout (see run_lgn_grid_task.py):
    <root>/<dataset>/<combo_dir>/<dataset>/lgn_l{l}_k{k}_seed{s}_onehot.json

--cleanup deletes the per-run JSON files (and prunes now-empty combo/dataset
directories) for every combo that made it into the summary, once the
summary has been written to disk successfully -- so a failed write never
loses data. Nothing is lost: each row keeps the raw per-seed test_acc and
infer_time values (not just mean/std), so the single summary file is a
lossless, queryable replacement for the thousands of tiny per-run files --
you can always re-derive a different aggregation (e.g. only some seeds)
from it later without re-running anything.

Reads from grid_search/runs/ and writes to grid_search/summary/ by
default -- kept fully separate from saved_models/ and aggregated_runs/,
which are for the production per-dataset runs (train_lgn.py /
run_benchmark.py), not this grid search.

Usage:
    python aggregate_lgn_grid.py                      # all 5 datasets
    python aggregate_lgn_grid.py --dataset wdbc        # just wdbc
    python aggregate_lgn_grid.py --dataset wdbc --cleanup   # + delete source files
    python aggregate_lgn_grid.py --root grid_search/runs --top 20
"""

import argparse
import glob
import json
import os

import numpy as np

from lgn_grid_config import DATASETS, DATASET_GRIDS, combo_dir


def _agg(values: list) -> dict:
    arr = np.array(values, dtype=float)
    return {"mean": round(float(arr.mean()), 6), "std": round(float(arr.std()), 6)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="grid_search/runs")
    parser.add_argument("--out", default="grid_search/summary/lgn_grid_summary.json")
    parser.add_argument("--top", type=int, default=15, help="rows to print per dataset")
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS,
                        help="restrict to these datasets (default: all)")
    parser.add_argument("--cleanup", action="store_true",
                        help="after writing --out successfully, delete the per-run JSON "
                             "files (and prune now-empty directories) for every combo "
                             "that was included in the summary")
    args = parser.parse_args()

    grid = [combo for dataset in args.dataset for combo in DATASET_GRIDS[dataset]]

    rows = []
    source_paths_by_row = []
    for combo in grid:
        dataset = combo["dataset"]
        result_dir = os.path.join(args.root, dataset, combo_dir(combo), dataset)
        paths = sorted(glob.glob(os.path.join(result_dir, "*.json")))
        records = []
        for path in paths:
            with open(path) as f:
                records.append(json.load(f))
        if not records:
            continue
        order = sorted(range(len(records)), key=lambda i: records[i]["seed"])
        records = [records[i] for i in order]
        rows.append({
            **combo,
            "n_seeds": len(records),
            "seeds":   [r["seed"] for r in records],
            "test_acc":                 _agg([r["test_acc"]                 for r in records]),
            "infer_time_per_sample_ns": _agg([r["infer_time_per_sample_ns"] for r in records]),
            "raw": {
                "test_acc":                 [r["test_acc"]                 for r in records],
                "infer_time_per_sample_ns": [r["infer_time_per_sample_ns"] for r in records],
            },
        })
        source_paths_by_row.append((result_dir, paths))

    if not rows:
        print(f"no results found under {args.root}")
        return

    n_expected = len(grid)
    n_found = len(rows)
    if n_found < n_expected:
        print(f"note: {n_found}/{n_expected} combos have results so far "
              f"(grid search may still be running)\n")

    for dataset in sorted({r["dataset"] for r in rows}):
        ds_rows = sorted([r for r in rows if r["dataset"] == dataset],
                          key=lambda r: r["test_acc"]["mean"], reverse=True)
        incomplete = [r for r in ds_rows if r["n_seeds"] < 10]
        print(f"=== {dataset}: top {min(args.top, len(ds_rows))} of {len(ds_rows)} combos with results ===")
        print(f"{'l':>3} {'k':>5} {'tau':>8} {'n_seeds':>8} {'acc mean':>10} {'acc std':>9}")
        print("-" * 50)
        for r in ds_rows[:args.top]:
            flag = "*" if r["n_seeds"] < 10 else " "
            print(f"{r['l']:>3} {r['k']:>5} {r['tau']:>8} {r['n_seeds']:>8}{flag} "
                  f"{r['test_acc']['mean']:>10.4f} {r['test_acc']['std']:>9.4f}")
        if incomplete:
            print(f"  (* = fewer than 10 seeds so far)")
        best = ds_rows[0]
        print(f"Best: l={best['l']} k={best['k']} tau={best['tau']}  "
              f"acc={best['test_acc']['mean']:.4f} +/- {best['test_acc']['std']:.4f} "
              f"(n={best['n_seeds']} seeds)\n")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved full results -> {args.out}")

    if args.cleanup:
        # Re-read what was just written from disk (not the in-memory `rows`)
        # before deleting anything -- catches a truncated/corrupted write.
        with open(args.out) as f:
            written = json.load(f)
        assert len(written) == len(rows), (
            f"refusing to clean up: wrote {len(rows)} rows but re-read {len(written)} "
            f"from {args.out}")

        n_files_deleted = 0
        bytes_freed = 0
        for result_dir, paths in source_paths_by_row:
            for path in paths:
                bytes_freed += os.path.getsize(path)
                os.remove(path)
                n_files_deleted += 1
            try:
                os.rmdir(result_dir)                    # .../<combo_dir>/<dataset>/
                os.rmdir(os.path.dirname(result_dir))   # .../<combo_dir>/
            except OSError:
                pass  # not empty (e.g. this combo isn't done yet) -- leave it
        print(f"Cleanup: deleted {n_files_deleted} source JSON files "
              f"({bytes_freed / 1024:.1f} KB) now that they're captured in {args.out}")


if __name__ == "__main__":
    main()
