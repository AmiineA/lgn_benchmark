"""
Aggregate a compas tau grid search into a mean +/- std test_acc table per tau,
so the best tau is chosen from multiple seeds rather than a single run.

Expects the directory layout produced by slurm/lgn_compas_tau_grid_multiseed.sh:
    <root>/tau_<value>/compas/lgn_l{l}_k{k}_seed{s}_{enc}.json   (one file per seed)

For a fixed seed, every tau in the grid is trained from the same LogicLayer
connections, the same initial weights, and the same train/test split (only
tau itself differs) -- train_lgn.py seeds torch/random/numpy once before
loading data and building the model, and tau doesn't consume any extra
randomness. So besides the marginal mean +/- std per tau, this script also
prints a per-seed x tau pivot table: the paired comparison, holding the
random init fixed and varying only tau.

Usage:
    python aggregate_compas_tau_grid.py
    python aggregate_compas_tau_grid.py --root saved_models/compas_tau_grid \
        --out aggregated_runs/compas/tau_grid_summary.json
"""

import argparse
import glob
import json
import os

import numpy as np


def _agg(values: list) -> dict:
    arr = np.array(values, dtype=float)
    return {"mean": round(float(arr.mean()), 6), "std": round(float(arr.std()), 6)}


def _load_tau_dir(tau_dir: str) -> list:
    records = []
    for path in sorted(glob.glob(os.path.join(tau_dir, "compas", "*.json"))):
        with open(path) as f:
            records.append(json.load(f))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="saved_models/compas_tau_grid")
    parser.add_argument("--out", default="aggregated_runs/compas/tau_grid_summary.json")
    args = parser.parse_args()

    if not os.path.isdir(args.root):
        raise SystemExit(f"no such directory: {args.root}")

    records_by_tau = {}
    for name in sorted(os.listdir(args.root)):
        tau_dir = os.path.join(args.root, name)
        if not os.path.isdir(tau_dir) or not name.startswith("tau_"):
            continue
        records = _load_tau_dir(tau_dir)
        if not records:
            print(f"  [skip] no JSON files in {tau_dir}")
            continue
        records_by_tau[records[0]["tau"]] = records

    if not records_by_tau:
        print("no tau_* directories with results found")
        return

    # ── marginal per-tau summary ────────────────────────────────────────────
    rows = []
    for tau, records in records_by_tau.items():
        rows.append({
            "tau":     tau,
            "n_seeds": len(records),
            "seeds":   sorted(r["seed"] for r in records),
            "test_acc":                 _agg([r["test_acc"]                 for r in records]),
            "infer_time_per_sample_ns": _agg([r["infer_time_per_sample_ns"] for r in records]),
            "train_time_s":             _agg([r["train_time_s"]             for r in records]),
        })
    rows.sort(key=lambda r: r["test_acc"]["mean"], reverse=True)

    print("Marginal per-tau summary (mean +/- std across seeds)")
    print(f"{'tau':>10} {'n_seeds':>8} {'acc mean':>10} {'acc std':>9} {'infer ns/s':>12}")
    print("-" * 55)
    for r in rows:
        print(f"{r['tau']:>10} {r['n_seeds']:>8} {r['test_acc']['mean']:>10.4f} "
              f"{r['test_acc']['std']:>9.4f} {r['infer_time_per_sample_ns']['mean']:>12.1f}")

    best = rows[0]
    print(f"\nBest tau (marginal): {best['tau']} "
          f"(acc={best['test_acc']['mean']:.4f} +/- {best['test_acc']['std']:.4f}, "
          f"n={best['n_seeds']} seeds)")

    # ── paired per-seed x tau pivot ─────────────────────────────────────────
    # For a fixed seed, every tau shares the same connections/init/split (see
    # module docstring), so this table is a like-for-like comparison of tau's
    # effect alone -- not confounded by which seed happened to get a
    # favourable initialisation.
    taus = sorted(records_by_tau.keys())
    seeds = sorted({r["seed"] for records in records_by_tau.values() for r in records})

    acc_by_seed_tau = {seed: {} for seed in seeds}
    for tau, records in records_by_tau.items():
        for r in records:
            acc_by_seed_tau[r["seed"]][tau] = r["test_acc"]

    print("\nPaired per-seed x tau (same connections/init/split within a row)")
    header = f"{'seed':>6}" + "".join(f"{tau:>10}" for tau in taus) + f"{'best_tau':>12}"
    print(header)
    print("-" * len(header))
    win_counts = {tau: 0 for tau in taus}
    pivot = []
    for seed in seeds:
        accs = acc_by_seed_tau[seed]
        row_str = f"{seed:>6}"
        for tau in taus:
            v = accs.get(tau)
            row_str += f"{v:>10.4f}" if v is not None else f"{'--':>10}"
        present = {tau: v for tau, v in accs.items() if v is not None}
        best_tau_for_seed = max(present, key=present.get) if present else None
        if best_tau_for_seed is not None:
            win_counts[best_tau_for_seed] += 1
        row_str += f"{best_tau_for_seed!s:>12}"
        print(row_str)
        pivot.append({"seed": seed, "acc_by_tau": accs, "best_tau": best_tau_for_seed})

    print(f"\nWin count (how many seeds each tau was the best for):")
    for tau in sorted(win_counts, key=win_counts.get, reverse=True):
        print(f"  tau={tau:<10} wins={win_counts[tau]}/{len(seeds)}")

    out = {
        "marginal_by_tau": rows,
        "pivot_seed_by_tau": pivot,
        "win_counts": win_counts,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
