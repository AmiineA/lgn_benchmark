"""
Run LGN + tree benchmarks for adult and breast_cancer over N seeds,
aggregate results into mean ± std, and organise outputs into two folders:

  saved_models/{dataset}/          <- per-seed LGN checkpoints + metadata
                                      (intermediate; cleaned up after aggregation)
  aggregated_runs/{dataset}/       <- aggregate JSONs + one representative checkpoint

Aggregate file naming:
  lgn_l{l}_k{k}_{suffix}_runs{n}.json          — LGN stats
  lgn_l{l}_k{k}_{suffix}_runs{n}_seed{s}.pt    — first seed checkpoint (kept for reproducibility)
  trees_runs{n}.json                             — DT / RF / XGBoost stats

Usage:
    python scripts/run_benchmark.py --n-seeds 10
    python scripts/run_benchmark.py --datasets adult breast_cancer --numeric-encoding thermometer
    python scripts/run_benchmark.py --seeds 0 --skip-lgn    # single-seed smoke-test for trees
"""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from lgn_benchmark.models.trees import train_all_models
from lgn_benchmark.config import BRANCHED_DATASETS as _TREE_BRANCHED, DT_MAX_LEAVES, TUNED_KWARGS


_CONFIGS = {
    "adult":         {"k": 256, "l": 5, "tau": 13.333, "num_iterations": 100_000},
    "breast_cancer": {"k": 128, "l": 5, "tau": 10.0,   "num_iterations": 600,
                      "batch_size": 100, "eval_freq": 200},
    # 4 layers x 200 neurons (k=201: nearest multiple of 3, required for
    # compas's 3-way Low/Medium/High GroupSum output). tau=6.666 chosen from
    # a 6-value grid search (3.333/6.666/10/20/33.333/66.666), 3 seeds each
    # (see aggregate_compas_tau_grid.py / saved_models/compas_tau_grid/).
    # num_iterations=97400 = 200 epochs at batch_size=100 (48638 train rows).
    "compas":        {"k": 201, "l": 4, "tau": 6.666,  "num_iterations": 97_400,
                      "batch_size": 100, "eval_freq": 9_740},
    # untuned starting point (like compas originally was): wdbc's default
    # encoding_size=10 quantile bins/feature x 30 features -> in_dim=300
    # (onehot), so k must be >= 150; k=300 gives ~2x headroom, matching
    # adult's ratio. num_iterations/batch_size mirror breast_cancer's
    # small-dataset settings (455 train rows here vs breast_cancer's ~155).
    "wdbc":          {"k": 300, "l": 4, "tau": 10.0,   "num_iterations": 600,
                      "batch_size": 100, "eval_freq": 200},
    # untuned starting point: encoding_size=10 quantile bins/feature x 8
    # features -> in_dim=80 (onehot), so k must be >= 40; k=160 gives ~2x
    # headroom, matching wdbc/adult's ratio. num_iterations/batch_size
    # mirror wdbc/breast_cancer's small-dataset settings (614 train rows).
    "diabetes":      {"k": 160, "l": 4, "tau": 10.0,   "num_iterations": 600,
                      "batch_size": 100, "eval_freq": 200},
}


def _enc_suffix(numeric_encoding: str) -> str:
    return "thermo" if numeric_encoding == "thermometer" else "onehot"


def _lgn_stem(cfg: dict, seed: int, enc: str) -> str:
    return f"lgn_l{cfg['l']}_k{cfg['k']}_seed{seed}_{_enc_suffix(enc)}"


_TRAIN_LGN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_lgn.py")


def run_lgn(dataset: str, seed: int, cfg: dict,
            checkpoint_dir: str, numeric_encoding: str) -> dict | None:
    """Launch train_lgn.py as a subprocess; checkpoints land in checkpoint_dir."""
    cmd = [
        sys.executable, _TRAIN_LGN_PATH,
        "--dataset", dataset,
        "--k",   str(cfg["k"]),
        "--l",   str(cfg["l"]),
        "--tau", str(cfg["tau"]),
        "--num-iterations", str(cfg["num_iterations"]),
        "--seed", str(seed),
        "--out",  checkpoint_dir,
    ]
    if "batch_size" in cfg:
        cmd += ["--batch-size", str(cfg["batch_size"])]
    if "eval_freq" in cfg:
        cmd += ["--eval-freq", str(cfg["eval_freq"])]
    cmd += ["--numeric-encoding", numeric_encoding]
    if subprocess.run(cmd, check=False).returncode != 0:
        print(f"  [ERROR] LGN {dataset} seed={seed} exited non-zero")
        return None
    path = os.path.join(checkpoint_dir, dataset,
                        f"{_lgn_stem(cfg, seed, numeric_encoding)}.json")
    with open(path) as f:
        return json.load(f)


def run_trees(dataset: str, seed: int, feature_encoding: str = "ordinal") -> dict | None:
    """Train DT/RF/XGBoost in-memory; no files written."""
    ds_mod = importlib.import_module(f"lgn_benchmark.datasets.{dataset}")
    load_kwargs = {"seed": seed}
    if dataset in _TREE_BRANCHED:
        load_kwargs["feature_encoding"] = feature_encoding
    X_train, X_test, y_train, y_test = ds_mod.load_for_trees(**load_kwargs)
    dt_max_leaves = DT_MAX_LEAVES.get(dataset, 50)
    tuned = TUNED_KWARGS.get(dataset, {})
    results = train_all_models(X_train, X_test, y_train, y_test, seed,
                               dt_max_leaf_nodes=dt_max_leaves,
                               rf_tuned_kwargs=tuned.get("rf"),
                               xgb_tuned_kwargs=tuned.get("xgb"))
    return {name: {k: v for k, v in r.items() if k != "clf"} for name, r in results.items()}


def _agg(values: list[float]) -> dict:
    arr = np.array(values)
    return {"mean": round(float(arr.mean()), 6), "std": round(float(arr.std()), 6)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Explicit seed list (overrides --n-seeds)")
    parser.add_argument("--datasets", nargs="+", default=["adult", "breast_cancer"])
    parser.add_argument("--out", default="aggregated_runs",
                        help="Root folder for aggregate outputs.")
    parser.add_argument("--checkpoint-dir", default="saved_models",
                        help="Root folder where train_lgn.py saves per-seed files.")
    parser.add_argument("--skip-lgn",   action="store_true")
    parser.add_argument("--skip-trees", action="store_true")
    parser.add_argument(
        "--numeric-encoding", choices=["onehot", "thermometer"], default="thermometer",
        help="LGN numeric encoding variant.",
    )
    parser.add_argument(
        "--feature-encoding", choices=["continuous", "ordinal"], default="ordinal",
        help="Tree numeric feature encoding (adult only).",
    )
    args = parser.parse_args()

    seeds    = args.seeds if args.seeds is not None else list(range(args.n_seeds))
    enc      = args.numeric_encoding
    feat_enc = args.feature_encoding
    print(f"Seeds: {seeds}  |  numeric-encoding: {enc}  |  feature-encoding: {feat_enc}")

    full_summary = {}

    for dataset in args.datasets:
        cfg      = _CONFIGS[dataset]
        agg_dir  = os.path.join(args.out, dataset)
        os.makedirs(agg_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Dataset: {dataset}  "
              f"(k={cfg['k']}, l={cfg['l']}, tau={cfg['tau']}, "
              f"num_iterations={cfg['num_iterations']})")
        print(f"{'='*60}")

        lgn_records   = []
        lgn_ckpt_paths = []   # per-seed .pt paths to clean up after aggregation
        lgn_json_paths = []   # per-seed .json paths to clean up after aggregation
        tree_records  = {}

        for seed in seeds:
            print(f"\n--- seed={seed} ---")

            if not args.skip_lgn:
                rec = run_lgn(dataset, seed, cfg, args.checkpoint_dir, enc)
                if rec:
                    lgn_records.append(rec)
                    stem = _lgn_stem(cfg, seed, enc)
                    lgn_ckpt_paths.append(
                        os.path.join(args.checkpoint_dir, dataset, f"{stem}.pt"))
                    lgn_json_paths.append(
                        os.path.join(args.checkpoint_dir, dataset, f"{stem}.json"))
                    print(f"  LGN  acc={rec['test_acc']:.4f}  "
                          f"infer={rec['infer_time_per_sample_ns']:.1f} ns/sample")

            if not args.skip_trees:
                res = run_trees(dataset, seed, feat_enc)
                if res:
                    for model_name, mres in res.items():
                        tree_records.setdefault(model_name, []).append(mres)
                    for m, mres in res.items():
                        print(f"  {m:20s} acc={mres['test_acc']:.4f}  "
                              f"infer={mres['infer_time_per_sample_ns']:.1f} ns/sample")

        n = len(seeds)
        ds_summary = {}

        # ── LGN aggregate ────────────────────────────────────────────────────
        if lgn_records:
            lgn_agg = {
                "model": "lgn",
                "dataset": dataset,
                "config": {**cfg, "numeric_encoding": enc},
                "n_runs": len(lgn_records),
                "test_acc":                 _agg([r["test_acc"]                  for r in lgn_records]),
                "infer_time_per_sample_ns": _agg([r["infer_time_per_sample_ns"]  for r in lgn_records]),
                "train_time_s":             _agg([r["train_time_s"]              for r in lgn_records]),
            }
            suffix  = _enc_suffix(enc)
            agg_stem = f"lgn_l{cfg['l']}_k{cfg['k']}_{suffix}_runs{n}"
            agg_json = os.path.join(agg_dir, f"{agg_stem}.json")
            with open(agg_json, "w") as f:
                json.dump(lgn_agg, f, indent=2)

            # Move first seed's checkpoint into aggregated_runs (seed in name for reproducibility)
            first_seed = seeds[0]
            first_ckpt = lgn_ckpt_paths[0]
            agg_ckpt   = os.path.join(agg_dir, f"{agg_stem}_seed{first_seed}.pt")
            if os.path.exists(first_ckpt):
                shutil.move(first_ckpt, agg_ckpt)

            # Clean up remaining per-seed checkpoints and all per-seed JSONs
            for p in lgn_ckpt_paths[1:] + lgn_json_paths:
                try:
                    os.remove(p)
                except FileNotFoundError:
                    pass
            # Remove the first seed's JSON (already merged into aggregate)
            try:
                os.remove(lgn_json_paths[0])
            except FileNotFoundError:
                pass

            ds_summary["lgn"] = lgn_agg

        # ── Trees aggregate ──────────────────────────────────────────────────
        if tree_records:
            trees_agg = {"dataset": dataset, "n_runs": n, "models": {}}
            for model_name, records in tree_records.items():
                trees_agg["models"][model_name] = {
                    "n_runs":  len(records),
                    "test_acc":                 _agg([r["test_acc"]                 for r in records]),
                    "infer_time_per_sample_ns": _agg([r["infer_time_per_sample_ns"] for r in records]),
                    "n_params": records[0]["n_params"],
                }
            trees_stem = f"trees_{feat_enc}_runs{n}" if dataset in _TREE_BRANCHED else f"trees_runs{n}"
            trees_json = os.path.join(agg_dir, f"{trees_stem}.json")
            with open(trees_json, "w") as f:
                json.dump(trees_agg, f, indent=2)
            ds_summary["trees"] = trees_agg

        full_summary[dataset] = ds_summary

        # ── Print summary ────────────────────────────────────────────────────
        print(f"\n--- {dataset} SUMMARY ({n} seeds) ---")
        print(f"{'Model':<22} {'Acc mean':>10} {'Acc std':>9} {'Infer ns/s mean':>16}")
        print("-" * 62)
        if "lgn" in ds_summary:
            s = ds_summary["lgn"]
            print(f"{'lgn':<22} {s['test_acc']['mean']:>10.4f} "
                  f"{s['test_acc']['std']:>9.4f} "
                  f"{s['infer_time_per_sample_ns']['mean']:>16.1f}")
        if "trees" in ds_summary:
            for m, s in ds_summary["trees"]["models"].items():
                print(f"{m:<22} {s['test_acc']['mean']:>10.4f} "
                      f"{s['test_acc']['std']:>9.4f} "
                      f"{s['infer_time_per_sample_ns']['mean']:>16.1f}")

    # ── Top-level cross-dataset summary ─────────────────────────────────────
    summary_path = os.path.join(args.out, "benchmark_summary.json")
    with open(summary_path, "w") as f:
        json.dump(full_summary, f, indent=2)
    print(f"\nSaved aggregate → {args.out}/")


if __name__ == "__main__":
    main()
