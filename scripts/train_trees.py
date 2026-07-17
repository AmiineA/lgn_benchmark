"""
Train Decision Tree, Random Forest, and XGBoost on a tabular dataset.

All models use default sklearn/xgboost hyperparameters (no tuning).

--feature-encoding (adult, wdbc, diabetes only):
  ordinal    — numeric features as bucket index (same thresholds as LGN). Default.
  continuous — numeric features as raw float values.
Nominal categoricals (adult) are always one-hot. Breast cancer / compas ignore
this flag (their one ordered feature has no bucketing thresholds to vary).

Inference timing (infer_time_per_sample_ns) is measured with every model
forced to a SINGLE thread (see lgn_benchmark.models.trees._infer):
RandomForestClassifier defaults to n_jobs=-1 (all cores) for both fit and
predict, while DecisionTreeClassifier has no parallelism and XGBoost is
already constructed with n_jobs=1 -- timing RF on all cores would make its
per-sample inference time incomparable to the other two. Only the TIMING
measurement is single-threaded; the returned `clf` keeps its original
n_jobs for any other use (e.g. robustness verification's repeated .predict
calls, which don't need this restriction).

Usage:
    python scripts/train_trees.py --dataset adult --feature-encoding ordinal
    python scripts/train_trees.py --dataset adult --feature-encoding continuous
    python scripts/train_trees.py --dataset wdbc  --feature-encoding ordinal
    python scripts/train_trees.py --dataset wdbc  --feature-encoding continuous
    python scripts/train_trees.py --dataset breast_cancer
    python scripts/train_trees.py --dataset compas --seed 0

Saves:
    saved_models/<dataset>/trees_<enc>_seed<seed>.json   (adult, wdbc, diabetes)
    saved_models/<dataset>/trees_seed<seed>.json          (other datasets)
    saved_models/<dataset>/trees_<enc|nothing>_seed<seed>_models.joblib
        (fitted classifiers, {name: clf} -- load directly with
        joblib.load(...) instead of retraining, e.g. from
        run_robustness_trees.py via --models-path)
"""

import os
import json
import argparse
import importlib

import joblib

from lgn_benchmark.config import BRANCHED_DATASETS, DT_MAX_LEAVES, TUNED_KWARGS
from lgn_benchmark.models.trees import train_all_models, json_stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["adult", "compas", "breast_cancer", "wdbc", "diabetes"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="saved_models")
    parser.add_argument(
        "--feature-encoding", choices=["continuous", "ordinal"], default="ordinal",
        help="How numeric features are encoded for tree models (adult, wdbc, diabetes only).",
    )
    args = parser.parse_args()

    ds_mod = importlib.import_module(f"lgn_benchmark.datasets.{args.dataset}")
    print(f"Loading {args.dataset} (seed={args.seed}) ...")
    load_kwargs = {"seed": args.seed}
    if args.dataset in BRANCHED_DATASETS:
        load_kwargs["feature_encoding"] = args.feature_encoding
    else:
        print(f"  note: --feature-encoding is ignored for {args.dataset} "
              f"(only applies to: {sorted(BRANCHED_DATASETS)})")
    X_train, X_test, y_train, y_test = ds_mod.load_for_trees(**load_kwargs)
    print(f"  train={X_train.shape}, test={X_test.shape}")

    out_dir = os.path.join(args.out, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    dt_max_leaves = DT_MAX_LEAVES.get(args.dataset, 50)
    tuned = TUNED_KWARGS.get(args.dataset, {})
    results = train_all_models(X_train, X_test, y_train, y_test, args.seed,
                               dt_max_leaf_nodes=dt_max_leaves,
                               rf_tuned_kwargs=tuned.get("rf"),
                               xgb_tuned_kwargs=tuned.get("xgb"))

    applied_feature_encoding = args.feature_encoding if args.dataset in BRANCHED_DATASETS else None
    summary = {"dataset": args.dataset, "seed": args.seed,
               "feature_encoding": applied_feature_encoding, "models": {}}
    for name, r in results.items():
        print(f"  {name}: acc={r['test_acc']:.4f}  train={r['train_time_s']:.3f}s  "
              f"infer={r['infer_time_per_sample_ns']:.1f} ns/sample  params={r['n_params']}")
        summary["models"][name] = {k: v for k, v in r.items() if k != "clf"}

    stem = json_stem(args.dataset, args.feature_encoding, args.seed)
    results_path = os.path.join(out_dir, f"{stem}.json")
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved → {results_path}")

    models_path = os.path.join(out_dir, f"{stem}_models.joblib")
    joblib.dump({name: r["clf"] for name, r in results.items()}, models_path)
    print(f"Saved fitted models → {models_path}")


if __name__ == "__main__":
    main()
