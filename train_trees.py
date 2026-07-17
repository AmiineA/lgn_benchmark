"""
Train Decision Tree, Random Forest, and XGBoost on a tabular dataset.

All models use default sklearn/xgboost hyperparameters (no tuning).

--feature-encoding (adult, wdbc, diabetes only):
  ordinal    — numeric features as bucket index (same thresholds as LGN). Default.
  continuous — numeric features as raw float values.
Nominal categoricals (adult) are always one-hot. Breast cancer / compas ignore
this flag (their one ordered feature has no bucketing thresholds to vary).

Inference timing (infer_time_per_sample_ns) is measured with every model
forced to a SINGLE thread (see _infer): RandomForestClassifier defaults to
n_jobs=-1 (all cores) for both fit and predict, while DecisionTreeClassifier
has no parallelism and XGBoost is already constructed with n_jobs=1 -- timing
RF on all cores would make its per-sample inference time incomparable to the
other two. Only the TIMING measurement is single-threaded; the returned
`clf` keeps its original n_jobs for any other use (e.g. robustness
verification's repeated .predict calls, which don't need this restriction).

Usage:
    python train_trees.py --dataset adult --feature-encoding ordinal
    python train_trees.py --dataset adult --feature-encoding continuous
    python train_trees.py --dataset wdbc  --feature-encoding ordinal
    python train_trees.py --dataset wdbc  --feature-encoding continuous
    python train_trees.py --dataset breast_cancer
    python train_trees.py --dataset compas --seed 0

Saves:
    saved_models/<dataset>/trees_<enc>_seed<seed>.json   (adult, wdbc, diabetes)
    saved_models/<dataset>/trees_seed<seed>.json          (other datasets)
    saved_models/<dataset>/trees_<enc|nothing>_seed<seed>_models.joblib
        (fitted classifiers, {name: clf} -- load directly with
        joblib.load(...) instead of retraining, e.g. from robustness_trees.py
        via --models-path)
"""

import os
import json
import time
import argparse
import importlib

import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import xgboost as xgb

# Datasets that support the feature_encoding branch (continuous vs ordinal numerics)
_BRANCHED_DATASETS = {"adult", "wdbc", "diabetes"}

# DT max_leaf_nodes tuned per dataset: small datasets need tighter constraints
# to avoid overfitting (breast_cancer: 207 samples → 15; adult: 30k → 50).
# wdbc: accuracy plateaus at 8 leaves (15 total nodes) in both feature
# encodings -- 15 leaves gains nothing and just doubles tree size, which
# matters since deep/large trees choke robustness-verification tooling.
_DT_MAX_LEAVES = {
    "adult":         50,
    "breast_cancer": 15,
    "wdbc":          8,
}

# Per-dataset tuned hyperparameters for RF and XGBoost. No "rf"/"xgb" key
# means that "_tuned" variant is skipped entirely -- library defaults
# already give small enough models on their own (wdbc: max 4110 params for
# untuned random_forest; skips both _tuned variants).
# adult:         RF max_depth=8 / default XGBoost work well at 30k samples.
# breast_cancer: shallow trees needed; XGBoost gains a lot from max_depth=2.
# diabetes: only RF needs tuning -- its untuned default explodes to
# ~22k-28k total nodes (100 unconstrained trees on a noisy 614-row
# problem), vs XGBoost's already-reasonable ~3300-4100. Swept
# n_estimators x max_depth in both feature encodings; n_est=20 depth=4
# lands at ~550-580 total nodes for acc~0.77-0.79 (untuned ceiling is
# ~0.79-0.81), the best size/accuracy tradeoff in the sweep.
_TUNED_KWARGS = {
    "adult": {
        "rf":  {"max_depth": 8,  "min_samples_leaf": 4},
        "xgb": {},
    },
    "breast_cancer": {
        "rf":  {"max_depth": 5,  "min_samples_leaf": 1},
        "xgb": {"max_depth": 2,  "learning_rate": 0.1,
                "n_estimators": 100, "min_child_weight": 5},
    },
    "diabetes": {
        "rf": {"max_depth": 4, "min_samples_leaf": 3, "n_estimators": 20},
    },
}


def _train(clf, X_train, y_train):
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    return clf, time.perf_counter() - t0


_N_TIMING_REPS = 20


def _infer(clf, X_test, time_inference=True):
    # Force single-threaded prediction for the TIMING measurement only (see
    # module docstring) -- RandomForestClassifier is the only model type
    # here whose n_jobs isn't already 1.
    if not time_inference:
        # Caller only wants the fitted classifier (e.g. robustness_trees.py
        # falling back to a from-scratch train because no persisted
        # *_models.joblib was found) -- skip the _N_TIMING_REPS extra
        # predict() passes entirely rather than measuring a latency no one
        # will read.
        return clf.predict(X_test), None
    orig_n_jobs = getattr(clf, "n_jobs", None)
    if orig_n_jobs is not None and orig_n_jobs != 1:
        clf.n_jobs = 1
    try:
        clf.predict(X_test)  # warmup
        best = float("inf")
        for _ in range(_N_TIMING_REPS):
            t0 = time.perf_counter()
            clf.predict(X_test)
            best = min(best, time.perf_counter() - t0)
        preds = clf.predict(X_test)
    finally:
        if orig_n_jobs is not None:
            clf.n_jobs = orig_n_jobs
    return preds, best


def _count_params(name, clf):
    if name == "decision_tree":
        return int(clf.tree_.node_count)
    elif name.startswith("random_forest"):
        return int(sum(e.tree_.node_count for e in clf.estimators_))
    elif name.startswith("xgboost"):
        return len(clf.get_booster().trees_to_dataframe())


def train_all_models(X_train, X_test, y_train, y_test, seed: int,
                     dt_max_leaf_nodes: int = 50,
                     rf_tuned_kwargs: dict = None,
                     xgb_tuned_kwargs: dict = None,
                     time_inference: bool = True) -> dict:
    """Train DT/RF/XGBoost and return results dict. Does not write any files.
    The "_tuned" variants only appear when kwargs are actually supplied for
    this dataset -- no silent fallback to a generic default for datasets
    with no tuning entry of their own. time_inference=False skips _infer's
    _N_TIMING_REPS latency measurement entirely (infer_time_per_sample_ns
    comes back None) for a caller that only wants the fitted classifiers,
    e.g. robustness_trees.py's from-scratch fallback when no persisted
    *_models.joblib was found."""
    models = {
        "decision_tree": DecisionTreeClassifier(random_state=seed,
                                                 max_leaf_nodes=dt_max_leaf_nodes),
        "random_forest": RandomForestClassifier(random_state=seed, n_jobs=-1),
        "xgboost":        xgb.XGBClassifier(random_state=seed, verbosity=0, n_jobs=1),
    }
    if rf_tuned_kwargs:
        models["random_forest_tuned"] = RandomForestClassifier(random_state=seed, n_jobs=-1,
                                                                 **rf_tuned_kwargs)
    if xgb_tuned_kwargs:
        models["xgboost_tuned"] = xgb.XGBClassifier(random_state=seed, verbosity=0,
                                                      n_jobs=1, **xgb_tuned_kwargs)

    n_test = len(y_test)
    results = {}
    for name, clf in models.items():
        clf, train_time = _train(clf, X_train, y_train)
        preds, infer_time = _infer(clf, X_test, time_inference=time_inference)
        acc = accuracy_score(y_test, preds)
        n_params = _count_params(name, clf)
        infer_ns = (infer_time / n_test * 1e9) if infer_time is not None else None
        results[name] = {
            "clf":                       clf,
            "test_acc":                  round(acc, 6),
            "train_time_s":              round(train_time, 4),
            "infer_time_per_sample_ns":  round(infer_ns, 2) if infer_ns is not None else None,
            "n_params":                  n_params,
        }
    return results


def _json_stem(dataset: str, feature_encoding: str, seed: int) -> str:
    if dataset in _BRANCHED_DATASETS:
        return f"trees_{feature_encoding}_seed{seed}"
    return f"trees_seed{seed}"


def load_or_train_models(dataset, seed, X_train, X_test, y_train, y_test, feature_encoding,
                         models_path=None, models_dir="saved_models", force_retrain=False,
                         time_inference=True):
    """Shared model-acquisition logic for every robustness CLI that attacks
    tree models (robustness_trees.py, run_robustness_paired.py): loads an
    already-fitted *_models.joblib -- either an explicit --models-path, or
    one auto-discovered at models_dir/dataset/{_json_stem(...)}_models.joblib
    (train_trees.py's own default save location/naming) -- instead of
    retraining DT/RF/XGB from scratch, unless force_retrain is set or no
    matching file exists (in which case this falls back to training, same
    as train_trees.py's own CLI). Returns the same shape train_all_models
    does: dict[name] -> {"clf", "test_acc", "n_params", ...}."""
    auto_path = os.path.join(models_dir, dataset,
                             f"{_json_stem(dataset, feature_encoding, seed)}_models.joblib")
    path = models_path or (auto_path if (not force_retrain and os.path.exists(auto_path)) else None)

    if path:
        import joblib
        from sklearn.metrics import accuracy_score
        loaded = joblib.load(path)
        results = {}
        for name, clf in loaded.items():
            preds = clf.predict(X_test)
            results[name] = {
                "clf": clf,
                "test_acc": round(float(accuracy_score(y_test, preds)), 6),
                "n_params": _count_params(name, clf),
            }
        print(f"  Loaded {len(results)} fitted models from {path}")
        return results

    if not force_retrain:
        print(f"  No trained models found at {auto_path} -- retraining from "
              f"scratch (run train_trees.py first to persist and reuse them next time).")
    dt_max_leaves = _DT_MAX_LEAVES.get(dataset, 50)
    tuned = _TUNED_KWARGS.get(dataset, {})
    return train_all_models(X_train, X_test, y_train, y_test, seed,
                            dt_max_leaf_nodes=dt_max_leaves,
                            rf_tuned_kwargs=tuned.get("rf"),
                            xgb_tuned_kwargs=tuned.get("xgb"),
                            time_inference=time_inference)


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

    ds_mod = importlib.import_module(f"datasets.{args.dataset}")
    print(f"Loading {args.dataset} (seed={args.seed}) ...")
    load_kwargs = {"seed": args.seed}
    if args.dataset in _BRANCHED_DATASETS:
        load_kwargs["feature_encoding"] = args.feature_encoding
    else:
        print(f"  note: --feature-encoding is ignored for {args.dataset} "
              f"(only applies to: {sorted(_BRANCHED_DATASETS)})")
    X_train, X_test, y_train, y_test = ds_mod.load_for_trees(**load_kwargs)
    print(f"  train={X_train.shape}, test={X_test.shape}")

    out_dir = os.path.join(args.out, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    dt_max_leaves = _DT_MAX_LEAVES.get(args.dataset, 50)
    tuned = _TUNED_KWARGS.get(args.dataset, {})
    results = train_all_models(X_train, X_test, y_train, y_test, args.seed,
                               dt_max_leaf_nodes=dt_max_leaves,
                               rf_tuned_kwargs=tuned.get("rf"),
                               xgb_tuned_kwargs=tuned.get("xgb"))

    applied_feature_encoding = args.feature_encoding if args.dataset in _BRANCHED_DATASETS else None
    summary = {"dataset": args.dataset, "seed": args.seed,
               "feature_encoding": applied_feature_encoding, "models": {}}
    for name, r in results.items():
        print(f"  {name}: acc={r['test_acc']:.4f}  train={r['train_time_s']:.3f}s  "
              f"infer={r['infer_time_per_sample_ns']:.1f} ns/sample  params={r['n_params']}")
        summary["models"][name] = {k: v for k, v in r.items() if k != "clf"}

    stem = _json_stem(args.dataset, args.feature_encoding, args.seed)
    results_path = os.path.join(out_dir, f"{stem}.json")
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved → {results_path}")

    models_path = os.path.join(out_dir, f"{stem}_models.joblib")
    joblib.dump({name: r["clf"] for name, r in results.items()}, models_path)
    print(f"Saved fitted models → {models_path}")


if __name__ == "__main__":
    main()
