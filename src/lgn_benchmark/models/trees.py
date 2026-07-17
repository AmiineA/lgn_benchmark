"""
Decision Tree / Random Forest / XGBoost training and model-acquisition
logic, shared by scripts/train_trees.py (the thin CLI), the robustness
CLIs that attack these models (scripts/run_robustness_trees.py,
scripts/run_robustness_paired.py), and tests -- kept out of the CLI script
itself so those callers import library code, not each other's script
modules.

All models use default sklearn/xgboost hyperparameters unless a
per-dataset tuning entry exists (see lgn_benchmark.config.TUNED_KWARGS).

Inference timing (infer_time_per_sample_ns) is measured with every model
forced to a SINGLE thread (see _infer): RandomForestClassifier defaults to
n_jobs=-1 (all cores) for both fit and predict, while DecisionTreeClassifier
has no parallelism and XGBoost is already constructed with n_jobs=1 -- timing
RF on all cores would make its per-sample inference time incomparable to the
other two. Only the TIMING measurement is single-threaded; the returned
`clf` keeps its original n_jobs for any other use (e.g. robustness
verification's repeated .predict calls, which don't need this restriction).
"""

import os
import time

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import xgboost as xgb

from lgn_benchmark.config import BRANCHED_DATASETS, DT_MAX_LEAVES, TUNED_KWARGS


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
        # Caller only wants the fitted classifier (e.g. a robustness CLI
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
    e.g. a robustness CLI's from-scratch fallback when no persisted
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


def json_stem(dataset: str, feature_encoding: str, seed: int) -> str:
    if dataset in BRANCHED_DATASETS:
        return f"trees_{feature_encoding}_seed{seed}"
    return f"trees_seed{seed}"


def load_or_train_models(dataset, seed, X_train, X_test, y_train, y_test, feature_encoding,
                         models_path=None, models_dir="saved_models", force_retrain=False,
                         time_inference=True):
    """Shared model-acquisition logic for every robustness CLI that attacks
    tree models: loads an already-fitted *_models.joblib -- either an
    explicit --models-path, or one auto-discovered at
    models_dir/dataset/{json_stem(...)}_models.joblib (train_trees.py's own
    default save location/naming) -- instead of retraining DT/RF/XGB from
    scratch, unless force_retrain is set or no matching file exists (in
    which case this falls back to training, same as train_trees.py's own
    CLI). Returns the same shape train_all_models does: dict[name] ->
    {"clf", "test_acc", "n_params", ...}."""
    auto_path = os.path.join(models_dir, dataset,
                             f"{json_stem(dataset, feature_encoding, seed)}_models.joblib")
    path = models_path or (auto_path if (not force_retrain and os.path.exists(auto_path)) else None)

    if path:
        import joblib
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
    dt_max_leaves = DT_MAX_LEAVES.get(dataset, 50)
    tuned = TUNED_KWARGS.get(dataset, {})
    return train_all_models(X_train, X_test, y_train, y_test, seed,
                            dt_max_leaf_nodes=dt_max_leaves,
                            rf_tuned_kwargs=tuned.get("rf"),
                            xgb_tuned_kwargs=tuned.get("xgb"),
                            time_inference=time_inference)
