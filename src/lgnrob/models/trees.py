"""
Tree-model fitting and inference timing, used by scripts/train_trees.py.

Inference is timed on one thread (the minimum over N_TIMING_REPS passes after
a warm-up): RandomForestClassifier would otherwise predict on all cores,
while the other models run on one. A random forest is timed through
treelite's GTIL engine, since sklearn's own predict loops over the trees in
Python and would be several times slower than a compiled forest; XGBoost
and decision trees use their own predictors. Predictions always come from
the model's own predict.
"""

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from lgnrob.config import N_TIMING_REPS


def _train(clf, X_train, y_train):
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    return clf, time.perf_counter() - t0


def _infer_rf_treelite(clf, X_test):
    """RF-specific timing path via treelite's GTIL engine (see module
    docstring) -- falls back to the naive sklearn path with a warning if
    treelite isn't installed. Correctness (the returned `preds`) always
    comes from sklearn's own .predict(), untouched by which engine times
    the inference -- confirmed treelite/sklearn predictions agree 100% on
    every dataset tested here."""
    try:
        import treelite
        import treelite.gtil as gtil
    except ImportError:
        print("  WARNING: treelite not installed -- falling back to naive "
              "sklearn RandomForestClassifier.predict() timing (~3-6x "
              "slower than a compiled forest due to Python per-tree dispatch "
              "overhead, not representative of an optimized deployment). "
              "pip install treelite (or `pip install -e '.[timing]'`) for "
              "a fair comparison against XGBoost's compiled booster.")
        return _infer_naive(clf, X_test)

    preds = clf.predict(X_test)
    tl_model = treelite.sklearn.import_model(clf)
    X = np.asarray(X_test, dtype=np.float64)
    gtil.predict(tl_model, X, nthread=1)  # warmup
    best = float("inf")
    for _ in range(N_TIMING_REPS):
        t0 = time.perf_counter()
        gtil.predict(tl_model, X, nthread=1)
        best = min(best, time.perf_counter() - t0)
    return preds, best


def _infer_naive(clf, X_test):
    """Single-threaded sklearn/xgboost .predict() timing -- see module
    docstring for why this is only used for DecisionTree/XGBoost (both
    already near-optimal) and as RF's fallback when treelite is absent."""
    orig_n_jobs = getattr(clf, "n_jobs", None)
    if orig_n_jobs is not None and orig_n_jobs != 1:
        clf.n_jobs = 1
    try:
        clf.predict(X_test)  # warmup
        best = float("inf")
        for _ in range(N_TIMING_REPS):
            t0 = time.perf_counter()
            clf.predict(X_test)
            best = min(best, time.perf_counter() - t0)
        preds = clf.predict(X_test)
    finally:
        if orig_n_jobs is not None:
            clf.n_jobs = orig_n_jobs
    return preds, best


def _infer(clf, X_test):
    """(predictions, seconds per full pass) on one thread."""
    if isinstance(clf, RandomForestClassifier):
        return _infer_rf_treelite(clf, X_test)
    return _infer_naive(clf, X_test)
