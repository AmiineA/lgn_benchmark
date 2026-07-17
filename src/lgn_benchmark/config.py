"""
Shared per-dataset configuration constants, single-sourced here so
scripts/train_trees.py, robustness CLIs, and tests never risk drifting
apart on what "the tuned RF for adult" or "the default encoding size" means.
"""

# Datasets that support the feature_encoding branch (continuous vs ordinal
# numerics) in load_for_trees/train_trees.py.
BRANCHED_DATASETS = {"adult", "wdbc", "diabetes"}

# DT max_leaf_nodes tuned per dataset: small datasets need tighter constraints
# to avoid overfitting (breast_cancer: 207 samples -> 15; adult: 30k -> 50).
# wdbc: accuracy plateaus at 8 leaves (15 total nodes) in both feature
# encodings -- 15 leaves gains nothing and just doubles tree size, which
# matters since deep/large trees choke robustness-verification tooling.
DT_MAX_LEAVES = {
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
TUNED_KWARGS = {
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

# Nominal quantile-bin count for diabetes/wdbc's numeric encoding
# (datasets/encoding.py's fit_bin_edges) when a caller doesn't override it
# with --encoding-size -- the EFFECTIVE per-feature bucket count can still be
# smaller after duplicate-edge deduplication, see that module's docstring.
DEFAULT_ENCODING_SIZE = 10
