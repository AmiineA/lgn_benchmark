"""
Shared per-dataset configuration constants, single-sourced here so
scripts/train_trees.py, robustness CLIs, and tests never risk drifting
apart on what "the tuned RF for adult" or "the default encoding size" means.
"""

# Datasets that support the feature_encoding branch (continuous vs ordinal
# numerics) in load_for_trees/train_trees.py.
BRANCHED_DATASETS = {"adult", "wdbc", "diabetes"}

# Datasets where robustness Variant A ("fixed categoricals, ordinal
# distance") is defined: numeric features with a real continuous span to
# weight by. compas's RecSupervisionLevel and breast_cancer's "ordered"
# features are atomic pre-binned codes with no such span, so Variant A
# simply isn't a well-defined metric for them (see
# robustness/variant_a.py's module docstring) -- not merely unimplemented.
VARIANT_A_DATASETS = {"adult", "diabetes", "wdbc"}

# Datasets whose numeric features go through the quantile-binning pipeline
# (datasets/encoding.py's fit_bin_edges) and therefore take an
# --encoding-size argument; every other dataset has fixed/pre-binned
# thresholds and ignores it.
QUANTILE_BINNED_DATASETS = {"diabetes", "wdbc"}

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
# means that "_tuned" variant is skipped entirely.
# Values match the project writeup's reported-accuracy tables exactly
# (breast_cancer/diabetes/wdbc), except:
# - adult: the paper's literal max_depth=20/n_estimators=100 gives 199,008
#   total nodes -- far past DEFAULT_MAX_NODES=50,000, so Z3 can't encode it
#   at all (robustness runs auto-skip it). Grid-searched max_depth in
#   9..12 x n_estimators in 10..50 x min_samples_leaf in 1..6 for the best
#   accuracy under a small node budget: max_depth=11/n_estimators=15/
#   min_samples_leaf=5 gives 84.75% (vs the paper's 85.0%, -0.25pp) at
#   5,809 total nodes -- comfortably Z3-tractable, same size range as
#   compas's/diabetes's working tuned RFs below.
# - compas: no paper table entry for a tuned RF -- max_depth=8/
#   n_estimators=20/min_samples_leaf=4 was chosen by the same kind of grid
#   search for the best size/accuracy tradeoff: 82.69% (vs decision_tree's
#   83.26%) at 4816 total nodes, comfortably Z3-tractable.
TUNED_KWARGS = {
    "adult": {
        "rf":  {"max_depth": 11, "min_samples_leaf": 5, "n_estimators": 15},
        "xgb": {},
    },
    "breast_cancer": {
        "rf":  {"max_depth": 5,  "min_samples_leaf": 1},
        "xgb": {"max_depth": 2,  "learning_rate": 0.1,
                "n_estimators": 100, "min_child_weight": 5},
    },
    "compas": {
        "rf": {"max_depth": 8, "n_estimators": 20, "min_samples_leaf": 4},
    },
    "diabetes": {
        "rf": {"max_depth": 5, "min_samples_leaf": 2, "n_estimators": 100},
    },
    "wdbc": {
        "rf": {"max_depth": 8, "min_samples_leaf": 1, "n_estimators": 100},
    },
}

# Nominal quantile-bin count for diabetes/wdbc's numeric encoding
# (datasets/encoding.py's fit_bin_edges) when a caller doesn't override it
# with --encoding-size -- the EFFECTIVE per-feature bucket count can still be
# smaller after duplicate-edge deduplication, see that module's docstring.
DEFAULT_ENCODING_SIZE = 10

# Repetitions for every inference-latency measurement (minimum over reps of
# a full test-set pass). Shared by models/lgn.py (compiled inference) and
# models/trees.py (clf.predict) so both sides use the same protocol.
N_TIMING_REPS = 20

# Fixed cost of switching a categorical block to a different valid category,
# used by robustness/variant_c.py (L_inf) and robustness/variant_d.py (L_1) --
# half of a full-range numeric traversal (numeric costs are rescaled to
# [0, 1], see robustness/tree_verifier.py's compute_feature_weights). Unlike
# fix_cat_L_inf/L_0 (robustness/variant_a.py, robustness/variant_b.py),
# giving categoricals a defined, finite cost instead of pinning them removes
# the reason fix_cat_L_inf is dataset-restricted -- L_inf/L_1 are defined for
# every dataset.
CATEGORICAL_SWITCH_COST = 0.5
