"""
The tree models, as a rule rather than a search -- same discipline as
`scripts/sizes.py` on the LGN side.

THREE METHODS, NOT THREE SIZES. The LGN and ReLU families each contribute a
small/mid/large ladder because size is the axis of interest there. Trees
contribute one model per LEARNER instead (decision tree, random forest,
gradient boosting), because that is the axis practitioners actually choose
along and it is what the report's contribution list promises.

DEPTH IS BOUNDED, AND THAT IS A REAL DECISION. sklearn's default
`RandomForestClassifier` grows 100 unbounded trees; on adult that is roughly
920,000 nodes, which no exact counterfactual method finishes on in reasonable
time -- `lgn_benchmark` capped its own verifier at 50,000 nodes for exactly
this reason and simply skipped anything larger. An unbounded forest would
therefore not produce a robustness column at all, so the choice is not
"bounded or unbounded", it is "bounded or absent".

MAX_DEPTH = 5 with 100 estimators is the regime OCEAN's own experiments use,
so the verification cost is known to be tractable there. The accuracy cost is
real and must be reported rather than hidden: a depth-5 forest is weaker than
an unbounded one, and the tree column should be read as "a tree ensemble one
can actually certify", not "the best tree ensemble obtainable".

DEPTH IS NOT ADAPTED PER DATASET, AND THAT IS CHECKED, NOT ASSUMED. The worry
a fixed depth is meant to guard against is a tree deep enough to memorise a
few dozen training rows each. Requiring floor(log2(n_train)) - 3 >= MAX_DEPTH
as a floor of "enough data per doubling of depth" gives 5.3 (students, the
smallest dataset at 316 rows) up to 12.1 (adult, 36177 rows) -- every dataset
clears MAX_DEPTH=5 with room to spare, so one fixed depth is already the
per-dataset-adapted answer for every dataset in this benchmark; it would only
need lowering if a much smaller dataset were added later.

DT_MAX_LEAVES *is* adapted, because leaves (not depth) are what a single
unbounded-depth tree can spend on memorisation, and the datasets range over
two orders of magnitude in n_train (316 to 36177). The rule is >= 15 training
rows per leaf on average: `min(50, max(8, n_train // 15))`. Every dataset
hits the 50 ceiling except `students` (316 rows -> 21 leaves); 50 itself
matches lgn_benchmark's own choice for the datasets large enough to reach it.
15 rows/leaf is a rule of thumb, not a tuned value -- sklearn's own default
`min_samples_leaf` is 1, and this is a much more conservative floor against a
50-leaf tree on 316 rows landing some leaves on a single training point.
"""

from __future__ import annotations

# Bounded so the ensembles are verifiable; see module docstring. Fixed across
# datasets -- the module docstring shows why that is already the
# per-dataset-adapted answer here, not an oversight.
N_ESTIMATORS = 100
MAX_DEPTH = 5

MIN_ROWS_PER_LEAF = 15
DT_MAX_LEAVES_CEILING = 50
DT_MAX_LEAVES_FLOOR = 8


def dt_max_leaves(n_train: int) -> int:
    """>= MIN_ROWS_PER_LEAF training rows per leaf on average, clamped to
    [DT_MAX_LEAVES_FLOOR, DT_MAX_LEAVES_CEILING]. See module docstring."""
    return min(DT_MAX_LEAVES_CEILING,
               max(DT_MAX_LEAVES_FLOOR, n_train // MIN_ROWS_PER_LEAF))

MODELS = ("decision_tree", "random_forest", "xgboost")

# Seeds: the same 10 the LGN and ReLU accuracy columns average over, so the
# three families' accuracy numbers carry the same amount of evidence.
N_SEEDS = 10


def model_specs(seed: int, n_train: int) -> dict:
    """The three learners, constructed identically for every dataset except
    for `DT_MAX_LEAVES`, which is adapted to `n_train` -- see module
    docstring. No other per-dataset hyperparameters: `lgn_benchmark` carried
    tuned kwargs for adult and compas; reusing them would reintroduce exactly
    the per-dataset branching this project removed everywhere else, and would
    make "the random forest" mean something different on each row of the
    table.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    import xgboost as xgb

    return {
        "decision_tree": DecisionTreeClassifier(
            random_state=seed, max_leaf_nodes=dt_max_leaves(n_train)),
        "random_forest": RandomForestClassifier(
            random_state=seed, n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH,
            n_jobs=-1),
        # hist tree_method matches sklearn's split-finding closely enough that
        # the two ensembles are comparable; `n_jobs=1` because the inference
        # timing below is single-threaded and training threads would otherwise
        # be the only thing that differs between the two ensemble rows.
        "xgboost": xgb.XGBClassifier(
            random_state=seed, n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH,
            verbosity=0, n_jobs=1, tree_method="hist"),
    }
