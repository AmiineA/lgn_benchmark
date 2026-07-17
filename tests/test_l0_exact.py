"""
The 3-feature exact-L0 smoke test: a toy model where flipping the
prediction provably requires exactly 2 of 3 binary features to move.
Confirms attack_l0 reports k=2 (not 1, not 3), witnessed, exact -- i.e. the
z3.AtMost cardinality encoding finds the true minimal changed-block count
rather than an over- or under-estimate.
"""

from itertools import product

import numpy as np
import veritas
from sklearn.tree import DecisionTreeClassifier

from lgn_benchmark.robustness.tree_verifier import (
    NumericFeature, calibrate_addtree, build_verifier_cache,
)
from lgn_benchmark.robustness.variant_b import attack_l0


def _majority_vote_clf():
    """3 binary features; label = 1 iff at least 2 of them are 1 (a
    majority vote) -- trained on all 8 combinations, so the tree
    reproduces the rule exactly."""
    X = np.array(list(product([0, 1], repeat=3)), dtype=float)
    y = np.array([1 if row.sum() >= 2 else 0 for row in X], dtype=int)
    clf = DecisionTreeClassifier(random_state=0)
    clf.fit(X, y)
    return clf, X, y


def test_l0_finds_exact_minimal_changed_count():
    clf, X, y = _majority_vote_clf()
    at = veritas.get_addtree(clf)
    calibrate_addtree(clf, at, X)

    numeric_features = [NumericFeature(f"f{i}", index=i, n_buckets=2, values=[0.0, 1.0]) for i in range(3)]
    cat_blocks = []

    vc = build_verifier_cache(at, n_features=3, base_timeout=5.0)
    pairwise_cache = {(0, 1): vc[0], (1, 0): vc[1]}
    predict_fn = lambda xp: int(at.eval(xp.reshape(1, -1))[0, 0] > 0)

    example = np.array([0.0, 0.0, 0.0])  # sum=0 -> predicted class 0
    pred_class = int(clf.predict(example.reshape(1, -1))[0])
    assert pred_class == 0

    result = attack_l0(
        pairwise_cache, predict_fn, example, pred_class, n_classes=2,
        numeric_features=numeric_features, cat_blocks=cat_blocks,
        max_time=10.0, per_query_timeout=3.0,
    )
    assert result["k"] == 2
    assert result["outcome"] == "flipped"
    assert result["witnessed"] is True
    assert result["exact"] is True
