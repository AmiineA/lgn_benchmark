"""
AddTree-vs-clf agreement, per model type, including compas's multiclass
path. calibrate_addtree/verify_multiclass_addtree already raise on
disagreement below their threshold -- these tests simply run every
conversion path against a real trained model and let that self-check do the
verification, catching a converter regression (e.g. a future dtai-veritas
upgrade changing a converter's leaf-value convention) immediately rather
than as a confusing failure deep inside a robustness run.
"""

import pytest
import veritas

from lgn_benchmark.datasets.wdbc import load_for_trees as load_wdbc
from lgn_benchmark.datasets.compas import load_for_trees as load_compas
from lgn_benchmark.models.trees import train_all_models
from lgn_benchmark.robustness.tree_verifier import calibrate_addtree
from lgn_benchmark.robustness.multiclass import get_multiclass_addtree, verify_multiclass_addtree


@pytest.mark.parametrize("model_name", ["decision_tree", "random_forest", "xgboost"])
def test_binary_addtree_agreement(model_name):
    X_train, X_test, y_train, y_test = load_wdbc(seed=0)
    results = train_all_models(X_train, X_test, y_train, y_test, seed=0, dt_max_leaf_nodes=15)
    clf = results[model_name]["clf"]
    at = veritas.get_addtree(clf)
    calibrate_addtree(clf, at, X_test)  # raises RuntimeError on disagreement >= 0.1%


@pytest.mark.parametrize("model_name", ["decision_tree", "xgboost"])
def test_multiclass_addtree_agreement_compas(model_name):
    # random_forest skipped: untuned compas RF is too large to be a fast test.
    X_train, X_test, y_train, y_test = load_compas(seed=0)
    results = train_all_models(X_train, X_test, y_train, y_test, seed=0, dt_max_leaf_nodes=50)
    clf = results[model_name]["clf"]
    at = get_multiclass_addtree(clf)
    verify_multiclass_addtree(clf, at, X_test)  # raises RuntimeError on disagreement >= 0.1%
