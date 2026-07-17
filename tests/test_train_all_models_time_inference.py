"""
Regression test for item 2.4's time_inference=False path: skips _infer's
_N_TIMING_REPS latency measurement (infer_time_per_sample_ns comes back
None) without changing the fitted classifier, test_acc, or n_params --
used by robustness_trees.py's from-scratch fallback when no persisted
*_models.joblib is found, since a robustness run never reads inference
latency.
"""

from lgn_benchmark.datasets.wdbc import load_for_trees as load_wdbc
from lgn_benchmark.models.trees import train_all_models


def test_time_inference_false_skips_timing_but_keeps_accuracy():
    X_train, X_test, y_train, y_test = load_wdbc(seed=0)

    timed = train_all_models(X_train, X_test, y_train, y_test, seed=0, dt_max_leaf_nodes=8)
    untimed = train_all_models(X_train, X_test, y_train, y_test, seed=0, dt_max_leaf_nodes=8,
                                time_inference=False)

    assert set(timed.keys()) == set(untimed.keys())
    for name in timed:
        assert timed[name]["infer_time_per_sample_ns"] is not None
        assert untimed[name]["infer_time_per_sample_ns"] is None
        # Same seed/data/hyperparameters -> identical fit, independent of timing.
        assert timed[name]["test_acc"] == untimed[name]["test_acc"]
        assert timed[name]["n_params"] == untimed[name]["n_params"]
