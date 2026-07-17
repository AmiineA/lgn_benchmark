"""
load_for_trees/load_for_lgn determinism per seed: calling either twice with
the same seed must return byte-identical data. This matters most for
compas/diabetes/wdbc (seed-DEPENDENT splits, see README's seed-semantics
table) but is checked for all five datasets uniformly.
"""

import numpy as np
import pytest


def _assert_arrays_equal(a, b):
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("dataset", ["adult", "breast_cancer", "compas", "diabetes", "wdbc"])
def test_load_for_trees_deterministic(dataset):
    import importlib
    mod = importlib.import_module(f"lgn_benchmark.datasets.{dataset}")
    a = mod.load_for_trees(seed=0)
    b = mod.load_for_trees(seed=0)
    _assert_arrays_equal(a, b)


@pytest.mark.parametrize("dataset", ["compas", "diabetes", "wdbc"])
def test_load_for_trees_seed_changes_split(dataset):
    """Seed-dependent datasets must actually produce a DIFFERENT split
    across seeds (a sanity check that --seed is wired to the split at
    all, not silently ignored)."""
    import importlib
    mod = importlib.import_module(f"lgn_benchmark.datasets.{dataset}")
    a = mod.load_for_trees(seed=0)
    b = mod.load_for_trees(seed=1)
    X_train_a, X_train_b = a[0], b[0]
    assert X_train_a.shape == X_train_b.shape
    assert not np.array_equal(X_train_a, X_train_b)


@pytest.mark.parametrize("dataset", ["adult", "breast_cancer"])
def test_load_for_trees_seed_inert_for_fixed_split_datasets(dataset):
    """adult (fixed UCI split) and breast_cancer (hardcoded random_state=0)
    ignore the seed argument entirely -- a change here would be a silent
    behavior change worth flagging, not treated as a bug fix."""
    import importlib
    mod = importlib.import_module(f"lgn_benchmark.datasets.{dataset}")
    a = mod.load_for_trees(seed=0)
    b = mod.load_for_trees(seed=1)
    _assert_arrays_equal(a, b)
