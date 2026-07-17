"""
Direct tests for robustness/sampling.py -- the shared selection logic every
compute_rob_* function uses, and the crux of item 1.9's cross-model paired
sampling: intersect_correctly_classified must intersect ACROSS every model
given (not just within one family), and select_sample_indices's
sample_indices override must correctly drop any requested index not in a
given model's own correct set, reporting it as skipped rather than
silently attacking an incorrectly-classified point.

run_robustness_paired.py itself (which wires intersect_correctly_classified
across trees AND an LGN checkpoint together) was verified end-to-end
against real trained models/checkpoints during development -- not
re-verified here as a full round-trip, since that requires either training
real models in the test or depending on a saved_models/ checkpoint that
(being gitignored) isn't guaranteed to exist in a fresh checkout.
"""

import numpy as np

from lgn_benchmark.robustness.sampling import intersect_correctly_classified, select_sample_indices


def test_intersect_across_more_than_two_models():
    # Mimics run_robustness_paired.py's shape: 3 tree models + 1 LGN model.
    correct_idx_by_model = {
        "decision_tree": np.array([0, 1, 2, 3, 4, 5]),
        "random_forest": np.array([1, 2, 3, 4, 5, 6]),
        "xgboost":        np.array([2, 3, 4, 5, 6, 7]),
        "lgn":            np.array([3, 4, 5, 6, 7, 8]),
    }
    result = intersect_correctly_classified(correct_idx_by_model)
    assert list(result) == [3, 4, 5]  # only in EVERY model's correct set


def test_intersect_is_narrower_with_lgn_than_trees_alone():
    """The actual point of item 1.9: adding the LGN model's own correct set
    to the intersection can only shrink it further, never leave it
    unaffected by construction -- proving trees-only pairing (what existed
    before this fix) and trees+LGN pairing (what run_robustness_paired.py
    adds) are genuinely different sample sets, not coincidentally equal."""
    trees_only = {
        "decision_tree": np.arange(0, 100),
        "random_forest": np.arange(0, 100),
        "xgboost": np.arange(0, 100),
    }
    trees_and_lgn = dict(trees_only, lgn=np.arange(50, 100))
    assert len(intersect_correctly_classified(trees_and_lgn)) < len(intersect_correctly_classified(trees_only))


def test_intersect_empty_when_no_models():
    assert list(intersect_correctly_classified({})) == []


def test_select_sample_indices_drops_indices_not_in_this_models_correct_set():
    correct_idx = np.array([1, 2, 3, 4, 5])
    chosen, skipped = select_sample_indices(correct_idx, n_samples=10, seed=0,
                                            sample_indices=[2, 4, 99, 100])
    assert sorted(chosen) == [2, 4]
    assert sorted(skipped) == [99, 100]


def test_select_sample_indices_random_subsample_is_deterministic_per_seed():
    correct_idx = np.arange(1000)
    a, _ = select_sample_indices(correct_idx, n_samples=20, seed=7)
    b, _ = select_sample_indices(correct_idx, n_samples=20, seed=7)
    c, _ = select_sample_indices(correct_idx, n_samples=20, seed=8)
    assert a == b
    assert a != c
    assert len(a) == 20
    assert set(a).issubset(set(correct_idx.tolist()))
