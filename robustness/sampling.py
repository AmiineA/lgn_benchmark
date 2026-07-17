"""
Shared attacked-point selection, used by every compute_rob_* function in
robustness/variant_a.py and robustness/variant_b.py, and by the CLIs'
intersect-then-sample pass (see intersect_correctly_classified).

Deliberately standalone (no import of variant_a/variant_b/audit) to avoid a
circular import: audit.py and the CLIs import query/compute functions from
variant_a.py/variant_b.py, which both import this module.
"""

import numpy as np


def select_sample_indices(correct_idx, n_samples, seed, sample_indices=None):
    """
    correct_idx: array of correctly-classified test-row indices for ONE model.
    sample_indices: explicit override -- either a user-supplied
    --sample-indices list, or a paired index list already intersected across
    every compared model (see intersect_correctly_classified). Any requested
    index not in correct_idx is skipped and reported, since Rob_inf/Rob_l0
    are only defined over correctly-classified points.

    Returns (chosen: list[int], skipped_incorrect: list[int]).
    """
    correct_set = set(int(i) for i in correct_idx)
    if sample_indices is not None:
        chosen = [int(i) for i in sample_indices if int(i) in correct_set]
        skipped_incorrect = [int(i) for i in sample_indices if int(i) not in correct_set]
        return chosen, skipped_incorrect
    rng = np.random.RandomState(seed)
    n_take = min(n_samples, len(correct_idx))
    chosen = rng.choice(correct_idx, size=n_take, replace=False)
    return [int(i) for i in chosen], []


def intersect_correctly_classified(correct_idx_by_model):
    """
    correct_idx_by_model: dict[name] -> array of correctly-classified
    indices for that model. Returns the sorted intersection across ALL
    models: the set of points every compared model gets right, so headline
    Rob_inf/Rob_l0 means are computed on the SAME attacked points across
    models rather than each model independently sampling from its own
    (different) correctly-classified set.
    """
    names = list(correct_idx_by_model.keys())
    if not names:
        return np.array([], dtype=np.int64)
    common = set(int(i) for i in correct_idx_by_model[names[0]])
    for name in names[1:]:
        common &= set(int(i) for i in correct_idx_by_model[name])
    return np.array(sorted(common), dtype=np.int64)
