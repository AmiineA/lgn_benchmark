"""
Regression tests for item 1.1's timeout_contaminated/n_timeout_contaminated
fields: a witnessed Variant A sample whose search also hit at least one
solver timeout must be flagged as contaminated (upper_optimistic for that
sample isn't certified, even though upper_sound still is), while a clean
witnessed sample or a fully-censored (unwitnessed) sample must not be.
"""

import numpy as np

from lgn_benchmark.robustness.tree_verifier import CachedTreeVerifier, NumericFeature
from lgn_benchmark.robustness.variant_a import attack_distance, _summarize_variant_a
from tests._helpers import build_identity_score_tree


def _sample(witnessed, n_timeouts, censored=None):
    return {
        "upper_sound": 1.0 if witnessed else None,
        "upper_optimistic": 1.0,
        "gap": 0.0,
        "witnessed": witnessed,
        "censored": (not witnessed) if censored is None else censored,
        "timeout_contaminated": witnessed and n_timeouts > 0,
        "n_timeouts": n_timeouts,
        "search_time_s": 0.01,
    }


def test_summarize_counts_timeout_contaminated_only_for_witnessed_samples():
    per_sample = [
        _sample(witnessed=True, n_timeouts=0),   # clean witness
        _sample(witnessed=True, n_timeouts=2),   # contaminated witness
        _sample(witnessed=False, n_timeouts=3),  # censored -- timeouts here don't count as "contaminated"
    ]
    y_test = np.zeros(3)
    summary = _summarize_variant_a(per_sample, y_test, correct_idx=np.arange(3), skipped_incorrect=[])

    assert summary["n_witnessed"] == 2
    assert summary["n_censored"] == 1
    assert summary["n_unwitnessed"] == 1
    assert summary["n_timeout_contaminated"] == 1
    assert summary["n_timeouts_total"] == 5


def test_attack_distance_reports_timeout_contaminated_key_end_to_end():
    """attack_distance/WeightedSMTRobustnessSearch had zero test coverage
    before this fix -- a minimal real search (identity-score tree, no
    timeouts) confirms the new field is wired into the actual code path,
    not just the standalone summarizer above."""
    at = build_identity_score_tree()  # eval(x0) == x0 for x0 in {-1, 0, 1}
    feat = NumericFeature("f0", index=0, n_buckets=3, values=[-1, 0, 1])
    verifier = CachedTreeVerifier(at, n_features=1, base_timeout=5.0, strict=True)
    predict_fn = lambda xp: int(at.eval(xp.reshape(1, -1))[0, 0] > 0)

    res = attack_distance(
        verifier, predict_fn, x_row=[-1], pred_class=0,
        numeric_features=[feat], cat_blocks=[], weights={"f0": 1.0},
        start_delta=2.0, max_time=5.0, num_steps=8,
    )

    assert res["witnessed"] is True
    assert res["n_timeouts"] == 0
    assert res["timeout_contaminated"] is False
