"""
Regression tests for item 2.3 (binary search over k, Variant B):
  - _bisect_l0's control flow, tested directly against synthetic probe
    sequences (deterministic, no real solver involved) -- covers the clean
    bisection path, exhaustion, the timeout-triggers-fallback path (both at
    the initial k=d probe and mid-bisection), and the wall-clock-with-an-
    existing-witness path.
  - attack_l0(k_scan="binary") vs attack_l0(k_scan="linear") on real toy
    AddTrees (small d=3 and a larger d=7 threshold rule, plus a 3-class
    case) -- must find the IDENTICAL (k, outcome, exact) whenever no
    per-query timeout occurs, per SAT(k)'s monotonicity.
"""

from itertools import product

import numpy as np
import veritas
from sklearn.tree import DecisionTreeClassifier

from lgn_benchmark.robustness.tree_verifier import (
    NumericFeature, calibrate_addtree, build_verifier_cache, CachedTreeVerifier,
)
from lgn_benchmark.robustness.variant_b import attack_l0, _bisect_l0


# ---------------------------------------------------------------------------
# _bisect_l0 control-flow unit tests (synthetic probes, no solver)
# ---------------------------------------------------------------------------

def _scripted_probe(script):
    """script: dict[k] -> (status, other, had_timeout). Returns a probe()
    callable that looks up k in the script and records every call made, so
    a test can assert exactly which k's were queried."""
    calls = []

    def probe(k):
        calls.append(k)
        return script[k]

    probe.calls = calls
    return probe


def test_bisect_exhausted_when_d_is_clean_unsat():
    probe = _scripted_probe({7: ("unsat", None, False)})
    status, k, other, certified = _bisect_l0(7, probe)
    assert (status, k, other, certified) == ("exhausted", None, None, True)
    assert probe.calls == [7]  # exhaustion is confirmed with a SINGLE probe


def test_bisect_finds_exact_minimal_k_matching_linear_scan():
    # Ground truth: smallest true k is 5, out of d=9. A linear scan would
    # visit k=1..5 (5 probes); bisection must find the SAME k in far fewer.
    true_k, d = 5, 9
    script = {k: (("sat", 1, False) if k >= true_k else ("unsat", None, False)) for k in range(0, d + 1)}
    probe = _scripted_probe(script)
    status, k, other, certified = _bisect_l0(d, probe)
    assert (status, k, other, certified) == ("flipped", true_k, 1, True)
    assert len(probe.calls) < d  # genuinely fewer than the linear scan's worst case


def test_bisect_falls_back_to_linear_on_timeout_at_d():
    probe = _scripted_probe({9: ("unsat", None, True)})  # unsat, but timeout-contaminated
    status, k, other, certified = _bisect_l0(9, probe)
    assert status == "fallback_to_linear"


def test_bisect_falls_back_to_linear_on_timeout_mid_bisection():
    # k=9 is a clean sat (establishes best=9); the bisection midpoint probe
    # then times out -- must not trust the "unsat-shaped" non-answer and
    # must not silently keep the k=9 witness as final, since a smaller k
    # might exist below the contaminated probe.
    script = {9: ("sat", 0, False), 4: ("unsat", None, True)}
    probe = _scripted_probe(script)
    status, k, other, certified = _bisect_l0(9, probe)
    assert status == "fallback_to_linear"


def test_bisect_returns_uncertified_witness_on_wall_clock_mid_refinement():
    # k=9 sat immediately; wall-clock hits on the very next (refinement) probe.
    script = {9: ("sat", 1, False)}

    def probe(k):
        if k not in script:
            return "wall", None, False
        return script[k]

    status, k, other, certified = _bisect_l0(9, probe)
    assert status == "flipped"
    assert k == 9
    assert certified is False  # a real witness, just not proven smallest


def test_bisect_returns_timed_out_when_wall_clock_hits_before_any_witness():
    def probe(k):
        return "wall", None, False

    status, k, other, certified = _bisect_l0(9, probe)
    assert status == "timed_out"
    assert k is None


# ---------------------------------------------------------------------------
# attack_l0(k_scan="binary") vs "linear" on real AddTrees
# ---------------------------------------------------------------------------

def _threshold_clf(n_features, threshold):
    """label = 1 iff at least `threshold` of n_features binary inputs are
    1 -- trained on every combination, so the tree reproduces the rule
    exactly. Attacking the all-zeros point (class 0) has an exact known
    minimal L0 distance of `threshold` (flip any `threshold` bits to 1)."""
    X = np.array(list(product([0, 1], repeat=n_features)), dtype=float)
    y = np.array([1 if row.sum() >= threshold else 0 for row in X], dtype=int)
    clf = DecisionTreeClassifier(random_state=0)
    clf.fit(X, y)
    return clf, X, y


def _attack_both_scans(n_features, threshold, max_time=15.0, per_query_timeout=3.0):
    clf, X, y = _threshold_clf(n_features, threshold)
    at = veritas.get_addtree(clf)
    calibrate_addtree(clf, at, X)

    numeric_features = [
        NumericFeature(f"f{i}", index=i, n_buckets=2, values=[0.0, 1.0]) for i in range(n_features)
    ]
    predict_fn = lambda xp: int(at.eval(xp.reshape(1, -1))[0, 0] > 0)
    example = np.zeros(n_features)
    pred_class = int(clf.predict(example.reshape(1, -1))[0])
    assert pred_class == 0

    results = {}
    for k_scan in ("linear", "binary"):
        vc = build_verifier_cache(at, n_features=n_features, base_timeout=5.0)
        pairwise_cache = {(0, 1): vc[0], (1, 0): vc[1]}
        results[k_scan] = attack_l0(
            pairwise_cache, predict_fn, example, pred_class, n_classes=2,
            numeric_features=numeric_features, cat_blocks=[],
            max_time=max_time, per_query_timeout=per_query_timeout, k_scan=k_scan,
        )
    return results


def test_binary_scan_matches_linear_scan_small():
    results = _attack_both_scans(n_features=3, threshold=2)
    assert results["linear"]["k"] == 2
    for k_scan in ("linear", "binary"):
        r = results[k_scan]
        assert r["k"] == 2
        assert r["outcome"] == "flipped"
        assert r["witnessed"] is True
        assert r["exact"] is True


def test_binary_scan_matches_linear_scan_larger_d():
    results = _attack_both_scans(n_features=7, threshold=5)
    linear, binary = results["linear"], results["binary"]
    assert linear["k"] == binary["k"] == 5
    assert linear["outcome"] == binary["outcome"] == "flipped"
    assert linear["exact"] and binary["exact"]
    # The actual point of item 2.3: fewer solver queries for the same answer.
    assert binary["n_queries"] < linear["n_queries"]


def test_binary_scan_matches_linear_scan_when_only_reachable_at_max_k():
    # threshold == n_features: label 1 requires EVERY bit set, so the only
    # reachable flip is at k=d exactly -- exercises bisection's initial
    # probe(d) landing directly on "sat" with no smaller alternative to
    # narrow toward (both classes are present in the training data, unlike
    # a threshold > n_features, which degenerates to a single-class tree
    # veritas's converter can't encode at all).
    results = _attack_both_scans(n_features=4, threshold=4)
    for k_scan in ("linear", "binary"):
        r = results[k_scan]
        assert r["outcome"] == "flipped"
        assert r["k"] == 4
        assert r["exact"] is True


def test_binary_scan_matches_linear_scan_multiclass():
    """3-class pairwise-decomposed case: attack_l0's other_classes loop
    inside each probe must behave identically to the linear scan's own
    inner loop -- built directly against CachedTreeVerifier pairwise
    verifiers (mirrors compute_rob_l0's multiclass wiring) rather than
    going through veritas's binary-only get_addtree/calibrate_addtree."""
    from lgn_benchmark.robustness.multiclass import build_multiclass_dt_addtree

    # 4 binary features; class = number of active bits, clipped to {0,1,2}
    # (so classes 1 and 2 are each reachable from the all-zeros point at
    # k=1 and k=2 changed bits respectively).
    X = np.array(list(product([0, 1], repeat=4)), dtype=float)
    y = np.array([min(int(row.sum()), 2) for row in X], dtype=int)
    clf = DecisionTreeClassifier(random_state=0)
    clf.fit(X, y)
    at = build_multiclass_dt_addtree(clf)

    numeric_features = [NumericFeature(f"f{i}", index=i, n_buckets=2, values=[0.0, 1.0]) for i in range(4)]
    predict_fn = lambda xp: int(np.argmax(at.eval(xp.reshape(1, -1))[0]))
    example = np.zeros(4)
    pred_class = int(clf.predict(example.reshape(1, -1))[0])
    assert pred_class == 0

    results = {}
    for k_scan in ("linear", "binary"):
        pairwise_cache = {}
        for i_cls in range(3):
            for j_cls in range(3):
                if i_cls == j_cls:
                    continue
                from lgn_benchmark.robustness.multiclass import build_pairwise_addtree
                pairwise_cache[(i_cls, j_cls)] = CachedTreeVerifier(
                    build_pairwise_addtree(at, i_cls, j_cls), n_features=4,
                    base_timeout=5.0, strict=(j_cls > i_cls),
                )
        results[k_scan] = attack_l0(
            pairwise_cache, predict_fn, example, pred_class, n_classes=3,
            numeric_features=numeric_features, cat_blocks=[],
            max_time=15.0, per_query_timeout=3.0, k_scan=k_scan,
        )

    assert results["linear"]["k"] == results["binary"]["k"] == 1
    assert results["linear"]["flip_to_class"] == results["binary"]["flip_to_class"] == 1
