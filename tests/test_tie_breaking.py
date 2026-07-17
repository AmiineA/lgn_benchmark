"""
Regression tests for the argmax/predict tie-breaking fix (both sides break
a tie toward the LOWER class index, matching torch.argmax and numpy argmax
respectively): a flip constraint or CachedTreeVerifier threshold must be
non-strict in the direction where the "other" class is a LOWER index than
the predicted class (a tie resolves TO the lower index -- a real flip), and
strict in the opposite direction (a tie stays with the lower, i.e. currently
predicted, class -- not a flip).
"""

import z3

from lgn_benchmark.robustness.lgn_circuit import flip_constraint
from lgn_benchmark.robustness.tree_verifier import CachedTreeVerifier
from tests._helpers import build_identity_score_tree


# ---------------------------------------------------------------------------
# LGN side: flip_constraint at an exact popcount tie
# ---------------------------------------------------------------------------

class _FakeCircuit:
    """popcount(0) == popcount(1) == x for any x -- an exact, controllable tie."""
    def __init__(self, x):
        self.x = x

    def popcount(self, class_idx):
        return self.x


def test_flip_constraint_tie_resolves_to_lower_index():
    x = z3.Int("x")
    circuit = _FakeCircuit(x)
    # pred_class=1, other_class=0: other IS the lower index -- a tie must be SAT.
    c = flip_constraint(circuit, pred_class=1, other_class=0)
    s = z3.Solver()
    s.add(c, x == 5)
    assert s.check() == z3.sat


def test_flip_constraint_tie_does_not_flip_to_higher_index():
    x = z3.Int("x")
    circuit = _FakeCircuit(x)
    # pred_class=0, other_class=1: other is the HIGHER index -- a tie must be UNSAT.
    c = flip_constraint(circuit, pred_class=0, other_class=1)
    s = z3.Solver()
    s.add(c, x == 5)
    assert s.check() == z3.unsat


class _TwoValCircuit:
    """popcount(0)/popcount(1) are independently controllable, for testing a
    genuine (non-tied) win in either direction."""
    def __init__(self, pc0, pc1):
        self._pc = {0: pc0, 1: pc1}

    def popcount(self, class_idx):
        return self._pc[class_idx]


def test_flip_constraint_strict_win_flips_to_higher_index():
    x0, x1 = z3.Int("x0"), z3.Int("x1")
    circuit = _TwoValCircuit(x0, x1)
    c = flip_constraint(circuit, pred_class=0, other_class=1)
    s = z3.Solver()
    s.add(c, x0 == 3, x1 == 4)  # other (1) strictly exceeds pred (0)
    assert s.check() == z3.sat


def test_flip_constraint_strict_win_flips_to_lower_index():
    x0, x1 = z3.Int("x0"), z3.Int("x1")
    circuit = _TwoValCircuit(x0, x1)
    c = flip_constraint(circuit, pred_class=1, other_class=0)
    s = z3.Solver()
    s.add(c, x0 == 4, x1 == 3)  # other (0) strictly exceeds pred (1)
    assert s.check() == z3.sat


# ---------------------------------------------------------------------------
# Tree side: CachedTreeVerifier's strict vs non-strict threshold at score==0
# ---------------------------------------------------------------------------

def test_strict_verifier_excludes_exact_zero_score():
    at = build_identity_score_tree()
    cv = CachedTreeVerifier(at, n_features=1, base_timeout=5.0, strict=True)
    res = cv.check([cv.xvar(0) == 0.0], 5.0)
    assert str(res) == "UNSAT"


def test_nonstrict_verifier_includes_exact_zero_score():
    at = build_identity_score_tree()
    cv = CachedTreeVerifier(at, n_features=1, base_timeout=5.0, strict=False)
    res = cv.check([cv.xvar(0) == 0.0], 5.0)
    assert str(res) == "SAT"


def test_both_verifiers_agree_on_a_genuine_positive_score():
    at = build_identity_score_tree()
    cv_strict = CachedTreeVerifier(at, n_features=1, base_timeout=5.0, strict=True)
    cv_nonstrict = CachedTreeVerifier(at, n_features=1, base_timeout=5.0, strict=False)
    assert str(cv_strict.check([cv_strict.xvar(0) == 1.0], 5.0)) == "SAT"
    assert str(cv_nonstrict.check([cv_nonstrict.xvar(0) == 1.0], 5.0)) == "SAT"


def test_both_verifiers_agree_on_a_genuine_negative_score():
    at = build_identity_score_tree()
    cv_strict = CachedTreeVerifier(at, n_features=1, base_timeout=5.0, strict=True)
    cv_nonstrict = CachedTreeVerifier(at, n_features=1, base_timeout=5.0, strict=False)
    assert str(cv_strict.check([cv_strict.xvar(0) == -1.0], 5.0)) == "UNSAT"
    assert str(cv_nonstrict.check([cv_nonstrict.xvar(0) == -1.0], 5.0)) == "UNSAT"
