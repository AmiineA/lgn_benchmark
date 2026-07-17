"""
Regression test for the claim CachedTreeVerifier's docstring makes:
Verifier.check(*constraints) passes constraints as temporary Z3 assumptions
with no state leakage between calls -- i.e. one persistent Verifier can
safely serve many successive, unrelated (even contradictory) queries without
push/pop bookkeeping. This is a property of the installed dtai-veritas
version, not guaranteed by the API in general, hence a regression test
rather than just a comment.
"""

from lgn_benchmark.robustness.tree_verifier import CachedTreeVerifier
from tests._helpers import build_identity_score_tree


def test_no_assumption_leakage_across_successive_checks():
    at = build_identity_score_tree()
    cv = CachedTreeVerifier(at, n_features=1, base_timeout=5.0, strict=True)

    r1 = cv.check([cv.xvar(0) == 1.0], 5.0)
    assert str(r1) == "SAT"

    # A contradictory query (score == -1 fails the persistent strict > 0
    # constraint) must not corrupt the verifier's state.
    r2 = cv.check([cv.xvar(0) == -1.0], 5.0)
    assert str(r2) == "UNSAT"

    # Re-running the ORIGINAL query must give the same answer as r1 --
    # if constraints leaked between calls, this could come back UNSAT.
    r3 = cv.check([cv.xvar(0) == 1.0], 5.0)
    assert str(r3) == "SAT"

    # And once more with a fresh pin, to rule out any two-call-only artifact.
    r4 = cv.check([cv.xvar(0) == 0.0], 5.0)
    assert str(r4) == "UNSAT"  # score==0 fails strict >0
    r5 = cv.check([cv.xvar(0) == 1.0], 5.0)
    assert str(r5) == "SAT"
