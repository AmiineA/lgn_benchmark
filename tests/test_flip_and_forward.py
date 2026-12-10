"""
The tie-break rule and the reference forward pass.

These two are where a silent, entirely plausible wrong answer is easiest to
produce, so they get their own file:

  * the tie-break must be DIRECTION-DEPENDENT, mirroring lgn_benchmark's
    adaptive integer delta. Setting delta = 0 in both directions solves a
    different problem and nothing downstream reveals it;
  * the reference forward pass must reproduce sklearn's own decisions
    exactly, including at the boundary, because it is the oracle every export
    and every backend is later checked against.
"""

import numpy as np
import pytest

from common.flip import (lgn_tie_delta, predicted_class_from_logit, relu_epsilon,
                         relu_flip_constraint)
from common.forward import forward_logits, forward_scalar_logit, predict


# ---------------------------------------------------------------------------
# tie-break
# ---------------------------------------------------------------------------

def test_config_records_lgn_benchmarks_live_convention():
    """config/solver.yaml records lgn_benchmark's tie-break margins. They are
    checked against its LIVE code, not trusted as a comment: if the LGN side
    changed its convention, every ReLU result would silently stop mirroring
    it, and nothing else in the harness would notice."""
    from common.flip import assert_lgn_convention_unchanged
    assert_lgn_convention_unchanged()


def test_lgn_delta_is_direction_dependent():
    """This is lgn_benchmark's own function, pinned here so a change on their
    side that flattened it into a scalar would break our suite too."""
    assert lgn_tie_delta(0, 1) == 1     # rival has the HIGHER index: must exceed
    assert lgn_tie_delta(1, 0) == 0     # rival has the LOWER index: a tie flips
    assert lgn_tie_delta(0, 2) == 1
    assert lgn_tie_delta(2, 1) == 0


def test_relu_flip_constraint_mirrors_the_lgn_asymmetry():
    scale, rel = 2.0, 1e-6
    c0 = relu_flip_constraint(0, scale, rel)
    c1 = relu_flip_constraint(1, scale, rel)

    # pred 0 -> target 1 is the STRICT direction (logit > 0), so it needs the
    # epsilon; exactly the direction where the LGN needs delta = 1.
    assert (c0.sense, c0.target_class, c0.strict_direction) == (">=", 1, True)
    assert c0.rhs == pytest.approx(scale * rel)
    assert c0.rhs > 0

    # pred 1 -> target 0 is NON-strict (logit <= 0); the LGN uses delta = 0.
    assert (c1.sense, c1.target_class, c1.strict_direction) == ("<=", 0, False)
    assert c1.rhs == 0.0

    # The two directions must NOT be the same constraint.
    assert (c0.sense, c0.rhs) != (c1.sense, c1.rhs)


def test_relu_epsilon_scales_with_the_model():
    """An absolute epsilon means different things on differently-scaled
    networks; a relative one does not."""
    assert relu_epsilon(2.0, 1e-6) == pytest.approx(2e-6)
    assert relu_epsilon(40.0, 1e-6) == pytest.approx(4e-5)
    assert relu_epsilon(40.0, 1e-6) == 20 * relu_epsilon(2.0, 1e-6)
    with pytest.raises(ValueError):
        relu_epsilon(0.0, 1e-6)


def test_boundary_logit_resolves_to_class_zero():
    """Lower-index-wins, the same rule torch.argmax uses on the LGN side."""
    assert int(predicted_class_from_logit(np.array([0.0]))[0]) == 0
    assert int(predicted_class_from_logit(np.array([-1e-12]))[0]) == 0
    assert int(predicted_class_from_logit(np.array([1e-12]))[0]) == 1


def test_a_witness_inside_the_epsilon_band_is_not_a_flip():
    """The band between 0 and +eps is exactly where a naive `logit > 0` check
    would wrongly accept a witness the constraint did not certify."""
    scale, rel = 1.0, 1e-3
    c = relu_flip_constraint(0, scale, rel)
    borderline = c.rhs / 2
    assert int(predicted_class_from_logit(np.array([borderline]))[0]) == 1  # "flipped"
    assert not (borderline >= c.rhs)                                        # but not certified


# ---------------------------------------------------------------------------
# reference forward pass
# ---------------------------------------------------------------------------

def _toy():
    rng = np.random.default_rng(0)
    coefs = [rng.normal(size=(6, 4)), rng.normal(size=(4, 1))]
    intercepts = [rng.normal(size=4), rng.normal(size=1)]
    return coefs, intercepts


def test_forward_applies_relu_to_hidden_layers_only():
    coefs = [np.array([[1.0], [1.0]]), np.array([[-1.0]])]
    intercepts = [np.array([0.0]), np.array([0.0])]
    X = np.array([[-5.0, -5.0]])
    # hidden pre-activation -10 -> ReLU -> 0 -> output 0 * -1 = 0
    assert forward_scalar_logit(coefs, intercepts, X)[0] == pytest.approx(0.0)
    X = np.array([[3.0, 4.0]])
    # hidden 7 -> ReLU -> 7 -> output -7, NOT max(0, -7): no output activation
    assert forward_scalar_logit(coefs, intercepts, X)[0] == pytest.approx(-7.0)


def test_forward_rejects_a_transposed_weight_matrix():
    coefs, intercepts = _toy()
    X = np.zeros((2, 6))
    forward_logits(coefs, intercepts, X)                      # correct orientation
    flipped = [c.T for c in coefs]
    with pytest.raises(ValueError, match="transposition"):
        forward_logits(flipped, intercepts, X)


def test_reference_matches_sklearn_exactly():
    """The oracle must agree with sklearn on decision AND on the logit that
    predict_proba is derived from."""
    from scipy.special import expit
    from sklearn.neural_network import MLPClassifier

    rng = np.random.default_rng(4)
    X = rng.integers(0, 2, size=(300, 10)).astype(float)
    y = (X[:, 0] + X[:, 3] + X[:, 7] >= 2).astype(int)
    clf = MLPClassifier(hidden_layer_sizes=(12, 8), activation="relu",
                        max_iter=800, random_state=0).fit(X, y)
    assert clf.n_outputs_ == 1

    logits = forward_scalar_logit(clf.coefs_, clf.intercepts_, X)
    assert np.allclose(expit(logits), clf.predict_proba(X)[:, 1], atol=1e-9)
    assert np.array_equal(predict(clf.coefs_, clf.intercepts_, X), clf.predict(X))


def test_logit_scale_is_positive_and_used_consistently():
    from common.forward import logit_scale
    coefs, intercepts = _toy()
    X = np.random.default_rng(1).normal(size=(50, 6))
    scale = logit_scale(coefs, intercepts, X)
    assert scale > 0
    assert scale == pytest.approx(
        float(np.median(np.abs(forward_scalar_logit(coefs, intercepts, X)))))


def test_random_valid_inputs_are_actually_valid():
    from common.encoding import layout
    from common.forward import random_valid_inputs
    specs = layout("diabetes", 0, 10)
    from common.encoding import is_valid
    X = random_valid_inputs(specs, 40, np.random.default_rng(2))
    assert X.shape == (40, specs[-1].stop)
    assert all(is_valid(row, specs) for row in X)
