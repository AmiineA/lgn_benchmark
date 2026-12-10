"""
THE single definition of "the prediction flipped", for every backend.

Two families, two arithmetics, ONE tie-breaking rule.

lgn_benchmark's rule (robustness/lgn_circuit.py::flip_constraint, mirrored by
robustness/milp_lgn.py::_tie_delta) is torch.argmax's: on a tie, the LOWER
class index wins. Because LGN class scores are integer popcounts, that rule is
expressible as a direction-dependent INTEGER margin:

    rival index > pred index  ->  s_rival >= s_pred + 1   (strict: must exceed)
    rival index < pred index  ->  s_rival >= s_pred + 0   (a tie IS a flip)

It is NOT a single scalar delta, and treating it as one is the single easiest
way to silently solve a different problem.

The ReLU side (single-logit, decided in Phase 0 / D1) has EXACTLY the same
asymmetry. sklearn's binary MLPClassifier predicts class 1 iff
sigmoid(logit) > 0.5, i.e. iff logit > 0; at logit == 0 the probability is
exactly 0.5 and LabelBinarizer.inverse_transform returns class 0 (verified).
So class 0 wins ties -- the same lower-index-wins rule -- and:

    pred = 0, target 1  ->  logit >  0   STRICT     -> logit >= +eps
    pred = 1, target 0  ->  logit <= 0   NON-STRICT -> logit <=  0

Gurobi (and MILP generally) cannot express a strict inequality, so the strict
direction needs a numerical epsilon. That epsilon is RELATIVE to the model's
own logit scale -- an absolute 1e-6 means something different on a network
whose logits span [-2, 2] than on one spanning [-40, 40]. It is derived from
config/solver.yaml's `tie_break.relu_epsilon_rel` times the model metadata's
recorded `logit_scale`, and it is written into every Instance and every
Result. Ledger entry B-1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# Re-exported, not reimplemented: this IS lgn_benchmark's function.
from lgnrob.verify.milp.lgn_milp import _tie_delta as lgn_tie_delta

__all__ = ["lgn_tie_delta", "FlipConstraint", "relu_flip_constraint", "relu_epsilon",
           "predicted_class_from_logit"]


@dataclass(frozen=True)
class FlipConstraint:
    """A single linear row on the network's scalar logit.

    `sense` is ">=" or "<=", so the constraint is `logit sense rhs`. One row,
    no indicator binaries, no big-M -- matching lgn_benchmark's specialized
    C=2 branch (robustness/milp_lgn.py: `class_scores[rival] >=
    class_scores[pred] + delta`), which is what these datasets actually
    exercise. The generic multiclass form is never reached for C=2 on either
    side, so neither side writes it.
    """

    sense: Literal[">=", "<="]
    rhs: float
    target_class: int
    strict_direction: bool   # True when the rule needed an epsilon to be expressible


def relu_epsilon(logit_scale: float, relu_epsilon_rel: float) -> float:
    """The absolute epsilon standing in for the strict inequality.

    `logit_scale` is a per-model statistic recorded at training time (the
    median |logit| over the test split). Scaling by it is what makes the
    epsilon mean the same thing across the size ladder.
    """
    if not (logit_scale > 0):
        raise ValueError(
            f"logit_scale must be positive, got {logit_scale!r} -- a model whose "
            f"logits are identically zero has no meaningful decision boundary"
        )
    return float(relu_epsilon_rel) * float(logit_scale)


def relu_flip_constraint(pred_class: int, logit_scale: float,
                         relu_epsilon_rel: float,
                         nonstrict_delta: float | None = None) -> FlipConstraint:
    """The misclassification constraint for a single-logit binary ReLU net.

    `nonstrict_delta` is the margin on the NON-strict direction. It is zero
    and is expected to stay zero -- `logit <= 0` is directly expressible, so
    no epsilon is needed there -- but it is read from
    `config.tie_break.relu_delta_nonstrict` rather than written as a literal,
    so the config file is not making a claim the code ignores.
    """
    if pred_class not in (0, 1):
        raise ValueError(f"single-logit convention is binary only, got pred_class={pred_class!r}")
    if nonstrict_delta is None:
        from common import config
        nonstrict_delta = float(config.tie_break_params()["relu_delta_nonstrict"])
    if pred_class == 0:
        # Flipping 0 -> 1 needs logit > 0, the strict direction.
        return FlipConstraint(sense=">=", rhs=relu_epsilon(logit_scale, relu_epsilon_rel),
                              target_class=1, strict_direction=True)
    # Flipping 1 -> 0 needs logit <= 0, which is directly expressible.
    return FlipConstraint(sense="<=", rhs=float(nonstrict_delta),
                          target_class=0, strict_direction=False)


def assert_lgn_convention_unchanged() -> None:
    """The config records lgn_benchmark's own tie-break margins. Check them
    against its live code rather than trusting a comment: if the LGN side ever
    changed its convention, every ReLU result would silently stop mirroring it.
    """
    from common import config
    tb = config.tie_break_params()
    if lgn_tie_delta(0, 1) != tb["lgn_delta_strict"]:
        raise AssertionError(
            f"lgn_benchmark's strict tie-break margin is now "
            f"{lgn_tie_delta(0, 1)}, but config/solver.yaml records "
            f"{tb['lgn_delta_strict']}. The ReLU side mirrors this convention, "
            f"so the mismatch must be resolved before any comparison.")
    if lgn_tie_delta(1, 0) != tb["lgn_delta_nonstrict"]:
        raise AssertionError(
            f"lgn_benchmark's non-strict tie-break margin is now "
            f"{lgn_tie_delta(1, 0)}, but config/solver.yaml records "
            f"{tb['lgn_delta_nonstrict']}.")


def predicted_class_from_logit(logit) -> int:
    """The decision rule, single-sourced.

    Matches sklearn's binary MLPClassifier.predict exactly, INCLUDING the
    boundary: logit == 0 -> probability 0.5 -> class 0.
    """
    import numpy as np
    return (np.asarray(logit) > 0.0).astype(np.int64)
