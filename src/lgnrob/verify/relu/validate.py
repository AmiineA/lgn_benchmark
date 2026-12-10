"""
Witness validation. Never trust a backend's self-reported answer.

Every returned witness is pushed through the reference forward pass in
common/forward.py and checked for three things:

  (a) it is a VALID encoded input (thermometer monotone, one-hot exact);
  (b) it classifies differently from the attacked point's class, under the
      SAME tie-breaking rule the constraint used (common/flip.py);
  (c) its distance under common/distance.py equals the reported objective.

(b) is the one worth dwelling on. Checking "the class differs" with a naive
`logit > 0` while the solver used `logit >= eps` would pass a witness sitting
exactly on the boundary, which is not a flip under the convention we
committed to. So the check uses the same predicate, and additionally
re-derives the constraint to confirm the witness satisfies it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.distance import distance
from common.encoding import FeatureSpec, block_problems, decode
from common.flip import predicted_class_from_logit, relu_flip_constraint
from common.forward import forward_scalar_logit


@dataclass
class Validation:
    ok: bool
    error: str | None
    recomputed_objective: float | None
    witness_decoded: list[int] | None
    witness_class: int | None
    witness_logit: float | None


def validate_witness(witness_bits, instance, coefs, intercepts,
                     reported_objective: float | None,
                     objective_tol: float = 1e-6) -> Validation:
    """Full (a)/(b)/(c) check. `instance` is a common.schema.Instance."""
    specs: list[FeatureSpec] = list(instance.feature_schema)
    problems: list[str] = []

    bits = np.asarray(witness_bits)
    if bits.shape != (specs[-1].stop,):
        return Validation(False, f"witness has {bits.shape} bits, expected "
                                 f"({specs[-1].stop},)", None, None, None, None)

    # (a) valid encoded input
    problems.extend(block_problems(bits, specs))

    decoded = None
    recomputed = None
    witness_class = None
    logit = None
    if not problems:
        decoded = decode(bits, specs)

        # (b) genuinely a different class, under the committed tie-break
        logit = float(forward_scalar_logit(coefs, intercepts, bits[None, :])[0])
        witness_class = int(predicted_class_from_logit(np.array([logit]))[0])
        if witness_class == instance.pred_class:
            problems.append(
                f"class did not flip: witness logit {logit!r} predicts class "
                f"{witness_class}, same as the attacked point's class "
                f"{instance.pred_class}"
            )
        else:
            constraint = relu_flip_constraint(
                instance.pred_class, instance.logit_scale, instance.tie_delta_rel)
            satisfied = (logit >= constraint.rhs - 1e-12 if constraint.sense == ">="
                         else logit <= constraint.rhs + 1e-12)
            if not satisfied:
                problems.append(
                    f"witness flips the class but violates the misclassification "
                    f"constraint actually solved (logit {logit!r} "
                    f"{constraint.sense} {constraint.rhs!r}); it sits inside the "
                    f"tie-break epsilon band, so it is not a certified flip"
                )

        # (c) distance agrees with what was reported
        recomputed = distance(instance.x0_decoded, decoded, specs, instance.norm,
                              instance.categorical_mismatch_cost)
        if reported_objective is not None and \
                abs(recomputed - reported_objective) > objective_tol:
            problems.append(
                f"objective mismatch: backend reported {reported_objective!r}, "
                f"common/distance.py recomputes {recomputed!r} from the witness "
                f"(tol {objective_tol!r})"
            )

    return Validation(
        ok=not problems,
        error=None if not problems else "; ".join(problems),
        recomputed_objective=recomputed,
        witness_decoded=None if decoded is None else [int(v) for v in decoded],
        witness_class=witness_class,
        witness_logit=logit,
    )


def check_export_matches_reference(exported_logits: np.ndarray,
                                   reference_logits: np.ndarray,
                                   tol: float | None = None,
                                   what: str = "export") -> None:
    """The transposition guard, used by every export contract test.

    A transposed weight matrix yields a valid network that is a DIFFERENT
    network; nothing downstream reveals it. Failing loudly here is the only
    place it gets caught.

    `tol` defaults to `validation.logit_tol` from config/solver.yaml rather
    than a literal, so the tolerance the config declares is the one actually
    enforced.
    """
    if tol is None:
        from common import config
        tol = float(config.validation_params()["logit_tol"])
    a = np.asarray(exported_logits, dtype=np.float64).reshape(-1)
    b = np.asarray(reference_logits, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise AssertionError(f"{what}: logit shape {a.shape} vs reference {b.shape}")
    max_abs = float(np.max(np.abs(a - b))) if a.size else 0.0
    if max_abs > tol:
        raise AssertionError(
            f"{what}: disagrees with the numpy reference forward pass by "
            f"{max_abs:.3e} > {tol:.0e} on valid encoded inputs. The classic "
            f"cause is a transposed weight matrix (sklearn stores coefs_ as "
            f"(n_in, n_out); torch nn.Linear stores (n_out, n_in))."
        )
