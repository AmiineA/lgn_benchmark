"""
THE single distance metric for this harness, and the achievable-distance grid
derived from it.

The metric is lgn_benchmark's, restated over common.encoding's flattened
specs. It is the same arithmetic as:

  robustness/milp_lgn.py::_numeric_l1_expr  (numeric L1 term, in bits)
  robustness/variant_c.py                   (L_inf, max-aggregated)
  robustness/variant_d.py                   (L_1,  sum-aggregated)
  robustness/lgn_circuit.py::compute_feature_weights_lgn  (w_j = 1/(n_buckets-1))
  config.CATEGORICAL_SWITCH_COST                          (0.5)

tests/test_distance_agreement.py asserts numerically that this module and
lgn_benchmark's own MILP objective agree on the same points, so "restated" is
checked rather than asserted.

Per-feature cost:
    numeric      w_j * |v_j - v0_j|,  w_j = 1/(n_buckets_j - 1)
    categorical  categorical_mismatch_cost if the block moved, else 0
Aggregation:
    L1    sum over blocks
    Linf  max over blocks

THE GRID. Because every input is discrete, the set of achievable distances is
finite. Two consumers need it:

  * MACE (D3): bisecting below the minimum gap between distinct achievable
    values, then snapping, converts MACE's epsilon-approximate upper bound
    into a certified exact answer.
  * alpha-beta-CROWN (B-6): its bisection must probe achievable values, not
    arbitrary reals.

For Linf the achievable set is a cheap UNION across blocks (max-aggregation's
total is always exactly one block's own cost), so it is enumerated exactly --
the same argument as variant_c.reachable_distance_levels. For L1 it is a
Minkowski SUM, combinatorially large, so it is NOT enumerated; instead every
cost is an exact integer multiple of 1/L with
L = lcm(2, *(n_buckets_j - 1)), which lower-bounds the gap by 1/L. That is
the same integer-tick reformulation variant_d.py uses.
"""

from __future__ import annotations

import math

import numpy as np

from lgnrob.config_lgn import CATEGORICAL_SWITCH_COST

from common.encoding import FeatureSpec

DEFAULT_CATEGORICAL_MISMATCH_COST = CATEGORICAL_SWITCH_COST

NORMS = ("L1", "Linf")


def block_costs(x0_decoded, x_decoded, specs: list[FeatureSpec],
                categorical_mismatch_cost: float = DEFAULT_CATEGORICAL_MISMATCH_COST
                ) -> np.ndarray:
    """Per-block cost, in block order. The aggregation is applied by
    `distance`; both norms share this vector, which is exactly why they cannot
    drift apart."""
    x0 = np.asarray(x0_decoded, dtype=np.int64)
    x = np.asarray(x_decoded, dtype=np.int64)
    if x0.shape != (len(specs),) or x.shape != (len(specs),):
        raise ValueError(f"expected {len(specs)} levels per point, "
                         f"got {x0.shape} and {x.shape}")
    costs = np.zeros(len(specs), dtype=np.float64)
    for i, spec in enumerate(specs):
        if spec.kind == "numeric":
            costs[i] = spec.weight * abs(int(x[i]) - int(x0[i]))
        else:
            costs[i] = categorical_mismatch_cost if int(x[i]) != int(x0[i]) else 0.0
    return costs


def distance(x0_decoded, x_decoded, specs: list[FeatureSpec], norm: str,
             categorical_mismatch_cost: float = DEFAULT_CATEGORICAL_MISMATCH_COST
             ) -> float:
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    costs = block_costs(x0_decoded, x_decoded, specs, categorical_mismatch_cost)
    return float(costs.sum()) if norm == "L1" else float(costs.max(initial=0.0))


def distance_from_bits(x0_bits, x_bits, specs: list[FeatureSpec], norm: str,
                       categorical_mismatch_cost: float = DEFAULT_CATEGORICAL_MISMATCH_COST
                       ) -> float:
    """Convenience wrapper: decode both points, then `distance`. Callers that
    already hold decoded levels should use `distance` directly -- this exists
    so a backend adapter that only ever sees bits cannot be tempted to write
    its own bit-space distance."""
    from common.encoding import decode
    return distance(decode(np.asarray(x0_bits), specs),
                    decode(np.asarray(x_bits), specs),
                    specs, norm, categorical_mismatch_cost)


# ---------------------------------------------------------------------------
# The objective, as DATA
# ---------------------------------------------------------------------------
#
# A backend adapter running in its own environment cannot import this module
# (MACE's sklearn is eight minor versions behind; the OMLT venv has no torch).
# The obvious workaround -- reimplementing the objective in each adapter -- is
# exactly the "second implementation" the harness forbids, and it is where a
# silent metric drift would come from.
#
# So the objective crosses the process boundary as COEFFICIENTS. Each block's
# cost is affine in the bits (exactly affine, no auxiliary variables, because
# thermometer monotonicity makes |v - v0| linear), so it serialises to a
# constant plus a sparse coefficient vector. The backend assembles
# `constant + sum(coef * x[bit])` and cannot express a different metric even
# if it wanted to.
#
# For a thermometer block at original level v0, with bits t[0..width-1]:
#     |v - v0| = sum_{i >= v0} t[i] + sum_{i < v0} (1 - t[i])
#              = v0 + sum_{i >= v0} t[i] - sum_{i < v0} t[i]
# so the cost is w*v0 + w*sum_{i>=v0} t[i] - w*sum_{i<v0} t[i].
#
# For a categorical block whose original category is c0:
#     cost = cat_cost * (1 - x[c0])

def block_cost_terms(x0_decoded, specs: list[FeatureSpec],
                     categorical_mismatch_cost: float = DEFAULT_CATEGORICAL_MISMATCH_COST
                     ) -> list[dict]:
    """Per-block affine cost, as serialisable data.

    Returns one dict per block: {"name", "kind", "constant", "coefficients":
    {bit_index: coefficient}}. Blocks with zero weight (a degenerate feature
    with a single bucket) are emitted with an empty coefficient map and a zero
    constant rather than dropped, so the backend's block list stays aligned
    with `feature_schema`.

    tests/test_distance_agreement.py asserts that evaluating these terms on a
    bit vector reproduces `block_costs` exactly, on every dataset.
    """
    x0 = np.asarray(x0_decoded, dtype=np.int64)
    terms: list[dict] = []
    for i, spec in enumerate(specs):
        coefficients: dict[int, float] = {}
        constant = 0.0
        if spec.kind == "numeric":
            w = float(spec.weight)
            if w > 1e-12:
                v0 = int(x0[i])
                constant = w * v0
                for bit in range(spec.width):
                    coefficients[spec.start + bit] = w if bit >= v0 else -w
        else:
            c0 = int(x0[i])
            constant = float(categorical_mismatch_cost)
            coefficients[spec.start + c0] = -float(categorical_mismatch_cost)
        terms.append({"name": spec.name, "kind": spec.kind,
                      "constant": constant,
                      "coefficients": {str(k): v for k, v in coefficients.items()}})
    return terms


def evaluate_cost_terms(terms: list[dict], bits) -> np.ndarray:
    """Evaluate serialised cost terms on a bit vector. The inverse check for
    `block_cost_terms`, used by the tests and by result validation."""
    x = np.asarray(bits, dtype=np.float64)
    out = np.zeros(len(terms), dtype=np.float64)
    for i, term in enumerate(terms):
        total = float(term["constant"])
        for bit, coef in term["coefficients"].items():
            total += float(coef) * float(x[int(bit)])
        out[i] = total
    return out


# ---------------------------------------------------------------------------
# The achievable grid
# ---------------------------------------------------------------------------

def tick_denominator(specs: list[FeatureSpec],
                     categorical_mismatch_cost: float = DEFAULT_CATEGORICAL_MISMATCH_COST
                     ) -> int:
    """Smallest L making every per-block cost an exact integer count of 1/L
    ticks.

    Identical to variant_d.py::tick_denominator -- lcm over (n_buckets_j - 1)
    for every numeric with n_buckets_j > 1, times the categorical cost's own
    denominator, which is included UNCONDITIONALLY exactly as lgn_benchmark
    includes its leading 2. On a dataset with no categorical blocks that
    factor is unused and merely makes the tick grid at most 2x finer than
    necessary, which is harmless for a bisection stopping rule and keeps the
    two sides' resolution identical. Generalised only in that a non-default
    categorical cost contributes its real denominator rather than a hardcoded
    2. tests/test_distance_agreement.py asserts equality with lgn_benchmark's
    function on the real layouts.

    Features with n_buckets <= 1 (span 0, weight 0) are excluded: they never
    move, and n_buckets-1 == 0 would zero out the lcm entirely.
    """
    denoms = [s.n_buckets - 1 for s in specs
              if s.kind == "numeric" and s.n_buckets > 1]
    denoms.append(_denominator_of(categorical_mismatch_cost))
    return math.lcm(*denoms)


def _denominator_of(value: float, max_denominator: int = 10_000) -> int:
    from fractions import Fraction
    frac = Fraction(value).limit_denominator(max_denominator)
    if abs(float(frac) - value) > 1e-12:
        raise ValueError(
            f"categorical_mismatch_cost={value!r} is not exactly representable as a "
            f"fraction with denominator <= {max_denominator}; the exact-integer tick "
            f"reformulation the MACE and alpha-beta-CROWN bisections rely on would "
            f"silently become approximate"
        )
    return frac.denominator


def reachable_levels_linf(x0_decoded, specs: list[FeatureSpec],
                          categorical_mismatch_cost: float = DEFAULT_CATEGORICAL_MISMATCH_COST
                          ) -> np.ndarray:
    """EXACT sorted set of Linf distances reachable from this point.

    A union across blocks, never a product: under max-aggregation the total is
    always exactly the cost of whichever single block attains the max, so every
    reachable total is a member of some block's own cost set. Same argument,
    and same result, as variant_c.reachable_distance_levels -- restated over
    bit-layout specs instead of the tree layout's column specs.
    """
    x0 = np.asarray(x0_decoded, dtype=np.int64)
    levels = {0.0}
    for i, spec in enumerate(specs):
        if spec.kind == "numeric":
            for v in range(spec.n_buckets):
                levels.add(spec.weight * abs(v - int(x0[i])))
        else:
            if spec.n_buckets > 1:
                levels.add(float(categorical_mismatch_cost))
    return np.array(sorted(levels), dtype=np.float64)


def min_grid_gap(x0_decoded, specs: list[FeatureSpec], norm: str,
                 categorical_mismatch_cost: float = DEFAULT_CATEGORICAL_MISMATCH_COST
                 ) -> float:
    """A strictly positive lower bound on the gap between distinct achievable
    distances from this point.

    Linf: exact -- the smallest consecutive difference in the enumerated set.
    L1:   1/L, since every achievable total is an integer number of 1/L ticks.
          Not the exact gap (the exact one is generally larger), but a valid
          bound, which is all a bisection stopping rule needs.
    """
    if norm == "Linf":
        levels = reachable_levels_linf(x0_decoded, specs, categorical_mismatch_cost)
        if len(levels) < 2:
            return 1.0 / tick_denominator(specs, categorical_mismatch_cost)
        return float(np.min(np.diff(levels)))
    if norm == "L1":
        return 1.0 / tick_denominator(specs, categorical_mismatch_cost)
    raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")


def snap_to_grid(value: float, x0_decoded, specs: list[FeatureSpec], norm: str,
                 categorical_mismatch_cost: float = DEFAULT_CATEGORICAL_MISMATCH_COST
                 ) -> float:
    """Round an approximate distance onto the achievable grid.

    This is what turns MACE's epsilon-bracket into an exact answer (D3): the
    caller bisects until the bracket is narrower than `min_grid_gap`, then
    snaps. `assert_unique_in_bracket` is the accompanying certificate.
    """
    if norm == "Linf":
        levels = reachable_levels_linf(x0_decoded, specs, categorical_mismatch_cost)
        return float(levels[int(np.argmin(np.abs(levels - value)))])
    ticks = tick_denominator(specs, categorical_mismatch_cost)
    return round(value * ticks) / ticks


def assert_unique_in_bracket(lower: float, upper: float, x0_decoded,
                             specs: list[FeatureSpec], norm: str,
                             categorical_mismatch_cost: float = DEFAULT_CATEGORICAL_MISMATCH_COST
                             ) -> float:
    """The certificate behind D3.

    Given a bracket [lower, upper] proven to contain the true minimum, assert
    it contains exactly ONE achievable distance and return it. If it contains
    two or more, the bisection stopped too early and the result is an upper
    bound, not an exact value -- raising here is the whole point: it makes the
    difference impossible to report as `exact` by accident.
    """
    tol = 1e-12
    if norm == "Linf":
        levels = reachable_levels_linf(x0_decoded, specs, categorical_mismatch_cost)
        inside = levels[(levels >= lower - tol) & (levels <= upper + tol)]
    else:
        ticks = tick_denominator(specs, categorical_mismatch_cost)
        lo_t = math.ceil(lower * ticks - tol)
        hi_t = math.floor(upper * ticks + tol)
        inside = np.array([t / ticks for t in range(lo_t, hi_t + 1)], dtype=np.float64)
    if len(inside) != 1:
        raise ValueError(
            f"bracket [{lower!r}, {upper!r}] contains {len(inside)} achievable "
            f"{norm} distances, not 1 -- the search cannot be reported as exact. "
            f"Tighten the bisection epsilon below min_grid_gap "
            f"({min_grid_gap(x0_decoded, specs, norm, categorical_mismatch_cost)!r})."
        )
    return float(inside[0])
