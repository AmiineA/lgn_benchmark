"""
The achievable-distance grid of Remark 2 (rem:grid), in exact arithmetic.

    L    = lcm( {k_f - 1 : f numeric} u {q} ),   q = denominator of gamma
    eta  = 1 / L

Every achievable distance -- a sum (L1) or a max (Linf) of terms j/(k_f-1)
and gamma -- is an integer multiple of eta, so two DISTINCT achievable
distances differ by at least eta. Algorithm 1's whole termination argument
is that one fact: having an incumbent of value v, a search at budget
v - eta that comes back infeasible proves v is optimal, because there is no
achievable distance strictly between v - eta and v.

Computed with fractions.Fraction and math.lcm, never with floats. A float
1/3 is not 1/3, and the "differ by at least eta" claim is exactly the kind
of statement that a 1e-16 discrepancy turns from true into
silently-sometimes-false -- producing an off-by-one-grid-step wrong radius
that looks entirely plausible.

Generalization over the paper's literal formula. The paper writes the
numeric denominators as k_f - 1 because it assumes the per-bucket cost is
1/(k_f - 1). This repository computes the cost as
1/(max(values) - min(values)) (lgn_circuit.compute_feature_weights_lgn),
which equals 1/(k_f - 1) for every dataset currently in the repository
(checked: adult, breast_cancer, compas, diabetes, wdbc) but need not in
general. So the lcm here is taken over the DENOMINATORS OF THE ACTUAL
per-step costs, which reduces to the paper's formula whenever the two
agree and stays correct if a future layout diverges.

gamma is included only when the layout actually has a categorical block:
with no categorical feature, gamma is never an achievable distance and
including q would only make eta finer than necessary. (Note the direction
of safety here: a FINER eta is always sound -- achievable distances still
lie on the finer grid -- it just costs extra loop iterations. A COARSER one
is not. Everything in this module errs fine.)
"""

import math
from fractions import Fraction

from lgnrob.verify.clearlgn.layout import CATEGORICAL, NUMERIC


def grid_gap(layout):
    """eta for a FeatureLayout, as an exact Fraction."""
    denominators = []
    for block in layout.blocks:
        if block.kind == NUMERIC:
            if block.step_cost == 0:
                # A zero-cost feature contributes only the distance 0 (and
                # milp_lgn drops it from the objective entirely). It cannot
                # refine the grid.
                continue
            denominators.append(block.step_cost.denominator)
        elif block.kind == CATEGORICAL and block.switch_cost != 0:
            denominators.append(block.switch_cost.denominator)
    if not denominators:
        # Nothing can cost anything: every achievable distance is 0. Any
        # positive eta is valid; 1 is the coarsest.
        return Fraction(1)
    return Fraction(1, math.lcm(*denominators))


def on_grid(value, eta):
    """Is `value` an integer multiple of eta? Used by the debug-mode loop
    invariants of Theorem 14's proof."""
    if eta == 0:
        return True
    return (Fraction(value) / eta).denominator == 1


def snap_down(value, eta):
    """Largest multiple of eta that is <= value. Used to normalize a
    solver-reported objective (a float) back onto the exact grid before it
    is used as an incumbent -- see clearlgn/loop.py, which prefers the
    witness's own recomputed exact distance and uses this only as a
    cross-check."""
    return eta * (Fraction(value) / eta).__floor__()
