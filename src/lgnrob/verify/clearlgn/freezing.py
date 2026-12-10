"""
PART 2.1 -- budget-induced input freezing (Lemma 5 / lem:freeze) and the
isolated costs c_p(alpha) of Definition 13 for INPUT BITS.

Both are query-dependent: they use x^0. So, per Section 4.8, they are timed
inside the per-instance budget, never amortized (only clearlgn/static.py is
amortizable).

Two layers, split so the loop does not recompute what does not change:

  OriginCosts  -- depends on (layout, x^0) only. Origin levels, each input
                  bit's value at x^0, and its two isolated costs
                  c_p(0), c_p(1). Computed ONCE per instance and reused at
                  every budget the outer loop tries.
  freeze(...)  -- depends additionally on beta. The certified domains D_p
                  and the fixed-bit map.

Lemma 5 is not transcribed
==========================
The paper's rule, in ITS 1-based bit convention, is: with
rho_f = floor(beta (k_f - 1)), fix t_{f,i} = 0 for i > v0 + rho and
t_{f,i} = 1 for i <= v0 - rho. This repository indexes thermometer bits from
0 (see clearlgn/layout.py's note), so a direct transcription is one
off-by-one away from a wrong-but-plausible radius.

Instead, freezing is DERIVED from the isolated costs:

    D_p = { alpha : c_p(alpha) <= beta },     and a bit is frozen iff |D_p| = 1

which is Corollary 15's own definition of the certified domain, and which
Definition 13 makes automatic (c_p(z_p(x^0)) = 0 <= beta always, so the
origin value is always in D_p and the domain is never empty). The two agree
-- tests/test_clearlgn_freezing.py checks this one against the literal
Lemma 5 formula, independently implemented, over every (k_f, v0, beta)
combination in range.

The costs are closed-form O(1) per bit, as Remark 16 says they are for
layer 1. `isolated_cost_bruteforce` below recomputes the same quantity as a
minimum over the block's levels straight from Definition 13; the two are
cross-checked in the tests.

Norms: Lemma 5 holds identically under L1 and Linf (its proof derives
d_f <= beta from both), so nothing in this module takes a norm argument.
The norm first matters in Corollary 15, i.e. in clearlgn/reduce.py.
"""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from lgnrob.verify.clearlgn.layout import NUMERIC

INF = float("inf")


def is_inf(x):
    """`x is INF` would be a bug: CPython does not intern float('inf'), so a
    budget that travelled through a caller as float('inf') would compare
    False by identity while being the same value."""
    return x == INF


def reachable(cost, beta):
    """Is a corner of cost `cost` inside budget `beta`? INF means "no valid
    input achieves this at all", which stays out of reach even at an
    unbounded budget -- so this is NOT just `cost <= beta`."""
    return (not is_inf(cost)) and (is_inf(beta) or cost <= beta)


def isolated_cost(block, v0, local_bit, alpha):
    """
    c_p(alpha) for the input bit at local index `local_bit` of `block`, whose
    feature sits at level `v0` in x^0. Closed form, O(1).

    By Lemma 10 (block splicing) the minimizer may be taken to agree with
    x^0 outside this block -- the other blocks then contribute 0 to a sum
    and nothing to a max -- so this single-block minimum IS the global
    minimum of Definition 13, under both norms.

    Returns a Fraction, or INF if no valid level of the block gives the bit
    the value `alpha`.
    """
    if block.kind == NUMERIC:
        # repo convention: bits[i] = 1 iff v > i, i.e. v >= i + 1.
        if alpha == 1:
            need = local_bit + 1                       # cheapest level with bit = 1
            if need > block.n_levels - 1:
                return INF                              # unreachable (cannot happen:
                                                        # width = n_levels - 1)
            return block.step_cost * max(0, need - v0)
        target = local_bit                              # cheapest level with bit = 0
        return block.step_cost * max(0, v0 - target)

    # categorical / one-hot: the bit is 1 exactly at its own category.
    c0 = v0
    if alpha == 1:
        return Fraction(0) if local_bit == c0 else block.switch_cost
    if local_bit != c0:
        return Fraction(0)
    # Turning off the origin's own category means moving to a different one,
    # which requires the block to HAVE a different one.
    return block.switch_cost if block.n_levels >= 2 else INF


def isolated_cost_bruteforce(block, v0, local_bit, alpha):
    """Definition 13 evaluated literally -- the minimum of d_f over the
    block's valid levels achieving the bit value. Only used to cross-check
    `isolated_cost` in the tests; O(n_levels) rather than O(1)."""
    best = INF
    for v in range(block.n_levels):
        if block.bit_value(v, local_bit) == alpha:
            c = block.cost(v0, v)
            if is_inf(best) or c < best:
                best = c
    return best


@dataclass
class OriginCosts:
    """Per-instance, budget-INDEPENDENT: everything Lemma 5 needs about x^0."""
    layout: object
    levels0: tuple                # per block: origin level v^0_f / c^0_f
    z0: np.ndarray                # (n_bits,) the origin's bit values
    cost0: tuple                  # per bit: c_p(0)
    cost1: tuple                  # per bit: c_p(1)
    flip_cost: tuple              # per bit: ell_p = c_p(1 - z_p(x^0))
    bit_block: np.ndarray         # per bit: owning block ordinal
    bit_local: np.ndarray         # per bit: index within its block

    def cost(self, bit, alpha):
        return self.cost1[bit] if alpha else self.cost0[bit]


def origin_costs(layout, x0):
    """Build OriginCosts for the attacked point x^0."""
    x0 = np.asarray(x0)
    if x0.shape[-1] != layout.n_bits:
        raise ValueError(f"x0 has {x0.shape[-1]} bits, layout has {layout.n_bits}")
    if not layout.is_valid(x0):
        raise ValueError(
            "x^0 is not a valid encoding (Section 2's set X): every result "
            "downstream assumes d(x^0, x^0) = 0 and x^0 in R^0(beta) for every "
            "beta >= 0, which is false for an invalid origin"
        )
    levels0 = tuple(layout.levels_at(x0))
    cost0, cost1, flip, blk, loc = [], [], [], [], []
    z0 = np.zeros(layout.n_bits, dtype=np.int64)
    for block in layout.blocks:
        v0 = levels0[block.index]
        for i in range(block.width):
            bit = block.start + i
            v = block.bit_value(v0, i)
            z0[bit] = v
            c0 = isolated_cost(block, v0, i, 0)
            c1 = isolated_cost(block, v0, i, 1)
            assert (c0 == 0) if v == 0 else (c1 == 0), (
                "c_p(z_p(x^0)) must be 0 by Definition 13 (take x = x^0)"
            )
            cost0.append(c0)
            cost1.append(c1)
            flip.append(c0 if v == 1 else c1)
            blk.append(block.index)
            loc.append(i)
    return OriginCosts(
        layout=layout, levels0=levels0, z0=z0,
        cost0=tuple(cost0), cost1=tuple(cost1), flip_cost=tuple(flip),
        bit_block=np.asarray(blk, dtype=np.int64),
        bit_local=np.asarray(loc, dtype=np.int64),
    )


@dataclass
class Freezing:
    """Lemma 5 applied at a specific budget."""
    beta: object                  # Fraction, or INF for "no budget"
    frozen: dict                  # bit -> fixed value
    domains: tuple                # bit -> frozenset, the certified domain D_p
    rho: tuple                    # per block: rho_f (numeric) / None (categorical)
    frozen_blocks: tuple          # ordinals of wholly-frozen blocks

    @property
    def n_frozen(self):
        return len(self.frozen)


def freeze(origin, beta):
    """
    The certified domains D_p = {alpha : c_p(alpha) <= beta} and the induced
    fixed-bit map, for budget `beta` (a Fraction, or INF meaning "no budget",
    in which case nothing freezes).

    Monotone in beta by construction, which is Remark 12: a smaller beta can
    only shrink each D_p, so nothing certified at a larger budget is ever
    discarded. clearlgn/loop.py asserts this across iterations.
    """
    layout = origin.layout
    frozen = {}
    domains = []
    for bit in range(layout.n_bits):
        d0 = reachable(origin.cost0[bit], beta)
        d1 = reachable(origin.cost1[bit], beta)
        assert d0 or d1, "the origin's own value always has cost 0 <= beta"
        if d0 and d1:
            domains.append(frozenset((0, 1)))
        else:
            v = 1 if d1 else 0
            assert v == origin.z0[bit], (
                "the surviving value of a frozen bit must be its value at x^0"
            )
            domains.append(frozenset((v,)))
            frozen[bit] = int(v)

    rho = []
    frozen_blocks = []
    for block in layout.blocks:
        if block.kind == NUMERIC:
            if block.step_cost == 0 or is_inf(beta):
                # step_cost == 0: free to move at any budget -- milp_lgn drops
                # zero-weight features from the objective, so they cost nothing.
                rho.append(block.n_levels - 1)
            else:
                rho.append(int(Fraction(beta) / block.step_cost))
        else:
            rho.append(None)
        block_bits = range(block.start, block.start + block.width)
        if all(bit in frozen for bit in block_bits):
            frozen_blocks.append(block.index)

    return Freezing(
        beta=beta, frozen=frozen, domains=tuple(domains),
        rho=tuple(rho), frozen_blocks=tuple(frozen_blocks),
    )


def lemma5_frozen_bits(layout, levels0, beta):
    """
    Lemma 5 transcribed LITERALLY from the paper (translated into repo bit
    indices, see clearlgn/layout.py) -- the independent implementation
    tests/test_clearlgn_freezing.py checks `freeze` against. Not used in
    production: `freeze` derives the same map from the isolated costs, which
    is what Corollary 15 actually needs.

        numeric f:  rho_f = floor(beta (k_f - 1))
                    paper: fix t_{f,i} = 0 for i > v0 + rho, = 1 for i <= v0 - rho
                    repo:  fix bits[i] = 0 for i >= v0 + rho, = 1 for i <  v0 - rho
        categorical: if gamma > beta, fix the entire one-hot block to x^0.
    """
    frozen = {}
    for block in layout.blocks:
        v0 = levels0[block.index]
        if block.kind == NUMERIC:
            if block.step_cost == 0 or is_inf(beta):
                continue
            rho = int(Fraction(beta) / block.step_cost)
            for i in range(block.width):
                if i >= v0 + rho:
                    frozen[block.start + i] = 0
                elif i < v0 - rho:
                    frozen[block.start + i] = 1
        else:
            if not is_inf(beta) and block.switch_cost > beta:
                for i in range(block.width):
                    frozen[block.start + i] = 1 if i == v0 else 0
    return frozen


def predicted_freeze_fraction(origin, beta):
    """
    What fraction of input bits Lemma 5 will freeze at budget `beta` -- WITHOUT
    running the reduction.

    This is the whole reduction's leading indicator, and it is available in
    O(n) from quantities already computed for x^0. A bit is frozen iff its
    flip cost exceeds the budget, so the answer is a single comparison per
    bit against `origin.flip_cost`, which does not depend on beta and is
    cached on the OriginCosts.

    Why it predicts the rest: freezing is what makes the certified domains
    singletons, and singleton domains are what let Theorem 8 fire. When
    rho_f = floor(beta / w_f) reaches the bit count on every feature, nothing
    freezes, every domain is {0,1}, and the only gates Theorem 8 can still
    eliminate are the ones that were structurally degenerate anyway -- which
    Gurobi's own presolve would find. Measured across 4200 instances: below
    ~0.6 of an r* unit the reduction eliminates >80% of gates, above it ~50%,
    and 50% is the structural floor.

    Used by the loop to decide whether to reduce at all (see
    clearlgn/loop.py's skip rule).
    """
    n = origin.layout.n_bits
    if n == 0:
        return 0.0
    frozen = sum(1 for c in origin.flip_cost if not reachable(c, beta))
    return frozen / n


def useful_budget_ceiling(origin, min_freeze_fraction):
    """
    The largest budget at which freezing still reaches `min_freeze_fraction`
    of the input bits -- computed from the isolated costs ALONE, with no
    attack, no circuit and no solve.

    This is the skip rule's decision made one step earlier, and that step
    matters. Knowing only that "the reduction will not pay at THIS beta" saves
    the reduction but still pays for the attack that produced beta; knowing
    the ceiling up front lets the attack itself be bounded, because searching
    beyond the ceiling cannot produce a budget the reduction can use.

    A bit is frozen at beta iff its flip cost exceeds beta, so the freeze
    fraction at beta is the fraction of flip costs above beta -- monotone
    decreasing. The ceiling is therefore an order statistic of the flip costs:
    with n bits and a target fraction f, freezing reaches f exactly while beta
    stays below the k-th smallest flip cost, k = n - ceil(f*n).

    Returns INF when every budget qualifies (nothing can ever unfreeze).
    """
    costs = sorted(c for c in origin.flip_cost if not is_inf(c))
    n = origin.layout.n_bits
    if not costs or n == 0:
        return INF
    k = n - int(-(-min_freeze_fraction * n // 1))     # n - ceil(f*n)
    if k <= 0:
        return INF
    if k > len(costs):
        return INF
    # Freezing is >= f for every beta strictly below this cost.
    return costs[k - 1]
