"""
`FeatureLayout` -- one unified, EXACT view of the input space that
robustness/lgn_circuit.py's NumericBitSpec/CatBitSpec pair describes in two
halves.

Two things this adds over the specs themselves.

1. Exact arithmetic. Every cost here is a `fractions.Fraction`, never a
   float. The whole correctness argument of Algorithm 1 rests on
   "two distinct achievable distances differ by at least eta"
   (Remark 2/rem:grid), and a float 1/3 breaks that claim silently.
   Floats are produced only at the boundary, when handing a number to
   Gurobi (see clearlgn/loop.py), and solver output coming back is compared
   with a tolerance.

2. A block abstraction that treats a numeric feature and a categorical
   block uniformly: both are "a contiguous bit range holding one of
   `n_levels` valid patterns, each at a known cost from the origin". The
   freezing, the isolated costs, the distance, the enumeration attack and
   the greedy attack are then written once instead of twice.

Bit-index convention -- READ THIS
=================================
The paper indexes thermometer bits from 1: `t_{f,i} = 1 iff v_f >= i`, for
i = 1..k_f-1. This repository indexes from 0: `bits[i] = 1 iff v_f > i`,
equivalently `v_f >= i+1` (see milp_lgn._numeric_l1_expr, which restates
Proposition 2 in exactly this convention). So

        repo bit i   ==   paper bit t_{f, i+1}

and Lemma 5's freezing rule, stated in the paper as "fix i > v0+rho to 0 and
i <= v0-rho to 1", becomes in repo indices

        fix bits[i] = 0  for  i >= v0 + rho
        fix bits[i] = 1  for  i <  v0 - rho

This off-by-one is the single easiest place to introduce a wrong-but-
plausible answer, so freezing is NOT implemented from that rule directly:
clearlgn/freezing.py derives it from the isolated costs c_p(alpha) computed
here, and tests/test_clearlgn_freezing.py checks the result against the
literal Lemma 5 formula independently.
"""

from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np

NUMERIC = "numeric"
CATEGORICAL = "categorical"

# Bucket counts in this repository run to about a dozen, so 1/(k_f - 1) never
# needs a denominator past three digits; 10^5 leaves five orders of magnitude
# of headroom while still being small enough for the round-trip check below to
# reject a genuine irrational (pi, sqrt(2) and e all fail it at this cap, and
# all three pass at 10^9 -- no float-based test can prove rationality, so the
# cap is what gives the check any teeth at all).
_MAX_DENOM = 10 ** 5


def exact_fraction(x, what="value"):
    """
    A float from the layout (a per-bucket weight, gamma) turned into the
    exact rational it is meant to be. Raises loudly rather than silently
    accepting an unrepresentable value: every weight in this repository is
    1/(k_f - 1) for an integer k_f and gamma is 1/2, so anything that does
    not round-trip means the layout has changed in a way the grid-gap
    argument of Remark 2 would not survive.
    """
    if isinstance(x, Fraction):
        return x
    fr = Fraction(float(x)).limit_denominator(_MAX_DENOM)
    if abs(float(fr) - float(x)) > 1e-12 * max(1.0, abs(float(x))):
        raise ValueError(
            f"{what}={x!r} is not an exact rational with denominator <= {_MAX_DENOM}. "
            f"ClearLGN needs exact costs: the grid gap eta of Remark 2 (and hence "
            f"the termination argument of Theorem 14) is only valid if every "
            f"achievable distance is an integer multiple of eta."
        )
    return fr


@dataclass(frozen=True)
class FeatureBlock:
    """One feature: a contiguous bit range with `n_levels` valid patterns.

    numeric     -- thermometer, level v in 0..n_levels-1, bits[i] = 1 iff
                   v > i, cost |v - v0| * step_cost.
    categorical -- one-hot, level c in 0..n_levels-1 selects the set bit,
                   cost 0 if c == c0 else switch_cost.
    """
    kind: str
    name: str
    start: int
    width: int
    n_levels: int
    step_cost: Fraction        # numeric: w_f = 1/(k_f - 1); categorical: unused
    switch_cost: Fraction      # categorical: gamma; numeric: unused
    index: int                 # ordinal in FeatureLayout.blocks

    def level_at(self, bits):
        """Decode this block's level from a full bit vector."""
        seg = np.asarray(bits[self.start:self.start + self.width], dtype=np.float64)
        if self.kind == NUMERIC:
            return int(round(float(seg.sum())))
        return int(np.argmax(seg))

    def pattern(self, level):
        """The block's `width` bits at `level`, as a list of ints."""
        if self.kind == NUMERIC:
            return [1 if i < level else 0 for i in range(self.width)]
        return [1 if i == level else 0 for i in range(self.width)]

    def bit_value(self, level, i):
        """Value of the block's local bit `i` at `level` -- pattern() without
        materializing the list (this is the inner loop of the isolated-cost
        computation)."""
        if self.kind == NUMERIC:
            return 1 if i < level else 0
        return 1 if i == level else 0

    def cost(self, v0, v):
        """d_f(x^0, x) when this block moves from level v0 to level v."""
        if self.kind == NUMERIC:
            return self.step_cost * abs(v - v0)
        return Fraction(0) if v == v0 else self.switch_cost

    def cost_denominator(self):
        """Denominator of every achievable d_f for this block -- what
        Remark 2's lcm is taken over. A zero-cost block (a numeric feature
        with no span, which milp_lgn drops from the objective entirely)
        contributes nothing."""
        if self.kind == NUMERIC:
            return 1 if self.step_cost == 0 else self.step_cost.denominator
        return self.switch_cost.denominator


class FeatureLayout:
    """
    Built from robustness/lgn_circuit.lgn_layout's (numeric_specs,
    cat_specs) plus compute_feature_weights_lgn's weights and the
    categorical switch cost gamma.

    Deliberately mirrors the feasible set of robustness/milp_lgn.py, NOT of
    the z3 backend: milp_lgn lets every categorical block reach any of its
    one-hot positions, ignoring CatBitSpec.allowed_positions (see
    lgn_circuit.lgn_layout's own docstring on that divergence). ClearLGN
    reduces the MILP, so it must reason about the MILP's feasible set --
    reasoning about the z3 one would produce fixings that are not
    beta-valid for the model actually being solved.
    """

    def __init__(self, numeric_specs, cat_specs, weights, gamma):
        blocks = []
        for feat in numeric_specs:
            if feat.encoding != "thermometer":
                raise ValueError(
                    f"ClearLGN requires a THERMOMETER-encoded checkpoint (same "
                    f"restriction as milp_lgn.MilpSearch) -- numeric feature "
                    f"{feat.name!r} is {feat.encoding!r}"
                )
            w = exact_fraction(weights[feat.name], what=f"weight[{feat.name!r}]")
            blocks.append(FeatureBlock(
                kind=NUMERIC, name=feat.name, start=feat.start, width=feat.width,
                n_levels=feat.n_buckets, step_cost=w, switch_cost=Fraction(0),
                index=len(blocks),
            ))
        gamma = exact_fraction(gamma, what="gamma")
        for block in cat_specs:
            blocks.append(FeatureBlock(
                kind=CATEGORICAL, name=block.name, start=block.start,
                width=block.length, n_levels=block.length,
                step_cost=Fraction(0), switch_cost=gamma, index=len(blocks),
            ))
        blocks.sort(key=lambda b: b.start)
        self.blocks = [replace(b, index=i) for i, b in enumerate(blocks)]
        self.gamma = gamma
        self.has_categorical = any(b.kind == CATEGORICAL for b in self.blocks)

        n_bits = 0
        bit_block = []
        for b in self.blocks:
            if b.start != n_bits:
                raise ValueError(
                    f"feature blocks are not contiguous: block {b.name!r} starts at "
                    f"{b.start} but the previous block ended at {n_bits}"
                )
            bit_block.extend([b.index] * b.width)
            n_bits += b.width
        self.n_bits = n_bits
        # bit index -> ordinal of the feature block owning it. This IS the
        # feature partition supp() is defined over (Definition 11).
        self.bit_block = np.asarray(bit_block, dtype=np.int64)

    def __len__(self):
        return len(self.blocks)

    def levels_at(self, x):
        """Per-block level of a full bit vector."""
        return [b.level_at(x) for b in self.blocks]

    def encode(self, levels):
        """Full bit vector from per-block levels."""
        x = np.zeros(self.n_bits, dtype=np.int64)
        for b, v in zip(self.blocks, levels):
            x[b.start:b.start + b.width] = b.pattern(v)
        return x

    def distance(self, levels0, levels, norm):
        """d(x^0, x) as an exact Fraction, from per-block levels."""
        terms = [b.cost(v0, v) for b, v0, v in zip(self.blocks, levels0, levels)]
        if norm == "l1":
            return sum(terms, Fraction(0))
        return max(terms) if terms else Fraction(0)

    def distance_bits(self, x0, x, norm):
        return self.distance(self.levels_at(x0), self.levels_at(x), norm)

    def is_valid(self, x):
        """Is this bit vector a valid encoding (the set X of Section 2)?"""
        x = np.asarray(x)
        if x.shape[-1] != self.n_bits:
            return False
        for b in self.blocks:
            seg = np.round(np.asarray(x[b.start:b.start + b.width], dtype=np.float64)).astype(int)
            if not np.all((seg == 0) | (seg == 1)):
                return False
            if b.kind == NUMERIC:
                if not np.all(seg[:-1] >= seg[1:]):
                    return False
            else:
                if seg.sum() != 1:
                    return False
        return True

    @staticmethod
    def from_specs(numeric_specs, cat_specs, weights, gamma):
        return FeatureLayout(numeric_specs, cat_specs, weights, gamma)

    def layout_hash(self):
        """Cache key component for supp() (which, unlike cone(), depends on
        the FEATURE partition of the input bits, not only on the circuit)."""
        import hashlib
        h = hashlib.blake2b(digest_size=8)
        for b in self.blocks:
            h.update(f"{b.kind}|{b.start}|{b.width}|{b.n_levels}|"
                     f"{b.step_cost}|{b.switch_cost};".encode())
        return h.hexdigest()
