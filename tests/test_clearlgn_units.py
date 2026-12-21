"""
Unit tests for the exact, solver-free parts of ClearLGN: the truth table and
The gate classification, the grid gap eta, cone vs supp, the
isolated costs and input freezing, and the L1 double-flip exclusion in
BOTH directions.

None of this needs Gurobi -- and it should not, since these are the parts
whose correctness a solver could not vouch for anyway.
"""

import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from difflogic.functional import bin_op

from lgnrob.verify.clearlgn.freezing import (
    INF, freeze, isolated_cost, isolated_cost_bruteforce, frozen_bits_by_formula,
    origin_costs,
)
from lgnrob.verify.clearlgn.grid import grid_gap, on_grid
from lgnrob.verify.clearlgn.layout import exact_fraction
from lgnrob.verify.clearlgn.reduce import (
    _box_pairs, _l1_double_flip_exclusion, reduce_network,
)
from lgnrob.verify.clearlgn.static import static_info
from lgnrob.verify.gate_truth_table import (
    OP_TABLE, apply_op, classify_gate, image,
    CONST, WIRE_A, INV_A, WIRE_B, INV_B, SURVIVES,
)

from _clearlgn_helpers import make_gatenet, make_layout


# ---------------------------------------------------------------------------
# The truth table -- pinned against difflogic's own definition of each gate.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("op_id", range(16))
def test_truth_table_matches_difflogic(op_id):
    for a in (0, 1):
        for b in (0, 1):
            expected = int(bin_op(torch.tensor([float(a)]), torch.tensor([float(b)]), op_id))
            assert apply_op(op_id, a, b) == expected, (op_id, a, b)


def test_truth_table_shift_formula_is_the_table():
    for op_id in range(16):
        assert OP_TABLE[op_id] == tuple(
            (op_id >> (3 - 2 * a - b)) & 1 for a in (0, 1) for b in (0, 1)
        )


# ---------------------------------------------------------------------------
# The gate classification.
# ---------------------------------------------------------------------------

ALL = ((0, 0), (0, 1), (1, 0), (1, 1))


def test_classify_degenerate_operators_without_any_certificate():
    # The six degenerate operators are already reducible on the FULL square.
    assert classify_gate(0, ALL) == (CONST, 0)
    assert classify_gate(15, ALL) == (CONST, 1)
    assert classify_gate(3, ALL) == (WIRE_A, None)     # op = A
    assert classify_gate(12, ALL) == (INV_A, None)     # op = NOT A
    assert classify_gate(5, ALL) == (WIRE_B, None)     # op = B
    assert classify_gate(10, ALL) == (INV_B, None)     # op = NOT B
    assert classify_gate(1, ALL) == (SURVIVES, None)   # AND survives unaided


def test_classify_special_cases():
    # "an AND whose input is certified 1 becomes a wire"
    assert classify_gate(1, ((1, 0), (1, 1))) == (WIRE_B, None)
    # "an AND whose input is certified 0 becomes the constant 0"
    assert classify_gate(1, ((0, 0), (0, 1))) == (CONST, 0)
    # XOR against a certified-1 input is an inverter
    assert classify_gate(6, ((0, 1), (1, 1))) == (INV_A, None)
    # XOR against a certified-0 input is a wire
    assert classify_gate(6, ((0, 0), (1, 0))) == (WIRE_A, None)


def test_classify_prefers_constant_over_wire():
    """When both predecessors are certified constant, both the constant and
    the wire test can fire. The constant is strictly stronger -- it removes a
    variable instead of aliasing one -- so it is checked first."""
    kind, payload = classify_gate(3, ((1, 0),))     # op = A, a certified 1
    assert (kind, payload) == (CONST, 1)


def test_classify_rejects_empty_pair_set():
    with pytest.raises(AssertionError):
        classify_gate(1, ())


def test_image_is_the_certified_domain():
    assert image(1, ALL) == frozenset((0, 1))
    assert image(1, ((0, 0), (0, 1))) == frozenset((0,))


# ---------------------------------------------------------------------------
# The grid gap eta. Hand-computed, coprime and non-coprime.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("buckets,cats,gamma,expected", [
    # single numeric, no categorical: eta = 1/(k-1), gamma does not enter
    ((4,), (), 0.5, Fraction(1, 3)),
    ((10,), (), 0.5, Fraction(1, 9)),
    # with a categorical block, q = 2 joins the lcm
    ((4,), (2,), 0.5, Fraction(1, 6)),          # lcm(3, 2) = 6 -- the worked example
    # coprime bucket counts
    ((4, 6), (), 0.5, Fraction(1, 15)),         # lcm(3, 5) = 15
    ((3, 4), (), 0.5, Fraction(1, 6)),          # lcm(2, 3) = 6
    # non-coprime bucket counts: the lcm collapses
    ((5, 9), (), 0.5, Fraction(1, 8)),          # lcm(4, 8) = 8
    ((5, 5, 5), (), 0.5, Fraction(1, 4)),       # lcm(4, 4, 4) = 4
    # non-coprime with a categorical
    ((5, 9), (3,), 0.5, Fraction(1, 8)),        # lcm(4, 8, 2) = 8
    ((4, 4), (3,), 0.5, Fraction(1, 6)),        # lcm(3, 3, 2) = 6
    # gamma = 1/3 contributes a 3
    ((5,), (2,), Fraction(1, 3), Fraction(1, 12)),   # lcm(4, 3) = 12
])
def test_grid_gap_matches_hand_computation(buckets, cats, gamma, expected):
    layout, *_ = make_layout(buckets, cats, gamma=gamma)
    assert grid_gap(layout) == expected


def test_grid_gap_matches_the_papers_lcm_formula():
    """The paper writes L = lcm({k_f - 1} u {q}). The implementation takes the
    lcm over the DENOMINATORS OF THE ACTUAL per-step costs, which must agree
    wherever the cost is 1/(k_f - 1) -- as it is for every layout in this
    repository."""
    for buckets in [(4, 6, 9), (3, 3, 5), (10, 10), (2, 7, 11)]:
        layout, *_ = make_layout(buckets, (2,), gamma=0.5)
        L = math.lcm(*[k - 1 for k in buckets], 2)
        assert grid_gap(layout) == Fraction(1, L)


def test_every_achievable_distance_is_on_the_grid():
    """The property eta actually has to have -- the one the loop's termination rests on."""
    layout, *_ = make_layout((4, 6), (3,), gamma=0.5)
    eta = grid_gap(layout)
    levels0 = (1, 2, 0)
    import itertools
    for levels in itertools.product(*[range(b.n_levels) for b in layout.blocks]):
        for norm in ("l1", "linf"):
            d = layout.distance(levels0, levels, norm)
            assert on_grid(d, eta), (levels, norm, d, eta)


def test_exact_fraction_rejects_an_unrepresentable_cost():
    with pytest.raises(ValueError):
        exact_fraction(math.pi, what="weight")


def test_no_floats_leak_into_the_grid():
    layout, *_ = make_layout((4,), (2,), gamma=0.5)
    eta = grid_gap(layout)
    assert isinstance(eta, Fraction)
    # 1/3 - 1/6 must be exactly 1/6, which it is not in floating point.
    assert Fraction(1, 3) - eta == Fraction(1, 6)


# ---------------------------------------------------------------------------
# Isolated costs and input freezing.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_buckets", [2, 3, 4, 5, 8])
def test_isolated_cost_closed_form_matches_definition_13(n_buckets):
    layout, *_ = make_layout((n_buckets,), (), gamma=0.5)
    block = layout.blocks[0]
    for v0 in range(n_buckets):
        for i in range(block.width):
            for alpha in (0, 1):
                assert isolated_cost(block, v0, i, alpha) == \
                    isolated_cost_bruteforce(block, v0, i, alpha), (v0, i, alpha)


@pytest.mark.parametrize("m", [1, 2, 5])
def test_isolated_cost_categorical_matches_definition_13(m):
    layout, *_ = make_layout((), (m,), gamma=0.5)
    block = layout.blocks[0]
    for c0 in range(m):
        for i in range(block.width):
            for alpha in (0, 1):
                assert isolated_cost(block, c0, i, alpha) == \
                    isolated_cost_bruteforce(block, c0, i, alpha), (c0, i, alpha)


def test_freezing_matches_the_closed_formula():
    """
    `freeze` derives the fixed bits from the certified domains
    D_p = {alpha : c_p(alpha) <= beta}. `frozen_bits_by_formula` transcribes the
    closed formula directly. They must agree for every bucket count, every
    origin level and every budget on the grid -- this is what guards the
    0-based/1-based bit-index translation.
    """
    layout, numeric_specs, cat_specs, weights = make_layout((2, 3, 4, 5, 9), (2, 4), 0.5)
    eta = grid_gap(layout)
    import itertools
    ranges = [range(b.n_levels) for b in layout.blocks]
    rng = np.random.RandomState(0)
    all_levels = list(itertools.product(*ranges))
    for levels0 in [all_levels[i] for i in rng.choice(len(all_levels), 40, replace=False)]:
        x0 = layout.encode(levels0)
        origin = origin_costs(layout, x0)
        for step in range(0, 20):
            beta = step * eta
            got = freeze(origin, beta).frozen
            want = frozen_bits_by_formula(layout, levels0, beta)
            assert got == want, (levels0, beta, got, want)


def test_freezing_is_monotone_in_beta():
    """Monotonicity: a smaller budget can only freeze MORE."""
    layout, *_ = make_layout((5, 9), (3,), 0.5)
    eta = grid_gap(layout)
    origin = origin_costs(layout, layout.encode((2, 4, 1)))
    prev = None
    for step in range(20, -1, -1):
        frozen = freeze(origin, step * eta).frozen
        if prev is not None:
            assert set(prev) <= set(frozen)
            for bit, v in prev.items():
                assert frozen[bit] == v
        prev = frozen


def test_freezing_at_infinite_budget_freezes_nothing():
    layout, *_ = make_layout((5,), (3,), 0.5)
    origin = origin_costs(layout, layout.encode((2, 1)))
    assert freeze(origin, INF).frozen == {}


def test_worked_example_freezing_numbers():
    """Worked by hand: k = 4, v0 = 2, beta = 1/3 fixes t1 to 1
    and the whole category block, leaving t2 and t3 free; beta = 1/6 fixes
    everything."""
    layout, *_ = make_layout((4,), (2,), 0.5)
    origin = origin_costs(layout, layout.encode((2, 0)))
    f = freeze(origin, Fraction(1, 3))
    assert f.rho[0] == 1
    assert f.frozen == {0: 1, 3: 1, 4: 0}       # repo bit 0 == paper t_1
    f = freeze(origin, Fraction(1, 6))
    assert f.rho[0] == 0
    assert f.frozen == {0: 1, 1: 1, 2: 0, 3: 1, 4: 0}


# ---------------------------------------------------------------------------
# cone vs supp -- the counterexample that keeps them apart.
# ---------------------------------------------------------------------------

def test_cone_and_supp_differ_on_the_papers_counterexample():
    """
    Two gates reading different bits of the SAME thermometer block have
    disjoint CONES yet identical SUPPORTS. Substituting one notion for the
    other is what the pair test would be unsound under, so the two must not
    coincide even on this small case.
    """
    layout, *_ = make_layout((5,), (), 0.5)      # one block, 4 bits
    # a reads bit 0 (1-based t_{f,1}); b reads bit 2 (1-based t_{f,3}).
    net = make_gatenet(4, [[(3, 0, 0), (3, 2, 2)], [(1, 4, 5)]], n_classes=1)
    info = static_info(net, layout, use_cache=False)
    a, b = 4, 5
    assert info.cones_disjoint(a, b), "the two gates read different bits"
    assert not info.supports_disjoint(a, b), "but they share the feature level v_f"


def test_supports_are_disjoint_across_feature_blocks():
    layout, *_ = make_layout((3, 3), (), 0.5)    # two blocks, 2 bits each
    net = make_gatenet(4, [[(3, 0, 0), (3, 2, 2)], [(1, 4, 5)]], n_classes=1)
    info = static_info(net, layout, use_cache=False)
    assert info.supports_disjoint(4, 5)
    assert info.cones_disjoint(4, 5)


def test_cone_is_the_transitive_input_set():
    layout, *_ = make_layout((5,), (), 0.5)
    net = make_gatenet(4, [[(1, 0, 1), (1, 2, 3)], [(1, 4, 5)]], n_classes=1)
    info = static_info(net, layout, use_cache=False)
    assert info.cone[4] == 0b0011
    assert info.cone[5] == 0b1100
    assert info.cone[6] == 0b1111


# ---------------------------------------------------------------------------
# The L1 double-flip exclusion, in BOTH directions.
# ---------------------------------------------------------------------------

def _cor15_fixture(beta, norm):
    """Two numeric features, k = 3 (per-step cost 1/2), both at level 0, and
    an AND gate reading the first bit of each. Flipping either bit costs 1/2;
    flipping both costs 1."""
    layout, numeric_specs, cat_specs, weights = make_layout((3, 3), (), 0.5)
    net = make_gatenet(4, [[(1, 0, 2)]], n_classes=1)
    static = static_info(net, layout, use_cache=False)
    origin = origin_costs(layout, layout.encode((0, 0)))
    red = reduce_network(net, layout, static, origin, beta, norm)
    return layout, net, origin, red


def test_l1_exclusion_fires_and_gate_fixing_exploits_it():
    """
    beta = 1/2: each bit is individually affordable (1/2 <= 1/2) but the
    double flip costs 1 > 1/2, so the corner (1, 1) is excluded. The AND gate
    then takes only the value 0 and becomes a CONSTANT -- an extra reduction
    the box test cannot see, since the box is the full square here.
    """
    layout, net, origin, red = _cor15_fixture(Fraction(1, 2), "l1")
    assert red.n_l1_pair_exclusions == 1
    gate = net.node_of_gate(0)
    assert red.gate_verdict[gate] == ("const", 0)
    assert red.frozen_bits == {1: 0, 3: 0}, "only the SECOND bit of each block freezes"


def test_l1_exclusion_does_not_fire_under_linf():
    """Under Linf the pair set is D_a x D_b unconditionally.
    The very same instance must therefore leave the gate alone."""
    layout, net, origin, red = _cor15_fixture(Fraction(1, 2), "linf")
    assert red.n_l1_pair_exclusions == 0
    assert net.node_of_gate(0) not in red.gate_verdict


def test_l1_exclusion_does_not_fire_when_the_corner_is_affordable():
    """beta = 1: ell_a + ell_b = 1 <= beta, so the double-flip corner IS
    attained and must be kept."""
    layout, net, origin, red = _cor15_fixture(Fraction(1), "l1")
    assert red.n_l1_pair_exclusions == 0
    assert net.node_of_gate(0) not in red.gate_verdict


def test_l1_exclusion_does_not_fire_when_a_bit_is_frozen():
    """beta = 1/4: neither bit can flip at all, so the corner is already
    absent from the box and there is nothing extra to exclude."""
    layout, net, origin, red = _cor15_fixture(Fraction(1, 4), "l1")
    assert red.n_l1_pair_exclusions == 0
    # Everything is frozen, so the gate is constant by the box test alone.
    assert red.gate_verdict[net.node_of_gate(0)][0] == "const"


def test_l1_exclusion_requires_disjoint_supports():
    """
    The same arithmetic, but with both bits taken from ONE thermometer block.
    Their cones are disjoint, so a cone-based test would fire; their supports
    are not, so splicing does not apply and the exclusion must be
    withheld. (It would also be WRONG here: bits 0 and 1 of one block cannot
    be flipped independently at all.)
    """
    layout, *_ = make_layout((5,), (), 0.5)          # one block, 4 bits, step 1/4
    net = make_gatenet(4, [[(1, 0, 2)]], n_classes=1)
    static = static_info(net, layout, use_cache=False)
    origin = origin_costs(layout, layout.encode((0,)))
    red = reduce_network(net, layout, static, origin, Fraction(1, 2), "l1")
    assert red.n_l1_pair_exclusions == 0


def test_l1_exclusion_helper_returns_none_when_nothing_changes():
    layout, *_ = make_layout((3, 3), (), 0.5)
    origin = origin_costs(layout, layout.encode((0, 0)))
    pairs = _box_pairs(frozenset((0, 1)), frozenset((0, 1)))
    assert _l1_double_flip_exclusion(origin, Fraction(1), 0, 2, pairs) is None
    tightened = _l1_double_flip_exclusion(origin, Fraction(1, 2), 0, 2, pairs)
    assert set(tightened) == {(0, 0), (0, 1), (1, 0)}
