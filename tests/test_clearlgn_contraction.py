"""
PART 2.4's non-negotiable tests: contraction bookkeeping.

A wrong contraction does not crash. It produces a model that builds, solves,
and returns a plausible but wrong distance -- so these are the tests that
have to be exhaustive rather than illustrative.

  * chains of length 1, 2 and 3 with mixed wire/inverter contractions
  * a gate whose BOTH predecessors were contracted
  * double inversion resolving to the identity
  * randomized: for 200 random networks and random valid origins, the
    REDUCED circuit's output must equal the ORIGINAL circuit's output for
    every input within the budget -- with the budgeted set enumerated in
    full, not sampled.

No Gurobi needed: this is about the circuit algebra, not the solver.
"""

from fractions import Fraction

import numpy as np
import pytest
import torch

from lgnrob.models.lgn import build_lgn
from lgnrob.verify.clearlgn.freezing import origin_costs
from lgnrob.verify.clearlgn.parity_uf import ParityUnionFind
from lgnrob.verify.clearlgn.reduce import (
    reduce_network, reduce_network_reference, reduce_network_vectorized,
    reduced_node_values,
)
from lgnrob.verify.clearlgn.static import static_info
from lgnrob.verify.gatenet import GateNet

from _clearlgn_helpers import enumerate_valid, make_gatenet, make_layout


# ---------------------------------------------------------------------------
# The union-find itself.
# ---------------------------------------------------------------------------

def test_chain_of_length_one():
    uf = ParityUnionFind(4)
    uf.set_alias(2, 0, 0)                      # node 2 == node 0
    assert uf.resolve(2) == ("var", 0, 0)
    uf.set_alias(3, 1, 1)                      # node 3 == NOT node 1
    assert uf.resolve(3) == ("var", 1, 1)


def test_chain_of_length_two_wire_then_inverter():
    uf = ParityUnionFind(4)
    uf.set_alias(2, 0, 0)                      # 2 == 0
    uf.set_alias(3, 2, 1)                      # 3 == NOT 2 == NOT 0
    assert uf.resolve(3) == ("var", 0, 1)


def test_double_inversion_is_the_identity():
    uf = ParityUnionFind(4)
    uf.set_alias(2, 0, 1)                      # 2 == NOT 0
    uf.set_alias(3, 2, 1)                      # 3 == NOT 2 == 0
    assert uf.resolve(3) == ("var", 0, 0)


def test_chain_of_length_three_mixed():
    for parities in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
                     (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]:
        uf = ParityUnionFind(5)
        uf.set_alias(1, 0, parities[0])
        uf.set_alias(2, 1, parities[1])
        uf.set_alias(3, 2, parities[2])
        expected = parities[0] ^ parities[1] ^ parities[2]
        assert uf.resolve(3) == ("var", 0, expected), parities
        # And every intermediate resolves consistently.
        assert uf.resolve(1) == ("var", 0, parities[0])
        assert uf.resolve(2) == ("var", 0, parities[0] ^ parities[1])


def test_alias_onto_a_constant_becomes_a_constant():
    uf = ParityUnionFind(4)
    uf.set_const(1, 1)
    uf.set_alias(2, 1, 1)                      # 2 == NOT 1 == 0
    assert uf.resolve(2) == ("const", 0)
    uf.set_alias(3, 2, 1)                      # 3 == NOT 2 == 1
    assert uf.resolve(3) == ("const", 1)


def test_constant_recorded_at_a_root_propagates_through_earlier_aliases():
    """A node aliased BEFORE its root was found constant must still resolve
    to the correctly complemented constant."""
    uf = ParityUnionFind(4)
    uf.set_alias(2, 1, 1)                      # 2 == NOT 1
    uf.set_const(1, 0)
    assert uf.resolve(1) == ("const", 0)
    assert uf.resolve(2) == ("const", 1)


def test_path_compression_preserves_parity():
    uf = ParityUnionFind(30)
    for i in range(1, 30):
        uf.set_alias(i, i - 1, i % 2)
    expected = 0
    for i in range(1, 30):
        expected ^= i % 2
        assert uf.resolve(i) == ("var", 0, expected), i
    # Resolve again after compression -- the answers must not move.
    expected = 0
    for i in range(1, 30):
        expected ^= i % 2
        assert uf.resolve(i) == ("var", 0, expected), i


def test_forward_alias_is_rejected():
    uf = ParityUnionFind(4)
    with pytest.raises(AssertionError):
        uf.set_alias(0, 2, 0)                  # would point forwards -> a cycle
    with pytest.raises(AssertionError):
        uf.set_alias(1, 1, 0)                  # self-reference


def test_double_classification_is_rejected():
    uf = ParityUnionFind(4)
    uf.set_alias(2, 0, 0)
    with pytest.raises(AssertionError):
        uf.set_alias(2, 1, 0)


# ---------------------------------------------------------------------------
# Contraction through the reducer, on hand-built circuits.
# ---------------------------------------------------------------------------

def test_gate_with_both_predecessors_contracted():
    """
    Layer 1: g0 = NOT t0 (op 12), g1 = t1 (op 3) -- both degenerate, so both
    contract regardless of budget. Layer 2: g2 = XOR(g0, g1), whose BOTH
    predecessor references must be resolved through the structure. The result
    must equal XOR(NOT t0, t1) on every input.
    """
    layout, *_ = make_layout((3, 3), (), 0.5)          # bits 0,1 | 2,3
    net = make_gatenet(4, [[(12, 0, 0), (3, 2, 2)], [(6, 4, 5)]], n_classes=1)
    static = static_info(net, layout, use_cache=False)
    origin = origin_costs(layout, layout.encode((0, 0)))
    red = reduce_network(net, layout, static, origin, float("inf"), "l1")

    assert red.uf.resolve(4) == ("var", 0, 1)          # g0 == NOT bit0
    assert red.uf.resolve(5) == ("var", 2, 0)          # g1 == bit2
    for x in enumerate_valid(layout):
        got = reduced_node_values(net, red, x)
        want = net.node_values(x)
        assert (got == want).all(), (x, got, want)


def test_inverter_chain_through_three_layers():
    """NOT(NOT(NOT t0)) must reduce to NOT t0, not to t0."""
    layout, *_ = make_layout((3,), (), 0.5)
    net = make_gatenet(2, [[(12, 0, 0)], [(12, 2, 2)], [(12, 3, 3)]], n_classes=1)
    static = static_info(net, layout, use_cache=False)
    origin = origin_costs(layout, layout.encode((0,)))
    red = reduce_network(net, layout, static, origin, float("inf"), "l1")
    assert red.uf.resolve(2) == ("var", 0, 1)
    assert red.uf.resolve(3) == ("var", 0, 0)
    assert red.uf.resolve(4) == ("var", 0, 1)


def test_same_root_refinement_collapses_a_double_inversion():
    """
    g0 = NOT t0 and g1 = NOT t0 both resolve to the same representative with
    parity 1, so an XOR of the two can only ever see (0,0) or (1,1) -- it is
    the constant 0. The box test alone would keep the full square and let the
    gate survive; the flag turns that extra, exact tightening off.
    """
    layout, *_ = make_layout((3,), (), 0.5)
    net = make_gatenet(2, [[(12, 0, 0), (12, 0, 0)], [(6, 2, 3)]], n_classes=1)
    static = static_info(net, layout, use_cache=False)
    origin = origin_costs(layout, layout.encode((0,)))

    red_on = reduce_network(net, layout, static, origin, float("inf"), "l1",
                            same_root_refinement=True)
    assert red_on.gate_verdict[4] == ("const", 0)
    # Three firings, not one: the two layer-1 gates each read bit 0 TWICE, so
    # the refinement also collapses their pair set to the diagonal. That case
    # (a and b literally the same node) is the degenerate instance of the same
    # rule and is handled by the same branch.
    assert red_on.n_same_root_refinements == 3

    red_off = reduce_network(net, layout, static, origin, float("inf"), "l1",
                             same_root_refinement=False)
    assert 4 not in red_off.gate_verdict
    assert red_off.n_same_root_refinements == 0

    # Both are SOUND -- the refinement only strengthens the reduction.
    for x in enumerate_valid(layout):
        for red in (red_on, red_off):
            assert (reduced_node_values(net, red, x) == net.node_values(x)).all()


# ---------------------------------------------------------------------------
# The randomized equivalence test: 200 networks, budgeted set enumerated in
# full.
# ---------------------------------------------------------------------------

def _random_family(seed):
    """A small trained-shaped difflogic circuit plus a matching layout whose
    valid input space is small enough to enumerate exhaustively."""
    torch.manual_seed(seed)
    # 2 numeric blocks (k=4 -> 3 bits each) + 1 categorical block of 2 = 8 bits.
    layout, numeric_specs, cat_specs, weights = make_layout((4, 4), (2,), 0.5)
    model = build_lgn(in_dim=layout.n_bits, C=2, k=8, l=3, tau=10.0)
    model.eval()
    return GateNet.from_torch(model), layout


@pytest.mark.parametrize("norm", ["l1", "linf"])
def test_reduced_circuit_equals_original_on_the_whole_budgeted_set(norm):
    """
    For 200 random networks, random origins and every budget on the grid:
    the reduced circuit must agree with the original at EVERY point of
    R^0(beta) -- not at a sample of them. The budgeted set is enumerated in
    full (the layout has 4 x 4 x 2 = 32 valid points).

    Agreement is checked node by node, which is stronger than agreeing on the
    output: a contraction error that cancels out at the output on this
    particular circuit would still be caught.
    """
    n_networks = 200
    rng = np.random.RandomState(0)
    checked_reductions = 0
    # Census of the contraction chains this run actually built. A polarity bug
    # is INVISIBLE on chains of depth 1 (there is nothing to accumulate), so a
    # run that only ever produced those would pass while proving nothing. The
    # assertions at the end make the test fail if the corpus degenerates that
    # way, rather than silently weakening.
    depth_hist = {}
    n_chained_inversions = 0
    for seed in range(n_networks):
        net, layout = _random_family(seed)
        static = static_info(net, layout, use_cache=False)
        X = enumerate_valid(layout)
        levels_all = [layout.levels_at(x) for x in X]

        x0 = X[rng.randint(len(X))]
        levels0 = layout.levels_at(x0)
        origin = origin_costs(layout, x0)

        for beta in [Fraction(0), Fraction(1, 3), Fraction(2, 3), Fraction(1),
                     Fraction(3, 2), float("inf")]:
            red = reduce_network(net, layout, static, origin, beta, norm, debug=True)
            checked_reductions += 1
            for d, c in red.chain_depth_histogram.items():
                depth_hist[d] = depth_hist.get(d, 0) + c
            n_chained_inversions += red.n_chained_inversions
            for x, levels in zip(X, levels_all):
                if beta != float("inf"):
                    if layout.distance(levels0, levels, norm) > beta:
                        continue
                got = reduced_node_values(net, red, x)
                want = net.node_values(x)
                assert (got == want).all(), (seed, beta, norm, x.tolist())
                # Every certified domain must contain the value actually
                # attained -- an exclusion that removes a reachable value is
                # exactly the unsound case.
                for node, dom in red.domains.items():
                    if node in red.dead_nodes:
                        continue
                    assert int(want[node]) in dom, (seed, beta, node)
    assert checked_reductions == n_networks * 6

    # The corpus has to contain the cases that can actually break.
    assert max(depth_hist, default=0) >= 3, (
        f"contraction chains in this corpus only reached depth "
        f"{max(depth_hist, default=0)}; a polarity bug needs depth >= 2 to show, "
        f"so the test is not exercising what it claims. Histogram: {depth_hist}"
    )
    assert n_chained_inversions >= 100, (
        f"only {n_chained_inversions} contractions landed on an ALREADY-INVERTED "
        f"source -- that is the only place the XOR accumulation does any work, "
        f"and the corpus must contain plenty of them"
    )
    print(f"\ncontraction chain depths: {dict(sorted(depth_hist.items()))}, "
          f"chained inversions: {n_chained_inversions}")


def test_reduction_is_monotone_across_shrinking_budgets():
    """Monotonicity: nothing certified at beta is discarded at beta' <= beta."""
    rng = np.random.RandomState(7)
    for seed in range(25):
        net, layout = _random_family(seed)
        static = static_info(net, layout, use_cache=False)
        X = enumerate_valid(layout)
        origin = origin_costs(layout, X[rng.randint(len(X))])
        prev = None
        for beta in [Fraction(2), Fraction(1), Fraction(2, 3), Fraction(1, 3), Fraction(0)]:
            red = reduce_network(net, layout, static, origin, beta, "l1")
            if prev is not None:
                assert set(prev.frozen_bits) <= set(red.frozen_bits)
                for bit, v in prev.frozen_bits.items():
                    assert red.frozen_bits[bit] == v
                assert set(prev.gate_verdict) <= set(red.gate_verdict)
            prev = red


def test_a_polarity_bug_is_actually_caught_by_the_equivalence_check():
    """
    Mutation test. The randomized check above is only worth something if it
    FAILS on a broken union-find -- otherwise "200 networks agreed" could just
    mean the check is blind.

    The injected bug is the realistic one: `set_alias` forgets to XOR in the
    source's own parity, so a contraction onto an already-inverted node loses
    an inversion. It is invisible at depth 1 and on non-inverting chains,
    which is exactly why the census above insists the corpus contains deep
    inverting chains.
    """
    class BuggyUnionFind(ParityUnionFind):
        def set_alias(self, node, src, parity):
            resolved = self.resolve(src)
            if resolved[0] == "const":
                self._const[node] = resolved[1] ^ parity
                return
            _, root, _src_parity = resolved
            self._parent[node] = root
            self._parity[node] = parity          # BUG: dropped ^ _src_parity

    import lgnrob.verify.clearlgn.reduce as reduce_mod
    real = reduce_mod.ParityUnionFind

    n_vulnerable = caught = 0
    for seed in range(30):
        net, layout = _random_family(seed)
        static = static_info(net, layout, use_cache=False)
        X = enumerate_valid(layout)
        origin = origin_costs(layout, X[0])

        # Does this network even contain the structure the bug corrupts?
        correct = reduce_network_reference(net, layout, static, origin,
                                           float("inf"), "l1")
        if correct.n_chained_inversions == 0:
            continue
        n_vulnerable += 1

        try:
            reduce_mod.ParityUnionFind = BuggyUnionFind
            broken = reduce_network_reference(net, layout, static, origin,
                                              float("inf"), "l1")
        finally:
            reduce_mod.ParityUnionFind = real
        if any((reduced_node_values(net, broken, x) != net.node_values(x)).any()
               for x in X):
            caught += 1

    # The claim is conditional and exact: WHEREVER the corrupted structure
    # exists, the check catches it. Networks without a deep inverting chain
    # are not evidence either way and are excluded rather than diluted into a
    # detection rate that would then need a threshold to be tuned.
    assert n_vulnerable >= 15, (
        f"only {n_vulnerable}/30 networks contracted onto an inverted source -- "
        f"too few for this test to mean anything"
    )
    print(f"\nmutation: {caught}/{n_vulnerable} networks with a chained inversion caught the injected polarity bug")
    assert caught == n_vulnerable, (
        f"the injected polarity bug went unnoticed on "
        f"{n_vulnerable - caught} of the {n_vulnerable} networks that DO "
        f"contract onto an inverted source -- the equivalence check is not the "
        f"independent check it is claimed to be"
    )


def test_a_polarity_bug_in_the_VECTORIZED_reducer_is_caught_too():
    """
    The same mutation, against the PRODUCTION path. The vectorized reducer
    carries the contraction in flat arrays rather than a union-find, so it has
    its own copy of the XOR accumulation and its own opportunity to get it
    wrong. Dropping the source's accumulated parity there is the identical
    bug, and it must be caught identically.
    """
    import lgnrob.verify.clearlgn.reduce as reduce_mod

    real = reduce_mod._accumulate_parity

    def buggy(source_parity, flip):
        # BUG: keep only this hop's inversion, forget what the source carried
        return np.full_like(np.asarray(source_parity), flip, dtype=np.int8)

    n_vulnerable = caught = 0
    for seed in range(30):
        net, layout = _random_family(seed)
        static = static_info(net, layout, use_cache=False)
        X = enumerate_valid(layout)
        origin = origin_costs(layout, X[0])
        correct = reduce_network_vectorized(net, layout, static, origin,
                                            float("inf"), "l1")
        if correct.n_chained_inversions == 0:
            continue
        n_vulnerable += 1
        try:
            reduce_mod._accumulate_parity = buggy
            broken = reduce_network_vectorized(net, layout, static, origin,
                                               float("inf"), "l1")
        finally:
            reduce_mod._accumulate_parity = real
        if any((reduced_node_values(net, broken, x) != net.node_values(x)).any()
               for x in X):
            caught += 1

    assert n_vulnerable >= 15, f"only {n_vulnerable}/30 networks were vulnerable"
    assert caught == n_vulnerable, (
        f"the injected polarity bug went unnoticed on {n_vulnerable - caught} "
        f"of the {n_vulnerable} vulnerable networks in the VECTORIZED reducer"
    )
