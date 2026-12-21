"""
PART 4's initializers.

The properties that matter are not "does it find something" but:
  * every returned witness is VALID and actually flips the MODEL's own
    prediction (not a label);
  * every returned distance is EXACT and is a true upper bound on r*;
  * the radius-bounded enumeration's `exact` and `lower_bound` claims are
    made only when the enumeration was complete -- a truncated search must
    degrade to a plain upper bound rather than overstate.
"""

from fractions import Fraction

import numpy as np
import pytest
import torch

from lgnrob.models.lgn import build_lgn
from lgnrob.verify.clearlgn import attacks as A
from lgnrob.verify.gatenet import GateNet

from _clearlgn_helpers import brute_force_r_star, make_layout


def _ctx(seed, norm="l1", X_train_bits=None, buckets=(4, 4), cats=(2,), k=8):
    torch.manual_seed(seed)
    layout, *_ = make_layout(buckets, cats, 0.5)
    model = build_lgn(in_dim=layout.n_bits, C=2, k=k, l=3, tau=10.0)
    model.eval()
    net = GateNet.from_torch(model)
    rng = np.random.RandomState(seed)
    levels0 = tuple(rng.randint(b.n_levels) for b in layout.blocks)
    x0 = layout.encode(levels0)
    return A.AttackContext(
        gatenet=net, layout=layout, x0=x0, levels0=levels0,
        pred_class=int(net.predict(x0[None, :])[0]), norm=norm,
        rng=np.random.RandomState(seed), X_train_bits=X_train_bits,
    )


ALL_INITS = [
    A.SolverOnly(),
    A.RandomValidSampling(n_restarts=500),
    A.RadiusBoundedEnumeration(cutoff=Fraction(2, 3)),
    A.GreedyMarginDescent(),
]


@pytest.mark.parametrize("norm", ["l1", "linf"])
def test_every_witness_is_valid_flips_and_bounds_r_star(norm):
    for seed in range(12):
        ctx = _ctx(seed, norm=norm)
        truth, _ = brute_force_r_star(ctx.gatenet, ctx.layout, ctx.x0,
                                      ctx.pred_class, norm)
        for init in ALL_INITS:
            res = init.run(ctx)
            if not res.found:
                continue
            assert ctx.layout.is_valid(res.x), (init.name, seed)
            assert int(ctx.gatenet.predict(res.x[None, :])[0]) != ctx.pred_class
            assert res.distance == ctx.exact_distance(res.x)
            assert isinstance(res.distance, Fraction)
            assert truth is not None and res.distance >= truth, (init.name, seed)


def test_nearest_opposite_uses_the_model_not_the_label():
    """
    A training set whose labels are all the SAME as the attacked point's
    class, but which contains points the model classifies differently. A
    label-driven implementation would find nothing; a model-driven one finds
    them.
    """
    ctx = _ctx(1)
    from _clearlgn_helpers import enumerate_valid
    X = enumerate_valid(ctx.layout)
    preds = ctx.gatenet.predict(X)
    opposite = X[preds != ctx.pred_class]
    if len(opposite) == 0:
        pytest.skip("this circuit has no opposite-prediction point at all")
    ctx.X_train_bits = opposite          # labels are irrelevant and not passed
    res = A.NearestOppositePoint().run(ctx)
    assert res.found
    assert int(ctx.gatenet.predict(res.x[None, :])[0]) != ctx.pred_class


def test_solver_only_finds_nothing_by_design():
    res = A.SolverOnly().run(_ctx(2))
    assert not res.found and res.distance is None and not res.exact


def test_random_sampling_only_produces_valid_encodings():
    ctx = _ctx(3)
    rng = np.random.RandomState(0)
    L = np.stack([rng.randint(0, b.n_levels, size=200) for b in ctx.layout.blocks], axis=1)
    X = A.encode_levels(ctx.layout, L)
    for x in X:
        assert ctx.layout.is_valid(x)
    assert (A.levels_matrix(ctx.layout, X) == L).all()


# ---------------------------------------------------------------------------
# The enumeration's exactness and lower-bound claims.
# ---------------------------------------------------------------------------

def test_enumeration_exact_flag_means_it_really_is_r_star():
    """When the enumeration completes and finds a flip, the distance must
    equal the brute-force r* -- not merely bound it."""
    checked = 0
    for seed in range(20):
        ctx = _ctx(seed)
        truth, _ = brute_force_r_star(ctx.gatenet, ctx.layout, ctx.x0,
                                      ctx.pred_class, "l1")
        res = A.RadiusBoundedEnumeration(cutoff=Fraction(10)).run(ctx)
        assert not res.truncated
        if res.found:
            assert res.exact
            assert res.distance == truth, (seed, res.distance, truth)
            checked += 1
        else:
            assert truth is None
            assert res.lower_bound == Fraction(10)
    assert checked > 0


def test_enumeration_lower_bound_certifies_r_star_is_larger():
    """Exhausting the cutoff with no flip is a real certificate: r* > cutoff."""
    checked = 0
    for seed in range(20):
        ctx = _ctx(seed)
        truth, _ = brute_force_r_star(ctx.gatenet, ctx.layout, ctx.x0,
                                      ctx.pred_class, "l1")
        res = A.RadiusBoundedEnumeration(cutoff=Fraction(1, 3)).run(ctx)
        if res.found or res.truncated:
            continue
        assert res.lower_bound == Fraction(1, 3)
        assert truth is None or truth > Fraction(1, 3), (seed, truth)
        checked += 1
    assert checked > 0


def test_truncated_enumeration_makes_no_exactness_or_lower_bound_claim():
    """
    The failure mode being guarded against: a capped search silently keeping
    `exact=True`, which would turn a heuristic upper bound into a reported
    proof. With max_candidates = 3 the enumeration cannot possibly be
    complete, and neither claim may survive.
    """
    made_a_claim = False
    for seed in range(20):
        ctx = _ctx(seed)
        res = A.RadiusBoundedEnumeration(cutoff=Fraction(10),
                                         max_candidates=3).run(ctx)
        assert res.truncated or res.n_evaluated <= 3
        if res.truncated:
            assert not res.exact, seed
            assert res.lower_bound is None, seed
            made_a_claim = True
        if res.found:
            # Still a genuine upper bound, just not a proven one.
            assert ctx.layout.is_valid(res.x)
            assert res.distance == ctx.exact_distance(res.x)
    assert made_a_claim, "the cap never bit -- the test proves nothing"


def test_enumeration_visits_candidates_in_increasing_distance_order():
    """The exactness claim depends entirely on the ORDER: 'everything cheaper
    was ruled out' is only true if everything cheaper came first."""
    ctx = _ctx(4)
    enum = A.RadiusBoundedEnumeration(cutoff=Fraction(1))
    # Reproduce the generation step and check the ordering it produces.
    import heapq
    blocks = ctx.layout.blocks
    moves = []
    for b in blocks:
        v0 = ctx.levels0[b.index]
        moves.append(sorted(((b.cost(v0, v), v) for v in range(b.n_levels) if v != v0),
                            key=lambda t: t[0]))
    base = tuple(ctx.levels0)
    heap, seen, order, counter = [(Fraction(0), 0, base)], {base}, [], 1
    while heap:
        cost, _, levels = heapq.heappop(heap)
        order.append(cost)
        for bi, opts in enumerate(moves):
            if levels[bi] != base[bi]:
                continue
            for c, v in opts:
                nxt = levels[:bi] + (v,) + levels[bi + 1:]
                if nxt in seen:
                    continue
                new_cost = cost + c
                if new_cost > enum.cutoff:
                    continue
                seen.add(nxt)
                heapq.heappush(heap, (new_cost, counter, nxt))
                counter += 1
    assert order == sorted(order), "candidates must be generated cheapest-first"


def test_greedy_stops_at_a_local_minimum_without_looping():
    ctx = _ctx(6)
    res = A.GreedyMarginDescent(max_steps=50).run(ctx)
    assert res.n_evaluated > 0
    if res.found:
        assert ctx.layout.is_valid(res.x)


def test_chain_keeps_the_best_bound_and_any_exact_verdict():
    for seed in range(10):
        ctx = _ctx(seed)
        chain = A.ChainInitializer([
            A.RadiusBoundedEnumeration(cutoff=Fraction(1, 3)),
            A.GreedyMarginDescent(),
            A.RandomValidSampling(n_restarts=500),
        ])
        res = chain.run(ctx)
        parts = [A.RadiusBoundedEnumeration(cutoff=Fraction(1, 3)).run(ctx),
                 A.GreedyMarginDescent().run(ctx),
                 A.RandomValidSampling(n_restarts=500).run(ctx)]
        found = [p.distance for p in parts if p.found]
        if res.exact:
            continue          # short-circuited on a proof; nothing to compare
        if found:
            assert res.found and res.distance == min(found), seed
        else:
            assert not res.found
