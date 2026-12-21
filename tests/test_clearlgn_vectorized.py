"""
The vectorized reducer must be the scalar one, exactly.

`reduce_network_vectorized` replaces frozensets and per-gate Python with
bitmask table lookups and one numpy step per layer. That is a ~100x speedup
on a rewrite of the most correctness-critical code in the package, so it is
checked field by field against `reduce_network_reference` -- not just on the
answer, but on the frozen bits, every gate verdict, the certified domains,
the contraction structure and the per-layer counts.

The two are compared across random circuits, every budget on the grid, both
norms, and every ablation flag combination, because a vectorized branch that
is only exercised at one budget is not exercised at all.
"""

from fractions import Fraction

import numpy as np
import pytest
import torch

from lgnrob.models.lgn import build_lgn
from lgnrob.verify.clearlgn.freezing import origin_costs
from lgnrob.verify.clearlgn.reduce import (
    reduce_network, reduce_network_reference, reduce_network_vectorized,
    reduced_node_values,
)
from lgnrob.verify.clearlgn.static import static_info
from lgnrob.verify.gatenet import GateNet

from _clearlgn_helpers import enumerate_valid, make_layout


def _family(seed, buckets=(4, 4), cats=(2,), k=8, l=3):
    torch.manual_seed(seed)
    layout, *_ = make_layout(buckets, cats, 0.5)
    model = build_lgn(in_dim=layout.n_bits, C=2, k=k, l=l, tau=10.0)
    model.eval()
    return GateNet.from_torch(model), layout


def _assert_same(ref, vec, ctx=""):
    assert ref.frozen_bits == vec.frozen_bits, f"frozen bits differ {ctx}"
    assert ref.gate_verdict == vec.gate_verdict, (
        f"gate verdicts differ {ctx}: "
        f"{set(ref.gate_verdict.items()) ^ set(vec.gate_verdict.items())}"
    )
    assert ref.domains == vec.domains, f"certified domains differ {ctx}"
    assert ref.n_const_gates == vec.n_const_gates, f"constant count {ctx}"
    assert ref.n_contracted_gates == vec.n_contracted_gates, f"contracted count {ctx}"
    assert ref.n_dead_gates == vec.n_dead_gates, f"dead count {ctx}"
    assert ref.n_l1_pair_exclusions == vec.n_l1_pair_exclusions, (
        f"L1 double-flip exclusions differ {ctx}: "
        f"{ref.n_l1_pair_exclusions} vs {vec.n_l1_pair_exclusions}"
    )
    assert ref.n_same_root_refinements == vec.n_same_root_refinements, (
        f"same-root refinements differ {ctx}")
    assert ref.chain_depth_histogram == vec.chain_depth_histogram, (
        f"chain depths differ {ctx}")
    assert ref.n_chained_inversions == vec.n_chained_inversions, (
        f"chained inversions differ {ctx}")
    for layer_ref, layer_vec in zip(ref.per_layer, vec.per_layer):
        assert layer_ref == layer_vec, f"per-layer counts differ {ctx}"


@pytest.mark.parametrize("norm", ["l1", "linf"])
def test_vectorized_matches_reference_across_budgets(norm):
    for seed in range(25):
        net, layout = _family(seed)
        static = static_info(net, layout, use_cache=False)
        X = enumerate_valid(layout)
        rng = np.random.RandomState(seed)
        origin = origin_costs(layout, X[rng.randint(len(X))])
        for beta in [Fraction(0), Fraction(1, 3), Fraction(1, 2), Fraction(2, 3),
                     Fraction(1), Fraction(4, 3), Fraction(2), float("inf")]:
            ref = reduce_network_reference(net, layout, static, origin, beta, norm)
            vec = reduce_network_vectorized(net, layout, static, origin, beta, norm)
            _assert_same(ref, vec, f"(seed={seed}, beta={beta}, norm={norm})")


@pytest.mark.parametrize("flags", [
    dict(use_freezing=False, use_gate_fixing=False),
    dict(use_freezing=True, use_gate_fixing=False),
    dict(use_freezing=True, use_gate_fixing=True, use_layer1_pair_test=False),
    dict(use_freezing=True, use_gate_fixing=True, use_layer1_pair_test=True),
    dict(same_root_refinement=False),
    dict(same_root_refinement=True),
])
def test_vectorized_matches_reference_under_every_ablation_flag(flags):
    for seed in range(12):
        net, layout = _family(seed)
        static = static_info(net, layout, use_cache=False)
        X = enumerate_valid(layout)
        origin = origin_costs(layout, X[seed % len(X)])
        for beta in (Fraction(1, 3), Fraction(2, 3), Fraction(4, 3)):
            ref = reduce_network_reference(net, layout, static, origin, beta,
                                           "l1", **flags)
            vec = reduce_network_vectorized(net, layout, static, origin, beta,
                                            "l1", **flags)
            _assert_same(ref, vec, f"(seed={seed}, beta={beta}, flags={flags})")


def test_vectorized_reduced_circuit_still_equals_the_original():
    """The property that actually matters, re-run against the fast path: the
    reduced circuit must compute the original on every point within budget."""
    for seed in range(40):
        net, layout = _family(seed)
        static = static_info(net, layout, use_cache=False)
        X = enumerate_valid(layout)
        rng = np.random.RandomState(seed)
        x0 = X[rng.randint(len(X))]
        levels0 = layout.levels_at(x0)
        origin = origin_costs(layout, x0)
        for norm in ("l1", "linf"):
            for beta in (Fraction(1, 3), Fraction(2, 3), Fraction(1)):
                red = reduce_network_vectorized(net, layout, static, origin,
                                                beta, norm, debug=True)
                for x in X:
                    if layout.distance(levels0, layout.levels_at(x), norm) > beta:
                        continue
                    assert (reduced_node_values(net, red, x)
                            == net.node_values(x)).all(), (seed, beta, norm)


def test_multiclass_and_wider_layouts():
    """Different shapes exercise different branches of the layer loop -- a
    layout with no categorical block, and a deeper/wider circuit."""
    for buckets, cats, k, l in [((5, 5, 5), (), 12, 4),
                                ((3,), (2, 2), 6, 2),
                                ((10,), (), 16, 5)]:
        for seed in range(6):
            torch.manual_seed(seed)
            layout, *_ = make_layout(buckets, cats, 0.5)
            model = build_lgn(in_dim=layout.n_bits, C=2, k=k, l=l, tau=10.0).eval()
            net = GateNet.from_torch(model)
            static = static_info(net, layout, use_cache=False)
            origin = origin_costs(layout, layout.encode([1] * len(layout.blocks)))
            for beta in (Fraction(1, 4), Fraction(1, 2), Fraction(1)):
                ref = reduce_network_reference(net, layout, static, origin, beta, "l1")
                vec = reduce_network_vectorized(net, layout, static, origin, beta, "l1")
                _assert_same(ref, vec, f"({buckets}, {cats}, seed={seed}, beta={beta})")


def test_dispatch_falls_back_to_the_reference_when_an_oracle_is_given():
    """An oracle is a per-gate Python callback and cannot be vectorized, so
    supplying one must silently take the scalar path rather than ignore it."""
    from lgnrob.verify.clearlgn.reduce import PairSetOracle

    class DropDoubleFlip(PairSetOracle):
        name = "test_oracle"
        fired = 0

        def exclude(self, ctx, layer, gate_index, node_a, node_b, pairs):
            out = tuple(p for p in pairs if p != (1, 1))
            if out and len(out) < len(pairs):
                DropDoubleFlip.fired += 1
                return out
            return pairs

    net, layout = _family(0)
    static = static_info(net, layout, use_cache=False)
    origin = origin_costs(layout, layout.encode([1, 1, 0]))
    red = reduce_network(net, layout, static, origin, Fraction(1), "l1",
                         oracles=[DropDoubleFlip()])
    assert DropDoubleFlip.fired > 0, "the oracle was never consulted"
    assert red.certificates_by_source["test_oracle"] > 0


def test_vectorized_is_substantially_faster():
    """Not a benchmark, a regression guard: if the 'fast' path stops being
    fast the reason to carry two implementations is gone."""
    import time
    torch.manual_seed(0)
    layout, *_ = make_layout((10,) * 6, (), 0.5)
    model = build_lgn(in_dim=layout.n_bits, C=2, k=256, l=4, tau=10.0).eval()
    net = GateNet.from_torch(model)
    static = static_info(net, layout, use_cache=False)
    origin = origin_costs(layout, layout.encode([4] * 6))
    beta = Fraction(1, 2)

    def best(fn):
        return min(_timed(fn) for _ in range(3))

    def _timed(fn):
        t = time.perf_counter()
        fn(net, layout, static, origin, beta, "l1")
        return time.perf_counter() - t

    ref_s = best(reduce_network_reference)
    vec_s = best(reduce_network_vectorized)
    assert vec_s * 8 < ref_s, (
        f"vectorized reducer is only {ref_s / vec_s:.1f}x faster than the "
        f"reference ({vec_s * 1e3:.1f} ms vs {ref_s * 1e3:.1f} ms)"
    )


# ---------------------------------------------------------------------------
# The skip rule.
# ---------------------------------------------------------------------------

def test_predicted_freeze_fraction_matches_what_freezing_actually_does():
    """The rule is only worth anything if the prediction is exact -- it is the
    same freezing comparison, so it must agree with `freeze` on every budget,
    not merely correlate with it."""
    from lgnrob.verify.clearlgn.freezing import (
        freeze, predicted_freeze_fraction,
    )
    from lgnrob.verify.clearlgn.grid import grid_gap

    for buckets, cats in [((4,), (2,)), ((5, 9), (3,)), ((10, 10, 10), ()),
                          ((3, 4, 6), (2, 2))]:
        layout, *_ = make_layout(buckets, cats, 0.5)
        eta = grid_gap(layout)
        for levels in ([0] * len(layout.blocks), [1] * len(layout.blocks),
                       [b.n_levels - 1 for b in layout.blocks]):
            origin = origin_costs(layout, layout.encode(levels))
            for step in range(0, 30):
                beta = step * eta
                predicted = predicted_freeze_fraction(origin, beta)
                actual = len(freeze(origin, beta).frozen) / layout.n_bits
                assert predicted == actual, (buckets, levels, beta)


def test_skip_rule_fires_exactly_where_freezing_stops_biting():
    """At a budget that freezes nothing the rule must skip; at one that
    freezes most of the input it must not."""
    from lgnrob.verify.clearlgn.loop import ClearLgnConfig, should_reduce

    layout, *_ = make_layout((10,) * 4, (), 0.5)
    origin = origin_costs(layout, layout.encode([4] * 4))
    cfg = ClearLgnConfig(ablation=5, min_freeze_fraction=0.02)

    do_small, frac_small = should_reduce(origin, Fraction(1, 9), cfg)
    do_large, frac_large = should_reduce(origin, Fraction(4), cfg)
    assert do_small and frac_small > 0.5, (frac_small,)
    assert not do_large and frac_large == 0.0, (frac_large,)

    # Rungs 1-4 are diagnostic and must always reduce, whatever the prediction.
    for rung in (1, 2, 3, 4):
        diag = ClearLgnConfig(ablation=rung, min_freeze_fraction=0.02)
        assert should_reduce(origin, Fraction(4), diag)[0]

    # min_freeze_fraction = 0 restores always-reduce at rung 5 too.
    off = ClearLgnConfig(ablation=5, min_freeze_fraction=0.0)
    assert should_reduce(origin, Fraction(4), off)[0]


def test_skip_rule_never_changes_the_answer():
    """The rule decides whether to reduce, never what to return. r* must be
    identical with the rule on and off, including on instances where it
    fires."""
    import gurobipy  # noqa: F401  (skip cleanly if unavailable)
    from lgnrob.verify.clearlgn.loop import ClearLgnConfig, clearlgn_solve

    rng = np.random.RandomState(4)
    fired = 0
    for seed in range(10):
        net, layout = _family(seed, buckets=(4, 4), cats=(2,))
        torch.manual_seed(seed)
        model = build_lgn(in_dim=layout.n_bits, C=2, k=8, l=3, tau=10.0).eval()
        net = GateNet.from_torch(model)
        ns = [type("S", (), dict(name=b.name, start=b.start, width=b.width,
                                 n_buckets=b.n_levels, encoding="thermometer"))()
              for b in layout.blocks if b.kind == "numeric"]
        cs = [type("C", (), dict(name=b.name, start=b.start, length=b.width))()
              for b in layout.blocks if b.kind == "categorical"]
        w = {b.name: float(b.step_cost) for b in layout.blocks if b.kind == "numeric"}
        for _ in range(3):
            levels = [rng.randint(b.n_levels) for b in layout.blocks]
            x0 = layout.encode(levels).astype(np.float64)
            pred = int(net.predict(x0[None, :])[0])
            answers = []
            for mff in (0.0, 0.02):
                cfg = ClearLgnConfig(objective="l1", ablation=5,
                                     trust_exact_initializer=False,
                                     min_freeze_fraction=mff)
                v, rec = clearlgn_solve(model, layout.n_bits, x0, pred, 2,
                                        ns, cs, w, cfg, gatenet=net)
                answers.append((v["status"], v["r_star"]))
                if mff > 0 and rec.reduction_skipped:
                    fired += 1
            assert answers[0] == answers[1], answers
    assert fired > 0, "the skip rule never fired -- the test proves nothing"
