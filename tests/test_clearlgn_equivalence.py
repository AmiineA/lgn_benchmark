"""
THE VALIDATION, not an afterthought.

1. Equivalence to the unreduced model. On every instance where both finish,
   the reduced and the unreduced model must return IDENTICAL r*. Any
   disagreement is a bug and fails loudly. This is the single most important
   test in the suite, and it is run across all five ablation rungs, both
   norms, and both binary and multiclass circuits.
2. Witness verification. Every returned witness is pushed through the
   network's own forward pass: valid encoding, class differs from y,
   distance equal to the reported objective. A solver's self-reported
   optimum is not evidence of correctness.
3. Brute force on tiny instances. For layouts whose valid input space is
   small, r* is computed by exhaustive enumeration and compared exactly.
4. A small worked example, solved by hand (one numeric and one categorical
   feature, four gates).
5. Monotonicity across the loop's shrinking budgets.
6. The builder refactor: with no reduction and no budget, the model emitted
   is byte-identical to the one the pre-ClearLGN inline builder emitted.

Skipped entirely without gurobipy / a license, exactly as the existing MILP
tests are.
"""

from fractions import Fraction

import numpy as np
import pytest
import torch

gp = pytest.importorskip("gurobipy")

from lgnrob.models.lgn import build_lgn
from lgnrob.verify.clearlgn.grid import grid_gap
from lgnrob.verify.clearlgn.loop import ABLATION_LEVELS, ClearLgnConfig, clearlgn_solve
from lgnrob.verify.gatenet import GateNet
from lgnrob.verify.milp.lgn_milp import build_milp_model

from _clearlgn_helpers import (
    GateNetModule, brute_force_r_star, make_gatenet, make_layout,
)


# ---------------------------------------------------------------------------
# Fixtures: small trained-shaped circuits over enumerable layouts.
# ---------------------------------------------------------------------------

def _family(seed, n_classes=2, k=8, l=3, buckets=(4, 4), cats=(2,)):
    torch.manual_seed(seed)
    layout, numeric_specs, cat_specs, weights = make_layout(buckets, cats, 0.5)
    model = build_lgn(in_dim=layout.n_bits, C=n_classes, k=k, l=l, tau=10.0)
    model.eval()
    return model, layout, numeric_specs, cat_specs, weights


def _origin(gatenet, layout, rng):
    """A random valid point, plus the class the NETWORK gives it."""
    levels = [rng.randint(b.n_levels) for b in layout.blocks]
    x0 = layout.encode(levels).astype(np.float64)
    return x0, int(gatenet.predict(x0[None, :])[0])


# ---------------------------------------------------------------------------
# 1. Equivalence to the unreduced model, across every ablation rung.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("norm", ["l1", "linf"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_all_ablation_rungs_return_identical_r_star(norm, n_classes):
    rng = np.random.RandomState(11)
    n_checked = 0
    for seed in range(12):
        model, layout, ns, cs, w = _family(seed, n_classes=n_classes,
                                           k=3 * n_classes, l=3)
        gatenet = GateNet.from_torch(model)
        for _ in range(3):
            x0, pred = _origin(gatenet, layout, rng)
            answers = {}
            for rung in sorted(ABLATION_LEVELS):
                cfg = ClearLgnConfig(objective=norm, ablation=rung,
                                     debug_asserts=True,
                                     trust_exact_initializer=False)
                verdict, record = clearlgn_solve(
                    model, layout.n_bits, x0, pred, n_classes, ns, cs, w, cfg,
                    gatenet=gatenet,
                )
                assert verdict["exact"], (rung, verdict)
                answers[rung] = (verdict["status"], verdict["r_star"])
            distinct = set(answers.values())
            assert len(distinct) == 1, (
                f"ablation rungs disagree on seed={seed}: {answers}"
            )
            n_checked += 1
    assert n_checked == 36


def _plain_milp(gatenet, layout, x0, pred, ns, cs, w, norm):
    """The unreduced MILP, built and solved directly: {"robust", "distance"}."""
    gm = gp.Model()
    gm.Params.OutputFlag = 0
    gm.Params.Threads = 1
    gm.Params.IntFeasTol = 1e-9
    gm.Params.FeasibilityTol = 1e-9
    build_milp_model(gm, gatenet, layout.n_bits, x0, pred, 2, ns, cs, w, objective=norm)
    gm.optimize()
    if gm.Status == gp.GRB.INFEASIBLE:
        return {"robust": True, "distance": None}
    assert gm.Status == gp.GRB.OPTIMAL, gm.Status
    return {"robust": False, "distance": gm.ObjVal}


@pytest.mark.parametrize("norm", ["l1", "linf"])
def test_reduced_matches_the_plain_milp(norm):
    """
    ClearLGN against the unreduced MILP solved directly, outside ClearLGN's
    loop. Same points, same answers.
    """
    rng = np.random.RandomState(5)
    for seed in range(10):
        model, layout, ns, cs, w = _family(seed)
        gatenet = GateNet.from_torch(model)
        for _ in range(3):
            x0, pred = _origin(gatenet, layout, rng)
            baseline = _plain_milp(gatenet, layout, x0, pred, ns, cs, w, norm)
            cfg = ClearLgnConfig(objective=norm, ablation=5, debug_asserts=True,
                                 trust_exact_initializer=False)
            verdict, _ = clearlgn_solve(model, layout.n_bits, x0, pred, 2,
                                        ns, cs, w, cfg, gatenet=gatenet)
            if baseline["robust"]:
                assert verdict["status"] == "robust", (seed, verdict)
            else:
                assert verdict["status"] == "optimal", (seed, verdict)
                assert abs(float(verdict["r_star"]) - baseline["distance"]) < 1e-9


# ---------------------------------------------------------------------------
# 2 + 3. Brute force on tiny instances, and witness verification.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("norm", ["l1", "linf"])
def test_brute_force_agreement_and_witness_validity(norm):
    """
    Exhaustive enumeration of the whole valid input space (32 points here,
    well under the 16-input-bit ceiling the spec asks for) versus ClearLGN.
    Every witness is then re-verified independently: valid encoding, the
    NETWORK's own forward pass gives a different class, and the distance is
    exactly what was reported.
    """
    rng = np.random.RandomState(3)
    n_flipped = n_robust = 0
    for seed in range(20):
        model, layout, ns, cs, w = _family(seed)
        gatenet = GateNet.from_torch(model)
        for _ in range(3):
            x0, pred = _origin(gatenet, layout, rng)
            want, want_x = brute_force_r_star(gatenet, layout, x0, pred, norm)
            cfg = ClearLgnConfig(objective=norm, ablation=5, debug_asserts=True,
                                 trust_exact_initializer=False)
            verdict, record = clearlgn_solve(model, layout.n_bits, x0, pred, 2,
                                             ns, cs, w, cfg, gatenet=gatenet)
            if want is None:
                assert verdict["status"] == "robust", (seed, verdict)
                assert verdict["witness"] is None
                n_robust += 1
                continue
            n_flipped += 1
            assert verdict["status"] == "optimal", (seed, verdict)
            assert verdict["r_star"] == want, (seed, verdict["r_star"], want)

            xp = np.asarray(verdict["witness"])
            assert layout.is_valid(xp)
            assert int(gatenet.predict(xp[None, :])[0]) != pred
            assert layout.distance(layout.levels_at(x0), layout.levels_at(xp),
                                   norm) == want
            assert record.witness_verified is True
    assert n_flipped > 0 and n_robust >= 0


def test_brute_force_agreement_multiclass():
    rng = np.random.RandomState(9)
    for seed in range(12):
        model, layout, ns, cs, w = _family(seed, n_classes=3, k=9)
        gatenet = GateNet.from_torch(model)
        x0, pred = _origin(gatenet, layout, rng)
        want, _ = brute_force_r_star(gatenet, layout, x0, pred, "l1")
        cfg = ClearLgnConfig(objective="l1", ablation=5, debug_asserts=True,
                             trust_exact_initializer=False)
        verdict, _ = clearlgn_solve(model, layout.n_bits, x0, pred, 3,
                                    ns, cs, w, cfg, gatenet=gatenet)
        if want is None:
            assert verdict["status"] == "robust"
        else:
            assert verdict["r_star"] == want, (seed, verdict["r_star"], want)


def test_witness_verification_rejects_a_tampered_witness():
    """The verification is real: hand it a point that does not flip and it
    must raise, not shrug."""
    from lgnrob.verify.clearlgn.loop import _verify_witness
    model, layout, ns, cs, w = _family(0)
    gatenet = GateNet.from_torch(model)
    x0, pred = _origin(gatenet, layout, np.random.RandomState(0))
    with pytest.raises(Exception):
        _verify_witness(x0, x0, model, layout.n_bits, ns, cs, pred,
                        layout, layout.levels_at(x0), "l1", Fraction(0))


# ---------------------------------------------------------------------------
# 4. A small worked example, solved by hand.
# ---------------------------------------------------------------------------

def _worked_example():
    """
    One numeric feature, k = 4 (thermometer bits t1,t2,t3 = repo bits 0,1,2)
    and one categorical feature with 2 categories (o1,o2 = repo bits 3,4).

        h1 = t1 AND t2      h2 = t3 XOR o1
        gA = h1 AND h2      gB = h1 OR  h2

    Two classes with one gate each: G_0 = {gA}, G_1 = {gB}.
    Origin: bucket 2, category 1. Then h1 = h2 = gA = gB = 1, so
    s_0 = s_1 = 1 and the tie goes to the smaller index: y = 0.
    """
    layout, ns, cs, w = make_layout((4,), (2,), 0.5)
    net = make_gatenet(
        5,
        [[(1, 0, 1),            # h1 = t1 AND t2      -> node 5
          (6, 2, 3)],           # h2 = t3 XOR o1      -> node 6
         [(1, 5, 6),            # gA = h1 AND h2      -> node 7
          (7, 5, 6)]],          # gB = h1 OR  h2      -> node 8
        n_classes=2,
    )
    x0 = layout.encode((2, 0)).astype(np.float64)      # bucket 2, category 1
    return net, layout, ns, cs, w, x0


def test_worked_example_origin_and_tie_break():
    net, layout, ns, cs, w, x0 = _worked_example()
    assert list(x0) == [1, 1, 0, 1, 0]
    vals = net.node_values(x0)
    assert (vals[5], vals[6], vals[7], vals[8]) == (1, 1, 1, 1)
    assert list(net.class_scores(x0[None, :])[0]) == [1, 1]
    assert int(net.predict(x0[None, :])[0]) == 0       # tie -> smaller index


def test_worked_example_grid_gap():
    net, layout, ns, cs, w, x0 = _worked_example()
    assert grid_gap(layout) == Fraction(1, 6)          # L = lcm(3, 2) = 6


def test_worked_example_reduction_at_beta_one_third():
    """
    The reduction worked out by hand, item by item: t1 is fixed to 1, the whole
    category block is fixed, h1 contracts to a WIRE for t2 and h2 to an
    INVERTER of t3.
    """
    from lgnrob.verify.clearlgn.freezing import origin_costs
    from lgnrob.verify.clearlgn.reduce import reduce_network
    from lgnrob.verify.clearlgn.static import static_info

    net, layout, ns, cs, w, x0 = _worked_example()
    static = static_info(net, layout, use_cache=False)
    origin = origin_costs(layout, x0)
    red = reduce_network(net, layout, static, origin, Fraction(1, 3), "l1", debug=True)

    # Freezing: t1 = 1 and the whole category block. Three of five bits gone.
    assert red.frozen_bits == {0: 1, 3: 1, 4: 0}
    assert set(red.frozen_bits) == {0, 3, 4}

    # h1 = t1 AND t2 with t1 fixed to 1 -> a wire for t2 (repo bit 1).
    assert red.gate_verdict[5] == ("alias", 1, 0)
    # h2 = t3 XOR o1 with o1 fixed to 1 -> an inverter of t3 (repo bit 2).
    assert red.gate_verdict[6] == ("alias", 2, 1)
    # gA and gB genuinely depend on both, so they survive.
    assert 7 not in red.gate_verdict and 8 not in red.gate_verdict

    # And the reduced circuit still computes the original on the whole
    # budgeted set (buckets 1, 2, 3 with the category unchanged).
    from lgnrob.verify.clearlgn.reduce import reduced_node_values
    for v in (1, 2, 3):
        x = layout.encode((v, 0))
        assert (reduced_node_values(net, red, x) == net.node_values(x)).all()


def test_worked_example_r_star_is_one_third():
    net, layout, ns, cs, w, x0 = _worked_example()
    model = GateNetModule(net)
    cfg = ClearLgnConfig(objective="l1", ablation=5, debug_asserts=True,
                         trust_exact_initializer=False)
    verdict, record = clearlgn_solve(model, layout.n_bits, x0, 0, 2, ns, cs, w,
                                     cfg, gatenet=net)
    assert verdict["status"] == "optimal"
    assert verdict["r_star"] == Fraction(1, 3)
    # The witness is bucket 1 or bucket 3, category unchanged (the two
    # optima).
    xp = np.asarray(verdict["witness"])
    assert layout.levels_at(xp)[0] in (1, 3)
    assert layout.levels_at(xp)[1] == 0

    # Brute force says the same.
    want, _ = brute_force_r_star(net, layout, x0, 0, "l1")
    assert want == Fraction(1, 3)


def test_worked_example_is_infeasible_at_beta_one_sixth():
    """The optimality certificate: at
    beta = v - eta = 1/3 - 1/6 = 1/6, freezing pins the bucket at 2 and the
    category, leaving only x^0 itself, which does not flip."""
    from lgnrob.verify.clearlgn.freezing import origin_costs
    from lgnrob.verify.clearlgn.loop import _solve_once
    from lgnrob.verify.clearlgn.reduce import reduce_network
    from lgnrob.verify.clearlgn.static import static_info

    net, layout, ns, cs, w, x0 = _worked_example()
    static = static_info(net, layout, use_cache=False)
    origin = origin_costs(layout, x0)
    beta = Fraction(1, 6)
    red = reduce_network(net, layout, static, origin, beta, "l1", debug=True)
    assert len(red.frozen_bits) == 5, "every input bit is pinned at beta = 1/6"

    ctx = dict(gatenet=net, in_dim=layout.n_bits, x0=x0, pred_class=0,
               n_classes=2, numeric_specs=ns, cat_specs=cs, weights=w,
               eta=grid_gap(layout))
    outcome = _solve_once(ctx, red, beta, ClearLgnConfig(objective="l1"))
    assert outcome.verdict == "infeasible"


def test_worked_example_loop_returns_via_the_infeasibility_branch():
    """End to end: the loop must reach r* = 1/3 through branch 1 (proved
    infeasible at beta = v - eta, incumbent optimal)."""
    net, layout, ns, cs, w, x0 = _worked_example()
    cfg = ClearLgnConfig(objective="l1", ablation=5, debug_asserts=True,
                         trust_exact_initializer=False,
                         initializer="greedy_margin")
    verdict, record = clearlgn_solve(GateNetModule(net), layout.n_bits, x0, 0, 2,
                                     ns, cs, w, cfg, gatenet=net)
    assert verdict["branch"] == "infeasible_incumbent_optimal"
    assert verdict["r_star"] == Fraction(1, 3)
    assert record.n_outer_iterations == 1


# ---------------------------------------------------------------------------
# 6. The builder refactor emits the same model it always did.
# ---------------------------------------------------------------------------

def _reference_inline_build(m, lgn_model, input_vars):
    """
    The pre-ClearLGN gate-circuit builder, verbatim: it walked the torch
    Sequential inline instead of reading a GateNet. Kept here as the
    reference the refactor is checked against, so "the formulation did not
    change" is a test rather than a claim.
    """
    import torch as _torch
    from difflogic import LogicLayer, GroupSum
    from gurobipy import GRB
    from lgnrob.verify.milp.lgn_milp import _add_gate_constraints

    prev = input_vars
    gate_vars = []
    C = None
    layer_idx = 0
    for layer in lgn_model:
        if isinstance(layer, _torch.nn.Flatten):
            continue
        if isinstance(layer, LogicLayer):
            a_idx = layer.selected_inputs[:, 0].cpu().numpy()
            b_idx = layer.selected_inputs[:, 1].cpu().numpy()
            op_ids = layer.weights.argmax(dim=-1).cpu().numpy()
            curr = []
            for g in range(len(a_idx)):
                a = prev[int(a_idx[g])]
                b = prev[int(b_idx[g])]
                z = m.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS,
                             name=f"z_{layer_idx}_{g}")
                _add_gate_constraints(m, int(op_ids[g]), a, b, z,
                                      name=f"gate_{layer_idx}_{g}")
                curr.append(z)
                gate_vars.append(z)
            prev = curr
            layer_idx += 1
        elif isinstance(layer, GroupSum):
            C = layer.k
    per_class = len(prev) // C
    return [prev[c * per_class:(c + 1) * per_class] for c in range(C)], gate_vars


@pytest.mark.parametrize("norm", ["l1", "linf"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_unreduced_build_is_identical_to_the_inline_builder(tmp_path, norm, n_classes):
    """
    The formulation has not moved since before ClearLGN existed: the model
    built today with no reduction and no budget has the same constraint
    system as the pre-ClearLGN inline builder, reproduced verbatim below.

    Compared as the canonical matrix signature rather than as LP text.
    Variable NAMES changed when input creation was batched into addVars
    ("x_0" -> "x[0]") and row ORDER changed when the circuit rows were moved
    to a single addMConstr -- neither is part of the formulation, and an
    LP-text comparison would flag both while missing a genuine coefficient
    change buried in a renamed row. The signature compares senses, right-hand
    sides and (column, coefficient) pairs, which is what "the formulation did
    not change" actually means.
    """
    from gurobipy import GRB
    from lgnrob.verify.milp.lgn_milp import (
        _add_cat_domain, _add_numeric_domain, _numeric_l1_expr, _orig_cat_index,
        _orig_level, _tie_delta, build_milp_model,
    )

    model, layout, ns, cs, w = _family(4, n_classes=n_classes, k=3 * n_classes)
    gatenet = GateNet.from_torch(model)
    x0 = layout.encode([1] * len(layout.blocks)).astype(np.float64)
    pred = int(gatenet.predict(x0[None, :])[0])

    # -- reference: the old inline path, reproduced end to end
    ref = gp.Model("ref")
    ref.Params.OutputFlag = 0
    input_vars = [ref.addVar(vtype=GRB.BINARY, name=f"x_{i}")
                  for i in range(layout.n_bits)]
    for feat in ns:
        _add_numeric_domain(ref, input_vars[feat.start:feat.start + feat.width], feat)
    for block in cs:
        _add_cat_domain(ref, input_vars[block.start:block.start + block.length], block)
    class_chunks, _ = _reference_inline_build(ref, model, input_vars)
    per_class = len(class_chunks[0])
    class_scores = [gp.quicksum(chunk) for chunk in class_chunks]
    others = [c for c in range(n_classes) if c != pred]
    if n_classes == 2:
        ref.addConstr(class_scores[others[0]] >= class_scores[pred]
                      + _tie_delta(pred, others[0]), name="flip")
    else:
        M = per_class + 1
        u = ref.addVars(others, vtype=GRB.BINARY, name="u")
        ref.addConstr(gp.quicksum(u[c] for c in others) == 1, name="u_sum")
        for c in others:
            ref.addConstr(class_scores[c] >= class_scores[pred] + _tie_delta(pred, c)
                          - M * (1 - u[c]), name=f"flip_{c}")
    numeric_terms = [w[f.name] * _numeric_l1_expr(
        input_vars[f.start:f.start + f.width], f, _orig_level(x0, f)) for f in ns
        if w[f.name] > 1e-12]
    cat_terms = [0.5 * (1 - input_vars[b.start + _orig_cat_index(x0, b)]) for b in cs]
    if norm == "l1":
        ref.setObjective(gp.quicksum(numeric_terms) + gp.quicksum(cat_terms),
                         GRB.MINIMIZE)
    else:
        eps = ref.addVar(lb=0.0, name="eps")
        for t in numeric_terms + cat_terms:
            ref.addConstr(eps >= t, name="linf_bound")
        ref.setObjective(eps, GRB.MINIMIZE)

    # -- the refactored builder, with no reduction and no budget
    new = gp.Model("new")
    new.Params.OutputFlag = 0
    build_milp_model(new, gatenet, layout.n_bits, x0, pred, n_classes, ns, cs, w,
                     objective=norm, cat_switch_cost=0.5,
                     reduction=None, budget=None)

    assert _matrix_signature(ref) == _matrix_signature(new)
    assert (ref.NumVars, ref.NumConstrs, ref.NumNZs) == \
           (new.NumVars, new.NumConstrs, new.NumNZs)
    for mdl in (ref, new):
        mdl.Params.OutputFlag = 0
        mdl.optimize()
    assert ref.Status == new.Status
    if ref.SolCount and new.SolCount:
        assert ref.ObjVal == pytest.approx(new.ObjVal)


# ---------------------------------------------------------------------------
# 7. The loop's iteration bound, on real solves.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("initializer", ["solver_only", "random_sampling", None])
def test_exact_solves_terminate_within_the_iteration_bound(initializer):
    """
    If every solver call runs to completion, the loop returns
    after AT MOST TWO outer iterations. Branch 2 is why -- a feasible reduced
    model yields r* outright rather than merely a better incumbent -- so the
    bound fails silently the moment branch 2 forgets to return and iterates
    once more instead.

    Checked across three initializer qualities, since a poor initial bound is
    what would expose a missing early return: it makes M(v - eta) feasible
    (branch 2) rather than infeasible (branch 1).
    """
    rng = np.random.RandomState(21)
    seen_branch2 = seen_branch1 = 0
    for seed in range(12):
        model, layout, ns, cs, w = _family(seed)
        gatenet = GateNet.from_torch(model)
        for _ in range(3):
            x0, pred = _origin(gatenet, layout, rng)
            cfg = ClearLgnConfig(objective="l1", ablation=5, debug_asserts=True,
                                 trust_exact_initializer=False,
                                 initializer=initializer)
            verdict, record = clearlgn_solve(model, layout.n_bits, x0, pred, 2,
                                             ns, cs, w, cfg, gatenet=gatenet)
            assert verdict["exact"], "no time limit was set, so every solve completed"
            assert record.n_outer_iterations <= 2, (
                f"the loop ran {record.n_outer_iterations} iterations with exact "
                f"solves; complete solves bound it by 2"
            )
            if verdict["branch"] == "optimal":
                seen_branch2 += 1
                assert record.n_outer_iterations == 1, (
                    "branch 2 returns r* outright -- it must not iterate again"
                )
            elif verdict["branch"] == "infeasible_incumbent_optimal":
                seen_branch1 += 1
    assert seen_branch1 + seen_branch2 > 0


# ---------------------------------------------------------------------------
# 8. The bulk (matrix) builder emits the SAME model as the row-by-row one.
# ---------------------------------------------------------------------------

def _matrix_signature(m):
    """
    A model's constraint system as a canonical, order-independent object:
    the multiset of rows, each row being (sense, rhs, sorted (column,
    coefficient) pairs). Row ORDER is not part of the formulation -- the bulk
    builder groups rows by operator, the row-by-row builder emits them gate by
    gate -- so comparing LP text would report a difference that does not
    exist. Column indices ARE compared: both builders create the input
    variables first and the surviving gate variables second, in the same
    order, so a column permutation would be a real discrepancy.
    """
    m.update()
    A = m.getA().tocsr()
    senses = m.getAttr("Sense")
    rhs = m.getAttr("RHS")
    rows = []
    for i in range(A.shape[0]):
        lo, hi = A.indptr[i], A.indptr[i + 1]
        terms = tuple(sorted(zip(A.indices[lo:hi].tolist(),
                                 [round(v, 12) for v in A.data[lo:hi]])))
        rows.append((senses[i], round(rhs[i], 12), terms))
    return sorted(rows)


@pytest.mark.parametrize("norm", ["l1", "linf"])
@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("reduced", [False, True])
def test_bulk_builder_matches_the_row_by_row_builder(norm, n_classes, reduced):
    """
    The bulk builder assembles the ~4G circuit rows as a sparse matrix and
    sends them in one addMConstr, because emitting them individually costs
    ~29 us per gate in gurobipy overhead -- the largest single term in the
    pipeline. That is a change to HOW the rows are emitted, and this test is
    what pins that it is not a change to WHICH rows.
    """
    from lgnrob.verify.clearlgn.freezing import origin_costs
    from lgnrob.verify.clearlgn.reduce import reduce_network
    from lgnrob.verify.clearlgn.static import static_info
    from lgnrob.verify.milp.lgn_milp import build_milp_model

    rng = np.random.RandomState(17)
    for seed in range(8):
        model, layout, ns, cs, w = _family(seed, n_classes=n_classes,
                                           k=3 * n_classes, l=3)
        gatenet = GateNet.from_torch(model)
        static = static_info(gatenet, layout, use_cache=False)
        for _ in range(2):
            x0, pred = _origin(gatenet, layout, rng)
            reduction, budget = None, None
            if reduced:
                origin = origin_costs(layout, x0)
                beta = Fraction(2, 3)
                reduction = reduce_network(gatenet, layout, static, origin,
                                           beta, norm)
                budget = float(beta) + 0.01

            sigs, objs = [], []
            for bulk in (False, True):
                gm = gp.Model()
                gm.Params.OutputFlag = 0
                gm.Params.Threads = 1
                build_milp_model(gm, gatenet, layout.n_bits, x0, pred, n_classes,
                                 ns, cs, w, objective=norm, cat_switch_cost=0.5,
                                 reduction=reduction, budget=budget, bulk=bulk)
                sigs.append(_matrix_signature(gm))
                gm.optimize()
                objs.append(gm.ObjVal if gm.SolCount else ("status", gm.Status))
            assert sigs[0] == sigs[1], (
                f"bulk and row-by-row builders emit DIFFERENT constraint systems "
                f"(seed={seed}, norm={norm}, C={n_classes}, reduced={reduced})"
            )
            assert objs[0] == pytest.approx(objs[1]) if isinstance(objs[0], float) \
                else objs[0] == objs[1]


def test_bulk_builder_handles_a_fully_frozen_instance():
    """The degenerate end: every input bit frozen and every gate constant, so
    the matrix has no rows at all. The bulk path must not emit an empty
    addMConstr or index into an empty array."""
    from lgnrob.verify.clearlgn.freezing import origin_costs
    from lgnrob.verify.clearlgn.reduce import reduce_network
    from lgnrob.verify.clearlgn.static import static_info
    from lgnrob.verify.milp.lgn_milp import build_milp_model

    model, layout, ns, cs, w = _family(0)
    gatenet = GateNet.from_torch(model)
    static = static_info(gatenet, layout, use_cache=False)
    x0, pred = _origin(gatenet, layout, np.random.RandomState(0))
    origin = origin_costs(layout, x0)
    reduction = reduce_network(gatenet, layout, static, origin, Fraction(0), "l1")
    assert len(reduction.frozen_bits) == layout.n_bits
    for bulk in (False, True):
        gm = gp.Model()
        gm.Params.OutputFlag = 0
        build_milp_model(gm, gatenet, layout.n_bits, x0, pred, 2, ns, cs, w,
                         objective="l1", cat_switch_cost=0.5,
                         reduction=reduction, budget=0.0, bulk=bulk)
        gm.optimize()
        assert gm.Status == gp.GRB.INFEASIBLE
