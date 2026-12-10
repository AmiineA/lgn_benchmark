"""
The distance metric must agree with lgn_benchmark's, numerically, on real
points.

`common/distance.py` restates lgn_benchmark's metric over a flattened bit
layout. "Restates" is a claim, so it is checked: these tests build the ACTUAL
Gurobi objective `robustness/milp_lgn.py` builds -- using that module's own
`_numeric_l1_expr`, `_orig_level`, `_orig_cat_index` and `_add_numeric_domain`
-- fix the input variables to a chosen adversarial point, and compare Gurobi's
objective value against `common.distance.distance`.

That is the strongest available check: it exercises milp_lgn's own expression
builders rather than a paraphrase of them, so if either side is edited later
the test fails rather than the benchmark quietly becoming inhomogeneous.
"""

import math

import numpy as np
import pytest

from conftest import ALL_DATASETS, FAST_DATASETS

from common import encoding as enc
from common.distance import (
    DEFAULT_CATEGORICAL_MISMATCH_COST, assert_unique_in_bracket, block_costs,
    distance, min_grid_gap, reachable_levels_linf, snap_to_grid, tick_denominator,
)

from conftest import gurobi_unusable_reason  # noqa: E402

# Importing gurobipy is not enough -- the node-locked licence can be present
# and unusable (see conftest.gurobi_unusable_reason). These tests compare
# against milp_lgn's ACTUAL Gurobi objective, so there is no substitute
# solver: HiGHS cannot evaluate a gurobipy LinExpr. When the licence is
# unusable they skip, loudly, rather than fail as if the metric were wrong.
# Scoped to the two tests that genuinely call Gurobi, NOT to the module: the
# grid, weight and aggregation checks below are pure Python, and skipping them
# too would quietly disable ~35 working assertions while the summary still
# said everything was fine.
_GUROBI_REASON = gurobi_unusable_reason()
needs_gurobi = pytest.mark.skipif(
    _GUROBI_REASON is not None,
    reason=f"metric-agreement check needs a working Gurobi: {_GUROBI_REASON}")

gp = pytest.importorskip("gurobipy")
from gurobipy import GRB  # noqa: E402

from lgnrob.config_lgn import CATEGORICAL_SWITCH_COST  # noqa: E402
from lgn_benchmark.robustness import milp_lgn  # noqa: E402
from lgnrob.verify.lgn_circuit import (  # noqa: E402
    compute_feature_weights_lgn, lgn_layout)
from lgnrob.verify.sat.l1 import (  # noqa: E402
    tick_denominator as lgn_tick_denominator)


def _lgn_objective(dataset, seed, encoding_size, x0_bits, xp_bits, objective):
    """The objective value robustness/milp_lgn.py would report for `xp_bits`,
    built with milp_lgn's own helpers and evaluated by Gurobi."""
    numeric_specs, cat_specs = lgn_layout(
        dataset, numeric_encoding="thermometer", seed=seed,
        encoding_size=encoding_size)
    weights = compute_feature_weights_lgn(numeric_specs)
    dim = len(x0_bits)

    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.Threads = 1
    # The same tolerances MilpSearch.search sets. They matter here: the Linf
    # objective is `min eps s.t. eps >= term_f`, and at Gurobi's default
    # FeasibilityTol of 1e-6 the returned eps sits a few times 1e-9 below the
    # true max. That is solver slack, not a metric disagreement -- but the
    # point of this test is to compare against what milp_lgn ACTUALLY reports,
    # so it must run with milp_lgn's actual configuration.
    m.Params.IntFeasTol = 1e-9
    m.Params.FeasibilityTol = 1e-9
    # Pin every input variable to the candidate point: the model then has a
    # single feasible solution and its objective value IS the distance
    # milp_lgn's objective assigns to that point.
    xs = [m.addVar(vtype=GRB.BINARY, lb=float(xp_bits[i]), ub=float(xp_bits[i]),
                   name=f"x_{i}") for i in range(dim)]
    for feat in numeric_specs:
        milp_lgn._add_numeric_domain(m, xs[feat.start:feat.start + feat.width], feat)
    for block in cat_specs:
        milp_lgn._add_cat_domain(m, xs[block.start:block.start + block.length], block)

    numeric_terms, cat_terms = [], []
    for feat in numeric_specs:
        w = weights[feat.name]
        if w <= 1e-12:
            continue
        bits = xs[feat.start:feat.start + feat.width]
        orig_level = milp_lgn._orig_level(np.asarray(x0_bits, dtype=np.float64), feat)
        numeric_terms.append(w * milp_lgn._numeric_l1_expr(bits, feat, orig_level))
    for block in cat_specs:
        bits = xs[block.start:block.start + block.length]
        c0 = milp_lgn._orig_cat_index(np.asarray(x0_bits, dtype=np.float64), block)
        cat_terms.append(CATEGORICAL_SWITCH_COST * (1 - bits[c0]))

    if objective == "l1":
        m.setObjective(gp.quicksum(numeric_terms) + gp.quicksum(cat_terms), GRB.MINIMIZE)
    else:
        eps = m.addVar(lb=0.0, name="eps")
        for t in numeric_terms + cat_terms:
            m.addConstr(eps >= t)
        m.setObjective(eps, GRB.MINIMIZE)

    m.optimize()
    assert m.Status == GRB.OPTIMAL, f"pinned model was not optimal: status {m.Status}"
    return float(m.ObjVal)


def _random_valid_point(specs, rng):
    return np.array([rng.integers(0, s.n_buckets) for s in specs], dtype=np.int64)


@needs_gurobi
@pytest.mark.parametrize("dataset", ALL_DATASETS)
@pytest.mark.parametrize("objective,norm", [("l1", "L1"), ("linf", "Linf")])
def test_metric_agrees_with_lgn_milp_objective(dataset, seed, encoding_size,
                                               objective, norm):
    specs = enc.layout(dataset, seed, encoding_size)
    rng = np.random.default_rng(12345)
    for _ in range(12):
        x0_levels = _random_valid_point(specs, rng)
        xp_levels = _random_valid_point(specs, rng)
        x0_bits = enc.encode(x0_levels, specs)
        xp_bits = enc.encode(xp_levels, specs)

        mine = distance(x0_levels, xp_levels, specs, norm,
                        DEFAULT_CATEGORICAL_MISMATCH_COST)
        theirs = _lgn_objective(dataset, seed, encoding_size, x0_bits, xp_bits, objective)
        # L1 is a plain linear expression and matches bit-exactly. Linf is
        # `min eps s.t. eps >= term_f`, so it retains a few ulps of LP slack
        # even at FeasibilityTol=1e-9 -- far below the 1e-6 the harness
        # validates witnesses at.
        tol = 1e-9 if norm == "L1" else 1e-7
        assert mine == pytest.approx(theirs, abs=tol), (
            f"{dataset}/{norm}: common/distance.py says {mine}, "
            f"milp_lgn's objective says {theirs}")


@needs_gurobi
@pytest.mark.parametrize("dataset", FAST_DATASETS)
def test_metric_agrees_on_real_test_points(dataset, seed, encoding_size):
    """Same check, but with x0 drawn from the actual test split rather than
    synthesised -- so the original bucket indices are whatever the data really
    contains, including any degenerate all-zeros or all-ones blocks."""
    from common.datasets import load_test_split
    X, _, _ = load_test_split(dataset, seed, encoding_size)
    specs = enc.layout(dataset, seed, encoding_size)
    rng = np.random.default_rng(7)
    for idx in rng.choice(len(X), size=min(6, len(X)), replace=False):
        x0_bits = np.asarray(X[idx], dtype=np.int8)
        x0_levels = enc.decode(x0_bits, specs)
        xp_levels = _random_valid_point(specs, rng)
        xp_bits = enc.encode(xp_levels, specs)
        for objective, norm in (("l1", "L1"), ("linf", "Linf")):
            mine = distance(x0_levels, xp_levels, specs, norm)
            theirs = _lgn_objective(dataset, seed, encoding_size, x0_bits, xp_bits, objective)
            assert mine == pytest.approx(theirs, abs=1e-9 if norm == "L1" else 1e-7)


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_weights_are_one_over_span(dataset, seed, encoding_size):
    specs = enc.layout(dataset, seed, encoding_size)
    for s in specs:
        if s.kind == "numeric" and s.n_buckets > 1:
            assert s.weight == pytest.approx(1.0 / (s.n_buckets - 1))
            # A full traversal of any single numeric feature costs exactly 1.0.
            x0 = np.zeros(len(specs), dtype=np.int64)
            xp = x0.copy()
            xp[specs.index(s)] = s.n_buckets - 1
            assert distance(x0, xp, specs, "Linf") == pytest.approx(1.0)


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_categorical_switch_costs_exactly_the_configured_amount(dataset, seed,
                                                                encoding_size):
    specs = enc.layout(dataset, seed, encoding_size)
    cats = [s for s in specs if s.kind == "categorical" and s.n_buckets > 1]
    if not cats:
        pytest.skip(f"{dataset} has no categorical blocks")
    x0 = np.zeros(len(specs), dtype=np.int64)
    xp = x0.copy()
    xp[specs.index(cats[0])] = 1
    assert distance(x0, xp, specs, "L1") == pytest.approx(CATEGORICAL_SWITCH_COST)
    assert distance(x0, xp, specs, "Linf") == pytest.approx(CATEGORICAL_SWITCH_COST)
    # Any OTHER category costs the same fixed amount, not a graded one.
    if cats[0].n_buckets > 2:
        xp[specs.index(cats[0])] = cats[0].n_buckets - 1
        assert distance(x0, xp, specs, "L1") == pytest.approx(CATEGORICAL_SWITCH_COST)


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_l1_is_sum_and_linf_is_max(dataset, seed, encoding_size):
    specs = enc.layout(dataset, seed, encoding_size)
    rng = np.random.default_rng(3)
    for _ in range(20):
        x0 = _random_valid_point(specs, rng)
        xp = _random_valid_point(specs, rng)
        costs = block_costs(x0, xp, specs)
        assert distance(x0, xp, specs, "L1") == pytest.approx(costs.sum())
        assert distance(x0, xp, specs, "Linf") == pytest.approx(costs.max())
        assert distance(x0, xp, specs, "Linf") <= distance(x0, xp, specs, "L1") + 1e-12


# ---------------------------------------------------------------------------
# The achievable grid (D3 / B-6 depend on it)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_tick_denominator_matches_lgn_benchmark(dataset, seed, encoding_size):
    numeric_specs, _ = lgn_layout(dataset, numeric_encoding="thermometer",
                                  seed=seed, encoding_size=encoding_size)
    specs = enc.layout(dataset, seed, encoding_size)
    assert tick_denominator(specs) == lgn_tick_denominator(numeric_specs)


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_every_achievable_l1_distance_is_an_integer_number_of_ticks(
        dataset, seed, encoding_size):
    specs = enc.layout(dataset, seed, encoding_size)
    L = tick_denominator(specs)
    rng = np.random.default_rng(11)
    for _ in range(60):
        x0 = _random_valid_point(specs, rng)
        xp = _random_valid_point(specs, rng)
        d = distance(x0, xp, specs, "L1")
        ticks = d * L
        assert abs(ticks - round(ticks)) < 1e-9, (
            f"{dataset}: L1 distance {d} is not an integer number of 1/{L} ticks, "
            f"so the tick reformulation the MACE/abcrown bisections rely on is unsound")


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_reachable_linf_levels_are_exactly_the_achievable_set(dataset, seed,
                                                              encoding_size):
    """Under max-aggregation the reachable total set is the union across
    blocks. Verified by brute force over every single-block move, which is
    where every Linf total comes from."""
    specs = enc.layout(dataset, seed, encoding_size)
    rng = np.random.default_rng(5)
    x0 = _random_valid_point(specs, rng)
    claimed = set(np.round(reachable_levels_linf(x0, specs), 12))

    brute = {0.0}
    for i, s in enumerate(specs):
        for level in range(s.n_buckets):
            xp = x0.copy()
            xp[i] = level
            brute.add(round(distance(x0, xp, specs, "Linf"), 12))
    assert claimed == brute

    # And every multi-block move's total is already a member of that set.
    for _ in range(50):
        xp = _random_valid_point(specs, rng)
        assert round(distance(x0, xp, specs, "Linf"), 12) in claimed


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_min_grid_gap_is_a_valid_lower_bound(dataset, seed, encoding_size):
    specs = enc.layout(dataset, seed, encoding_size)
    rng = np.random.default_rng(9)
    x0 = _random_valid_point(specs, rng)

    gap_inf = min_grid_gap(x0, specs, "Linf")
    levels = reachable_levels_linf(x0, specs)
    assert gap_inf > 0
    assert gap_inf == pytest.approx(float(np.min(np.diff(levels))))

    gap_l1 = min_grid_gap(x0, specs, "L1")
    assert gap_l1 == pytest.approx(1.0 / tick_denominator(specs))
    # Every observed pair of distinct L1 distances must be at least gap apart.
    seen = sorted({round(distance(x0, _random_valid_point(specs, rng), specs, "L1"), 12)
                   for _ in range(200)})
    for a, b in zip(seen, seen[1:]):
        assert b - a >= gap_l1 - 1e-12


@pytest.mark.parametrize("dataset", FAST_DATASETS)
@pytest.mark.parametrize("norm", ["L1", "Linf"])
def test_snap_and_bracket_certificate(dataset, seed, encoding_size, norm):
    """This is the D3 machinery: bisect below the grid gap, snap, and the
    bracket provably contains exactly one achievable value."""
    specs = enc.layout(dataset, seed, encoding_size)
    rng = np.random.default_rng(21)
    x0 = _random_valid_point(specs, rng)
    xp = _random_valid_point(specs, rng)
    true_d = distance(x0, xp, specs, norm)
    gap = min_grid_gap(x0, specs, norm)

    # A bracket narrower than the gap, straddling the true value.
    lo, hi = true_d - gap / 4, true_d + gap / 4
    assert assert_unique_in_bracket(lo, hi, x0, specs, norm) == pytest.approx(true_d)
    assert snap_to_grid(true_d + gap / 8, x0, specs, norm) == pytest.approx(true_d)

    # A bracket WIDER than the gap must refuse to certify, so an
    # under-converged bisection can never be reported as exact.
    if norm == "L1":
        with pytest.raises(ValueError, match="not 1"):
            assert_unique_in_bracket(true_d - 2 * gap, true_d + 2 * gap, x0, specs, norm)


def test_denominator_of_rejects_unrepresentable_costs():
    from common.distance import _denominator_of
    assert _denominator_of(0.5) == 2
    assert _denominator_of(0.25) == 4
    with pytest.raises(ValueError):
        _denominator_of(math.pi)
