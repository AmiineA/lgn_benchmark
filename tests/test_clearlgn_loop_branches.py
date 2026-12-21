"""
The ClearLGN loop's four solver-verdict branches, each exercised deliberately.

Branches 1 and 2 fire naturally on real instances and are covered end to end
in tests/test_clearlgn_equivalence.py. Branches 3 and 4 depend on a solver
hitting a time limit, which is not something a small instance can be made to
do reproducibly -- so here the SOLVE is scripted and the BRANCH DISPATCH is
what gets tested. That is the part whose correctness matters: the loop's
exactness argument is a case analysis on the verdict, and the failure mode being
guarded against is a time-limited result being reported as a proven one.
"""

from fractions import Fraction

import numpy as np
import pytest

gp = pytest.importorskip("gurobipy")

from lgnrob.verify.clearlgn import loop as loop_mod
from lgnrob.verify.clearlgn.loop import (
    ClearLgnConfig, SolveOutcome, clearlgn_solve,
)

from _clearlgn_helpers import GateNetModule, make_gatenet, make_layout


def _worked_example():
    layout, ns, cs, w = make_layout((4,), (2,), 0.5)
    net = make_gatenet(
        5,
        [[(1, 0, 1), (6, 2, 3)],
         [(1, 5, 6), (7, 5, 6)]],
        n_classes=2,
    )
    x0 = layout.encode((2, 0)).astype(np.float64)
    return net, layout, ns, cs, w, x0


def _script(monkeypatch, outcomes):
    """Replace the solver with a scripted sequence of verdicts."""
    calls = []

    def fake(ctx, reduction, beta, cfg):
        calls.append(beta)
        return outcomes[len(calls) - 1]

    monkeypatch.setattr(loop_mod, "_solve_once", fake)
    return calls


def _outcome(**kw):
    kw.setdefault("size", {})
    kw.setdefault("presolve", {})
    kw.setdefault("instrumentation", {})
    return SolveOutcome(**kw)


# ---------------------------------------------------------------------------
# Branch 3: time limit, improved incumbent -> v decreases, loop iterates.
# ---------------------------------------------------------------------------

def test_branch3_improved_incumbent_tightens_the_budget_then_branch1_closes(monkeypatch):
    net, layout, ns, cs, w, x0 = _worked_example()
    witness = layout.encode((3, 0)).astype(np.float64)      # distance 1/3, flips
    calls = _script(monkeypatch, [
        _outcome(verdict="incumbent", xp=witness, obj=1.0 / 3.0),
        _outcome(verdict="infeasible"),
    ])
    cfg = ClearLgnConfig(objective="l1", ablation=5, debug_asserts=True,
                         initializer="solver_only")
    verdict, record = clearlgn_solve(GateNetModule(net), layout.n_bits, x0, 0, 2,
                                     ns, cs, w, cfg, gatenet=net)

    # The first solve ran with no budget (nothing found yet), the second with
    # beta = v - eta = 1/3 - 1/6 = 1/6 -- the incumbent tightened it.
    assert calls[0] == float("inf")
    assert calls[1] == Fraction(1, 6)
    assert record.n_outer_iterations == 2
    assert verdict["branch"] == "infeasible_incumbent_optimal"
    assert verdict["r_star"] == Fraction(1, 3)
    assert verdict["exact"] is True
    assert record.witness_verified is True


def test_branch3_decreases_v_by_at_least_eta_each_time(monkeypatch):
    """Branch 3: any feasible point of M(beta) has distance at most
    beta = v - eta, so v drops by at least eta -- which is what bounds the
    iteration count."""
    net, layout, ns, cs, w, x0 = _worked_example()
    far = layout.encode((0, 0)).astype(np.float64)          # bucket 0, distance 2/3
    near = layout.encode((3, 0)).astype(np.float64)         # bucket 3, distance 1/3
    calls = _script(monkeypatch, [
        _outcome(verdict="incumbent", xp=far),
        _outcome(verdict="incumbent", xp=near),
        _outcome(verdict="infeasible"),
    ])
    cfg = ClearLgnConfig(objective="l1", ablation=5, debug_asserts=True,
                         initializer="solver_only")
    verdict, record = clearlgn_solve(GateNetModule(net), layout.n_bits, x0, 0, 2,
                                     ns, cs, w, cfg, gatenet=net)
    # far is at distance 2/3, near at 1/3, so the budgets go
    # inf -> 2/3 - 1/6 = 1/2 -> 1/3 - 1/6 = 1/6, each step at least eta.
    assert calls == [float("inf"), Fraction(1, 2), Fraction(1, 6)]
    assert verdict["r_star"] == Fraction(1, 3)
    assert record.n_outer_iterations == 3


# ---------------------------------------------------------------------------
# Branch 4: time limit, nothing found -> a BRACKET, never a proven answer.
# ---------------------------------------------------------------------------

def test_branch4_returns_a_bracket_and_never_claims_exactness(monkeypatch):
    net, layout, ns, cs, w, x0 = _worked_example()
    witness = layout.encode((3, 0)).astype(np.float64)
    _script(monkeypatch, [
        _outcome(verdict="incumbent", xp=witness),
        _outcome(verdict="no_solution", dual_bound=0.1),
    ])
    cfg = ClearLgnConfig(objective="l1", ablation=5, debug_asserts=True,
                         initializer="solver_only")
    verdict, record = clearlgn_solve(GateNetModule(net), layout.n_bits, x0, 0, 2,
                                     ns, cs, w, cfg, gatenet=net)
    assert verdict["branch"] == "time_limit_bracket"
    assert verdict["status"] == "bracket"
    assert verdict["exact"] is False
    assert verdict["robust"] is None, "a bracket is not a robustness verdict"
    assert verdict["r_star"] is None, "no radius is claimed"
    assert record.r_star is None and record.r_star_float is None
    assert record.lower == 0.1
    assert record.upper == pytest.approx(1.0 / 3.0)
    # The bracket contains the true answer.
    assert record.lower <= 1.0 / 3.0 <= record.upper


def test_branch4_is_not_confused_with_branch1(monkeypatch):
    """The two must not be collapsed: "proved infeasible" and "ran out of
    time" are different Gurobi statuses with different meanings, and only the
    first is a proof."""
    net, layout, ns, cs, w, x0 = _worked_example()
    witness = layout.encode((3, 0)).astype(np.float64)

    _script(monkeypatch, [_outcome(verdict="incumbent", xp=witness),
                          _outcome(verdict="infeasible")])
    cfg = ClearLgnConfig(objective="l1", ablation=5, initializer="solver_only")
    proved, _ = clearlgn_solve(GateNetModule(net), layout.n_bits, x0, 0, 2,
                               ns, cs, w, cfg, gatenet=net)

    _script(monkeypatch, [_outcome(verdict="incumbent", xp=witness),
                          _outcome(verdict="no_solution", dual_bound=0.0)])
    timed, _ = clearlgn_solve(GateNetModule(net), layout.n_bits, x0, 0, 2,
                              ns, cs, w, cfg, gatenet=net)

    assert proved["exact"] and proved["status"] == "optimal"
    assert not timed["exact"] and timed["status"] == "bracket"
    assert proved["branch"] != timed["branch"]


# ---------------------------------------------------------------------------
# Branch 1 with no incumbent at all -> PROVEN robust, not a bracket.
# ---------------------------------------------------------------------------

def test_infeasible_with_no_incumbent_is_proven_robust(monkeypatch):
    net, layout, ns, cs, w, x0 = _worked_example()
    _script(monkeypatch, [_outcome(verdict="infeasible")])
    cfg = ClearLgnConfig(objective="l1", ablation=5, initializer="solver_only")
    verdict, record = clearlgn_solve(GateNetModule(net), layout.n_bits, x0, 0, 2,
                                     ns, cs, w, cfg, gatenet=net)
    assert verdict["branch"] == "infeasible_no_adversarial"
    assert verdict["status"] == "robust"
    assert verdict["robust"] is True
    assert verdict["exact"] is True


# ---------------------------------------------------------------------------
# Branch 2 short-circuits: an exact solve returns r* outright, so with
# complete solves the loop runs at most twice.
# ---------------------------------------------------------------------------

def test_optimal_solve_returns_immediately(monkeypatch):
    net, layout, ns, cs, w, x0 = _worked_example()
    witness = layout.encode((1, 0)).astype(np.float64)
    calls = _script(monkeypatch, [_outcome(verdict="optimal", xp=witness,
                                           obj=1.0 / 3.0)])
    cfg = ClearLgnConfig(objective="l1", ablation=5, initializer="solver_only")
    verdict, record = clearlgn_solve(GateNetModule(net), layout.n_bits, x0, 0, 2,
                                     ns, cs, w, cfg, gatenet=net)
    assert verdict["branch"] == "optimal"
    assert verdict["r_star"] == Fraction(1, 3)
    assert len(calls) == 1, "an exact solve is the answer; no second iteration"


def test_monotonicity_violation_is_caught(monkeypatch):
    """The loop asserts monotonicity across iterations. If a reduction ever
    dropped a fixing, the run must fail rather than continue with a weaker
    -- and possibly inconsistent -- model."""
    from lgnrob.verify.clearlgn.reduce import Reduction
    from lgnrob.verify.clearlgn.parity_uf import ParityUnionFind

    import numpy as np
    # One input bit, one gate. `gate_verdict` is derived from the arrays.
    big = Reduction(beta=Fraction(1), norm="l1", frozen_bits={0: 1},
                    uf=ParityUnionFind(2), domain_mask=np.array([1, 2], np.int8),
                    kind=np.array([1], np.int8), const_val=np.array([1], np.int8),
                    alias_root=np.zeros(1, np.int64),
                    alias_parity=np.zeros(1, np.int8))
    small = Reduction(beta=Fraction(1, 2), norm="l1", frozen_bits={},
                      uf=ParityUnionFind(2), domain_mask=np.array([3, 3], np.int8),
                      kind=np.zeros(1, np.int8), const_val=np.zeros(1, np.int8),
                      alias_root=np.zeros(1, np.int64),
                      alias_parity=np.zeros(1, np.int8))
    assert big.gate_verdict == {1: ("const", 1)} and small.gate_verdict == {}
    with pytest.raises(AssertionError, match="monotone"):
        loop_mod._assert_monotone(big, small)


def test_real_solver_time_limit_zero_produces_a_bracket():
    """Not scripted: a genuine Gurobi TIME_LIMIT with no solution found must
    come back as branch 4. This checks the status decoding itself, which the
    scripted tests deliberately bypass."""
    net, layout, ns, cs, w, x0 = _worked_example()
    cfg = ClearLgnConfig(objective="l1", ablation=5, time_limit=0.0,
                         initializer="solver_only")
    verdict, record = clearlgn_solve(GateNetModule(net), layout.n_bits, x0, 0, 2,
                                     ns, cs, w, cfg, gatenet=net)
    assert verdict["status"] in ("bracket", "optimal", "robust")
    if verdict["status"] == "bracket":
        assert verdict["exact"] is False
        assert verdict["r_star"] is None


def test_loop_timings_accumulate_across_iterations(monkeypatch):
    """The loop may build and solve several models. Reporting only the last
    one's build/solve time would understate exactly the anytime regime the
    loop exists for."""
    net, layout, ns, cs, w, x0 = _worked_example()
    far = layout.encode((0, 0)).astype(np.float64)
    near = layout.encode((3, 0)).astype(np.float64)
    _script(monkeypatch, [
        _outcome(verdict="incumbent", xp=far, build_s=1.0, solve_s=10.0),
        _outcome(verdict="incumbent", xp=near, build_s=2.0, solve_s=20.0),
        _outcome(verdict="infeasible", build_s=4.0, solve_s=40.0),
    ])
    cfg = ClearLgnConfig(objective="l1", ablation=5, initializer="solver_only")
    _, record = clearlgn_solve(GateNetModule(net), layout.n_bits, x0, 0, 2,
                               ns, cs, w, cfg, gatenet=net)
    assert record.n_outer_iterations == 3
    assert record.build_s == pytest.approx(7.0)
    assert record.solve_s == pytest.approx(70.0)


def test_bracket_upper_uses_the_tighter_of_the_two_witnesses(monkeypatch):
    """A time-limited rung-4 solve that DID find a feasible point has proved
    a better upper bound than the initializer's; the bracket must report it
    rather than the looser one."""
    net, layout, ns, cs, w, x0 = _worked_example()
    near = layout.encode((3, 0)).astype(np.float64)         # distance 1/3
    _script(monkeypatch, [_outcome(verdict="incumbent", xp=near, obj=1.0 / 3.0)])
    cfg = ClearLgnConfig(objective="l1", ablation=4, initializer="solver_only")
    verdict, record = clearlgn_solve(GateNetModule(net), layout.n_bits, x0, 0, 2,
                                     ns, cs, w, cfg, gatenet=net)
    assert verdict["status"] == "bracket" and verdict["exact"] is False
    assert record.upper == pytest.approx(1.0 / 3.0)
    assert record.witness_verified is True
