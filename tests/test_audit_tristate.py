"""
Regression test for the audit tri-state fix: a forced timeout must be
recorded as "timeout", never conflated with "sat" (the LGN-side bug this
fixes: single_query_at_budget_lgn used to reuse the search's optimistic
z3.unknown -> "may exist" convention, reporting an inconclusive timeout as a
completed SAT) or with "unsat" (which would trigger audit.py's loud
"encoding inconsistency" warning for what is actually just a slow query).
"""

import warnings

from lgn_benchmark.robustness.audit import run_audit_queries


def test_forced_timeout_recorded_as_timeout_not_sat_or_unsat():
    def always_times_out(test_index, budget):
        return "timeout", None, 0.001

    shared_budgets = {0: 1.0, 1: 0.5}
    query_fns = {"fake_model": always_times_out}
    results = run_audit_queries(shared_budgets, query_fns)
    for r in results["fake_model"]:
        assert r["audit_result"] == "timeout"


def test_unsat_triggers_a_warning_sat_and_timeout_do_not():
    def always_unsat(test_index, budget):
        return "unsat", None, 0.001

    def always_sat(test_index, budget):
        return "sat", None, 0.001

    def always_timeout(test_index, budget):
        return "timeout", None, 0.001

    shared_budgets = {0: 1.0}

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run_audit_queries(shared_budgets, {"m": always_unsat})
        assert len(w) == 1

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run_audit_queries(shared_budgets, {"m": always_sat})
        assert len(w) == 0

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run_audit_queries(shared_budgets, {"m": always_timeout})
        assert len(w) == 0
