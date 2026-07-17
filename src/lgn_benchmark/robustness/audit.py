"""
Cross-model "auditability" comparison: at a shared, fixed budget (large
enough that EVERY compared model has some counterexample at that sample),
how long does a single query take per model? This isolates raw per-query
solver cost from each model's own search-convergence overhead, which is
what Timer 1 (search_time_s) already measures per model on its own.

Two-pass process, run once per dataset across whichever models were already
attacked (trees, LGN, or both -- homogeneous by construction since Variant
A/B mean the same quantity on both sides, see robustness/variant_a.py,
robustness/variant_b.py):

  1. Each model's normal compute_rob_* pass (already run by the CLIs) gives
     every sample's own epsilon (Variant A: "upper_sound") or k (Variant B:
     "k"), plus its own search_time_s.
  2. compute_shared_budgets: for every test_index attacked by EVERY compared
     model, budget_shared = max over models of that model's own WITNESSED
     value for that sample -- guarantees a counterexample exists for every
     model at that budget (SAT(budget) is monotone in budget on both sides).
  3. run_audit_queries: one single_query_at_budget/single_query_at_k call
     per model per shared sample, timed, TRI-STATE ("sat"|"unsat"|"timeout").
     A conclusive "unsat" at the shared budget is a loud, logged anomaly:
     by construction the budget is >= every compared model's own witnessed
     distance, so an "unsat" there means either this model's own value was
     wrong or the encodings disagree on the budget's meaning -- both are
     encoding bugs, not just under-convergence.
  4. merge_audit_into_per_sample: splices audit_budget/audit_result/
     audit_query_time_s into each model's existing per-sample dict (matched
     by test_index).

Only binary (2-class) datasets are wired here (adult/diabetes/wdbc for
Variant A, any dataset for Variant B) -- compas's 3-class L0 pairwise
decomposition would need a shared "which other class" choice per sample in
addition to a shared budget, which none of the currently-trained checkpoints
need (compas has no LGN checkpoint yet), so that generalization is deferred
until it's actually needed.
"""

import warnings


# ---------------------------------------------------------------------------
# Generic shared-budget / query-orchestration helpers
# ---------------------------------------------------------------------------

def compute_shared_budgets(own_values_by_model):
    """
    own_values_by_model: dict[model_name] -> dict[test_index] -> own
    WITNESSED value (float epsilon for Variant A's upper_sound, int k for
    Variant B), restricted to samples actually witnessed for that model (an
    un-witnessed/censored sample has no reliable own value to take a max
    over).

    Returns dict[test_index] -> shared_budget, restricted to the
    INTERSECTION of test indices present in every model's dict.
    """
    names = list(own_values_by_model.keys())
    if not names:
        return {}
    common = set(own_values_by_model[names[0]].keys())
    for name in names[1:]:
        common &= set(own_values_by_model[name].keys())
    return {idx: max(own_values_by_model[name][idx] for name in names) for idx in common}


def run_audit_queries(shared_budgets, query_fns):
    """
    query_fns: dict[model_name] -> callable(test_index, budget) ->
    ("sat"|"unsat"|"timeout", xp_or_None, elapsed_s).

    Returns dict[model_name] -> list[{"test_index", "audit_budget",
    "audit_result", "audit_query_time_s"}], one entry per shared sample.

    Logs a loud warning (and prints, for CLI visibility) whenever a query
    comes back "unsat": by construction budget_shared is >= every compared
    model's own witnessed distance for this sample, so a conclusive UNSAT
    there is inconsistent with the model's own compute_rob_* result --
    almost certainly an encoding bug, not just solver under-convergence
    (which would show up as "timeout", not "unsat").
    """
    results = {name: [] for name in query_fns}
    for idx, budget in shared_budgets.items():
        for name, qfn in query_fns.items():
            result, _xp, elapsed = qfn(idx, budget)
            if result == "unsat":
                msg = (
                    f"audit query for model={name!r} test_index={idx} at "
                    f"shared budget={budget} returned UNSAT -- by construction "
                    f"this budget is >= {name!r}'s own witnessed distance for "
                    f"this sample, so this is an encoding inconsistency, not "
                    f"expected under-convergence"
                )
                warnings.warn(msg)
                print(f"WARNING: {msg}")
            results[name].append({
                "test_index": int(idx),
                "audit_budget": budget,
                "audit_result": result,
                "audit_query_time_s": elapsed,
            })
    return results


def merge_audit_into_per_sample(per_sample, audit_results_for_model):
    """Splices audit_budget/audit_result/audit_query_time_s into an existing
    per_sample list (as returned by compute_rob_inf/compute_rob_l0/their LGN
    counterparts), matched by test_index. Samples with no corresponding
    audit entry (not in the shared-budget intersection) are left untouched."""
    audit_by_idx = {r["test_index"]: r for r in audit_results_for_model}
    for s in per_sample:
        a = audit_by_idx.get(s["test_index"])
        if a is not None:
            s["audit_budget"] = a["audit_budget"]
            s["audit_result"] = a["audit_result"]
            s["audit_query_time_s"] = a["audit_query_time_s"]
    return per_sample


# ---------------------------------------------------------------------------
# Query-fn builders -- Variant A (binary datasets only: adult/diabetes/wdbc)
# ---------------------------------------------------------------------------

def build_query_fn_variant_a_tree(verifier_cache, predict_fn, X_test_bucket, preds,
                                   numeric_features, cat_blocks, weights, timeout_s=5.0):
    """Returns callable(test_index, budget) -> tri-state for a tree model's
    Variant A search, reusing an already-built verifier_cache (see
    robustness.tree_verifier.build_verifier_cache)."""
    from lgn_benchmark.robustness.variant_a import single_query_at_budget

    def query_fn(test_index, budget):
        pred_i = int(preds[test_index])
        return single_query_at_budget(
            verifier_cache[pred_i], predict_fn, X_test_bucket[test_index], pred_i,
            numeric_features, cat_blocks, weights, budget, timeout_s,
        )
    return query_fn


def build_query_fn_variant_a_lgn(circuit, model, in_dim, X_test_bits, preds,
                                  numeric_specs, cat_specs, weights, timeout_s=5.0):
    """LGN counterpart to build_query_fn_variant_a_tree."""
    from lgn_benchmark.robustness.variant_a import single_query_at_budget_lgn

    def query_fn(test_index, budget):
        pred_i = int(preds[test_index])
        other = 1 - pred_i
        return single_query_at_budget_lgn(
            circuit, model, in_dim, X_test_bits[test_index], pred_i, other,
            numeric_specs, cat_specs, weights, budget, timeout_s,
        )
    return query_fn


# ---------------------------------------------------------------------------
# Query-fn builders -- Variant B / L0 (any dataset)
# ---------------------------------------------------------------------------

def build_query_fn_l0_tree(pairwise_cache, predict_fn, X_test_bucket, preds,
                            numeric_features, cat_blocks, timeout_s=3.0):
    from lgn_benchmark.robustness.variant_b import single_query_at_k

    def query_fn(test_index, budget):
        pred_i = int(preds[test_index])
        other = 1 - pred_i
        k = int(round(budget))
        return single_query_at_k(
            pairwise_cache, predict_fn, X_test_bucket[test_index], pred_i, other,
            numeric_features, cat_blocks, k, timeout_s,
        )
    return query_fn


def build_query_fn_l0_lgn(circuit, model, in_dim, X_test_bits, preds,
                           numeric_specs, cat_specs, timeout_s=3.0):
    from lgn_benchmark.robustness.variant_b import single_query_at_k_lgn

    def query_fn(test_index, budget):
        pred_i = int(preds[test_index])
        other = 1 - pred_i
        k = int(round(budget))
        return single_query_at_k_lgn(
            circuit, model, in_dim, X_test_bits[test_index], pred_i, other,
            numeric_specs, cat_specs, k, timeout_s,
        )
    return query_fn


# ---------------------------------------------------------------------------
# End-to-end convenience wrapper
# ---------------------------------------------------------------------------

def run_audit(per_sample_by_model, query_fns, own_value_key):
    """
    per_sample_by_model: dict[model_name] -> per_sample list (as returned by
    a compute_rob_* function). Only entries with "witnessed" truthy and a
    non-None own value are used to compute the shared budget.
    query_fns: dict[model_name] -> callable(test_index, budget) -> tri-state.
    own_value_key: "upper_sound" (Variant A) or "k" (Variant B).

    Returns (per_sample_by_model, shared_budgets) -- per_sample dicts are
    mutated in place with audit_budget/audit_result/audit_query_time_s.
    """
    own_values_by_model = {}
    for name, per_sample in per_sample_by_model.items():
        d = {}
        for s in per_sample:
            v = s.get(own_value_key)
            if v is not None and s.get("witnessed"):
                d[s["test_index"]] = v
        own_values_by_model[name] = d

    shared_budgets = compute_shared_budgets(own_values_by_model)
    audit_results = run_audit_queries(shared_budgets, query_fns)

    for name, per_sample in per_sample_by_model.items():
        merge_audit_into_per_sample(per_sample, audit_results[name])

    return per_sample_by_model, shared_budgets
