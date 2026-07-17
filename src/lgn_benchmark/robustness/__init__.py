"""
Robustness verification package: formal adversarial-robustness metrics for
tree ensembles (dtai-veritas, Z3-backed) and Logic Gate Networks (plain
z3.Solver over the gate circuit), computed so the two are comparable
feature-for-feature.

  robustness/tree_verifier.py -- shared tree-side infrastructure: AddTree
    calibration, per-dataset feature layout, CachedTreeVerifier, adversarial-
    example validation.
  robustness/lgn_circuit.py -- shared LGN-side infrastructure: gate-circuit
    encoding, per-dataset bit layout, CachedLgnCircuit, domain constraints,
    adversarial-example validation.
  robustness/variant_a.py -- Variant A ("fixed categoricals, ordinal
    distance"): weighted-L-infinity attack distance over numeric features
    only. Tree (WeightedSMTRobustnessSearch/compute_rob_inf) and LGN
    (LgnVariantASearch/compute_rob_inf_lgn) searches side by side.
  robustness/variant_b.py -- Variant B ("L0"): exact minimal count of
    feature blocks that must change to flip the prediction. Tree
    (attack_l0/compute_rob_l0) and LGN (attack_l0_lgn/compute_rob_l0_lgn)
    side by side.
  robustness/multiclass.py -- pairwise class-decomposition for compas's
    3-class AddTrees (dtai-veritas's Verifier is single-output only).
  robustness/sampling.py -- shared attacked-point selection, including the
    intersect-then-sample helper every compute_rob_* and
    run_robustness_paired.py use for cross-model paired comparisons.
  robustness/audit.py -- cross-model "auditability" comparison: one timed
    query per model at a budget shared across every compared model.

Per-sample JSON schema
=======================
Every compute_rob_inf/compute_rob_inf_lgn/compute_rob_l0/compute_rob_l0_lgn
call returns {"per_sample": [...], **summary_stats}. Each per_sample entry
always has "test_index" (int, the attacked row's index into the test
array), "n_timeouts" (per-query solver timeouts encountered), and
"search_time_s" (wall-clock time for that point's search) -- beyond that,
the fields are Variant-specific but named identically on the tree and LGN
side, so a tree entry and an LGN entry for the "same" metric are
structurally interchangeable:

Variant A (attack_distance / attack_distance_lgn, see variant_a.py's module
docstring for the full soundness rationale):
  lower              -- confirmed-infeasible weighted-L-inf budget.
  upper_optimistic   -- raw bisection result; a timeout during the search
                         is treated OPTIMISTICALLY ("may still be
                         reachable"), so this is NOT on its own a certified
                         upper bound.
  upper_sound        -- minimum weighted distance actually REALIZED by a
                         concrete witnessed adversarial example, or None if
                         never witnessed. THE certified attack distance;
                         compute_rob_inf*'s headline rob_inf_mean/std are
                         computed over this, witnessed samples only.
  gap                -- upper_optimistic - lower.
  witnessed          -- True iff at least one concrete adversarial example
                         was found (upper_sound is not None).
  censored           -- not witnessed: the true minimal distance could be
                         anywhere >= start_delta, only a lower bound is
                         known. Equivalently len(per_sample) - n_witnessed.
  timeout_contaminated -- witnessed, but a timeout ALSO occurred somewhere
                         in this point's search, so upper_optimistic (not
                         upper_sound) for this sample isn't certified.
  n_examples         -- number of concrete adversarial examples generated.

Variant B (_l0_result, see variant_b.py's module docstring for the
outcome/exact/censoring rationale):
  k                  -- minimal changed-block count found, or None.
  flip_to_class      -- the class k achieves a flip to, or None.
  outcome            -- "flipped" | "exhausted" | "timed_out".
  exact              -- n_timeouts == 0 (or, for a k_scan="binary" search
                         whose wall-clock budget cut the minimality
                         refinement short: a real witness, just not proven
                         smallest -- see attack_l0's docstring).
  witnessed          -- outcome == "flipped".
  n_queries          -- total solver queries issued for this point.
  d                  -- total block count (search space size).

Audit fields (merge_audit_into_per_sample, robustness/audit.py), present
only for samples in the cross-model shared-budget intersection:
  audit_budget       -- the shared budget/k this query ran at.
  audit_result       -- "sat" | "unsat" | "timeout" (tri-state -- never
                         collapsed to a boolean, see audit.py's docstring).
  audit_query_time_s -- elapsed time for this single query.

Summary-level fields (outside per_sample): n_samples, n_correct, n_total,
skipped_incorrect (requested indices that weren't correctly classified),
search_time_mean_s, n_timeouts_total, plus the Variant-specific means
described above (rob_inf_mean/std [+ _optimistic], n_witnessed, n_censored,
n_unwitnessed, n_timeout_contaminated for Variant A; rob_l0_mean/std [+
_censored], n_unflippable_exhausted, n_inconclusive_timeout for Variant B).
"""
