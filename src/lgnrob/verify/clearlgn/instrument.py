"""
PART 5 -- per-instance instrumentation.

The headline diagnostic is the REDUCTION RATIO plotted against beta / r*,
because it exhibits the mechanism rather than only the outcome: a speedup
number says the method helped, the ratio curve says why and predicts where
it will stop helping. `to_row` therefore emits a flat, tidy record with
`beta_over_rstar` and the ratios already computed, so the plot is a direct
read of the CSV with no post-processing.

Timings are kept STRICTLY separate, per Section 4.8:
  static_precompute_s -- network-level (cone/supp, dead gates), AMORTIZABLE
                         across instances, reported but never folded into
                         the per-instance total;
  attack_s            -- the initializer;
  reduce_s            -- freezing + gate fixing + contraction, PER INSTANCE
                         (it uses x^0), charged to build time as the
                         protocol requires;
  build_s / solve_s   -- Gurobi model construction and optimization,
                         summed over the outer loop's iterations.

Gurobi's own presolve is reported alongside ours (`gurobi_presolve_*`) so
the ablation can state which reductions came from where. Rung 1 hands the
full literal circuit to a solver whose default presolve will fold constants
itself; without this column, ClearLGN's reduction and Gurobi's would be
indistinguishable in the results.
"""

import csv
import json
import os
from dataclasses import dataclass, field, asdict


@dataclass
class ClearLgnRecord:
    """One attacked point. Every field is JSON-serializable."""
    # -- identity
    dataset: str = None
    test_index: int = None
    objective: str = None
    ablation: int = None
    initializer: str = None

    # -- answer
    r_star: str = None                 # EXACT, as "p/q" (a Fraction repr)
    r_star_float: float = None
    status: str = None                 # see loop.STATUSES
    branch: str = None                 # which Algorithm-1 branch returned
    exact: bool = None                 # False for a time-limited bracket
    lower: float = None                # bracket lower end, when not exact
    upper: float = None
    flip_to_class: int = None
    witness_verified: bool = None

    # -- the budget the reduction ran at (last iteration)
    beta: float = None
    beta_over_rstar: float = None
    beta_init: float = None
    beta_init_over_rstar: float = None
    eta: str = None

    # -- what the initializer alone achieved, recorded REGARDLESS of whether
    # the loop was allowed to act on it. `initializer_exact` is the key
    # column for the question "does a cheap attack already settle this
    # dataset outright, leaving the MILP nothing to do?".
    initializer_found: bool = None
    initializer_exact: bool = None
    initializer_truncated: bool = None
    initializer_n_evaluated: int = None
    initializer_lower_bound: float = None

    # The skip rule (loop.should_reduce): what Lemma 5 predicted BEFORE the
    # reduction ran, and whether the reduction was skipped as a result.
    predicted_freeze_fraction: float = None
    reduction_skipped: bool = None
    useful_budget_ceiling: float = None

    # -- reduction ratios (the headline plot)
    n_input_bits: int = None
    n_frozen_bits: int = None
    frozen_fraction: float = None
    n_gates: int = None
    n_gates_eliminated: int = None
    gates_eliminated_fraction: float = None
    n_const_gates: int = None
    n_contracted_gates: int = None
    n_dead_gates: int = None
    n_l1_pair_exclusions: int = None
    n_same_root_refinements: int = None
    per_layer: list = field(default_factory=list)

    # -- loop
    n_outer_iterations: int = None

    # -- solver
    root_relaxation_bound: float = None
    root_gap: float = None
    root_simplex_iterations: int = None
    node_count: int = None
    simplex_iterations: int = None
    mip_gap: float = None

    # -- model size, ours vs Gurobi's presolve
    n_binary_vars: int = None
    n_continuous_vars: int = None
    n_constraints: int = None
    n_nonzeros: int = None
    unreduced_n_binary_vars: int = None
    unreduced_n_continuous_vars: int = None
    unreduced_n_constraints: int = None
    unreduced_n_nonzeros: int = None
    gurobi_presolve_n_vars: int = None
    gurobi_presolve_n_constraints: int = None
    gurobi_presolve_n_nonzeros: int = None

    # -- timings, separately
    #
    # pipeline_s is THE number for any speedup claim: end-to-end wall clock
    # for this configuration's whole pipeline, with nothing excluded except
    # measurement scaffolding. For rung 1 that is
    #     build unreduced model -> solve
    # and for rung 5 it is
    #     attack -> reduce -> build reduced model -> solve
    # plus, on both sides, the shared per-instance overhead (layout decode,
    # origin costs, witness verification). Comparing solve_s alone would be
    # wrong in two directions at once: it omits the attack and the reduction,
    # which are real work ClearLGN must do, and it omits the build, which on
    # small networks DOMINATES the solve -- so a large solve-time ratio can
    # coexist with an end-to-end ratio of nearly 1.
    #
    # instrumentation_s is the measurement-only work (the Gurobi presolve
    # probe, the root LP relaxation, the unreduced-size probe). It is
    # subtracted from pipeline_s so that switching a reporting column on
    # cannot make the method look slower.
    #
    # static_precompute_s is network-level (cone/supp, dead gates) and is
    # amortized over every attacked point, so it is NOT in pipeline_s. It is
    # reported separately at full size for anyone who wants to add it back
    # for a single-instance use case.
    static_precompute_s: float = None
    attack_s: float = None
    reduce_s: float = None
    build_s: float = None
    solve_s: float = None
    instrumentation_s: float = None
    pipeline_s: float = None
    total_s: float = None

    def to_row(self):
        """Flat dict for CSV: nested fields JSON-encoded so the file stays
        one row per instance."""
        d = asdict(self)
        d["per_layer"] = json.dumps(d["per_layer"])
        return d


def gurobi_presolve_stats(model):
    """
    Size of the model AFTER Gurobi's own presolve -- the column that keeps
    the ablation honest. Reported alongside our reduction, never instead of
    it, and never subtracted from it: the two overlap in unknown ways and
    the point of the column is to make that visible rather than to net it
    out.

    Returns Nones if presolve cannot run (e.g. a license ceiling), which is
    the same treatment milp_lgn gives a license-limited solve.
    """
    try:
        model.update()
        pre = model.presolve()
        if pre is None:
            # Gurobi presolved the model away entirely -- it proved
            # infeasibility on its own. Report an empty model rather than
            # nothing, so the column distinguishes "presolve solved it" from
            # "presolve could not run".
            return {
                "gurobi_presolve_n_vars": 0,
                "gurobi_presolve_n_constraints": 0,
                "gurobi_presolve_n_nonzeros": 0,
            }
        pre.update()
        return {
            "gurobi_presolve_n_vars": int(pre.NumVars),
            "gurobi_presolve_n_constraints": int(pre.NumConstrs),
            "gurobi_presolve_n_nonzeros": int(pre.NumNZs),
        }
    except Exception:
        return {
            "gurobi_presolve_n_vars": None,
            "gurobi_presolve_n_constraints": None,
            "gurobi_presolve_n_nonzeros": None,
        }


def write_json(path, records, extra=None, per_sample=True):
    """
    The run's JSON. `per_sample=False` writes the run-level summary only.

    The per-sample half duplicates the CSV exactly (same fields, one row per
    record) and is several times its size once `per_layer` is expanded, so a
    run that emits both is storing the same evidence twice. The CSV is the
    per-instance record -- it is what scripts/clearlgn_regime_map.py reads --
    and the summary JSON carries what the CSV has no room for: the
    checkpoint, eta, the network shape, the dead-gate count, and the run's
    configuration.
    """
    payload = dict(extra or {})
    if per_sample:
        payload["per_sample"] = [asdict(r) for r in records]
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)


def write_csv(path, records):
    if not records:
        return
    rows = [r.to_row() for r in records]
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
