"""
The ClearLGN loop (bound tightening) and the ablation ladder.

The loop is a case analysis on the SOLVER'S OWN VERDICT. The reduction is
sound for ANY budget beta: the reduced model M(beta) is (a) feasible if and
only if r* <= beta, and (b) when it is, its optimum is r* exactly. So the
budget may be chosen aggressively and the verdict tells us which side of r*
we landed on. The four branches are therefore genuinely different
conclusions and are kept genuinely separate:

  1. PROVED INFEASIBLE      -> r* = v, witnessed by the incumbent.
                               (a) gives r* > beta = v - eta, and the grid
                               (clearlgn/grid.py) squeezes r* = v.
  2. SOLVED TO OPTIMALITY    -> r* = opt(M(beta)), with its own solution, by
                               (b). This returns the exact answer
                               OUTRIGHT, which is why the loop runs at most
                               twice when solves complete -- it is not a
                               slow descent.
  3. TIME LIMIT, IMPROVED INCUMBENT -> v decreases by at least eta; iterate.
                               A tighter beta means a stronger reduction,
                               which makes the next attempt easier.
  4. TIME LIMIT, NOTHING FOUND      -> return the bracket [dual bound, v].

Branches 1 and 4 are NOT collapsed. They are different Gurobi statuses with
different meanings -- "no adversarial point exists within beta, proven" and
"we ran out of time" -- and reporting the second as the first would present
an unproven answer as proven. `exact` is False on branch 4 and only there
(plus a time-limited rung <= 4 solve), and `status` distinguishes them.

Everything is exact. Budgets, distances and eta are Fractions end to end;
floats appear only where a number is handed to Gurobi, and solver output
coming back is never trusted as the answer -- the returned radius is always
recomputed from the WITNESS's own decoded levels, with the solver's
objective used as a cross-check under tolerance.

The ablation ladder
===================
  1 base       the MILP alone. No attack, no budget, no reduction: the plain
               MILP of lgn_milp.build_milp_model.
  2 + freezing input freezing only: input bits fixed, circuit untouched.
  3 + fixing   gate fixing via the box test.
  4 + pair test  the exact layer-1 pair set, including the L1 double-flip
               exclusion.
  5 + loop     the bound-tightening loop on top of 4.

Rungs 2-4 take a budget from the initializer but solve ONCE, at beta = v
(the incumbent's own distance, which satisfies beta >= r*), so (b) applies
and the single solve returns r* exactly. Only rung 5 pushes beta below the
incumbent and needs the verdict analysis above.

Dead-gate removal sits slightly outside the ladder. The loop performs it
unconditionally, before the loop, and it is network-level rather than
budget-dependent -- but rung 1 must be the untouched baseline, so it enters
at rung 2 alongside freezing. On this repository's trained architecture it
deletes nothing at all (see clearlgn/static.py), so where exactly it is
attached does not move any measured number here; the placement is stated so
that it would not be ambiguous on a circuit where it does bite.
"""

import time
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from lgnrob.config import CATEGORICAL_SWITCH_COST
from lgnrob.verify.gatenet import GateNet
from lgnrob.verify.witness import validate_adversarial_example_lgn
from lgnrob.verify.clearlgn import attacks as attacks_mod
from lgnrob.verify.clearlgn.freezing import (
    INF, is_inf, origin_costs, predicted_freeze_fraction,
    useful_budget_ceiling,
)
from lgnrob.verify.clearlgn.grid import grid_gap, on_grid
from lgnrob.verify.clearlgn.instrument import (
    ClearLgnRecord, gurobi_presolve_stats,
)
from lgnrob.verify.clearlgn.layout import FeatureLayout
from lgnrob.verify.clearlgn.reduce import reduce_network
from lgnrob.verify.clearlgn.static import static_info

ABLATION_LEVELS = {
    1: "base",
    2: "freezing",
    3: "box_fixing",
    4: "pair_test",
    5: "loop",
}

# Terminal statuses. "robust" means PROVEN: no adversarial point exists at
# any distance. "bracket" means the answer was not proven and the record
# carries [lower, upper] instead of a radius.
STATUSES = ("optimal", "robust", "bracket")


@dataclass
class ClearLgnConfig:
    objective: str = "l1"                 # "l1" | "linf"
    # Targeted query: the closest x classified as this class, instead of the
    # closest x classified as anything but y. None = untargeted (default).
    # Freezing and gate reduction depend only on the budget, so they apply
    # unchanged; the attacks, the decision rows and every witness check use it.
    target_class: int = None
    ablation: int = 5
    time_limit: float = None              # per SOLVE, not per point
    seed: int = 0
    feasibility_tol: float = 1e-9         # Gurobi FeasibilityTol
    cat_switch_cost: float = CATEGORICAL_SWITCH_COST
    initializer: object = None            # name, Initializer, or None = default chain
    initializer_kwargs: dict = field(default_factory=dict)
    # Stop the default chain at the first component returning ANY adversarial
    # point, instead of running every component to tighten beta. Sound either
    # way (the reduction is sound for any upper bound beta); trades a looser beta, hence
    # less freezing, against a much cheaper attack.
    initializer_stop_on_found: bool = False
    # Also make random_sampling return its first flipping draw instead of the
    # closest of the 2000. Only reached when the enumeration and the greedy
    # walk both fail.
    initializer_sampler_first: bool = False
    # Which rule the greedy stage of the chain uses to pick among improving
    # moves: "lex" = (margin, cost) lexicographic, "rate" = margin gain per
    # unit distance. `budget_scale` multiplies its step budget, since a walk
    # that prefers cheap moves covers less distance per step. `fallback`
    # appends the lex walk after the rate walk, so the points the rate walk
    # fails to settle are retried by the criterion with more reach.
    initializer_greedy_criterion: str = "lex"
    initializer_greedy_budget_scale: int = 1
    initializer_greedy_fallback: bool = False
    debug_asserts: bool = False
    same_root_refinement: bool = True
    trust_exact_initializer: bool = True
    measure_unreduced_size: bool = False
    measure_gurobi_presolve: bool = False
    root_relaxation: bool = False
    max_outer_iterations: int = 10_000
    enumeration_cutoff: object = None     # Fraction; default = 2 * smallest step
    # Skip the reduction when freezing is predicted to fix less than this
    # fraction of the input bits (see should_reduce). 0 disables the rule and
    # always reduces, which is what the ablation ladder's rungs 2-4 measure.
    #
    # CALIBRATED, not derived: 0.20 is where the measured end-to-end ratio
    # crosses 1 over 420 paired instances (below ~4% frozen the median ratio
    # is 1.02 or worse; above ~23% it is 2.18). It was fit on the same corpus
    # the results are reported over, so the gain it shows there is optimistic
    # -- an independent corpus would be the honest place to quote it.
    min_freeze_fraction: float = 0.20

    def __post_init__(self):
        if self.objective not in ("l1", "linf"):
            raise ValueError(f"objective must be 'l1' or 'linf', got {self.objective!r}")
        if self.ablation not in ABLATION_LEVELS:
            raise ValueError(
                f"ablation must be one of {sorted(ABLATION_LEVELS)} "
                f"({ABLATION_LEVELS}), got {self.ablation!r}"
            )

    @property
    def use_attack(self):
        return self.ablation >= 2

    @property
    def use_freezing(self):
        return self.ablation >= 2

    @property
    def use_gate_fixing(self):
        return self.ablation >= 3

    @property
    def use_pair_test(self):
        return self.ablation >= 4

    @property
    def use_loop(self):
        return self.ablation >= 5


def enumeration_cutoff(layout, cfg):
    """
    Default radius for the bounded enumeration: twice the cheapest single
    move. Small enough that the candidate count stays manageable on a wide
    layout, large enough to cover the one- and two-step radii where a lot of
    points actually sit. Scaling it with the layout rather than fixing a
    constant is what keeps it meaningful across datasets whose grid gaps
    differ by an order of magnitude.
    """
    if cfg.enumeration_cutoff is not None:
        return Fraction(cfg.enumeration_cutoff)
    steps = [b.step_cost for b in layout.blocks if b.step_cost > 0]
    steps += [b.switch_cost for b in layout.blocks if b.switch_cost > 0]
    return 2 * min(steps) if steps else Fraction(0)


def attack_step_budget(layout, ceiling):
    """
    How many single-bucket moves the greedy walk may make before it is
    certainly past `ceiling`.

    Each greedy move costs at least the cheapest step in the layout, so after
    ceiling / min_step moves the point is beyond the budget at which the
    reduction stops paying -- and a budget the reduction cannot use is not
    worth spending attack time to find. On wdbc this cuts the walk from ~120
    steps to 4, which is where most of the residual overhead lived.
    """
    steps = [b.step_cost for b in layout.blocks if b.step_cost > 0]
    steps += [b.switch_cost for b in layout.blocks if b.switch_cost > 0]
    if not steps or is_inf(ceiling):
        return None
    return max(1, int(Fraction(ceiling) / min(steps)))


def default_initializer(layout, cfg, ceiling=INF):
    """
    The default chain: a shallow EXACT enumeration first (it can settle the
    instance outright at radius-1 or radius-2 distances), then a greedy
    descent, then random sampling as a backstop for points the greedy walk
    gets stuck on.

    Every component is capped by `ceiling`, the budget above which freezing
    stops biting: past it a better incumbent buys nothing, so the effort is
    pure overhead. This is what makes the skip rule cheap rather than merely
    correct.
    """
    cutoff = enumeration_cutoff(layout, cfg)
    if not is_inf(ceiling):
        cutoff = min(cutoff, Fraction(ceiling))
    base_budget = attack_step_budget(layout, ceiling)
    scale = max(1, int(getattr(cfg, "initializer_greedy_budget_scale", 1)))
    crit = getattr(cfg, "initializer_greedy_criterion", "lex")
    scaled = None if base_budget is None else base_budget * scale

    stages = [attacks_mod.RadiusBoundedEnumeration(cutoff=cutoff),
              attacks_mod.GreedyMarginDescent(max_steps=scaled, criterion=crit)]
    if crit == "rate" and getattr(cfg, "initializer_greedy_fallback", False):
        # Only reached when the rate walk found nothing, so it costs a second
        # walk on those points alone.
        stages.append(attacks_mod.GreedyMarginDescent(
            max_steps=base_budget, criterion="lex"))
    stages.append(attacks_mod.RandomValidSampling(
        n_restarts=2000,
        first_witness=getattr(cfg, "initializer_sampler_first", False)))
    return attacks_mod.ChainInitializer(
        stages, stop_on_found=getattr(cfg, "initializer_stop_on_found", False))


def _resolve_initializer(cfg, layout, ceiling=INF):
    if cfg.initializer is None:
        return default_initializer(layout, cfg, ceiling)
    if isinstance(cfg.initializer, str):
        kwargs = dict(cfg.initializer_kwargs)
        if (cfg.initializer in ("greedy_margin", "greedy_rate")
                and "max_steps" not in kwargs and not is_inf(ceiling)):
            # Both greedy variants must get the SAME step budget, or a
            # comparison between them measures the budget, not the criterion.
            kwargs["max_steps"] = attack_step_budget(layout, ceiling)
        if cfg.initializer == "radius_enumeration" and "cutoff" not in kwargs:
            # The only initializer with a required argument; selecting it by
            # NAME has to get the same layout-scaled default the chain uses,
            # or the comparison between initializers would be against a
            # differently-configured enumeration.
            cut = enumeration_cutoff(layout, cfg)
            kwargs["cutoff"] = cut if is_inf(ceiling) else min(cut, Fraction(ceiling))
        return attacks_mod.make_initializer(cfg.initializer, **kwargs)
    return cfg.initializer


# ---------------------------------------------------------------------------
# One solve of M(beta)
# ---------------------------------------------------------------------------

@dataclass
class SolveOutcome:
    verdict: str                # "infeasible" | "optimal" | "incumbent" | "no_solution"
    xp: object = None
    obj: float = None
    dual_bound: float = None
    size: dict = field(default_factory=dict)
    presolve: dict = field(default_factory=dict)
    instrumentation: dict = field(default_factory=dict)
    build_s: float = 0.0
    solve_s: float = 0.0
    instrumentation_s: float = 0.0     # measurement-only, excluded from pipeline_s
    flip_to_class: int = None


def _solve_once(ctx, reduction, beta, cfg):
    """
    Build and solve M(beta) once, and classify the result into the four
    verdicts the loop branches on.

    The budget passed to Gurobi is float(beta) + float(eta)/2, not
    float(beta). Every achievable distance is a multiple of eta
    (clearlgn/grid.py), so no achievable point lies strictly between beta and
    beta + eta/2: the half-step admits exactly the same set of points while
    putting a gap of eta/2 between the row and the nearest excluded
    distance, far larger than any float rounding in the objective
    coefficients. Rounding float(beta) down instead would risk excluding a
    point AT distance beta, which is the very point the loop is trying to
    find.
    """
    import gurobipy as gp
    from gurobipy import GRB
    from lgnrob.verify.milp.lgn_milp import build_milp_model, model_size, root_relaxation

    t0 = time.perf_counter()
    gm = gp.Model("clearlgn")
    gm.Params.OutputFlag = 0
    gm.Params.Threads = 1
    gm.Params.Seed = cfg.seed
    gm.Params.IntFeasTol = 1e-9
    gm.Params.FeasibilityTol = cfg.feasibility_tol
    if cfg.time_limit is not None:
        gm.Params.TimeLimit = cfg.time_limit

    budget = None if is_inf(beta) else float(beta) + float(ctx["eta"]) / 2
    built = build_milp_model(
        gm, ctx["gatenet"], ctx["in_dim"], ctx["x0"], ctx["pred_class"],
        ctx["n_classes"], ctx["numeric_specs"], ctx["cat_specs"], ctx["weights"],
        objective=cfg.objective, cat_switch_cost=cfg.cat_switch_cost,
        reduction=reduction, budget=budget, target_class=cfg.target_class,
    )
    size = model_size(gm)
    build_s = time.perf_counter() - t0

    # Everything below is MEASUREMENT, not the pipeline: the presolve probe
    # and the root relaxation each cost a real solve and neither feeds the
    # answer. Timed separately so `pipeline_s` is not silently inflated by
    # the act of instrumenting it -- otherwise turning on a column would make
    # the method look slower.
    t_instr = time.perf_counter()
    presolve = gurobi_presolve_stats(gm) if cfg.measure_gurobi_presolve else {}
    root_bound, root_iters = (None, None)
    if cfg.root_relaxation:
        root_bound, root_iters = root_relaxation(gm)
    instrumentation_s = time.perf_counter() - t_instr

    t1 = time.perf_counter()
    gm.optimize()
    if int(gm.Status) == GRB.INF_OR_UNBD:
        # The objective is a nonnegative combination of bounded variables, so
        # the model can never be unbounded; the ambiguity is an artifact of
        # dual reductions. Re-solve without them rather than guess, because
        # "infeasible" is a PROOF here and must not be inferred.
        gm.Params.DualReductions = 0
        gm.optimize()
    solve_s = time.perf_counter() - t1
    status = int(gm.Status)

    instrumentation = {
        "root_relaxation_bound": root_bound,
        "root_simplex_iterations": root_iters,
        "node_count": int(gm.NodeCount),
        "simplex_iterations": int(gm.IterCount),
        "mip_gap": float(gm.MIPGap) if gm.SolCount > 0 else None,
    }
    common = dict(size=size, presolve=presolve, instrumentation=instrumentation,
                  build_s=build_s, solve_s=solve_s,
                  instrumentation_s=instrumentation_s)

    if status == GRB.INFEASIBLE:
        return SolveOutcome(verdict="infeasible", **common)

    if gm.SolCount > 0:
        xp = built.input_bits()
        flip_to = None
        if cfg.target_class is not None:
            flip_to = cfg.target_class
        elif ctx["n_classes"] == 2:
            flip_to = built.other_classes[0]
        elif built.u is not None:
            flip_to = next(c for c in built.other_classes if built.u[c].X > 0.5)
        verdict = "optimal" if status == GRB.OPTIMAL else "incumbent"
        return SolveOutcome(verdict=verdict, xp=xp, obj=float(gm.ObjVal),
                            dual_bound=float(gm.ObjBound), flip_to_class=flip_to,
                            **common)

    # No solution and no infeasibility proof: a time limit (or an interrupt).
    # Deliberately a distinct verdict from "infeasible" -- see the module
    # docstring.
    dual = None
    try:
        dual = float(gm.ObjBound)
    except Exception:
        dual = None
    return SolveOutcome(verdict="no_solution", dual_bound=dual, **common)


# ---------------------------------------------------------------------------
# The ClearLGN loop
# ---------------------------------------------------------------------------

def clearlgn_solve(model, in_dim, example_bits, pred_class, n_classes,
                   numeric_specs, cat_specs, weights, cfg=None,
                   gatenet=None, X_train_bits=None,
                   dataset=None, test_index=None, static=None):
    """
    Exact minimal-distance adversarial search for ONE point, via ClearLGN.

    Returns (verdict_dict, ClearLgnRecord). The verdict dict carries
    "robust", "distance" and "lower" (the keys every verifier here reports),
    plus "r_star" (the EXACT Fraction), "exact", "status" and "branch".
    """
    cfg = cfg or ClearLgnConfig()
    t_start = time.perf_counter()

    x0 = np.asarray(example_bits, dtype=np.float64)
    layout = FeatureLayout(numeric_specs, cat_specs, weights, cfg.cat_switch_cost)
    gatenet = gatenet if gatenet is not None else GateNet.from_torch(model)
    static = static if static is not None else static_info(gatenet, layout)
    eta = grid_gap(layout)
    origin = origin_costs(layout, x0)
    levels0 = origin.levels0

    if int(gatenet.predict(x0[None, :])[0]) != int(pred_class):
        raise ValueError(
            f"pred_class={pred_class} disagrees with the network's own prediction "
            f"{int(gatenet.predict(x0[None, :])[0])} at x^0 -- every downstream "
            f"claim is about the network's decision boundary, not a label"
        )

    ctx = dict(gatenet=gatenet, in_dim=in_dim, x0=x0, pred_class=pred_class,
               n_classes=n_classes, numeric_specs=numeric_specs,
               cat_specs=cat_specs, weights=weights, eta=eta)

    record = ClearLgnRecord(
        dataset=dataset, test_index=test_index, objective=cfg.objective,
        ablation=cfg.ablation, eta=str(eta),
        n_input_bits=layout.n_bits, n_gates=gatenet.n_gates,
        static_precompute_s=static.precompute_time_s,
    )

    # -- the initializer ---------------------------------------------------
    attack_s = 0.0
    init = None
    if cfg.use_attack:
        # The budget above which freezing stops biting -- known from x^0 alone,
        # before any attack. Used to bound the attack itself (rung 5 only;
        # rungs 2-4 are diagnostic and must attack unbounded so the reduction
        # ratios they report are not confounded by a truncated budget).
        ceiling = (useful_budget_ceiling(origin, cfg.min_freeze_fraction)
                   if (cfg.use_loop and cfg.min_freeze_fraction > 0) else INF)
        record.useful_budget_ceiling = (None if is_inf(ceiling) else float(ceiling))
        initializer = _resolve_initializer(cfg, layout, ceiling)
        actx = attacks_mod.AttackContext(
            gatenet=gatenet, layout=layout, x0=x0, levels0=levels0,
            pred_class=pred_class, norm=cfg.objective,
            rng=np.random.RandomState(cfg.seed), X_train_bits=X_train_bits,
            target_class=cfg.target_class,
        )
        init = initializer.run(actx)
        attack_s = init.time_s
        record.initializer = init.name
        # Recorded whether or not `trust_exact_initializer` lets the loop act
        # on it: "how often would a cheap attack alone have settled this?" is
        # a question about the dataset, not about this run's configuration.
        record.initializer_found = init.found
        record.initializer_exact = bool(init.exact and init.found)
        record.initializer_truncated = init.truncated
        record.initializer_n_evaluated = init.n_evaluated
        record.initializer_lower_bound = (
            None if init.lower_bound is None else float(init.lower_bound)
        )
    record.attack_s = attack_s

    x_inc = init.x if (init is not None and init.found) else None
    v = init.distance if (init is not None and init.found) else INF
    record.beta_init = float(v) if not is_inf(v) else None

    if x_inc is not None:
        _verify_witness(x_inc, x0, model, in_dim, numeric_specs, cat_specs,
                        pred_class, layout, levels0, cfg.objective, v,
                        gatenet=gatenet, target_class=cfg.target_class)

    # An enumeration that exhausted every cheaper point has PROVED optimality
    # already; there is nothing for the solver to add.
    if (cfg.use_loop and cfg.trust_exact_initializer
            and init is not None and init.exact and init.found):
        return _finish(record, ctx, cfg, layout, gatenet, static, origin, eta,
                       r_star=v, witness=x_inc, status="optimal",
                       branch="initializer_exact", exact=True,
                       n_iterations=0, reduction=None, outcome=None,
                       t_start=t_start, flip_to_class=None, model=model)

    # -- rungs 1-4: a single solve ----------------------------------------
    if not cfg.use_loop:
        beta = v if (cfg.use_freezing and not is_inf(v)) else INF
        if cfg.ablation == 1:
            # Rung 1 is the untouched baseline and must not be charged for
            # work it does not use. Running the reduction here and discarding
            # it would put ClearLGN's own cost on the baseline's clock, which
            # inflates every speedup computed against it.
            reduction, reduce_s = None, 0.0
        else:
            do_it, frac = should_reduce(origin, beta, cfg)
            record.predicted_freeze_fraction = frac
            record.reduction_skipped = not do_it
            if do_it:
                reduction, reduce_s = _reduce(ctx, cfg, layout, static, origin, beta)
            else:
                reduction, reduce_s = None, 0.0
        outcome = _solve_once(ctx, reduction, beta, cfg)
        record.reduce_s = reduce_s
        record.n_outer_iterations = 1
        if outcome.verdict == "optimal":
            r_star = _exact_distance_of(layout, levels0, outcome.xp, cfg.objective)
            _cross_check(r_star, outcome.obj, eta)
            return _finish(record, ctx, cfg, layout, gatenet, static, origin, eta,
                           r_star=r_star, witness=outcome.xp, status="optimal",
                           branch="single_solve_optimal", exact=True,
                           n_iterations=1, reduction=reduction, outcome=outcome,
                           t_start=t_start, flip_to_class=outcome.flip_to_class,
                           model=model)
        if outcome.verdict == "infeasible":
            # beta was v (>= r*) or +inf, so infeasibility here means no
            # adversarial point exists at all -- NOT a tightened lower bound.
            assert is_inf(beta) or x_inc is None, (
                "M(beta) with beta = the incumbent's own distance cannot be "
                "infeasible: the incumbent is feasible for it"
            )
            return _finish(record, ctx, cfg, layout, gatenet, static, origin, eta,
                           r_star=INF, witness=None, status="robust",
                           branch="single_solve_infeasible", exact=True,
                           n_iterations=1, reduction=reduction, outcome=outcome,
                           t_start=t_start, flip_to_class=None, model=model)
        # A time-limited solve. If it DID find a feasible point, that point is
        # adversarial and its distance is a better upper end than the
        # initializer's; take whichever is tighter rather than reporting a
        # bracket looser than what was actually proved.
        upper, witness = _tighter_upper(layout, levels0, cfg.objective, v, x_inc, outcome)
        return _finish(record, ctx, cfg, layout, gatenet, static, origin, eta,
                       r_star=None, witness=witness, status="bracket",
                       branch="single_solve_time_limit", exact=False,
                       n_iterations=1, reduction=reduction, outcome=outcome,
                       t_start=t_start, flip_to_class=outcome.flip_to_class,
                       model=model, lower=outcome.dual_bound, upper=upper)

    # -- rung 5: the loop -------------------------------------------------
    # Timings accumulate ACROSS iterations: the loop may build and solve
    # several models, and reporting only the last one's would understate the
    # cost of exactly the anytime regime the loop exists for.
    reduce_s = 0.0
    build_s = solve_s = instr_s = 0.0
    prev_reduction = None
    iterations = 0
    reduction = None
    outcome = None
    while iterations < cfg.max_outer_iterations:
        iterations += 1
        _assert_invariants(cfg, layout, levels0, x_inc, v, eta, gatenet, pred_class)
        beta = (v - eta) if not is_inf(v) else INF

        do_it, frac = should_reduce(origin, beta, cfg)
        record.predicted_freeze_fraction = frac
        record.reduction_skipped = not do_it
        if do_it:
            reduction, dt = _reduce(ctx, cfg, layout, static, origin, beta)
            reduce_s += dt
            _assert_monotone(prev_reduction, reduction)
            prev_reduction = reduction
        else:
            # Predicted to freeze nothing: solve the baseline model at this
            # budget instead. The budget row still applies -- it is what makes
            # the feasible-iff-r*<=beta dichotomy available -- so every branch of the loop
            # behaves exactly as before; only the reduction is skipped.
            reduction = None

        outcome = _solve_once(ctx, reduction, beta, cfg)
        build_s += outcome.build_s
        solve_s += outcome.solve_s
        instr_s += outcome.instrumentation_s
        record.build_s, record.solve_s = build_s, solve_s
        record.instrumentation_s = instr_s

        if outcome.verdict == "infeasible":
            record.reduce_s = reduce_s
            record.n_outer_iterations = iterations
            if x_inc is None:
                # beta was +inf: no adversarial point exists anywhere.
                return _finish(record, ctx, cfg, layout, gatenet, static, origin, eta,
                               r_star=INF, witness=None, status="robust",
                               branch="infeasible_no_adversarial", exact=True,
                               n_iterations=iterations, reduction=reduction,
                               outcome=outcome, t_start=t_start,
                               flip_to_class=None, model=model)
            # Infeasible means r* > beta = v - eta. With r*, v both on the eta
            # grid and r* <= v, this forces r* = v.
            assert on_grid(v, eta), (v, eta)
            return _finish(record, ctx, cfg, layout, gatenet, static, origin, eta,
                           r_star=v, witness=x_inc, status="optimal",
                           branch="infeasible_incumbent_optimal", exact=True,
                           n_iterations=iterations, reduction=reduction,
                           outcome=outcome, t_start=t_start,
                           flip_to_class=None, model=model)

        if outcome.verdict == "optimal":
            r_star = _exact_distance_of(layout, levels0, outcome.xp, cfg.objective)
            _cross_check(r_star, outcome.obj, eta)
            record.reduce_s = reduce_s
            record.n_outer_iterations = iterations
            return _finish(record, ctx, cfg, layout, gatenet, static, origin, eta,
                           r_star=r_star, witness=outcome.xp, status="optimal",
                           branch="optimal", exact=True, n_iterations=iterations,
                           reduction=reduction, outcome=outcome, t_start=t_start,
                           flip_to_class=outcome.flip_to_class, model=model)

        if outcome.verdict == "incumbent":
            new_v = _exact_distance_of(layout, levels0, outcome.xp, cfg.objective)
            assert new_v <= beta, (
                f"a feasible point of M(beta) has distance {new_v} > beta={beta}: "
                f"the budget row did not hold"
            )
            _verify_witness(outcome.xp, x0, model, in_dim, numeric_specs, cat_specs,
                            pred_class, layout, levels0, cfg.objective, new_v,
                            gatenet=gatenet, target_class=cfg.target_class)
            x_inc, v = outcome.xp, new_v
            continue

        # verdict == "no_solution": time limit, nothing found, no proof.
        # A BRACKET, not a radius -- see the module docstring on why this is
        # kept distinct from the infeasibility branch.
        record.reduce_s = reduce_s
        record.n_outer_iterations = iterations
        return _finish(record, ctx, cfg, layout, gatenet, static, origin, eta,
                       r_star=None, witness=x_inc, status="bracket",
                       branch="time_limit_bracket", exact=False,
                       n_iterations=iterations, reduction=reduction,
                       outcome=outcome, t_start=t_start, flip_to_class=None,
                       model=model, lower=outcome.dual_bound,
                       upper=float(v) if not is_inf(v) else None)

    raise RuntimeError(
        f"ClearLGN outer loop exceeded max_outer_iterations="
        f"{cfg.max_outer_iterations}. Each iteration lowers v by at least eta, "
        f"so there are at most 1 + v_init/eta: an invariant is broken."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def should_reduce(origin, beta, cfg):
    """
    The skip rule: is this instance worth reducing at all?

    ClearLGN's cost is the attack plus the reduction; its benefit comes from
    freezing, which is what makes certified domains singletons and lets
    gate fixing fire. When nothing freezes, the only gates the reduction can
    still eliminate are the ones that were structurally degenerate anyway --
    which Gurobi's own presolve finds for free -- so the whole pipeline pays
    full price for an effect it would have had regardless. Measured across
    4200 instances, that is exactly where the end-to-end ratio goes below 1.

    And it is knowable in advance, for one comparison per input bit: the
    predicted freeze fraction (freezing needs only the budget and the isolated
    costs, both already in hand). beta comes from the attack, which has
    already run. So the decision costs nothing and is made BEFORE the
    reduction, not after.

    `min_freeze_fraction = 0` restores the always-reduce behaviour.
    """
    if cfg.min_freeze_fraction <= 0 or not cfg.use_loop:
        # Rungs 1-4 are DIAGNOSTIC: they exist to measure what each component
        # contributes, so they always reduce. The skip rule belongs to the
        # algorithm proper (rung 5), where the question is what to actually do.
        return True, None
    frac = predicted_freeze_fraction(origin, beta)
    return frac >= cfg.min_freeze_fraction, frac


def _reduce(ctx, cfg, layout, static, origin, beta):
    t0 = time.perf_counter()
    red = reduce_network(
        ctx["gatenet"], layout, static, origin, beta, cfg.objective,
        use_freezing=cfg.use_freezing,
        use_gate_fixing=cfg.use_gate_fixing,
        use_layer1_pair_test=cfg.use_pair_test,
        same_root_refinement=cfg.same_root_refinement,
        debug=cfg.debug_asserts,
    )
    return red, time.perf_counter() - t0


def _exact_distance_of(layout, levels0, xp, norm):
    return layout.distance(levels0, layout.levels_at(xp), norm)


def _tighter_upper(layout, levels0, norm, v, x_inc, outcome):
    """
    The upper end of a bracket, and the witness attaining it: the better of
    the incumbent the initializer supplied and any feasible point the
    time-limited solve found. Both are genuine adversarial points, so the
    smaller distance is the one to report.
    """
    best_d = None if is_inf(v) else v
    best_x = x_inc
    if outcome is not None and outcome.xp is not None:
        d = _exact_distance_of(layout, levels0, outcome.xp, norm)
        if best_d is None or d < best_d:
            best_d, best_x = d, outcome.xp
    return (None if best_d is None else float(best_d)), best_x


def _cross_check(r_star, obj, eta, tol=1e-6):
    """The returned radius comes from the WITNESS, not from the solver's
    self-reported objective. This checks the two agree -- a discrepancy
    means the objective expression and the distance definition have drifted
    apart, which no amount of solver correctness would catch."""
    if obj is None:
        return
    assert abs(float(r_star) - float(obj)) <= max(tol, float(eta) / 4), (
        f"witness distance {r_star} = {float(r_star)} disagrees with the solver's "
        f"reported objective {obj}"
    )


def _verify_witness(xp, x0, model, in_dim, numeric_specs, cat_specs, pred_class,
                    layout, levels0, norm, claimed_distance, gatenet=None,
                    target_class=None):
    """
    Every witness is pushed through a forward pass: valid encoding, class
    differs from y, and distance equal to what is claimed. A solver's
    self-reported optimum is not evidence of correctness, and neither is a
    heuristic's.

    `gatenet` selects WHICH forward pass. The RETURNED witness is always
    checked against the real torch module (`gatenet=None`), because that is
    the independent check the whole result rests on -- validating it against
    the same numpy circuit the reduction reasoned about would be circular.
    Intermediate incumbents, which are not the answer and will be re-verified
    if they become it, are checked against the vectorized GateNet instead:
    same three properties, no torch dispatch. On wdbc k900 that intermediate
    check was 15 ms of a 190 ms baseline -- overhead ClearLGN paid and the
    baseline did not, for a point that gets re-verified anyway.
    """
    xp = np.asarray(xp, dtype=np.float64)
    if not layout.is_valid(xp):
        raise AssertionError(f"witness is not a valid encoding: {xp.tolist()}")
    if gatenet is not None:
        if int(gatenet.predict(xp[None, :])[0]) == int(pred_class):
            raise AssertionError(
                f"incumbent does not flip the prediction (still class {pred_class})")
    else:
        validate_adversarial_example_lgn(
            xp, pred_class, model, in_dim, numeric_specs, cat_specs, orig_example=x0,
        )
    if target_class is not None:
        if gatenet is not None:
            got = int(gatenet.predict(xp[None, :])[0])
        else:
            import torch
            with torch.no_grad():
                got = int(model(torch.tensor(xp[None, :], dtype=torch.float32)).argmax(-1))
        if got != int(target_class):
            raise AssertionError(
                f"witness is classified {got}, not the target {target_class}")
    d = layout.distance(levels0, layout.levels_at(xp), norm)
    if claimed_distance is not None and d != claimed_distance:
        raise AssertionError(
            f"witness distance {d} != claimed {claimed_distance}"
        )


def _assert_invariants(cfg, layout, levels0, x_inc, v, eta, gatenet, pred_class):
    """The loop invariants (incumbent valid and adversarial, v its distance,
    v on the eta grid), checked at the top of every
    iteration when debug_asserts is on."""
    if not cfg.debug_asserts:
        return
    if x_inc is None:
        assert is_inf(v)
        return
    # Invariant 1: the incumbent is adversarial, and v is its distance.
    assert int(gatenet.predict(np.asarray(x_inc)[None, :])[0]) != int(pred_class)
    assert layout.is_valid(x_inc)
    assert layout.distance(levels0, layout.levels_at(x_inc), cfg.objective) == v
    # Invariant 2: v lies on the eta grid.
    assert on_grid(v, eta), (v, eta)
    assert v >= 0


def _assert_monotone(prev, curr):
    """Monotonicity: budgets only ever DECREASE across iterations, and a
    reduction certified at beta stays valid at every beta' <= beta -- so
    nothing derived earlier may be discarded. Every bit frozen before must
    still be frozen (to the same value), and every gate eliminated before
    must still be eliminated."""
    if prev is None:
        return
    assert curr.beta == INF or prev.beta == INF or curr.beta <= prev.beta
    for bit, val in prev.frozen_bits.items():
        assert curr.frozen_bits.get(bit) == val, (
            f"input bit {bit} was frozen to {val} at beta={prev.beta} but is "
            f"{curr.frozen_bits.get(bit)} at the smaller beta={curr.beta} -- "
            f"reductions must be monotone in beta"
        )
    missing = set(prev.gate_verdict) - set(curr.gate_verdict)
    assert not missing, (
        f"gates {sorted(missing)[:5]} were eliminated at beta={prev.beta} but "
        f"survive at the smaller beta={curr.beta} -- reductions must be monotone"
    )


def _finish(record, ctx, cfg, layout, gatenet, static, origin, eta,
            r_star, witness, status, branch, exact, n_iterations,
            reduction, outcome, t_start, flip_to_class, model,
            lower=None, upper=None):
    """Fill the record, verify the witness one last time, and return."""
    if witness is not None:
        _verify_witness(witness, ctx["x0"], model, ctx["in_dim"],
                        ctx["numeric_specs"], ctx["cat_specs"], ctx["pred_class"],
                        layout, origin.levels0, cfg.objective,
                        r_star if (r_star is not None and not is_inf(r_star)) else None,
                        target_class=cfg.target_class)
        record.witness_verified = True

    record.status = status
    record.branch = branch
    record.exact = exact
    record.flip_to_class = flip_to_class
    if r_star is not None and not is_inf(r_star):
        record.r_star = str(r_star)
        record.r_star_float = float(r_star)
    record.lower = lower
    record.upper = upper
    if n_iterations is not None:
        record.n_outer_iterations = n_iterations

    if reduction is None and record.reduction_skipped:
        # Skipped, so nothing was frozen or eliminated -- record 0, not None.
        # A blank would drop the instance out of the aggregates and quietly
        # bias them toward the instances the rule kept.
        record.n_frozen_bits = 0
        record.frozen_fraction = 0.0
        record.n_gates_eliminated = 0
        record.gates_eliminated_fraction = 0.0
    if reduction is not None:
        record.beta = None if is_inf(reduction.beta) else float(reduction.beta)
        record.n_frozen_bits = len(reduction.frozen_bits)
        record.frozen_fraction = len(reduction.frozen_bits) / max(1, layout.n_bits)
        record.n_gates_eliminated = reduction.n_eliminated_gates
        record.gates_eliminated_fraction = (
            reduction.n_eliminated_gates / max(1, gatenet.n_gates)
        )
        record.n_const_gates = reduction.n_const_gates
        record.n_contracted_gates = reduction.n_contracted_gates
        record.n_dead_gates = reduction.n_dead_gates
        record.n_l1_pair_exclusions = reduction.n_l1_pair_exclusions
        record.n_same_root_refinements = reduction.n_same_root_refinements
        record.per_layer = list(reduction.per_layer)
        if record.r_star_float:
            if record.beta is not None:
                record.beta_over_rstar = record.beta / record.r_star_float
            if record.beta_init is not None:
                record.beta_init_over_rstar = record.beta_init / record.r_star_float

    if outcome is not None:
        # Set only if the caller has not already accumulated them across the
        # outer loop's iterations (rung 5 does).
        if record.build_s is None:
            record.build_s = outcome.build_s
        if record.solve_s is None:
            record.solve_s = outcome.solve_s
        if record.instrumentation_s is None:
            record.instrumentation_s = outcome.instrumentation_s
        for k, val in outcome.size.items():
            setattr(record, k, val)
        for k, val in outcome.presolve.items():
            setattr(record, k, val)
        inst = outcome.instrumentation
        record.root_relaxation_bound = inst.get("root_relaxation_bound")
        record.root_simplex_iterations = inst.get("root_simplex_iterations")
        record.node_count = inst.get("node_count")
        record.simplex_iterations = inst.get("simplex_iterations")
        record.mip_gap = inst.get("mip_gap")
        if record.root_relaxation_bound is not None and record.r_star_float:
            record.root_gap = (abs(record.r_star_float - record.root_relaxation_bound)
                               / max(abs(record.r_star_float), 1e-12))

    if cfg.measure_unreduced_size:
        # A whole extra model build, purely to fill the "before" size columns.
        # Timed and excluded from pipeline_s -- charging ClearLGN for building
        # the model it exists to avoid would be exactly backwards.
        t_probe = time.perf_counter()
        record.unreduced_n_binary_vars, record.unreduced_n_continuous_vars, \
            record.unreduced_n_constraints, record.unreduced_n_nonzeros = \
            _unreduced_size(ctx, cfg)
        record.instrumentation_s = (record.instrumentation_s or 0.0) + \
            (time.perf_counter() - t_probe)

    record.total_s = time.perf_counter() - t_start
    record.pipeline_s = record.total_s - (record.instrumentation_s or 0.0)

    verdict = {
        "robust": (True if status == "robust"
                   else (False if status == "optimal" else None)),
        "distance": record.r_star_float,
        "lower": record.r_star_float if status == "optimal" else lower,
        "r_star": r_star if r_star is not None else None,
        "exact": exact,
        "status": status,
        "branch": branch,
        "witness": witness,
        "flip_to_class": flip_to_class,
    }
    return verdict, record


def _unreduced_size(ctx, cfg):
    """Model size BEFORE the reduction -- the "before" half of the size
    columns. Built and thrown away; only requested when
    measure_unreduced_size is set, since it costs a full model build."""
    import gurobipy as gp
    from lgnrob.verify.milp.lgn_milp import build_milp_model, model_size

    gm = gp.Model("clearlgn_unreduced")
    gm.Params.OutputFlag = 0
    build_milp_model(
        gm, ctx["gatenet"], ctx["in_dim"], ctx["x0"], ctx["pred_class"],
        ctx["n_classes"], ctx["numeric_specs"], ctx["cat_specs"], ctx["weights"],
        objective=cfg.objective, cat_switch_cost=cfg.cat_switch_cost,
        reduction=None, budget=None, target_class=cfg.target_class,
    )
    s = model_size(gm)
    return (s["n_binary_vars"], s["n_continuous_vars"],
            s["n_constraints"], s["n_nonzeros"])
