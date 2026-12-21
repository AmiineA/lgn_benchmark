"""
Exact robustness radius of an LGN by constraint programming, solved with
CP-SAT (OR-Tools) on one worker. The problem of encoding.py maps directly: the
clauses and one-hot blocks are posted as such, the comparison of the two class
scores is one linear constraint and the distance is a linear objective.
"""

import time

from ortools.sat.python import cp_model

from lgnrob.verify.gatenet import GateNet
from lgnrob.verify.sat.encoding import checked_distance, problem_stats, queries
from lgnrob.verify.sat.result import Clock, record


def build(P):
    m = cp_model.CpModel()
    v = [None] + [m.new_bool_var("") for _ in range(P.n_vars)]
    neg = [None] + [b.negated() for b in v[1:]]

    def L(k):
        return v[k] if k > 0 else neg[-k]
    for c in P.clauses:
        m.add_bool_or([L(k) for k in c])
    for bits in P.exactly_one:
        m.add_exactly_one([v[b] for b in bits])
    for score, bound in P.scores:
        m.add(cp_model.LinearExpr.weighted_sum([L(k) for k in score],
                                               list(score.values())) >= bound)
    m.minimize(cp_model.LinearExpr.weighted_sum([L(-k) for k, _ in P.soft],
                                                [w for _, w in P.soft]))
    return m, v


class Incumbents(cp_model.CpSolverSolutionCallback):
    def __init__(self, t0):
        super().__init__()
        self.t0, self.trace = t0, []

    def on_solution_callback(self):
        self.trace.append((time.perf_counter() - self.t0, self.objective_value))


_COUNTERS = ("num_booleans", "num_integers", "num_fixed_booleans", "num_conflicts",
             "num_branches", "num_binary_propagations", "num_integer_propagations",
             "num_restarts", "num_lp_iterations", "wall_time", "user_time",
             "deterministic_time", "gap_integral")


def solve_point(model, x, pred, n_classes, numeric_specs, cat_specs, weights,
                time_limit, seed=0, target_class=None, gatenet=None, trace=True):
    """The record (result.py) of one point; `trace` records the bounds over time."""
    clock = Clock()
    net = GateNet.from_torch(model) if gatenet is None else gatenet
    clock.lap("extract_s")
    problems = queries(net, x, pred, n_classes, numeric_specs, cat_specs, weights, target_class)
    models = [build(P) for P in problems]
    clock.lap("encode_s")
    D, best, done, bounds = problems[0].D, None, True, []
    uppers, lowers, stats = [], [], {}
    t0 = time.perf_counter()
    for m, v in models:
        s = cp_model.CpSolver()
        s.parameters.num_workers = 1
        s.parameters.random_seed = seed
        s.parameters.max_time_in_seconds = max(0.0, time_limit - (time.perf_counter() - t0))
        found = Incumbents(t0)
        if trace:
            s.best_bound_callback = lambda b: lowers.append((time.perf_counter() - t0, b / D))
        status = s.solve(m, found if trace else None)
        if status == cp_model.MODEL_INVALID:
            raise RuntimeError(f"CP-SAT: invalid model ({m.validate()})")
        done &= status in (cp_model.OPTIMAL, cp_model.INFEASIBLE)
        uppers += [(t, c / D) for t, c in found.trace]
        r = s.response_proto
        for k in _COUNTERS:
            stats[k] = stats.get(k, 0) + getattr(r, k)
        stats["solution_info"] = r.solution_info
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            cost = round(s.objective_value)
            if best is None or cost < best[0]:
                best = (cost, [int(s.boolean_value(b)) for b in v[1:net.n_inputs + 1]])
        if status != cp_model.INFEASIBLE:
            bounds.append(max(0.0, s.best_objective_bound / D))
    clock.lap("solve_s")
    d = None
    if best is not None:
        d = checked_distance(best[1], best[0] / D, model, net, x, pred, numeric_specs,
                             cat_specs, target_class)
    clock.lap("check_s")
    times = clock.stop()
    if len(problems) > 1:                 # a bound holds for one class only
        lowers = []
    size = {**problem_stats(problems[0]),
            "cp_constraints": max(len(m.proto.constraints) for m, _ in models)}
    if best is None and done:
        return record("robust", None, None, None, times, [], lowers, size, stats)
    if not done:
        return record("timeout", None, d, min(bounds, default=0.0), times, uppers, lowers,
                      size, stats, witness=best and best[1])
    return record("optimal", d, d, d, times, uppers, lowers, size, stats, witness=best[1])
