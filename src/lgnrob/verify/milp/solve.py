"""
One audit of an LGN with the plain MILP (lgn_milp.py) and Gurobi, with the clock
and the record that every solver shares (verify/sat/result.py).
"""

import time

import gurobipy as gp
from gurobipy import GRB

from lgnrob.verify.gatenet import GateNet
from lgnrob.verify.milp.lgn_milp import build_milp_model, model_size, root_relaxation
from lgnrob.verify.sat.encoding import checked_distance
from lgnrob.verify.sat.result import Clock, record

PROBE_LIMIT_S = 60.0      # for the root relaxation, which is not on the clock


def solve_point(model, x, pred, n_classes, numeric_specs, cat_specs, weights, time_limit,
                seed=0, feasibility_tol=1e-9, target_class=None, gatenet=None, probes=True, trace=True):
    """The record of one point; `probes` adds the root relaxation and the
    presolved size, measured after the clock has stopped. `trace` records the
    bounds over time through a callback, which costs about 2 ms per solve."""
    clock = Clock()
    net = GateNet.from_torch(model) if gatenet is None else gatenet
    clock.lap("extract_s")
    gm = gp.Model()
    gm.Params.OutputFlag = 0
    gm.Params.Threads = 1
    gm.Params.Seed = seed
    gm.Params.IntFeasTol = 1e-9
    gm.Params.FeasibilityTol = feasibility_tol
    gm.Params.TimeLimit = time_limit
    built = build_milp_model(gm, net, net.n_inputs, x, pred, n_classes, numeric_specs,
                             cat_specs, weights, target_class=target_class)
    gm.update()
    clock.lap("encode_s")

    t0, uppers, lowers = time.perf_counter(), [], []

    def note(m, where):
        if where == GRB.Callback.MIPSOL:
            uppers.append((time.perf_counter() - t0, m.cbGet(GRB.Callback.MIPSOL_OBJ)))
        elif where == GRB.Callback.MIP:
            b = m.cbGet(GRB.Callback.MIP_OBJBND)
            if b > -1e50 and (not lowers or b > lowers[-1][1]):
                lowers.append((time.perf_counter() - t0, b))

    gm.optimize(*[note] * trace)
    if gm.Status == GRB.INF_OR_UNBD:     # bounded objective: settle infeasibility
        gm.Params.DualReductions = 0
        gm.optimize(*[note] * trace)
    clock.lap("solve_s")
    bits, d = None, None
    if gm.SolCount > 0:
        bits = [int(b) for b in built.input_bits()]
        d = checked_distance(bits, gm.ObjVal, model, net, x, pred, numeric_specs,
                             cat_specs, target_class)
    clock.lap("check_s")
    times = clock.stop()

    status = {GRB.OPTIMAL: "optimal", GRB.INFEASIBLE: "robust",
              GRB.TIME_LIMIT: "timeout"}.get(gm.Status)
    if status is None:
        raise RuntimeError(f"unexpected Gurobi status {gm.Status}")
    stats = {"runtime": gm.Runtime, "work": gm.Work, "node_count": gm.NodeCount,
             "simplex_iterations": gm.IterCount, "barrier_iterations": gm.BarIterCount,
             "solution_count": gm.SolCount,
             "mip_gap": gm.MIPGap if gm.SolCount > 0 else None}
    bound = gm.ObjBound if status != "robust" else None
    size, t1 = model_size(gm), time.perf_counter()
    if probes:
        stats["root_bound"], stats["root_iterations"] = root_relaxation(gm, PROBE_LIMIT_S)
        if d and stats["root_bound"] is not None:
            stats["root_gap"] = (float(d) - stats["root_bound"]) / float(d)
        if status != "robust":
            pre = gm.presolve()
            size.update({f"presolved_{k}": v for k, v in model_size(pre).items()})
            pre.dispose()
    probes_s = time.perf_counter() - t1
    gm.dispose()
    extra = {"probes_s": probes_s, "witness": bits, "t_solver": stats["runtime"],
             "work": stats["work"]}
    if status == "optimal":
        return record(status, d, d, d, times, uppers, lowers, size, stats, **extra)
    return record(status, None, d, max(0.0, bound) if bound is not None else None, times,
                  uppers, lowers, size, stats, **extra)
