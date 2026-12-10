"""
OMLT + Gurobi backend entrypoint. Runs INSIDE the OMLT venv (`.venvs/omlt`),
invoked as a subprocess with a job JSON in and a result JSON out.

    python backends/omlt/entrypoint.py --job job.json --out result.json

It deliberately imports NOTHING from `common/`. It cannot: the OMLT venv has
no torch, so `common.encoding` (which imports lgn_benchmark) is unavailable
there. That constraint is a feature -- everything problem-specific arrives as
DATA in the job file:

  * the objective as per-block affine coefficients (common/distance.py's
    `block_cost_terms`), so this file cannot express a different metric;
  * the domain constraints as index lists (common/encoding.py's
    `domain_constraints`);
  * the misclassification row as a sense and a right-hand side
    (common/flip.py's `relu_flip_constraint`).

What this file DOES own is the OMLT/Pyomo/Gurobi plumbing, which is the only
thing it should own. No ReLU encoding is written here: `build_formulation`
does that, which is the entire reason OMLT was chosen.

Solver settings come from the job file, which the runner fills from
config/solver.yaml -- they are never defaulted here, so this backend cannot
drift from the LGN MILP's configuration.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

# OMLT exposes several ReLU formulations; the choice is a job-file option so
# the formulation ablation comes for free. Default is big-M full-space, which
# is the closest analogue to the LGN MILP's own linearisation.
FORMULATIONS = {
    "relu_bigm": ("omlt.neuralnet", "ReluBigMFormulation"),
    "full_space": ("omlt.neuralnet", "FullSpaceNNFormulation"),
    "relu_complementarity": ("omlt.neuralnet", "ReluComplementarityFormulation"),
    "relu_partition": ("omlt.neuralnet", "ReluPartitionFormulation"),
    "reduced_space": ("omlt.neuralnet", "ReducedSpaceNNFormulation"),
}


def _formulation(name: str, net):
    import importlib
    if name not in FORMULATIONS:
        raise ValueError(f"unknown formulation {name!r}; expected one of "
                         f"{sorted(FORMULATIONS)}")
    module, cls = FORMULATIONS[name]
    return getattr(importlib.import_module(module), cls)(net)


def _model_size(gm) -> dict:
    """Pre-presolve counts, matching robustness/milp_lgn.py::_model_size."""
    gm.update()
    return {
        "n_binary_vars": int(gm.NumBinVars),
        "n_continuous_vars": int(gm.NumVars - gm.NumIntVars),
        "n_constraints": int(gm.NumConstrs),
        "n_nonzeros": int(gm.NumNZs),
    }


def _pyomo_model_size(m) -> dict:
    """Solver-independent counts, read off the Pyomo model.

    Used by the HiGHS path, which exposes no equivalent of Gurobi's
    NumBinVars/NumNZs. Nonzeros are left None rather than guessed -- a
    fabricated column is worse than a missing one.
    """
    import pyomo.environ as pyo
    n_bin = n_cont = 0
    for v in m.component_data_objects(pyo.Var, active=True, descend_into=True):
        if v.is_binary():
            n_bin += 1
        elif v.is_continuous():
            n_cont += 1
    n_con = sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True,
                                                    descend_into=True))
    return {"n_binary_vars": n_bin, "n_continuous_vars": n_cont,
            "n_constraints": n_con, "n_nonzeros": None}


def _presolved_size(gm) -> dict:
    """Post-presolve counts.

    Reported ALONGSIDE the pre-presolve ones because OMLT's block introduces
    three variables per input bit (`inputs`, `scaled_inputs`, and the input
    layer's `z`) linked by equality constraints, where milp_lgn declares one.
    Pre-presolve counts are therefore not comparable between the two families
    without this caveat; post-presolve they largely are, since Gurobi
    substitutes the aliases out. Ledger B-11.
    """
    try:
        p = gm.presolve()
        out = {
            "n_binary_vars_post_presolve": int(p.NumBinVars),
            "n_continuous_vars_post_presolve": int(p.NumVars - p.NumIntVars),
            "n_constraints_post_presolve": int(p.NumConstrs),
            "n_nonzeros_post_presolve": int(p.NumNZs),
        }
        p.dispose()
        return out
    except Exception:                                  # noqa: BLE001
        return {}


def solve(job: dict) -> dict:
    import pyomo.environ as pyo
    from gurobipy import GRB
    from omlt import OmltBlock
    from omlt.io import load_onnx_neural_network

    import onnx

    t0 = time.perf_counter()
    timings = {"t_adapt": 0.0, "t_build": 0.0, "t_solve": 0.0, "t_postprocess": 0.0}

    instance = job["instance"]
    solver_cfg = job["solver"]
    in_dim = int(job["in_dim"])
    norm = instance["norm"]

    # --- adapt ------------------------------------------------------------
    t = time.perf_counter()
    onnx_model = onnx.load(job["onnx_path"])
    meta = {p.key: p.value for p in onnx_model.metadata_props}
    if meta.get("model_id") != job["model_id"]:
        raise RuntimeError(
            f"stale export: {job['onnx_path']} carries model_id "
            f"{meta.get('model_id')!r} but the job expects {job['model_id']!r}")
    if meta.get("final_activation") != "none":
        raise RuntimeError(
            f"export declares final_activation={meta.get('final_activation')!r}; "
            f"the graph must emit raw pre-activation logits")

    # Input bounds are fixed HERE, before the block is built, because big-M
    # coefficients are derived from them at build time. A future budget-based
    # input freezing narrows this list and nothing else changes.
    input_bounds = [tuple(b) for b in job["input_bounds"]]
    if len(input_bounds) != in_dim:
        raise RuntimeError(f"{len(input_bounds)} bounds for {in_dim} inputs")
    net = load_onnx_neural_network(onnx_model, input_bounds=input_bounds)
    timings["t_adapt"] = time.perf_counter() - t

    # --- build ------------------------------------------------------------
    t = time.perf_counter()
    m = pyo.ConcreteModel()
    m.nn = OmltBlock()
    m.nn.build_formulation(_formulation(job["formulation"], net))

    x = m.nn.inputs
    if len(x) != in_dim:
        raise RuntimeError(f"OMLT block has {len(x)} inputs, expected {in_dim}")

    # Discrete input space. Setting the domain on OMLT's own input variables
    # (rather than declaring a parallel binary vector and linking it) adds no
    # variables and no constraints, so the reported encoding statistics stay
    # as close to milp_lgn's as this backend can make them.
    #
    # `relax_inputs` drops integrality only (the domain constraints and the
    # objective are untouched), which is the mandated monotonicity check: the
    # relaxed optimum is a lower bound on the discrete one, so a relaxed
    # objective that came out LARGER would prove the encoding wrong. It is not
    # a reporting mode -- nothing produced with it is an r*.
    relax_inputs = bool(job.get("relax_inputs", False))
    for i in range(in_dim):
        if relax_inputs:
            x[i].domain = pyo.UnitInterval
        else:
            x[i].domain = pyo.Binary

    # Validity of the encoding, as data (see module docstring).
    m.domain = pyo.ConstraintList()
    for con in job["domain_constraints"]:
        idx = con["indices"]
        if con["kind"] == "monotone":
            for a, b in zip(idx, idx[1:]):
                m.domain.add(x[b] <= x[a])
        elif con["kind"] == "sum_one":
            m.domain.add(sum(x[i] for i in idx) == 1)
        else:
            raise ValueError(f"unknown domain constraint kind {con['kind']!r}")

    # Misclassification: ONE row on the scalar logit, no indicator binaries
    # and no big-M -- mirroring milp_lgn's specialized C=2 branch. The sense
    # and rhs encode the direction-dependent tie-break.
    flip = job["flip_constraint"]
    if flip.get("kind") == "target":
        # Targeted, multi-class: output t beats every other output c by
        # margin[c] (a small eps where the tie rule needs strictness, 0
        # otherwise). A conjunction, so no indicator binaries.
        out, tgt = m.nn.outputs, int(flip["target"])
        m.flip = pyo.ConstraintList()
        for c, margin in flip["margins"].items():
            m.flip.add(out[tgt] - out[int(c)] >= float(margin))
    else:
        logit = m.nn.outputs[0]
        m.flip = pyo.Constraint(
            expr=(logit >= flip["rhs"]) if flip["sense"] == ">=" else (logit <= flip["rhs"]))

    # Objective, assembled from the serialised per-block affine costs.
    def block_expr(term):
        return term["constant"] + sum(
            float(c) * x[int(i)] for i, c in term["coefficients"].items())

    terms = job["cost_terms"]
    if norm == "L1":
        m.obj = pyo.Objective(expr=sum(block_expr(t_) for t_ in terms),
                              sense=pyo.minimize)
    elif norm == "Linf":
        m.eps = pyo.Var(domain=pyo.NonNegativeReals)
        m.linf = pyo.ConstraintList()
        for t_ in terms:
            m.linf.add(m.eps >= block_expr(t_))
        m.obj = pyo.Objective(expr=m.eps, sense=pyo.minimize)
    else:
        raise ValueError(f"unsupported norm {norm!r}")

    solver_name = solver_cfg.get("name", "gurobi")
    if solver_name == "highs":
        return _solve_with_highs(m, x, in_dim, job, timings, t0, t)

    opt = pyo.SolverFactory("gurobi_persistent")
    opt.set_instance(m)
    gm = opt._solver_model
    gm.Params.OutputFlag = solver_cfg["output_flag"]
    gm.Params.Threads = solver_cfg["threads"]
    gm.Params.Seed = solver_cfg["seed"]
    gm.Params.IntFeasTol = solver_cfg["int_feas_tol"]
    gm.Params.FeasibilityTol = solver_cfg["feasibility_tol"]
    if solver_cfg.get("time_limit_s"):
        gm.Params.TimeLimit = solver_cfg["time_limit_s"]

    size = _model_size(gm)
    timings["t_build"] = time.perf_counter() - t

    # Root LP relaxation, solved as a SEPARATE model purely for
    # instrumentation -- exactly as milp_lgn._root_relaxation does, and
    # likewise NOT counted in solve time.
    root_bound = None
    root_iters = None
    if job.get("collect_root_relaxation", True):
        try:
            relaxed = gm.relax()
            relaxed.Params.OutputFlag = 0
            relaxed.Params.Threads = solver_cfg["threads"]
            relaxed.optimize()
            from gurobipy import GRB as _GRB
            root_bound = float(relaxed.ObjVal) if relaxed.Status == _GRB.OPTIMAL else None
            root_iters = int(relaxed.IterCount)
            relaxed.dispose()
        except Exception:                              # noqa: BLE001
            pass

    presolved = _presolved_size(gm)

    # --- solve ------------------------------------------------------------
    # `gm` is the RAW gurobipy model (opt._solver_model, gurobi_persistent),
    # so this perf_counter wraps exactly the same call milp_lgn.py wraps
    # (`gm.optimize()`), with no Pyomo write/parse in between. That is what
    # makes the two sides' solve times comparable in the first place.
    t = time.perf_counter()
    gm.optimize()
    timings["t_solve"] = time.perf_counter() - t
    status = int(gm.Status)

    # Gurobi's OWN accounting, recorded alongside our wall clock rather than
    # instead of it:
    #   Runtime -- the solver's internal wall clock. Should track t_solve
    #              closely; a large divergence means Python overhead crept in.
    #   Work    -- DETERMINISTIC work units. Machine-independent and immune to
    #              the scheduling/timer noise WSL2 adds to every wall clock,
    #              so it is the right headline cost metric for this benchmark.
    gurobi_runtime = float(gm.Runtime)
    try:
        gurobi_work = float(gm.Work)
    except AttributeError:          # Work predates Gurobi 9.5; degrade, never guess
        gurobi_work = None

    # --- postprocess ------------------------------------------------------
    t = time.perf_counter()
    status_name = {
        GRB.OPTIMAL: "optimal", GRB.INFEASIBLE: "infeasible",
        GRB.TIME_LIMIT: "timeout", GRB.INF_OR_UNBD: "infeasible",
    }.get(status, "error")

    witness = None
    objective = None
    mip_gap = None
    bound = None
    if status == GRB.OPTIMAL:
        opt.load_vars()
        # Round to exact 0/1: Gurobi returns values within IntFeasTol of
        # integral, and every consumer downstream expects an exact bit vector.
        witness = [1 if pyo.value(x[i]) > 0.5 else 0 for i in range(in_dim)]
        objective = float(gm.ObjVal)
        mip_gap = float(gm.MIPGap)
        bound = float(gm.ObjBound)
    elif status == GRB.TIME_LIMIT and gm.SolCount > 0:
        opt.load_vars()
        witness = [1 if pyo.value(x[i]) > 0.5 else 0 for i in range(in_dim)]
        objective = float(gm.ObjVal)
        mip_gap = float(gm.MIPGap)
        bound = float(gm.ObjBound)
    elif status == GRB.TIME_LIMIT:
        # No incumbent, but the dual bound is still a valid lower bound on r*.
        try:
            bound = float(gm.ObjBound)
        except Exception:                              # noqa: BLE001
            bound = None

    result = {
        "status": status_name,
        "gurobi_status": int(status),
        "objective_self_reported": objective,
        "mip_gap": mip_gap,
        "bound": bound,
        "witness_encoded": witness,
        "formulation": job["formulation"],
        "relax_inputs": relax_inputs,
        "model_stats": {**size, **presolved, "stats_stage": "pre_presolve"},
        "solver_stats": {
            "n_nodes": int(gm.NodeCount),
            "n_simplex_iterations": int(gm.IterCount),
            "n_solver_calls": 1,
            "root_relaxation_bound": root_bound,
            "root_simplex_iterations": root_iters,
            "gurobi_work": gurobi_work,
        },
        "backend_version": _versions(),
    }
    timings["t_postprocess"] = time.perf_counter() - t
    timings["t_wall_total"] = time.perf_counter() - t0
    timings["t_solve_self_reported"] = gurobi_runtime
    result["timings"] = timings
    return result


def _solve_with_highs(m, x, in_dim, job, timings, t0, t_build_start) -> dict:
    """HiGHS path -- a VERIFICATION FALLBACK, not a reported backend.

    It exists because Gurobi's node-locked licence dies whenever WSL2
    reassigns the VM's MAC address, and the encoding still has to be
    checkable when that happens. lgn_benchmark itself carries a HiGHS MILP
    backend (robustness/milp_highs.py) and committed z3-vs-HiGHS runs, so this
    is a solver the project already treats as legitimate -- but the LGN
    reference numbers this harness compares against were produced by GUROBI,
    and mixing solvers in a timing table would be meaningless.

    So: never the default (`solver.name` must be set to "highs" explicitly),
    always carries the `solver_highs_fallback` caveat, and reports no
    Gurobi-specific statistics rather than inventing analogues.
    """
    import pyomo.environ as pyo

    solver_cfg = job["solver"]
    size = _pyomo_model_size(m)
    timings["t_build"] = time.perf_counter() - t_build_start

    opt = pyo.SolverFactory("appsi_highs")
    opt.config.stream_solver = bool(solver_cfg.get("output_flag", 0))
    if solver_cfg.get("time_limit_s"):
        opt.config.time_limit = float(solver_cfg["time_limit_s"])
    opt.highs_options = {"threads": int(solver_cfg["threads"]),
                         "random_seed": int(solver_cfg["seed"]),
                         "mip_feasibility_tolerance": float(solver_cfg["int_feas_tol"]),
                         "primal_feasibility_tolerance": float(solver_cfg["feasibility_tol"])}

    t = time.perf_counter()
    res = opt.solve(m)
    timings["t_solve"] = time.perf_counter() - t

    t = time.perf_counter()
    # SolverFactory("appsi_highs") hands back a legacy-wrapped solver whose
    # solve() returns a SolverResults (termination under .solver), while the
    # APPSI object returns a Results (termination at top level). Accept both
    # rather than pinning one Pyomo shape.
    tc = str(getattr(res, "termination_condition", None)
             or getattr(getattr(res, "solver", None), "termination_condition", "unknown")).lower()
    if "optimal" in tc:
        status_name = "optimal"
    elif "infeasible" in tc:
        status_name = "infeasible"
    elif "maxtimelimit" in tc or "time" in tc:
        status_name = "timeout"
    else:
        status_name = "error"

    witness = objective = None
    relax_inputs = bool(job.get("relax_inputs", False))
    if relax_inputs:
        # A relaxed solution is not a valid encoded input, so there is no
        # witness to return -- only the bound.
        try:
            objective = float(pyo.value(m.obj))
        except Exception:                              # noqa: BLE001
            objective = None
        status_name = status_name
    elif status_name in ("optimal", "timeout"):
        try:
            witness = [1 if pyo.value(x[i]) > 0.5 else 0 for i in range(in_dim)]
            objective = float(pyo.value(m.obj))
        except Exception:                              # noqa: BLE001
            witness = objective = None
            status_name = "error" if status_name == "optimal" else status_name

    result = {
        "status": status_name,
        "solver_termination": tc,
        "objective_self_reported": objective,
        "mip_gap": None, "bound": None,
        "witness_encoded": witness,
        "formulation": job["formulation"],
        "relax_inputs": relax_inputs,
        "model_stats": {**size, "stats_stage": "pre_presolve"},
        "solver_stats": {"n_nodes": None, "n_simplex_iterations": None,
                         "n_solver_calls": 1, "root_relaxation_bound": None},
        "backend_version": _versions(),
        "caveats": ["solver_highs_fallback"],
    }
    timings["t_postprocess"] = time.perf_counter() - t
    timings["t_wall_total"] = time.perf_counter() - t0
    result["timings"] = timings
    return result


def _versions() -> str:
    import omlt
    import pyomo
    parts = [f"omlt {omlt.__version__}", f"pyomo {pyomo.__version__}"]
    try:
        import gurobipy
        parts.append(f"gurobi {gurobipy.__version__}")
    except ImportError:
        pass
    return " / ".join(parts)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    job = json.loads(Path(args.job).read_text())
    try:
        result = solve(job)
    except Exception as exc:                           # noqa: BLE001
        import traceback
        result = {"status": "error",
                  "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc(),
                  "backend_version": _versions()}
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True,
                                         default=_json_default))
    return 0 if result.get("status") != "error" else 1


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


if __name__ == "__main__":
    raise SystemExit(main())
