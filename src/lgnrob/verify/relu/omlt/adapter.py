"""
OMLT backend adapter. Runs in the TOP environment.

Responsibilities, and nothing else:
  1. build the job file (the objective as coefficients, the domain
     constraints as index lists, the flip row as a sense and rhs, the solver
     settings from config/solver.yaml);
  2. launch `backends/omlt/entrypoint.py` in the OMLT venv as a subprocess;
  3. validate the returned witness with common/validate.py and recompute the
     objective with common/distance.py;
  4. assemble a common/schema.py Result.

Step 3 is the point. The backend's own objective value NEVER becomes
`Result.objective` -- it is recorded as `objective_self_reported` and the
authoritative number is recomputed here from the witness. If the two disagree
by more than the configured tolerance, the result is marked invalid and says
why.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

from common import config  # noqa: E402
from common.distance import block_cost_terms  # noqa: E402
from common.encoding import domain_constraints  # noqa: E402
from common.flip import relu_flip_constraint  # noqa: E402
from common.schema import Instance, ModelStats, Result, SolverStats, Timings  # noqa: E402
from common.timing import median_and_mad, thread_pinning_env, pinning_available, taskset_prefix  # noqa: E402
from common.validate import validate_witness  # noqa: E402

BACKEND = "omlt"
VENV_PYTHON = REPO_ROOT / ".venvs" / "omlt" / "bin" / "python"
ENTRYPOINT = REPO_ROOT / "backends" / "omlt" / "entrypoint.py"

DEFAULT_FORMULATION = "relu_bigm"


def available() -> bool:
    """Whether this backend can run at all. Every backend is independently
    skippable -- a missing venv must never block the rest of the harness."""
    return VENV_PYTHON.is_file() and ENTRYPOINT.is_file()


def build_job(instance: Instance, onnx_path: Path, formulation: str,
              input_bounds: list[tuple[float, float]] | None = None,
              relax_inputs: bool = False) -> dict:
    """Everything the entrypoint needs, as data.

    `input_bounds` defaults to [0,1] per bit. It is an explicit argument
    because OMLT fixes big-M coefficients from these bounds at BUILD time, so
    a future budget-based input freezing has to narrow them here, before the
    block exists -- not afterwards.
    """
    specs = list(instance.feature_schema)
    in_dim = specs[-1].stop
    if input_bounds is None:
        input_bounds = [(0.0, 1.0)] * in_dim

    flip = relu_flip_constraint(instance.pred_class, instance.logit_scale,
                                instance.tie_delta_rel)
    return {
        "instance": instance.to_dict(),
        "in_dim": in_dim,
        "onnx_path": str(onnx_path),
        "model_id": instance.model_id,
        "formulation": formulation,
        "input_bounds": [list(b) for b in input_bounds],
        "domain_constraints": domain_constraints(specs),
        "cost_terms": block_cost_terms(instance.x0_decoded, specs,
                                       instance.categorical_mismatch_cost),
        "flip_constraint": {"sense": flip.sense, "rhs": flip.rhs,
                            "target_class": flip.target_class,
                            "strict_direction": flip.strict_direction},
        "solver": config.gurobi_params(instance.time_limit_s),
        "collect_root_relaxation": True,
        "relax_inputs": relax_inputs,
    }


def _run_subprocess(job: dict, workdir: Path, pin_cpu: int | None = 0
                    ) -> tuple[dict, float, bool]:
    """One entrypoint invocation. Returns (result, cpu_seconds, pinned)."""
    job_path = workdir / "job.json"
    out_path = workdir / "result.json"
    job_path.write_text(json.dumps(job, default=_json_default))

    cfg = config.timing_params()
    env = thread_pinning_env(cfg["env_pins"]) if cfg.get("pin_threads") else dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    prefix = taskset_prefix(pin_cpu) if (cfg.get("pin_threads") and pin_cpu is not None) else []
    pinned = bool(prefix) and pinning_available()

    before = os.times()
    proc = subprocess.run(
        [*prefix, str(VENV_PYTHON), str(ENTRYPOINT),
         "--job", str(job_path), "--out", str(out_path)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))
    after = os.times()
    cpu = (after.children_user - before.children_user) + \
          (after.children_system - before.children_system)

    if not out_path.is_file():
        return ({"status": "error",
                 "error": f"entrypoint produced no output (exit {proc.returncode})",
                 "stderr": proc.stderr[-4000:]}, cpu, pinned)
    return json.loads(out_path.read_text()), cpu, pinned


def _median_or_none(values) -> float | None:
    """Median of the non-None values, or None if there are none.

    `median_and_mad([])` returns nan, which would serialise as the literal
    `NaN` -- not valid JSON, and silently unreadable downstream. A missing
    measurement must stay missing.
    """
    present = [v for v in values if v is not None]
    return median_and_mad(present)[0] if present else None


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def run(instance: Instance, onnx_path: Path, coefs, intercepts,
        formulation: str = DEFAULT_FORMULATION,
        warmups: int | None = None, repeats: int | None = None,
        env_provenance: dict | None = None,
        solver_name: str = "gurobi", pin_cpu: int | None = 0) -> Result:
    """Solve one instance, with warm-up and repeats, and validate the answer.

    `pin_cpu` selects WHICH core every solve is pinned to. It matters for
    more than tidiness: two runs pinned to the SAME core timeshare it, and the
    measured solve times inflate accordingly -- observed at 2.2x when two
    sweeps were launched concurrently, both defaulting to core 0. Concurrent
    runs must therefore be given distinct cores, and `None` disables pinning
    (reproducible timings are then not claimed).

    `solver_name="highs"` is a VERIFICATION FALLBACK for when Gurobi's
    node-locked licence is unusable (WSL2 reassigns the VM's MAC and the
    hostid stops matching). It is never the default, and any result produced
    that way carries the `solver_highs_fallback` caveat -- the LGN reference
    numbers were produced by Gurobi, so a HiGHS timing is not comparable to
    them and must not appear in the same table.
    """
    if not available():
        raise RuntimeError(
            f"the OMLT venv is missing at {VENV_PYTHON}; run `make setup-omlt`. "
            f"This backend is independently skippable -- the rest of the harness "
            f"runs without it.")

    warmups = config.warmups(BACKEND) if warmups is None else warmups
    repeats = config.repeats(BACKEND) if repeats is None else repeats
    tol = float(config.validation_params()["objective_tol"])

    job = build_job(instance, onnx_path, formulation)
    job["solver"]["name"] = solver_name

    raw_runs: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="omlt_job_") as tmp:
        workdir = Path(tmp)
        # Warm-up results are DISCARDED, never averaged in: the first call in
        # a fresh process pays Gurobi licence init and every import.
        for _ in range(warmups):
            _run_subprocess(job, workdir, pin_cpu)
        for _ in range(repeats):
            raw, cpu, pinned = _run_subprocess(job, workdir, pin_cpu)
            raw["_cpu_s"] = cpu
            raw["_pinned"] = pinned
            raw_runs.append(raw)

    last = raw_runs[-1]
    if last.get("status") == "error":
        return Result(
            instance_id=instance.instance_id, backend=BACKEND,
            backend_version=last.get("backend_version", "unknown"), commit_hash=None,
            result_kind="exact", status="error", input_domain="discrete",
            objective=None, norm=instance.norm, formulation=formulation,
            validated=False,
            validation_error=last.get("error", "") + "\n" + last.get("stderr", "")[-2000:],
            env=env_provenance or {}, repeats=repeats, warmups=warmups,
        )

    # Every measured repeat must agree on the answer; if they do not, the
    # solve is not deterministic and no aggregate is meaningful.
    objectives = {round(r["objective_self_reported"], 12) if r["objective_self_reported"]
                  is not None else None for r in raw_runs}
    nondeterministic = len(objectives) > 1

    timings_all = [r["timings"] for r in raw_runs]
    agg = {}
    for key in ("t_adapt", "t_build", "t_solve", "t_postprocess", "t_wall_total"):
        med, mad = median_and_mad([t[key] for t in timings_all])
        agg[key] = (med, mad)
    cpu_med, cpu_mad = median_and_mad([r["_cpu_s"] for r in raw_runs])

    timings = Timings(
        t_adapt=agg["t_adapt"][0], t_build=agg["t_build"][0],
        t_solve=agg["t_solve"][0], t_postprocess=agg["t_postprocess"][0],
        t_wall_total=agg["t_wall_total"][0], t_cpu_process=cpu_med,
        # Gurobi does not expose a build/solve split of its own beyond what we
        # already measure, so these stay None rather than being filled with a
        # duplicate of our own number.
        # Gurobi's own Runtime, kept ALONGSIDE our perf_counter rather than
        # replacing it. Because `gm` is the raw gurobipy model, the two wrap
        # the same call and should agree closely; a divergence is the signal
        # that Python overhead has crept into the measured region.
        t_build_self_reported=None,
        t_solve_self_reported=_median_or_none(
            [t.get("t_solve_self_reported") for t in timings_all]),
    )

    ms = last["model_stats"]
    ss = last["solver_stats"]

    # --- validation: the backend's answer is never taken on trust ----------
    witness = last.get("witness_encoded")
    objective = None
    validated = False
    validation_error = None
    witness_decoded = None
    flip_to_class = None

    if witness is not None:
        v = validate_witness(np.asarray(witness), instance, coefs, intercepts,
                             last.get("objective_self_reported"), objective_tol=tol)
        validated = v.ok
        validation_error = v.error
        objective = v.recomputed_objective
        witness_decoded = v.witness_decoded
        flip_to_class = v.witness_class
    elif last.get("status") == "infeasible":
        # Genuinely robust: no valid input of any distance flips the class.
        validated = True

    if nondeterministic:
        validated = False
        validation_error = ((validation_error or "") +
                            f" repeats disagreed on the objective: {sorted(objectives)}")

    status = last["status"]
    caveats = list(last.get("caveats", []))
    if not raw_runs[-1].get("_pinned"):
        caveats.append("thread_pinning_unavailable")
    if status == "timeout":
        caveats.append("time_limit_reached")

    return Result(
        instance_id=instance.instance_id, backend=BACKEND,
        backend_version=last["backend_version"], commit_hash=None,
        # OMLT+Gurobi solves the discrete problem to proven optimality, so an
        # OPTIMAL status is exact. A timeout with an incumbent is an upper
        # bound and must never be reported as exact.
        result_kind="exact" if status == "optimal" else (
            "upper_bound" if status == "timeout" and witness is not None else "exact"),
        status=status, input_domain="discrete",
        objective=objective,
        objective_self_reported=last.get("objective_self_reported"),
        mip_gap=last.get("mip_gap"), bound=last.get("bound"),
        witness_encoded=witness, witness_decoded=witness_decoded,
        flip_to_class=flip_to_class,
        formulation=formulation, norm=instance.norm,
        timings=timings, repeats=repeats, warmups=warmups,
        timings_all=timings_all,
        timing_mad={k: v[1] for k, v in agg.items()} | {"t_cpu_process": cpu_mad},
        model_stats=ModelStats(
            n_binary_vars=ms.get("n_binary_vars"),
            n_continuous_vars=ms.get("n_continuous_vars"),
            n_constraints=ms.get("n_constraints"),
            n_nonzeros=ms.get("n_nonzeros"),
            stats_stage=ms.get("stats_stage", "pre_presolve"),
        ),
        solver_stats=SolverStats(
            n_nodes=ss.get("n_nodes"),
            n_simplex_iterations=ss.get("n_simplex_iterations"),
            n_solver_calls=ss.get("n_solver_calls"),
            root_relaxation_bound=ss.get("root_relaxation_bound"),
            root_simplex_iterations=ss.get("root_simplex_iterations"),
            # Aggregated across repeats by median, like every other cost
            # number: Work is deterministic per solve, but the repeats are
            # separate processes and a stray one must not skew the report.
            gurobi_work=_median_or_none(
                [r.get("solver_stats", {}).get("gurobi_work") for r in raw_runs]),
        ),
        validated=validated, validation_error=validation_error,
        env=env_provenance or {},
        thread_pinning_ok=bool(raw_runs[-1].get("_pinned")),
        caveats=caveats,
    )
