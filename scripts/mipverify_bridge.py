"""
Python side of the MIPVerify reference (scripts/mipverify_runner.jl).

`solve_points` runs one Julia process per point (so a total wall-time cap
can be enforced) and returns one record per point in the schema the other runners use. Every
witness is checked here, independently of MIPVerify: it lies in [0,1]^n, the
network classifies it as required, and its L1 distance equals the reported
objective.

The query is MIPVerify's own: continuous inputs, unweighted L1, no encoding
constraints. On MNIST (one bit per pixel, unit cost) this is exactly our
relaxed-input query; on tabular data it is looser still, so only its times are
comparable there, not its distances.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from audit_common import Contended
from lgnrob.models.relu import relu_classes, relu_forward

REPO = Path(__file__).resolve().parent.parent
RUNNER = REPO / "scripts" / "mipverify_runner.jl"
PROJECT_ENV = Path(os.environ.get("MIPVERIFY_ENV", REPO / "external" / "mipverify_env"))
JULIA = os.environ.get("JULIA", "julia")


def _run_julia(job, cap):
    """One Julia process on job's points; returns (results, proc or None if
    killed). Raises Contended if it was killed before it started on a point:
    Julia's own start-up filled the cap, which says nothing about the point."""
    with tempfile.TemporaryDirectory() as td:
        jp, rp = Path(td) / "job.json", Path(td) / "out.json"
        jp.write_text(json.dumps(job))
        try:
            proc = subprocess.run([JULIA, f"--project={PROJECT_ENV}", str(RUNNER),
                                   str(jp), str(rp)], capture_output=True, text=True,
                                  timeout=cap)
        except subprocess.TimeoutExpired:
            proc = None
        try:
            res = json.loads(rp.read_text())["results"] if rp.is_file() else []
        except json.JSONDecodeError:
            # Killed at the cap while writing its result file: the file is
            # empty or cut short, which means no result, as for no file.
            if proc is not None:
                raise
            res = []
        if proc is None and not Path(f"{rp}.started").is_file():
            raise Contended(f"Julia did not finish starting within {cap:.0f}s")
    return res, proc


def solve_points(weights_npz, coefs, inter, model_id, points, time_limit,
                 feasibility_tol=1e-9, tightening="lp", tightening_time_limit=20.0,
                 margin=1e-6, point_cap=None, log=print):
    """points: [{"idx", "x", "pred", "target" (None = untargeted)}].
    feasibility_tol: Gurobi FeasibilityTol of the main MIP.

    point_cap (seconds, default env MIPVERIFY_POINT_CAP or 600): total wall
    time per point, bound tightening included. MIPVerify only limits each
    optimizer call (time_limit for the main MIP, tightening_time_limit per
    bound LP), so on wide networks the bounds alone can take hours. Each point
    runs in its own Julia process; one that passes the cap is killed and
    recorded as TOTAL_TIME_LIMIT. Julia start-up and the warm-up solve are
    not charged to the point: the cap allows START_ALLOWANCE extra seconds.
    """
    if not points:
        return []
    if point_cap is None:
        point_cap = float(os.environ.get("MIPVERIFY_POINT_CAP", 600))
    START_ALLOWANCE = float(os.environ.get("MIPVERIFY_START_ALLOWANCE", 180))
    out = []
    for p in points:
        job = {"weights": str(weights_npz), "model_id": model_id,
               "time_limit": time_limit, "feasibility_tol": feasibility_tol,
               "tightening": tightening,
               "tightening_time_limit": tightening_time_limit, "margin": margin,
               "points": [{"idx": int(p["idx"]), "x": np.asarray(p["x"], float).tolist(),
                           "pred": int(p["pred"]),
                           "target": None if p["target"] is None else int(p["target"])}]}
        res, proc = _run_julia(job, point_cap + START_ALLOWANCE)
        if proc is not None:
            for line in proc.stdout.splitlines():
                if not line.startswith(("Set parameter", "Academic license", "WLS")):
                    log(line)
        if not res:
            if proc is None:
                out.append({"test_index": int(p["idx"]), "status": "TOTAL_TIME_LIMIT",
                            "distance": None, "lower": None, "pipeline_s": point_cap,
                            "exact": False, "tightening": tightening, "margin": margin,
                            "point_cap_s": point_cap})
                continue
            raise RuntimeError(f"MIPVerify failed on idx={p['idx']}\n"
                               f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
        r = res[0]
        rec = {"test_index": int(r["idx"]), "status": r["solve_status"],
               "distance": r.get("distance"), "lower": r.get("objective_bound"),
               "pipeline_s": r["wall_s"], "solve_s": r.get("solve_s"),
               "node_count": r.get("node_count"), "n_binary_vars": r.get("n_binary_vars"),
               "tightening": tightening, "margin": margin, "point_cap_s": point_cap}
        rec["exact"] = r["solve_status"] == "OPTIMAL"
        if r["wall_s"] > point_cap:
            # finished inside the start-up allowance but past the cap: the
            # same outcome as a killed point, so every point has one budget
            rec.update(status="TOTAL_TIME_LIMIT", exact=False,
                       solver_status_past_cap=r["solve_status"])
        w = r.get("witness")
        if w is not None:
            w = np.asarray(w, dtype=np.float64)
            x = np.asarray(p["x"], dtype=np.float64)
            if w.min() < -1e-7 or w.max() > 1 + 1e-7:
                raise AssertionError(f"idx={r['idx']}: witness leaves [0,1]")
            got = int(relu_classes(relu_forward(coefs, inter, w[None]))[0])
            ok = got == p["target"] if p["target"] is not None else got != p["pred"]
            if not ok:
                raise AssertionError(f"idx={r['idx']}: witness classified {got}")
            d = float(np.abs(w - x).sum())
            if abs(d - r["distance"]) > 1e-5 * max(1.0, d):
                raise AssertionError(f"idx={r['idx']}: witness L1 {d} != objective {r['distance']}")
            rec["witness_verified"] = True
        out.append(rec)
    return out
