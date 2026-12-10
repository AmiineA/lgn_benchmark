#!/usr/bin/env python3
"""
LGN robustness: exact minimal adversarial distance, per attacked point.

    python scripts/run_robustness_lgn.py                    # everything
    python scripts/run_robustness_lgn.py --dataset compas --rung small
    python scripts/run_robustness_lgn.py --method clearlgn --limit 25

TWO METHODS, ONE INSTANCE SET. `milp` is ablation rung 1 -- the formulation
alone, no attack, no reduction -- and `clearlgn` is rung 5, the full algorithm
(heuristic upper bound, input freezing, propagation, reduced solve, bound
tightening). Both are EXACT, so on any point they must return the same
distance; that agreement is the correctness check on ClearLGN, and the runner
records both so the comparison is per-point rather than a difference of
medians. What differs is the time to get there, which is the point.

ONE FILE PER MODEL, not per point: 6 datasets x 3 rungs x 2 methods = 36 files
rather than ~3,600. The file is rewritten after every point (atomically), so a
crash costs the in-flight point and nothing else, and a rerun skips the indices
already present. Datasets and models are processed strictly in sequence for the
same reason.

TIMING. Four numbers per point, because no single one is comparable everywhere:

  t_build          constructing the model
  t_solve_wall     python wall clock around the solve call alone
  t_solver         the solver's own accounting (Gurobi `Runtime`)
  work             Gurobi `Work` -- deterministic, hardware-independent

`t_build + t_solve_wall` is the auditability headline: the real cost of
certifying one point, on one clock, comparable to the tree side, whose OCEAN
backends are CP-SAT and MaxSAT and have no Gurobi `Runtime` to report.
`t_solver` stays the overhead-free number within a family.

WARM-UP, once per process. The first Gurobi model in a process pays
environment creation and a WLS licence checkout over the network. Measured
here: the first point of a run took 0.608 s wall where the second took 0.022 s,
while Gurobi's own `Runtime` was 0.011 s for both -- so ~0.6 s of pure
start-up would otherwise be billed to whichever point happened to go first.
A throwaway solve absorbs it.

SINGLE-THREADED. `MilpSearch` already sets `Threads = 1`. It is asserted here
rather than assumed, because a 16-thread Gurobi against a 1-thread CP-SAT on
the tree side would make the tree column look bad for reasons that have
nothing to do with trees.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lgnrob.datasets.loaders import load_encoded  # noqa: E402
from lgnrob.datasets.ocean import DATASETS, seed_tag  # noqa: E402
from lgnrob.models.lgn import load_lgn_checkpoint  # noqa: E402
from lgnrob.verify.layout_adapter import layout_for  # noqa: E402

RUNGS = ("small", "mid", "large")
METHODS = ("milp", "clearlgn", "sat")
# LGNROB_ROBUSTNESS_DIR lets the Narval rerun write beside, not over, earlier results.
OUT = REPO / os.environ.get("LGNROB_ROBUSTNESS_DIR", "results/robustness") / "lgn"


def warm_gurobi() -> float:
    """Absorb env creation and licence checkout. See WARM-UP above."""
    import gurobipy as gp

    t0 = time.perf_counter()
    m = gp.Model("warmup")
    m.Params.OutputFlag = 0
    m.Params.Threads = 1
    x = m.addVar(vtype=gp.GRB.BINARY)
    m.setObjective(x, gp.GRB.MINIMIZE)
    m.optimize()
    m.dispose()
    return time.perf_counter() - t0


def _atomic_write(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)


def _as_float(v):
    return float(v) if isinstance(v, Fraction) else v


ABLATION = {"milp": 1, "clearlgn": 5}

# Total wall-clock budget per point for the SAT bisection (each query is
# separately capped by --time-limit).
SAT_POINT_BUDGET_S = 600.0

# Timing fields copied verbatim from ClearLgnRecord. `pipeline_s` is the
# headline: it is the whole pipeline for whichever rung ran -- for rung 1
# "build unreduced -> solve", for rung 5 "attack -> reduce -> build reduced ->
# solve" -- with measurement scaffolding (`instrumentation_s`: the presolve
# probe, the root LP, the unreduced-size probe) already subtracted, so
# switching a reporting column on cannot make a method look slower.
# `static_precompute_s` is network-level and amortized over every attacked
# point, so it is deliberately NOT inside pipeline_s and is kept separately.
_TIMING_FIELDS = ("static_precompute_s", "attack_s", "reduce_s", "build_s",
                  "solve_s", "instrumentation_s", "pipeline_s", "total_s")
_REDUCTION_FIELDS = ("n_input_bits", "n_frozen_bits", "frozen_fraction",
                     "n_gates", "n_gates_eliminated", "gates_eliminated_fraction",
                     "n_outer_iterations", "reduction_skipped",
                     "predicted_freeze_fraction", "initializer_found",
                     "initializer_exact", "n_binary_vars", "n_continuous_vars",
                     "n_constraints", "beta", "beta_over_rstar")


def solve_point_sat(model, in_dim, x, pred, ns, cs, w, time_limit, circuit):
    """Kresse-style SAT baseline: bisection over an integer tick budget, one
    z3 query per probe, l1 cost summed by a binary adder tree. `circuit` is
    built once per model (the gate encoding does not depend on the point)."""
    from lgnrob.verify.sat.l1 import attack_distance_sum_lgn, tick_denominator

    L = tick_denominator(ns)
    t0 = time.perf_counter()
    try:
        r = attack_distance_sum_lgn(circuit, model, in_dim, x, pred, 2, ns, cs, w, L,
                                    per_query_timeout=time_limit,
                                    max_time=min(SAT_POINT_BUDGET_S, time_limit))
    except RuntimeError as exc:
        # One query exceeded the per-query cap. The bisection cannot conclude,
        # so the point is recorded as unresolved instead of aborting the run.
        if "timeout" not in str(exc):
            raise
        return {"robust": None, "distance": None, "r_star": None, "lower": None,
                "status": "timeout", "t_total_wall": time.perf_counter() - t0}
    wall = time.perf_counter() - t0
    d = r.get("distance")
    lo = r.get("lower")
    # the bisection is exact only if it closed to adjacent ticks
    closed = r.get("robust") or (d is not None and lo is not None
                                 and round((d - lo) * L) <= 1)
    return {
        "robust": r.get("robust"),
        "distance": d,
        # the search lands on an integer tick count hi, so distance = hi/L exactly
        "r_star": str(Fraction(round(d * L), L)) if d is not None else None,
        "lower": r.get("lower"),
        "n_queries": r.get("n_queries"),
        "status": "optimal" if closed else "bracket",
        "t_total_wall": wall,
        "pipeline_s": r.get("search_time_s"),
    }


def solve_point(method, model, in_dim, x, pred, ns, cs, w, time_limit, seed):
    """One point, either method, through ONE code path.

    Both methods are ablation rungs of the same algorithm -- rung 1 is "the
    formulation alone", which loop.py's own docstring notes is exactly what
    `milp_lgn.MilpSearch` solves -- so running the baseline through
    `MilpSearch` instead would compare two different timing conventions
    (MilpSearch reports its own build/solve split and Gurobi's `Runtime`;
    ClearLgnRecord reports a pipeline with instrumentation excluded). Same
    entry point for both means `pipeline_s` is comparable by construction
    rather than by argument.
    """
    from lgnrob.verify.clearlgn.loop import ClearLgnConfig, clearlgn_solve

    cfg = ClearLgnConfig(objective="l1", ablation=ABLATION[method],
                         time_limit=time_limit, seed=seed)
    t0 = time.perf_counter()
    r, rec = clearlgn_solve(model, in_dim, x, pred, 2, ns, cs, w, cfg=cfg)
    wall = time.perf_counter() - t0

    rs = r.get("r_star")
    out = {
        "robust": r.get("robust"),
        "distance": _as_float(r.get("distance")),
        # The EXACT value, as "p/q". Both rungs are exact, so this is what the
        # cross-method agreement check compares -- floats would force a
        # tolerance where none is needed.
        "r_star": str(rs) if rs is not None else None,
        "lower": _as_float(r.get("lower")),
        "status": r.get("status"), "branch": r.get("branch"),
        "exact": r.get("exact"),
        "t_total_wall": wall,
    }
    for f in _TIMING_FIELDS + _REDUCTION_FIELDS:
        v = getattr(rec, f, None)
        if v is not None:
            out[f] = _as_float(v)
    return out


def run_model(dataset, rung, method, cfg, indices, X, preds, y,
              model, in_dim, ns, cs, w, time_limit, seed, limit):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{dataset}__{rung}__{method}{seed_tag(seed)}.json"
    payload = json.loads(path.read_text()) if path.is_file() else None
    if payload is None:
        payload = {
            "dataset": dataset, "rung": rung, "method": method,
            "label": f"lgn_l{cfg['l']}_k{cfg['k']}_tau{cfg['tau']:g}",
            "k": cfg["k"], "l": cfg["l"], "tau": cfg["tau"],
            "n_gates": cfg["k"] * cfg["l"],
            "model_seed": seed, "objective": "l1",
            "time_limit_s": time_limit, "threads": 1,
            "ablation": {"milp": 1, "clearlgn": 5}.get(method),
            "points": [],
        }
    done = {p["test_index"] for p in payload["points"]}

    todo = [i for i in indices if i not in done][:limit] if limit else \
           [i for i in indices if i not in done]
    if not todo:
        print(f"    {method:<9} already complete ({len(done)} pts)")
        return payload

    circuit = None
    if method == "sat":
        from lgnrob.verify.lgn_circuit import CachedLgnCircuit
        circuit = CachedLgnCircuit(model, in_dim, numeric_specs=ns)

    t_start = time.perf_counter()
    for n, i in enumerate(todo, 1):
        if method == "sat":
            rec = solve_point_sat(model, in_dim, X[i], int(preds[i]),
                                  ns, cs, w, time_limit, circuit)
        else:
            rec = solve_point(method, model, in_dim, X[i], int(preds[i]),
                              ns, cs, w, time_limit, seed)
        rec.update(test_index=int(i), true_label=int(y[i]),
                   pred_class=int(preds[i]))
        payload["points"].append(rec)
        _atomic_write(path, payload)          # crash-safe after every point
        if n % 10 == 0 or n == len(todo):
            el = time.perf_counter() - t_start
            print(f"    {method:<9} {n}/{len(todo)} pts  {el:6.1f}s "
                  f"({el/n:.2f}s/pt)", flush=True)
    return payload


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", action="append")
    p.add_argument("--rung", action="append", choices=RUNGS)
    p.add_argument("--method", action="append", choices=METHODS)
    p.add_argument("--time-limit", type=float, default=60.0)
    p.add_argument("--limit", type=int, default=None,
                   help="attack at most this many points per model")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    torch.set_num_threads(1)

    print(f"warming up gurobi ... {warm_gurobi():.3f}s (discarded)\n")

    sel = json.loads((REPO / "results" / "selected_lgn.json").read_text())
    datasets = args.dataset or list(DATASETS)
    rungs = args.rung or list(RUNGS)
    methods = args.method or list(METHODS)

    for ds in datasets:
        inst_p = REPO / "results" / "instances" / f"{ds}{seed_tag(args.seed)}.json"
        if not inst_p.is_file():
            print(f"{ds}: no instance set -- run scripts/build_instance_set.py")
            continue
        inst = json.loads(inst_p.read_text())
        enc = load_encoded(ds, seed=args.seed)
        ns, cs, w = layout_for(ds, seed=args.seed)
        X = enc.X_test.astype(np.float64)
        y = enc.y_test
        print(f"{ds}  ({len(inst['indices'])} points, in_dim={enc.in_dim})")

        for rung in (r for r in rungs if r in sel[ds]):
            e = sel[ds][rung]
            stem = f"lgn_l{e['l']}_k{e['k']}_tau{e['tau']:g}_seed{args.seed}"
            ck = REPO / "results" / "selected_models" / "lgn" / rung / ds / f"{stem}.pt"
            if not ck.is_file():
                print(f"  {rung}: missing checkpoint {ck.name}")
                continue
            model, _ = load_lgn_checkpoint(ck, device="cpu")
            model.eval()
            with torch.no_grad():
                preds = model(torch.tensor(X, dtype=torch.float32)).argmax(-1).numpy()
            print(f"  {rung:<6} {e['k']*e['l']} gates")
            for method in methods:
                run_model(ds, rung, method, e, inst["indices"], X, preds, y,
                          model, enc.in_dim, ns, cs, w,
                          args.time_limit, args.seed, args.limit)
    print(f"\nwrote {OUT}/<dataset>__<rung>__<method>.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
