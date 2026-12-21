#!/usr/bin/env python3
"""
LGN robustness: exact minimal adversarial distance, per attacked point.

    python scripts/run_robustness_lgn.py                    # milp + clearlgn, every model
    python scripts/run_robustness_lgn.py --dataset compas --rung small
    python scripts/run_robustness_lgn.py --method clearlgn --limit 25

TWO METHODS, ONE INSTANCE SET. `milp` is ablation rung 1 -- the formulation
alone, no attack, no reduction -- and `clearlgn` is rung 5, the full algorithm
(heuristic upper bound, input freezing, propagation, reduced solve, bound
tightening). Both are EXACT, so on any point they must return the same
distance; that agreement is the correctness check on ClearLGN, and the runner
records both so the comparison is per-point rather than a difference of
medians. What differs is the time to get there, which is the point.
The comparison with MaxSAT and CP-SAT is scripts/compare_solvers.py.

ONE FILE PER (dataset, rung, method, seed), not per point. The file is
rewritten after every point (atomically), so a
crash costs the in-flight point and nothing else, and a rerun skips the indices
already present. Datasets and models are processed strictly in sequence for the
same reason.

TIMING. `pipeline_s` is the audit time of a point: the whole pipeline of the
rung that ran (rung 1: build, solve; rung 5: attack, reduce, build, solve),
with measurement scaffolding excluded. Its stages (attack_s, reduce_s,
build_s, solve_s) are recorded beside it, and `t_total_wall` is the wall clock
around the whole call. See _TIMING_FIELDS below.

WARM-UP, once per process. The first Gurobi model in a process pays
environment creation and a WLS licence checkout over the network. Measured
here: the first point of a run took 0.608 s wall where the second took 0.022 s,
while Gurobi's own `Runtime` was 0.011 s for both -- so ~0.6 s of pure
start-up would otherwise be billed to whichever point happened to go first.
A throwaway solve absorbs it.

SINGLE-THREADED. clearlgn_solve sets Gurobi's `Threads = 1` and the file
header records it, so that no family's times benefit from parallelism the
others do not get.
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

from audit_common import atomic_write, warm_gurobi, with_licence_retry  # noqa: E402
from sizes import RUNGS, lgn_name  # noqa: E402
from lgnrob.datasets.loaders import load_encoded  # noqa: E402
from lgnrob.datasets.ocean import DATASETS, seed_tag  # noqa: E402
from lgnrob.models.lgn import load_lgn_checkpoint  # noqa: E402
from lgnrob.verify.layout_adapter import layout_for  # noqa: E402

METHODS = ("milp", "clearlgn")
# LGNROB_ROBUSTNESS_DIR lets a rerun write beside, not over, earlier results.
OUT = REPO / os.environ.get("LGNROB_ROBUSTNESS_DIR", "results/robustness") / "lgn"


def _as_float(v):
    return float(v) if isinstance(v, Fraction) else v


ABLATION = {"milp": 1, "clearlgn": 5}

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


# Solver statistics recorded when `solver_stats` is on (the study and MNIST
# runners): they need the root relaxation, which costs an extra LP solve
# (counted in instrumentation_s, never in pipeline_s).
_SOLVER_FIELDS = ("root_relaxation_bound", "root_gap", "node_count",
                  "simplex_iterations", "n_nonzeros", "mip_gap", "witness_verified")


def solve_point(method, model, in_dim, x, pred, ns, cs, w, time_limit, seed, *,
                n_classes=2, target_class=None, feas_tol=1e-9, solver_stats=False):
    """One point, either method, through ONE code path -- also for the study
    (audit_study.py) and MNIST (run_robustness_images_targeted.py) runners.

    Both methods are ablation rungs of the same algorithm (rung 1 is the
    formulation alone), so both go through clearlgn_solve and `pipeline_s`
    is measured the same way for both by construction. `target_class` makes
    the query targeted (closest x classified as that class).
    """
    from lgnrob.verify.clearlgn.loop import ClearLgnConfig, clearlgn_solve

    cfg = ClearLgnConfig(objective="l1", ablation=ABLATION[method],
                         time_limit=time_limit, seed=seed, target_class=target_class,
                         feasibility_tol=feas_tol, root_relaxation=solver_stats)
    t0 = time.perf_counter()
    r, rec = with_licence_retry(clearlgn_solve, model, in_dim, x, pred, n_classes,
                                ns, cs, w, cfg=cfg)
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
    for f in _TIMING_FIELDS + _REDUCTION_FIELDS + (_SOLVER_FIELDS if solver_stats else ()):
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
            "label": lgn_name(cfg['l'], cfg['k'], cfg['tau']),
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

    t_start = time.perf_counter()
    for n, i in enumerate(todo, 1):
        rec = solve_point(method, model, in_dim, X[i], int(preds[i]),
                          ns, cs, w, time_limit, seed)
        rec.update(test_index=int(i), true_label=int(y[i]),
                   pred_class=int(preds[i]))
        payload["points"].append(rec)
        atomic_write(path, payload)          # crash-safe after every point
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
    p.add_argument("--method", action="append", choices=METHODS,
                   help="default: both")
    p.add_argument("--time-limit", type=float, default=60.0)
    p.add_argument("--limit", type=int, default=None,
                   help="attack at most this many points per model")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    torch.set_num_threads(1)

    print(f"warming up gurobi ... {with_licence_retry(warm_gurobi):.3f}s (discarded)\n")

    sel = json.loads((REPO / "results" / "selected_lgn.json").read_text())
    datasets = args.dataset or list(DATASETS)
    rungs = args.rung or list(RUNGS)
    methods = args.method or list(METHODS)

    missing = []          # any missing input makes the run exit 1
    for ds in datasets:
        inst_p = REPO / "results" / "instances" / f"{ds}{seed_tag(args.seed)}.json"
        if not inst_p.is_file():
            print(f"{ds}: no instance set -- run scripts/build_instance_set.py")
            missing.append(str(inst_p))
            continue
        inst = json.loads(inst_p.read_text())
        enc = load_encoded(ds, seed=args.seed)
        ns, cs, w = layout_for(ds, seed=args.seed)
        X = enc.X_test.astype(np.float64)
        y = enc.y_test
        print(f"{ds}  ({len(inst['indices'])} points, in_dim={enc.in_dim})")

        for rung in (r for r in rungs if r in sel[ds]):
            e = sel[ds][rung]
            stem = lgn_name(e['l'], e['k'], e['tau'], args.seed)
            ck = REPO / "results" / "selected_models" / "lgn" / rung / ds / f"{stem}.pt"
            if not ck.is_file():
                print(f"  {rung}: missing checkpoint {ck.name}")
                missing.append(str(ck))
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
    if missing:
        print("\nMISSING INPUTS:\n  " + "\n  ".join(missing))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
