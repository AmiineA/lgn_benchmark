#!/usr/bin/env python3
"""
Which exact solver audits an LGN best? The plain MILP (Gurobi), MaxSAT (RC2 with
Gluecard) and constraint programming (CP-SAT) on the same networks, points and
clock, one thread each.

    python scripts/compare_solvers.py --suite scaling --list
    python scripts/compare_solvers.py --suite scaling --task-id 12
    python scripts/compare_solvers.py --suite scaling --todo

Suites
  tabular  the benchmark LGNs: 5 datasets, 3 sizes, 10 seeds, the shared points
           of results/instances/, 60 s. One task per (dataset, seed), which runs
           the three sizes and the three methods.
  scaling  the depth and width sweeps on Adult and Credit Card (the study LGNs
           matched in memory with ReLU networks), 3 seeds, 50 points, 600 s.
           One task per (network, method).
  mnist    the MNIST benchmark LGNs, 3 sizes, 10 seeds, 50 images with a target
           class each, 600 s. One task per (network, method); tasks 0-29 are the
           large networks.

Output: results/solver_comparison/<suite>/<network>__<method>.json, rewritten
after every point; a rerun skips the points already there. The header describes
the network (size, gate types, live gates, fan-out) and the software; each point
has the record of lgnrob/verify/sat/result.py (parts of the time, traces of the
bounds, problem size, solver counters, memory) and what is known of the point
itself (score margin, features changed). A first solve is discarded, so that no
point pays for start-up. A point timed on a shared core is not recorded
(audit_common.uncontended).
"""

import argparse
import datetime
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

import study_config  # noqa: E402
from audit_common import (CONTENDED_EXIT, Contended, atomic_write,  # noqa: E402
                          uncontended, with_licence_retry)
from sizes import RUNGS, lgn_name  # noqa: E402

from lgnrob.datasets.ocean import seed_tag  # noqa: E402

OUT = REPO / "results" / "solver_comparison"
DATASETS = ("adult", "compas", "credit_card", "german_credit", "phishing")
METHODS = ("milp", "maxsat", "cpsat")
TIME_LIMIT = {"tabular": 60.0, "scaling": 600.0, "mnist": 600.0}
# 1e-6 on MNIST, as in the MNIST benchmark; the other two solvers are exact
FEASIBILITY_TOL = {"tabular": 1e-9, "scaling": 1e-9, "mnist": 1e-6}
# The bounds over time cost a few ms per solve for the MILP and CP-SAT, too much
# for audits that last tens of ms. RC2 notes its own at no measurable cost.
TRACE = {"tabular": False, "scaling": True, "mnist": True}
OPTIONS = {"milp": {"seed": 0},
           "maxsat": {"solver": "gc4", "card": "native", "stratified": True},
           "cpsat": {"seed": 0}}
SCALING_POINTS = 50


# ---------------------------------------------------------------- the networks

def networks(suite) -> list[dict]:
    """The networks of a suite, in a fixed order."""
    if suite == "tabular":
        sel = json.loads((REPO / "results" / "selected_lgn.json").read_text())
        out = []
        for ds in DATASETS:
            for seed in range(10):
                for r in RUNGS:
                    e = sel[ds][r]
                    stem = lgn_name(e["l"], e["k"], e["tau"], seed)
                    out.append({"dataset": ds, "seed": seed, "size": r, "tau": e["tau"],
                                "name": f"{ds}__{r}__seed{seed}",
                                "path": REPO / "results" / "selected_models" / "lgn" / r / ds
                                / f"{stem}.pt"})
        return out
    if suite == "scaling":
        from train_study import out_dir, stem
        out = []
        for c in study_config.cells("lgn"):
            if c["group"] == "mem":
                s, suf = stem("lgn", c)
                out.append({"dataset": c["dataset"], "seed": c["seed"], "l": c["l"], "k": c["k"],
                            "tau": c["tau"], "name": f"{c['dataset']}__{s}",
                            "path": out_dir("lgn", c) / c["dataset"] / f"{s}{suf}"})
        return out
    from run_robustness_images_targeted import bench_models
    paths = bench_models()
    return [{"dataset": "mnist", "seed": s, "size": r, "name": f"mnist__{r}__seed{s}",
             "path": paths[f"lgn_{r}_seed{s}"]}
            for r in reversed(RUNGS) for s in study_config.MNIST_SEEDS
            if f"lgn_{r}_seed{s}" in paths]


def tasks(suite) -> list[list[tuple[dict, str]]]:
    nets = networks(suite)
    if suite == "tabular":
        n = len(RUNGS)
        return [[(net, m) for net in nets[i:i + n] for m in METHODS]
                for i in range(0, len(nets), n)]
    if suite == "mnist":
        return [[(net, m)] for r in reversed(RUNGS) for m in METHODS
                for net in nets if net["size"] == r]
    return [[(net, m)] for m in METHODS for net in nets]


def points(suite, net, y, preds, n_classes) -> list[tuple[int, int | None]]:
    """(test index, target class or None), the same for every method."""
    if suite == "tabular":
        f = REPO / "results" / "instances" / f"{net['dataset']}{seed_tag(net['seed'])}.json"
        return [(i, None) for i in json.loads(f.read_text())["indices"]]
    if suite == "scaling":
        from audit_study import pick_points
        return [(i, None) for i in pick_points(preds, y, net["seed"], SCALING_POINTS)]
    from run_robustness_images_targeted import BENCH_FILE, target_for
    return [(i, target_for(0, i, int(y[i]), n_classes))
            for i in json.loads(BENCH_FILE.read_text())["indices"]]


# ---------------------------------------------------------------- descriptions

def describe(gnet, specs) -> dict:
    from audit_study import lgn_diagnostics

    n, a, b = gnet.n_inputs, np.asarray(gnet.pred_a), np.asarray(gnet.pred_b)
    live = np.zeros(n + len(a), dtype=bool)          # nodes that reach an output
    for g in gnet.output_groups():
        live[np.asarray(g)] = True
    for i in range(len(a) - 1, -1, -1):
        if live[n + i]:
            live[a[i]] = live[b[i]] = True
    fan = np.bincount(np.concatenate([a, b]), minlength=n + len(a))
    return {**lgn_diagnostics(gnet), "n_inputs": n, "n_features": len(specs),
            "n_layers": gnet.n_layers,
            "gates_per_layer": [len(gnet.gates_in_layer(j)) for j in range(1, gnet.n_layers + 1)],
            "n_classes": gnet.n_classes, "class_size": gnet.class_size,
            "live_gates": int(live[n:].sum()), "live_inputs": int(live[:n].sum()),
            "max_fan_out": int(fan.max()), "mean_input_fan_out": float(fan[:n].mean()),
            "network_hash": gnet.network_hash(),
            "feature_encodings": dict(Counter(s.encoding for s in specs))}


def software() -> dict:
    from importlib.metadata import version
    import gurobipy as gp
    import ortools
    import pysat
    import torch
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l), "")
    return {"python": platform.python_version(), "numpy": version("numpy"),
            "torch": torch.__version__, "gurobi": ".".join(map(str, gp.gurobi.version())),
            "pysat": pysat.__version__, "ortools": ortools.__version__, "cpu": cpu,
            "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "started": datetime.datetime.now().isoformat(timespec="seconds")}


def about_point(x, scores, pred, target, witness, ns, cs) -> dict:
    """What makes a point hard, independently of the solver, and what changed."""
    rivals = [c for c in range(len(scores)) if c != pred]
    rival = target if target is not None else max(rivals, key=lambda c: scores[c])
    out = {"scores": [int(s) for s in scores], "margin": int(scores[pred] - scores[rival])}
    if witness is not None:
        w, x = np.asarray(witness), np.asarray(x).astype(int)
        changed = lambda f, n: bool(np.any(w[f.start:f.start + n] != x[f.start:f.start + n]))  # noqa: E731
        out["flipped_bits"] = np.flatnonzero(w != x).tolist()
        out["features_changed"] = sum(changed(f, f.width) for f in ns) \
            + sum(changed(c, c.length) for c in cs)
    return out


# ------------------------------------------------------------------------ run

def solver(method, suite):
    if method == "milp":
        from lgnrob.verify.milp.solve import solve_point
        extra = {"feasibility_tol": FEASIBILITY_TOL[suite], "trace": TRACE[suite]}
    elif method == "maxsat":
        from lgnrob.verify.sat.maxsat import solve_point
        extra = {}
    else:
        from lgnrob.verify.sat.cpsat import solve_point
        extra = {"trace": TRACE[suite]}
    return lambda *a, **k: solve_point(*a, **k, **OPTIONS[method], **extra)


def run(suite, net, method, args) -> None:
    from lgnrob.datasets.loaders import load_encoded
    from lgnrob.models.lgn import load_lgn_checkpoint
    from lgnrob.verify.gatenet import GateNet
    from lgnrob.verify.layout_adapter import layout_from_specs
    from lgnrob.verify.sat.result import memory_mb, reset_peak_memory

    limit = args.time_limit or TIME_LIMIT[suite]
    if not net["path"].is_file():
        raise SystemExit(f"missing network {net['path']}")
    enc = load_encoded(net["dataset"], seed=net["seed"]) if suite != "mnist" \
        else load_encoded("mnist")
    ns, cs, w = layout_from_specs(enc.specs)
    X, y = enc.X_test.astype(np.float64), enc.y_test.astype(int)
    model, _ = load_lgn_checkpoint(net["path"], device="cpu")
    model.eval()
    gnet = GateNet.from_torch(model)
    scores = np.concatenate([np.asarray(gnet.class_scores(X[i:i + 1000]))
                             for i in range(0, len(X), 1000)])
    preds = scores.argmax(-1)                          # ties: the smaller index
    pts = points(suite, net, y, preds, enc.n_classes)
    if any(preds[i] != y[i] for i, _ in pts):
        raise SystemExit(f"{net['name']} misclassifies some of its points")
    if args.limit:
        pts = pts[:args.limit]

    path = OUT / suite / f"{net['name']}__{method}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    head = {"suite": suite, **{k: v for k, v in net.items() if k != "path"},
            "network": str(net["path"].relative_to(REPO)), "method": method,
            "time_limit_s": limit, "threads": 1, "trace": TRACE[suite], "options": OPTIONS[method],
            "feasibility_tol": FEASIBILITY_TOL[suite] if method == "milp" else None}
    payload = json.loads(path.read_text()) if path.is_file() else {
        **head, "test_accuracy": float(np.mean(preds == y)),
        "description": describe(gnet, enc.specs), "sessions": [], "points": []}
    for k, v in head.items():
        if payload[k] != v:
            raise SystemExit(f"{path.name} was made with {k} = {payload[k]}, now {v}")
    done = {p["test_index"] for p in payload["points"]}
    todo = [p for p in pts if p[0] not in done]
    if not todo:
        print(f"{path.name}: complete ({len(done)} points)", flush=True)
        return
    payload["sessions"].append(software())

    solve = solver(method, suite)

    def one(i, target, seconds):
        reset_peak_memory()
        rec = solve(model, X[i], int(preds[i]), enc.n_classes, ns, cs, w, seconds,
                    target_class=target)
        return {**rec, **memory_mb()}

    with_licence_retry(one, *todo[0], min(5.0, limit))       # start-up, discarded
    for n, (i, target) in enumerate(todo, 1):
        rec = with_licence_retry(uncontended, one, i, target, limit)
        rec.update(test_index=int(i), label=int(y[i]), target=target,
                   **about_point(X[i], scores[i], int(preds[i]), target, rec.pop("witness", None),
                                 ns, cs),
                   session=len(payload["sessions"]) - 1)
        payload["points"].append(rec)
        atomic_write(path, payload)
        if n == 1 or n % 10 == 0 or n == len(todo) or rec["total_s"] > 30:
            print(f"{path.stem} {n}/{len(todo)} idx={i} {rec['status']} r*={rec['r_star']} "
                  f"{rec['total_s']:.3f}s", flush=True)


def expected(suite, net) -> int:
    if suite == "tabular":
        f = REPO / "results" / "instances" / f"{net['dataset']}{seed_tag(net['seed'])}.json"
        return len(json.loads(f.read_text())["indices"])
    return 50


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", required=True, choices=sorted(TIME_LIMIT))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--task-id", type=int)
    g.add_argument("--list", action="store_true")
    g.add_argument("--todo", action="store_true", help="the array of the unfinished tasks")
    p.add_argument("--limit", type=int, help="at most this many points per network")
    p.add_argument("--time-limit", type=float, help="seconds; default: the suite's")
    p.add_argument("--out", type=Path, help="another output folder, for tests")
    args = p.parse_args(argv)
    global OUT
    OUT = args.out or OUT

    T = tasks(args.suite)
    if args.list or args.todo:
        left = []
        for t, jobs in enumerate(T):
            have = want = 0
            for net, m in jobs:
                f = OUT / args.suite / f"{net['name']}__{m}.json"
                have += len(json.loads(f.read_text())["points"]) if f.is_file() else 0
                want += expected(args.suite, net)
            missing = sum(not net["path"].is_file() for net, _ in jobs)
            if have < want:
                left.append(t)
            if args.list or have < want:
                print(f"{t:4d}  {have:4d}/{want} points  {jobs[0][0]['name']} "
                      f"{'all methods' if len(jobs) > 1 else jobs[0][1]}"
                      f"{f'  {missing} NETWORKS MISSING' if missing else ''}")
        print(f"{len(T)} tasks, {len(left)} unfinished")
        if left:
            print("--array=" + ",".join(map(str, left)))
        return 0

    import torch
    torch.set_num_threads(1)
    for net, method in T[args.task_id]:
        run(args.suite, net, method, args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Contended as e:
        print(f"CONTENDED: stopped, {e}. Points already done are kept; resubmit this task "
              f"with --exclude={platform.node().split('.')[0]}", flush=True)
        raise SystemExit(CONTENDED_EXIT)
