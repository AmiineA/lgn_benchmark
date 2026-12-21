#!/usr/bin/env python3
"""
Audits of the mechanism study: one (model, method) per invocation.

    python scripts/audit_study.py --list
    python scripts/audit_study.py --task-id 12
    python scripts/audit_study.py --task-id 12 --n-points 10 --time-limit 600 --tag long

Methods
  lgn      milp           the plain LGN MILP (ClearLGN ablation rung 1)
           clearlgn       ClearLGN (rung 5), for the optimisations part
  relu     omlt           OMLT big-M with interval bounds, binary inputs
           omlt_relaxed   the same with continuous inputs on conv(X)
           mipverify      MIPVerify.jl as is: continuous inputs, unweighted L1,
                          no encoding constraints, LP-tightened bounds. The
                          state-of-the-art ReLU reference; on tabular data its
                          query is looser than ours, so only its times compare
  lgn (E3) omlt_embed     OMLT on the ReLU embedding of the LGN, which is the
                          same function, so r* must equal the milp one

Points. For each (dataset, seed) split, one fixed random order of the test
set (numpy generator seeded with the split seed); a model takes the first
`--n-points` of that order it classifies correctly, so models of a sweep
share most of their points.

Timing as in the main benchmark: `pipeline_s` = build + solve, one Gurobi
thread, the root LP solved separately and excluded. Every witness is checked
against the model.

Model-level diagnostics are stored once per file: ReLU per-layer interval
bounds (the ones OMLT derives from the [0,1] input box), unstable fraction and
weight scale; LGN gate mix.

Output: results/robustness/study/<dataset>__<model>__<method>[__tag].json,
rewritten after every point; a rerun skips the points already there. A point
timed on a contended core is not recorded (audit_common.uncontended): the task
stops with exit code 75 and is to be resubmitted on another node. `--todo`
prints the sbatch arguments for everything still missing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

import study_config as cfgmod  # noqa: E402
from audit_common import (CONTENDED_EXIT, Contended, atomic_write, run_omlt,  # noqa: E402
                          uncontended, warm_gurobi, with_licence_retry)
from run_robustness_lgn import solve_point  # noqa: E402
from train_study import out_dir, stem  # noqa: E402

OUT = REPO / "results" / "robustness" / "study"
RELU_EPSILON_REL = 1e-6
XOR_OPS, CONST_OPS, COPY_OPS = {6, 9}, {0, 15}, {3, 5, 10, 12}


# --------------------------------------------------------------------- cells

def audit_cells() -> list[dict]:
    """(model, method) pairs in a fixed order. MNIST is audited by
    run_robustness_images_targeted.py, not here."""
    out = []
    # the memory-matched sweeps come last, so that older task ids never move
    for mem in (False, True):
        for fam in ("lgn", "relu"):
            out += _audit_cells(fam, mem)
    return out


def _audit_cells(fam: str, mem: bool) -> list[dict]:
    out = []
    for c in cfgmod.cells(fam):
        if c["dataset"] == "mnist" or (c["group"] == "mem") != mem:
            continue
        if fam == "relu":
            methods = ["omlt", "omlt_relaxed", "mipverify"]
        elif mem:                     # LGN against ReLU: the plain MILP only
            methods = ["milp"]
        else:
            methods = ["milp", "clearlgn"]
            if c["group"] == "sweep" and c["k"] == 256:       # E3: depth sweep
                methods.append("omlt_embed")
        for m in methods:
            out.append(dict(c, family=fam, method=m))
    return out


def model_paths(c: dict) -> tuple[Path, Path]:
    s, suf = stem(c["family"], c)
    d = out_dir(c["family"], c) / c["dataset"]
    return d / f"{s}{suf}", d / f"{s}.json"


def out_path(c: dict, tag: str | None) -> Path:
    s, _ = stem(c["family"], c)
    grp = "" if c["group"] == "sweep" else f"{c['group']}_"
    return OUT / f"{c['dataset']}__{grp}{s}__{c['method']}{'__' + tag if tag else ''}.json"


def pick_points(preds, y, seed, n) -> list[int]:
    order = np.random.default_rng(seed).permutation(len(y))
    return [int(i) for i in order if preds[i] == y[i]][:n]


# --------------------------------------------------------------- diagnostics

def relu_diagnostics(coefs, inter, in_dim) -> dict:
    """Interval bounds over the [0,1]^n box, layer by layer, as OMLT computes
    them; big-M of an unstable unit j is U_j for the upper and -L_j for the
    lower constraint."""
    lo, hi = np.zeros(in_dim), np.ones(in_dim)
    layers = []
    for W, b in zip(coefs[:-1], inter[:-1]):
        Wp, Wn = np.maximum(W, 0), np.minimum(W, 0)
        L = lo @ Wp + hi @ Wn + b
        U = hi @ Wp + lo @ Wn + b
        unst = (L < 0) & (U > 0)
        layers.append({
            "width": int(W.shape[1]),
            "n_unstable": int(unst.sum()),
            "unstable_fraction": float(unst.mean()),
            "stable_active": int((L >= 0).sum()),
            "stable_inactive": int((U <= 0).sum()),
            "median_U_unstable": float(np.median(U[unst])) if unst.any() else None,
            "median_negL_unstable": float(np.median(-L[unst])) if unst.any() else None,
            "max_bigM": float(np.max(np.maximum(U, -L)[unst])) if unst.any() else None,
            "median_bigM": float(np.median(np.maximum(U, -L)[unst])) if unst.any() else None,
            "mean_abs_weight": float(np.abs(W).mean()),
            "fan_in": int(W.shape[0]),
        })
        lo, hi = np.maximum(L, 0), np.maximum(U, 0)
    Wl, bl = coefs[-1], inter[-1]
    out_lo = lo @ np.maximum(Wl, 0) + hi @ np.minimum(Wl, 0) + bl
    out_hi = hi @ np.maximum(Wl, 0) + lo @ np.minimum(Wl, 0) + bl
    return {"layers": layers,
            "n_units": int(sum(x["width"] for x in layers)),
            "n_unstable": int(sum(x["n_unstable"] for x in layers)),
            "n_parameters": int(sum(W.size for W in coefs) + sum(b.size for b in inter)),
            "output_bounds": [out_lo.tolist(), out_hi.tolist()]}


def lgn_diagnostics(gnet) -> dict:
    ops = np.asarray(gnet.op_ids)
    per_layer = []
    for layer in range(1, gnet.n_layers + 1):
        o = ops[list(gnet.gates_in_layer(layer))]
        per_layer.append({"xor": float(np.isin(o, list(XOR_OPS)).mean()),
                          "const": float(np.isin(o, list(CONST_OPS)).mean()),
                          "copy": float(np.isin(o, list(COPY_OPS)).mean())})
    xor = float(np.isin(ops, list(XOR_OPS)).mean())
    const = float(np.isin(ops, list(CONST_OPS)).mean())
    copy = float(np.isin(ops, list(COPY_OPS)).mean())
    return {"n_gates": int(len(ops)), "op_histogram": np.bincount(ops, minlength=16).tolist(),
            "xor_fraction": xor, "const_fraction": const, "copy_fraction": copy,
            "and_type_fraction": 1 - xor - const - copy, "per_layer": per_layer}


# ------------------------------------------------------------------- solvers

def reusable_points(cell, idxs, time_limit, feas_tol, tag):
    """Points whose outcome at `time_limit` is already known (see --reuse).

    MIPVerify has ONE budget per point, bound tightening included
    (MIPVERIFY_POINT_CAP): a point that already used it up, whatever the split
    between bounds and search, is a time-out and is not run again.
    """
    cap = float(os.environ.get("MIPVERIFY_POINT_CAP", 600))
    found = {}
    for src in ("e3", "e3long") if tag.startswith("e3") else (None, "long"):
        f = out_path(cell, src)
        if not f.is_file():
            continue
        d = json.loads(f.read_text())
        if d.get("feasibility_tol", 1e-9) != feas_tol or d["time_limit_s"] > time_limit:
            continue
        for pt in d["points"]:
            if pt["test_index"] not in idxs:
                continue
            solved = str(pt["status"]).lower() == "optimal"
            pt = {**pt, "reused_from_limit_s": d["time_limit_s"]}
            if cell["method"] == "mipverify":
                if pt["pipeline_s"] >= cap:
                    pt.update(status="TOTAL_TIME_LIMIT", exact=False, pipeline_s=cap,
                              point_cap_s=cap)
                elif not solved:
                    continue
            elif not solved and d["time_limit_s"] != time_limit:
                continue
            found[pt["test_index"]] = pt
    return list(found.values())


def solve_relu(method, specs, x, pred, coefs, inter, onnx_path, model_id,
               logit_scale, time_limit, seed, test_index, feas_tol=1e-9):
    from run_robustness_relu import cost_terms, domain_constraints, verify_witness

    relax = method == "omlt_relaxed"
    eps = RELU_EPSILON_REL * max(logit_scale, 1e-12)
    flip = ({"sense": "<=", "rhs": 0.0} if pred == 1 else {"sense": ">=", "rhs": eps})
    job = {
        "instance": {"test_index": test_index, "norm": "L1", "pred_class": pred},
        "in_dim": len(x), "onnx_path": str(onnx_path), "model_id": model_id,
        "formulation": "relu_bigm", "input_bounds": [[0.0, 1.0]] * len(x),
        "binary_inputs": not relax, "relax_inputs": relax,
        "domain_constraints": domain_constraints(specs),
        "flip_constraint": flip, "cost_terms": cost_terms(specs, x), "norm": "L1",
        "collect_root_relaxation": True,
        "solver": {"name": "gurobi", "output_flag": 0, "threads": 1, "seed": seed,
                   "int_feas_tol": 1e-9, "feasibility_tol": feas_tol,
                   "time_limit_s": time_limit},
    }
    res, wall = run_omlt(job, f"idx={test_index}")
    tm, st, ms = res.get("timings") or {}, res.get("solver_stats") or {}, res.get("model_stats") or {}
    status = res["status"]
    rec = {"robust": status == "infeasible", "distance": res.get("objective_self_reported"),
           "lower": res.get("bound"), "status": status, "exact": status == "optimal",
           "mip_gap": res.get("mip_gap"),
           "t_adapt": tm.get("t_adapt"), "t_build": tm.get("t_build"),
           "t_solve_wall": tm.get("t_solve"), "t_solver": tm.get("t_solve_self_reported"),
           "pipeline_s": sum(tm.get(k) or 0.0 for k in ("t_adapt", "t_build", "t_solve")),
           "t_total_wall": wall, "work": st.get("gurobi_work"),
           "node_count": st.get("n_nodes"), "simplex_iterations": st.get("n_simplex_iterations"),
           "root_relaxation_bound": st.get("root_relaxation_bound"),
           "n_binary_vars": ms.get("n_binary_vars"), "n_continuous_vars": ms.get("n_continuous_vars"),
           "n_constraints": ms.get("n_constraints"), "n_nonzeros": ms.get("n_nonzeros")}
    d, rb = rec["distance"], rec["root_relaxation_bound"]
    if d and rb is not None:
        rec["root_gap"] = (d - rb) / d
    wit = res.get("witness_encoded")
    if wit is not None and not rec["robust"] and not relax:
        verify_witness(specs, x, wit, coefs, inter, pred, rec["distance"])
        rec["witness_verified"] = True
    return rec


# ---------------------------------------------------------------------- main

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--task-id", type=int)
    g.add_argument("--list", action="store_true")
    g.add_argument("--todo", action="store_true",
                   help="print the array of tasks with fewer than --n-points points "
                        "(with --tag, --filter) and the nodes found contended")
    p.add_argument("--n-points", type=int, default=50)
    p.add_argument("--time-limit", type=float, default=60.0)
    p.add_argument("--feas-tol", type=float, default=1e-9,
                   help="Gurobi FeasibilityTol. Experiment E3 (omlt_embed and its "
                        "milp counterpart) must use 1e-6: at 1e-9 Gurobi 11-13 "
                        "return false optima on the embedded LGNs")
    p.add_argument("--reuse", action="store_true",
                   help="start a longer-limit file from what is already known: "
                        "points solved at 60 s (a higher limit cannot change them) "
                        "and points already run at this limit (untagged and 'long' "
                        "files, or 'e3' and 'e3long' for a tag starting with e3); "
                        "only the others are run")
    p.add_argument("--tag", default=None, help="suffix of the output file, e.g. long")
    p.add_argument("--filter", default=None,
                   help="--list and --todo: only the cells whose name contains this text")
    args = p.parse_args(argv)

    cells = audit_cells()
    if args.list:
        for i, c in enumerate(cells):
            op = out_path(c, args.tag)
            n = len(json.loads(op.read_text())["points"]) if op.is_file() else 0
            name = op.name
            if args.filter and args.filter not in name:
                continue
            ok = model_paths(c)[0].is_file()
            print(f"{i:4d}  {n:3d} pts  {'' if ok else 'NO MODEL  '}{name}")
        print(f"{len(cells)} cells -> array=0-{len(cells) - 1}")
        return 0

    if args.todo:
        return todo(cells, args)

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    import torch
    torch.set_num_threads(1)
    from lgnrob.datasets.loaders import load_encoded
    from lgnrob.verify.layout_adapter import layout_for

    c = cells[args.task_id]
    ckpt, rec_path = model_paths(c)
    if not ckpt.is_file():
        raise SystemExit(f"missing model {ckpt}")
    trec = json.loads(rec_path.read_text())
    ds, seed, method = c["dataset"], c["seed"], c["method"]
    if method == "omlt_embed" and args.feas_tol < 1e-6:
        raise SystemExit("omlt_embed needs --feas-tol 1e-6 (see --help)")
    enc = load_encoded(ds, seed=seed)
    X, y, specs = enc.X_test.astype(np.float64), enc.y_test.astype(int), enc.specs
    print(f"task {args.task_id}: {ds} {ckpt.name} {method}", flush=True)
    print(f"warming up gurobi ... {with_licence_retry(warm_gurobi):.3f}s (discarded)", flush=True)

    model = gnet = coefs = inter = None
    if c["family"] == "lgn":
        from lgnrob.models.lgn import load_lgn_checkpoint
        from lgnrob.verify.gatenet import GateNet
        model, _ = load_lgn_checkpoint(ckpt, device="cpu")
        model.eval()
        gnet = GateNet.from_torch(model)
        preds = gnet.predict(X)
        diag = {"lgn": lgn_diagnostics(gnet)}
        if method == "omlt_embed":
            from lgnrob.models.embed import lgn_to_relu, check_embedding
            coefs, inter = lgn_to_relu(gnet)
            diag["embedding_rows_checked"] = check_embedding(gnet, coefs, inter, X)
            diag["relu"] = relu_diagnostics(coefs, inter, enc.in_dim)
            logit_scale = 1.0
    else:
        from lgnrob.models.relu import load_relu_npz, relu_classes, relu_forward
        coefs, inter = load_relu_npz(ckpt.with_name(ckpt.stem + "_weights.npz"))
        preds = relu_classes(relu_forward(coefs, inter, X))
        diag = {"relu": relu_diagnostics(coefs, inter, enc.in_dim)}
        logit_scale = float(trec["logit_scale"])

    onnx_path = model_id = None
    work = Path(tempfile.mkdtemp(prefix="audit_onnx_"))
    if method.startswith("omlt"):  # (mipverify reads the .npz directly)
        import onnx
        from lgnrob.models.export import build_onnx
        model_id = f"{ds}_{ckpt.stem}_{method}"
        onnx_path = work / f"{model_id}.onnx"
        onnx.save(build_onnx(coefs, inter, int(enc.in_dim),
                             metadata={"model_id": model_id, "final_activation": "none"}),
                  str(onnx_path))

    OUT.mkdir(parents=True, exist_ok=True)
    path = out_path(c, args.tag)
    payload = json.loads(path.read_text()) if path.is_file() else {
        "cell": {k: v for k, v in c.items()}, "model": str(ckpt.relative_to(REPO)),
        "test_accuracy": trec["test_accuracy"], "method": method,
        "time_limit_s": args.time_limit, "feasibility_tol": args.feas_tol, "threads": 1, "objective": "l1",
        "point_order_seed": seed, "diagnostics": diag, "points": []}
    # never resume a file made under another protocol
    old = (payload["time_limit_s"], payload.get("feasibility_tol", 1e-9))
    if old != (args.time_limit, args.feas_tol):
        raise SystemExit(f"{path.name} has (time limit, feasibility tol) {old}, this run "
                         f"{(args.time_limit, args.feas_tol)}: use another --tag")
    idxs = pick_points(preds, y, seed, args.n_points)
    if args.reuse and not path.is_file():
        if not args.tag:
            raise SystemExit("--reuse needs --tag")
        payload["points"] = reusable_points(c, set(idxs), args.time_limit,
                                            args.feas_tol, args.tag)
        path.write_text(json.dumps(payload, indent=1))
        print(f"reused {len(payload['points'])} of {len(idxs)} points", flush=True)
    done = {pt["test_index"] for pt in payload["points"]}

    if c["family"] == "lgn" and method != "omlt_embed":
        ns, cs, w = layout_for(ds, seed=seed)

    if method == "mipverify":
        from mipverify_bridge import solve_points
        npz = ckpt.with_name(ckpt.stem + "_weights.npz")
        for i in idxs:
            if i in done:
                continue
            pts = [{"idx": i, "x": X[i], "pred": int(preds[i]), "target": None}]
            for rec in with_licence_retry(uncontended, solve_points, npz, coefs, inter,
                                          f"{ds}_{ckpt.stem}", pts, args.time_limit,
                                          args.feas_tol):
                rec.update(true_label=int(y[i]), pred_class=int(preds[i]))
                payload["points"].append(rec)
                print(f"  idx={i} {rec['status']} d={rec['distance']} "
                      f"pipe={rec['pipeline_s']:.2f}s", flush=True)
            atomic_write(path, payload)
        idxs = []

    t_start = time.perf_counter()
    for n, i in enumerate(idxs, 1):
        if i in done:
            continue
        pred = int(preds[i])
        if c["family"] == "lgn" and method != "omlt_embed":
            rec = uncontended(solve_point, method, model, enc.in_dim, X[i], pred, ns, cs, w,
                              args.time_limit, 0, feas_tol=args.feas_tol, solver_stats=True)
        else:
            rec = with_licence_retry(uncontended, solve_relu, method, specs, X[i], pred, coefs, inter,
                                     onnx_path, model_id, logit_scale, args.time_limit, 0, i,
                                     args.feas_tol)
        rec.update(test_index=i, true_label=int(y[i]), pred_class=pred)
        payload["points"].append(rec)
        atomic_write(path, payload)
        el = time.perf_counter() - t_start
        print(f"  {n}/{len(idxs)} idx={i} {rec['status']} r*={rec.get('distance')} "
              f"pipe={rec.get('pipeline_s') or 0:.2f}s nodes={rec.get('node_count')}  "
              f"[{el:.0f}s]", flush=True)
    print(f"wrote {path}")
    return 0


def todo(cells, args) -> int:
    """What is left to run, as sbatch arguments. Reads files only."""
    ids = []
    for i, c in enumerate(cells):
        op = out_path(c, args.tag)
        if args.filter and args.filter not in op.name:
            continue
        n = len(json.loads(op.read_text())["points"]) if op.is_file() else 0
        if n < args.n_points:
            ids.append(i)
            print(f"{i:4d}  {n:3d}/{args.n_points} pts  {op.name}")
    hosts = set()
    for log in (REPO / "logs").glob("audit-*.out"):
        hosts.update(re.findall(r"contended core on ([\w-]+)", log.read_text(errors="replace")))
    print(f"{len(ids)} tasks incomplete")
    if ids:
        print("--array=" + ",".join(map(str, ids))
              + (f" --exclude={','.join(sorted(hosts))}" if hosts else ""))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Contended as e:
        print(f"CONTENDED: stopped, {e}. Points already done are kept; resubmit "
              f"this task with --exclude={os.uname().nodename.split('.')[0]}", flush=True)
        raise SystemExit(CONTENDED_EXIT)
