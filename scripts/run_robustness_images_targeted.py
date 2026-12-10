#!/usr/bin/env python3
"""
Targeted exact robustness on binarized MNIST: for each test point, the closest
valid input (in flipped pixels) that the model classifies as a fixed target
class, drawn at random among the other nine.

    python scripts/run_robustness_images_targeted.py --model lgn --method milp --n-points 1
    python scripts/run_robustness_images_targeted.py --model relu_500 --method omlt --n-points 1

Models: the MNIST models of the study (results/study_models, trained on
Narval by scripts/train_study.py). Methods:
  lgn    milp          the plain MILP (ClearLGN ablation rung 1)
         clearlgn      ClearLGN (rung 5)
  relu   omlt          OMLT's big-M encoding with interval bounds
         omlt_relaxed  the same with continuous inputs (relaxed control)
         mipverify     MIPVerify.jl as is (continuous inputs, LP-tightened
                       bounds): the state-of-the-art relaxed ReLU reference

A targeted query is a conjunction -- the target beats every other class
under the tie rule (smaller index wins ties) -- so neither formulation needs
the indicator binaries and big-M of an untargeted multi-class query.

Points: the first `--n-points` test images the model classifies correctly.
Target: drawn from numpy's generator seeded with (--seed, test index), so it
depends only on the point, and every model of a comparison gets the same one.

Output: results/robustness/images_targeted/mnist__<model>__<method>.json,
rewritten after every point.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lgnrob.datasets.loaders import load_encoded  # noqa: E402
from lgnrob.verify.layout_adapter import layout_from_specs  # noqa: E402

STUDY = REPO / "results" / "study_models"
MODELS = {
    "lgn": STUDY / "lgn" / "mnist" / "lgn_l6_k8000_tau10_seed0.pt",
    **{f"relu_{a}": STUDY / "relu" / "mnist" / f"relu_{a}_seed0_weights.npz"
       for a in ("20x20", "20x20x20", "500", "200x200")},
}
METHODS = {"lgn": ("milp", "clearlgn"), "relu": ("omlt", "omlt_relaxed", "mipverify")}
MIPVERIFY_CHUNK = 10      # points per Julia process (JIT warm-up is per process)
OUT = REPO / "results" / "robustness" / "images_targeted"
ENTRYPOINT = REPO / "src" / "lgnrob" / "verify" / "relu" / "omlt" / "entrypoint.py"
EPS_REL = 1e-6        # strict-inequality margin, relative to the logit scale


def target_for(seed: int, idx: int, label: int, n_classes: int) -> int:
    rng = np.random.default_rng([seed, idx])
    return int(rng.choice([c for c in range(n_classes) if c != label]))


def load_relu(path: Path):
    """sklearn weights (train_relu.py's .npz) -> (coefs, intercepts)."""
    with np.load(path) as z:
        n = sum(1 for k in z.files if k.startswith("W"))
        return ([z[f"W{i}"].astype(np.float64) for i in range(n)],
                [z[f"b{i}"].astype(np.float64) for i in range(n)])


def relu_forward(coefs, inter, X):
    a = np.asarray(X, dtype=np.float64)
    for W, b in zip(coefs[:-1], inter[:-1]):
        a = np.maximum(a @ W + b, 0.0)
    return a @ coefs[-1] + inter[-1]


def solve_lgn(method, model, enc, ns, cs, w, x, pred, target, time_limit):
    from lgnrob.verify.clearlgn.loop import ClearLgnConfig, clearlgn_solve
    from run_robustness_lgn import (ABLATION, _TIMING_FIELDS, _REDUCTION_FIELDS,
                                    _as_float)

    cfg = ClearLgnConfig(objective="l1", ablation=ABLATION[method],
                         time_limit=time_limit, seed=0, root_relaxation=True,
                         target_class=target)
    t0 = time.perf_counter()
    r, rec = clearlgn_solve(model, enc.in_dim, x, pred, enc.n_classes, ns, cs, w,
                            cfg=cfg)
    wall = time.perf_counter() - t0
    out = {"status": r.get("status"), "distance": _as_float(r.get("distance")),
           "r_star": str(r["r_star"]) if r.get("r_star") is not None else None,
           "lower": _as_float(r.get("lower")), "exact": r.get("exact"),
           "t_total_wall": wall}
    for f in _TIMING_FIELDS + _REDUCTION_FIELDS + (
            "root_relaxation_bound", "root_gap", "node_count", "simplex_iterations",
            "n_nonzeros", "mip_gap", "witness_verified"):
        v = getattr(rec, f, None)
        if v is not None:
            out[f] = _as_float(v)
    # convenience aliases shared with the ReLU records
    out["build_s"], out["solve_s"] = out.get("build_s"), out.get("solve_s")
    out["root_bound"] = out.get("root_relaxation_bound")
    return out


def solve_relu(coefs, inter, enc, x, pred, target, time_limit, onnx_path, model_id,
               relax):
    from run_robustness_relu import cost_terms, domain_constraints

    logits = relu_forward(coefs, inter, x[None])[0]
    eps = EPS_REL * max(float(np.median(np.abs(logits))), 1e-12)
    # target beats c strictly when c < target (ties go to the smaller index)
    margins = {str(c): (eps if c < target else 0.0)
               for c in range(enc.n_classes) if c != target}
    job = {
        "instance": {"dataset": "mnist", "norm": "L1", "pred_class": pred,
                     "target_class": target},
        "in_dim": int(enc.in_dim), "onnx_path": str(onnx_path), "model_id": model_id,
        "formulation": "relu_bigm",
        "input_bounds": [[0.0, 1.0]] * int(enc.in_dim),
        "binary_inputs": not relax, "relax_inputs": relax,
        "domain_constraints": domain_constraints(enc.specs),
        "flip_constraint": {"kind": "target", "target": target, "margins": margins},
        "cost_terms": cost_terms(enc.specs, x),
        "norm": "L1",
        "solver": {"name": "gurobi", "output_flag": 0, "threads": 1, "seed": 0,
                   "int_feas_tol": 1e-9, "feasibility_tol": 1e-9,
                   "time_limit_s": time_limit},
    }
    with tempfile.TemporaryDirectory() as td:
        jp, rp = Path(td) / "job.json", Path(td) / "res.json"
        jp.write_text(json.dumps(job))
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(ENTRYPOINT), "--job", str(jp),
                               "--out", str(rp)], capture_output=True, text=True)
        wall = time.perf_counter() - t0
        if not rp.is_file():
            raise RuntimeError(proc.stdout[-1500:] + proc.stderr[-1500:])
        res = json.loads(rp.read_text())
    if res.get("status") == "error":
        raise RuntimeError(f"{res.get('error')}\n{(res.get('traceback') or '')[-1500:]}")
    tm, st = res.get("timings", {}), res.get("solver_stats", {})
    rec = {"status": res["status"], "distance": res.get("objective_self_reported"),
           "lower": res.get("bound"),
           "build_s": (tm.get("t_adapt") or 0) + (tm.get("t_build") or 0),
           "solve_s": tm.get("t_solve"),
           "pipeline_s": sum(tm.get(k) or 0 for k in ("t_adapt", "t_build", "t_solve")),
           "t_adapt": tm.get("t_adapt"), "t_build": tm.get("t_build"),
           "work": st.get("gurobi_work"),
           "t_total_wall": wall, "node_count": st.get("n_nodes"),
           "root_bound": st.get("root_relaxation_bound"),
           "n_binary_vars": res.get("model_stats", {}).get("n_binary_vars"),
           "n_constraints": res.get("model_stats", {}).get("n_constraints")}
    wit = res.get("witness_encoded")
    if wit is not None and not relax:
        xp = np.asarray(wit, dtype=np.float64)
        got = int(np.argmax(relu_forward(coefs, inter, xp[None])[0]))
        if got != target:
            raise RuntimeError(f"ReLU witness classified {got}, target {target}")
        flips = int(np.abs(xp - x).sum())
        if abs(flips - rec["distance"]) > 1e-6:
            raise RuntimeError(f"reported distance {rec['distance']}, witness {flips}")
        rec["witness_verified"] = True
        rec["witness_flips"] = flips
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--method", required=True,
                   choices=sorted(set(METHODS["lgn"]) | set(METHODS["relu"])))
    p.add_argument("--n-points", type=int, default=1)
    p.add_argument("--time-limit", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0, help="target draw seed")
    p.add_argument("--tag", default=None, help="suffix of the output file, e.g. long")
    args = p.parse_args(argv)
    torch.set_num_threads(1)

    enc = load_encoded("mnist")
    ns, cs, w = layout_from_specs(enc.specs)
    X = enc.X_test.astype(np.float64)
    y = enc.y_test.astype(int)
    is_lgn = args.model == "lgn"
    if args.method not in METHODS["lgn" if is_lgn else "relu"]:
        p.error(f"--method {args.method} does not apply to {args.model}")
    args.relax = args.method == "omlt_relaxed"

    work = Path(tempfile.mkdtemp(prefix="img_onnx_"))
    if is_lgn:
        from lgnrob.models.lgn import load_lgn_checkpoint
        import gurobipy as gp
        gp.Model().dispose()                            # licence checkout, untimed
        model, _ = load_lgn_checkpoint(MODELS["lgn"], device="cpu")
        model.eval()
        with torch.no_grad():
            preds = np.concatenate([
                model(torch.tensor(X[i:i + 1000], dtype=torch.float32)).argmax(-1).numpy()
                for i in range(0, len(X), 1000)])
    else:
        from lgnrob.models.export import build_onnx
        import onnx
        coefs, inter = load_relu(MODELS[args.model])
        preds = relu_forward(coefs, inter, X).argmax(-1)
        model_id = f"mnist_{args.model}"
        onnx_path = work / f"{model_id}.onnx"
        onnx.save(build_onnx(coefs, inter, int(enc.in_dim),
                             metadata={"model_id": model_id, "final_activation": "none"},
                             n_outputs=enc.n_classes),
                  str(onnx_path))
    print(f"{args.model}: test accuracy {np.mean(preds == y):.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    method = args.method
    path = OUT / f"mnist__{args.model}__{method}{'__' + args.tag if args.tag else ''}.json"
    payload = (json.loads(path.read_text()) if path.is_file() else
               {"dataset": "mnist", "model": args.model, "method": method,
                "checkpoint": str(MODELS[args.model]), "targeted": True,
                "target_seed": args.seed, "time_limit_s": args.time_limit,
                "threads": 1, "points": []})
    done = {pt["idx"] for pt in payload["points"]}
    idxs = [i for i in range(len(X)) if preds[i] == y[i]][:args.n_points]

    if method == "mipverify":
        from mipverify_bridge import solve_points
        todo = [i for i in idxs if i not in done]
        for k in range(0, len(todo), MIPVERIFY_CHUNK):
            pts = [{"idx": i, "x": X[i], "pred": int(y[i]),
                    "target": target_for(args.seed, i, int(y[i]), enc.n_classes)}
                   for i in todo[k:k + MIPVERIFY_CHUNK]]
            for rec, pt in zip(solve_points(MODELS[args.model], coefs, inter, model_id,
                                            pts, args.time_limit), pts):
                rec.update(idx=pt["idx"], label=pt["pred"], target=pt["target"])
                payload["points"].append(rec)
                print(f"  idx={pt['idx']} target={pt['target']} {rec['status']} "
                      f"r*={rec['distance']} pipe={rec['pipeline_s']:.1f}s", flush=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=1))
            tmp.replace(path)
        idxs = []

    for idx in idxs:
        if idx in done:
            continue
        x, label = X[idx], int(y[idx])
        target = target_for(args.seed, idx, label, enc.n_classes)
        from audit_study import with_licence_retry
        if is_lgn:
            rec = with_licence_retry(solve_lgn, method, model, enc, ns, cs, w, x, label,
                                     target, args.time_limit)
        else:
            rec = with_licence_retry(solve_relu, coefs, inter, enc, x, label, target,
                                     args.time_limit, onnx_path, model_id, args.relax)
        rec.update(idx=idx, label=label, target=target)
        payload["points"].append(rec)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1))
        tmp.replace(path)
        print(f"  idx={idx} label={label} target={target} {rec.get('status')} "
              f"r*={rec.get('distance')} lower={rec.get('lower')} "
              f"build={rec.get('build_s') or 0:.1f}s solve={rec.get('solve_s') or 0:.1f}s "
              f"nodes={rec.get('node_count')}", flush=True)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
