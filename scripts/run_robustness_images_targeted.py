#!/usr/bin/env python3
"""
Targeted exact robustness on binarized MNIST: for each test point, the closest
valid input (in flipped pixels) that the model classifies as a fixed target
class, drawn at random among the other nine.

    python scripts/run_robustness_images_targeted.py --model lgn --method milp --n-points 1
    python scripts/run_robustness_images_targeted.py --model relu_500 --method omlt --n-points 1

Models: the MNIST models of the study (results/study_models, trained
by scripts/train_study.py). Methods:
  lgn    milp          the plain MILP (ClearLGN ablation rung 1)
         clearlgn      ClearLGN (rung 5)
  relu   omlt          OMLT's big-M encoding with interval bounds
         omlt_relaxed  the same with continuous inputs (relaxed control)
         mipverify     MIPVerify.jl as is (continuous inputs, LP-tightened
                       bounds): the state-of-the-art relaxed ReLU reference

A targeted query is a conjunction -- the target beats every other class
under the tie rule (smaller index wins ties) -- so neither formulation needs
the indicator binaries and big-M of an untargeted multi-class query.

MNIST benchmark (small / mid / large LGN and ReLU networks, ten seeds,
study_config.MNIST_BENCH_*), results in images_targeted/bench/:

    python scripts/select_mnist_bench.py                      # once, after training
    python scripts/run_robustness_images_targeted.py --list
    python scripts/run_robustness_images_targeted.py --task-id 0

MNIST matched pair (the small difflogic LGN against the smallest ReLU network
of equal accuracy, three seeds each), the same with --pair:

    python scripts/select_mnist_pair.py
    python scripts/run_robustness_images_targeted.py --pair --task-id 0

Both: one shared image list, 600 s per image, FeasibilityTol 1e-6 for both
families.

Points (without --points): the first `--n-points` test images the model
classifies correctly.
Target: drawn from numpy's generator seeded with (--seed, test index), so it
depends only on the point, and every model of a comparison gets the same one.

Output: results/robustness/images_targeted/mnist__<model>__<method>.json,
rewritten after every point.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import study_config as cfgmod  # noqa: E402
from audit_common import atomic_write, run_omlt, with_licence_retry  # noqa: E402
from run_robustness_lgn import solve_point  # noqa: E402
from sizes import RUNGS, lgn_name, relu_name  # noqa: E402

from lgnrob.datasets.loaders import load_encoded  # noqa: E402
from lgnrob.models.relu import load_relu_npz, relu_forward  # noqa: E402
from lgnrob.verify.layout_adapter import layout_from_specs  # noqa: E402

STUDY = REPO / "results" / "study_models"
MODELS = {
    "lgn": STUDY / "lgn" / "mnist" / "lgn_l6_k8000_tau10_seed0.pt",
    **{f"relu_{a}": STUDY / "relu" / "mnist" / f"relu_{a}_seed0_weights.npz"
       for a in ("20x20", "20x20x20", "500", "200x200")},
}
_L, _K, _TAU = cfgmod.MNIST_LGN[:3]
PAIR_LGN = [f"lgn_seed{s}" for s in cfgmod.SEEDS]
PAIR_RELU_GRID = [f"relu_{a}_seed{s}" for a in cfgmod.MNIST_PAIR_RELU for s in cfgmod.SEEDS]
MODELS.update({f"lgn_seed{s}": STUDY / "lgn" / "mnist" / f"{lgn_name(_L, _K, _TAU, s)}.pt"
               for s in cfgmod.SEEDS})
MODELS.update({n: STUDY / "relu" / "mnist" / f"{n}_weights.npz" for n in PAIR_RELU_GRID})
PAIR_FILE = REPO / "results" / "instances" / "mnist_pair.json"
BENCH_FILE = REPO / "results" / "instances" / "mnist_bench.json"


def bench_lgn_path(k: float, tau: float, seed: int) -> Path:
    return STUDY / "lgn" / "mnist" / f"{lgn_name(_L, k, tau, seed)}.pt"


def bench_models() -> dict[str, Path]:
    """Benchmark model name -> file. The LGN tau of small and mid comes from
    the selection (select_mnist_bench.py); before it, only large is known."""
    taus = (json.loads(BENCH_FILE.read_text())["lgn_tau"] if BENCH_FILE.is_file()
            else {"large": _TAU})
    out = {}
    for r in RUNGS:
        for s in cfgmod.MNIST_SEEDS:
            if r in taus:
                out[f"lgn_{r}_seed{s}"] = bench_lgn_path(cfgmod.MNIST_BENCH_LGN_K[r], taus[r], s)
            out[f"relu_{r}_seed{s}"] = (STUDY / "relu" / "mnist" /
                                        f"{relu_name(cfgmod.MNIST_BENCH_RELU[r], s)}_weights.npz")
    return out


MODELS.update(bench_models())


def bench_tasks() -> list[tuple[str, str]]:
    """Per rung: LGN MILP, LGN ClearLGN, ReLU OMLT, ten seeds each (90 tasks)."""
    S = cfgmod.MNIST_SEEDS
    return [(f"{f}_{r}_seed{s}", m) for r in RUNGS
            for f, m in (("lgn", "milp"), ("lgn", "clearlgn"), ("relu", "omlt")) for s in S]


def pair_tasks() -> list[tuple[str, str]]:
    """LGN MILP and ClearLGN for each seed, then the selected ReLU network."""
    arch = json.loads(PAIR_FILE.read_text())["relu_arch"] if PAIR_FILE.is_file() else "?"
    return ([(n, "milp") for n in PAIR_LGN] + [(n, "clearlgn") for n in PAIR_LGN]
            + [(f"relu_{arch}_seed{s}", "omlt") for s in cfgmod.SEEDS])
METHODS = {"lgn": ("milp", "clearlgn"), "relu": ("omlt", "omlt_relaxed", "mipverify")}
MIPVERIFY_CHUNK = 10      # points solved between two writes of the result file
OUT = REPO / "results" / "robustness" / "images_targeted"
EPS_REL = 1e-6        # strict-inequality margin, relative to the logit scale


def target_for(seed: int, idx: int, label: int, n_classes: int) -> int:
    rng = np.random.default_rng([seed, idx])
    return int(rng.choice([c for c in range(n_classes) if c != label]))


def solve_relu(coefs, inter, enc, x, pred, target, time_limit, onnx_path, model_id,
               relax, feas_tol=1e-9):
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
                   "int_feas_tol": 1e-9, "feasibility_tol": feas_tol,
                   "time_limit_s": time_limit},
    }
    res, wall = run_omlt(job, f"{model_id} target={target}")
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
    p.add_argument("--list", action="store_true", help="print the benchmark tasks and exit")
    p.add_argument("--task-id", type=int, help="run one benchmark task, with its settings")
    p.add_argument("--pair", action="store_true",
                   help="--list / --task-id refer to the matched pair, not the benchmark")
    p.add_argument("--points", type=Path, help="JSON file with the shared image indices")
    p.add_argument("--feas-tol", type=float, default=1e-9, help="Gurobi FeasibilityTol")
    p.add_argument("--model", choices=sorted(MODELS))
    p.add_argument("--method",
                   choices=sorted(set(METHODS["lgn"]) | set(METHODS["relu"])))
    p.add_argument("--n-points", type=int, default=1)
    p.add_argument("--time-limit", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0, help="target draw seed")
    p.add_argument("--tag", default=None, help="suffix of the output file, e.g. long")
    args = p.parse_args(argv)
    out = OUT
    kind, tasks, sel = (("pair", pair_tasks(), PAIR_FILE) if args.pair
                        else ("bench", bench_tasks(), BENCH_FILE))
    if args.list:
        for i, (m, me) in enumerate(tasks):
            f = OUT / kind / f"mnist__{m}__{me}.json"
            n = len(json.loads(f.read_text())["points"]) if f.is_file() else 0
            print(f"{i:3d}  {n:3d} pts  {'' if MODELS.get(m, Path()).is_file() else 'NO MODEL  '}{m} {me}")
        return 0
    if args.task_id is not None:
        if not sel.is_file():
            raise SystemExit(f"{sel} missing: run scripts/select_mnist_{kind}.py")
        args.model, args.method = tasks[args.task_id]
        args.points, args.feas_tol, args.time_limit = sel, 1e-6, 600.0
        out = OUT / kind
    if not (args.model and args.method):
        p.error("give --model and --method, or --task-id")
    if not MODELS[args.model].is_file():
        raise SystemExit(f"missing model {MODELS[args.model]}")
    torch.set_num_threads(1)

    enc = load_encoded("mnist")
    ns, cs, w = layout_from_specs(enc.specs)
    X = enc.X_test.astype(np.float64)
    y = enc.y_test.astype(int)
    is_lgn = args.model.startswith("lgn")
    if args.method not in METHODS["lgn" if is_lgn else "relu"]:
        p.error(f"--method {args.method} does not apply to {args.model}")
    args.relax = args.method == "omlt_relaxed"

    work = Path(tempfile.mkdtemp(prefix="img_onnx_"))
    if is_lgn:
        from lgnrob.models.lgn import load_lgn_checkpoint
        import gurobipy as gp
        gp.Model().dispose()                            # licence checkout, untimed
        model, _ = load_lgn_checkpoint(MODELS[args.model], device="cpu")
        model.eval()
        with torch.no_grad():
            preds = np.concatenate([
                model(torch.tensor(X[i:i + 1000], dtype=torch.float32)).argmax(-1).numpy()
                for i in range(0, len(X), 1000)])
    else:
        from lgnrob.models.export import build_onnx
        import onnx
        coefs, inter = load_relu_npz(MODELS[args.model])
        preds = relu_forward(coefs, inter, X).argmax(-1)
        model_id = f"mnist_{args.model}"
        onnx_path = work / f"{model_id}.onnx"
        onnx.save(build_onnx(coefs, inter, int(enc.in_dim),
                             metadata={"model_id": model_id, "final_activation": "none"},
                             n_outputs=enc.n_classes),
                  str(onnx_path))
    print(f"{args.model}: test accuracy {np.mean(preds == y):.4f}")

    out.mkdir(parents=True, exist_ok=True)
    method = args.method
    path = out / f"mnist__{args.model}__{method}{'__' + args.tag if args.tag else ''}.json"
    payload = (json.loads(path.read_text()) if path.is_file() else
               {"dataset": "mnist", "model": args.model, "method": method,
                "checkpoint": str(MODELS[args.model]), "targeted": True,
                "target_seed": args.seed, "time_limit_s": args.time_limit,
                "feasibility_tol": args.feas_tol, "test_accuracy": float(np.mean(preds == y)),
                "threads": 1, "points": []})
    done = {pt["idx"] for pt in payload["points"]}
    old = (payload["time_limit_s"], payload.get("feasibility_tol", 1e-9))
    if old != (args.time_limit, args.feas_tol):
        raise SystemExit(f"{path.name} was made with (time limit, tol) {old}: use another --tag")
    if args.points:
        idxs = json.loads(args.points.read_text())["indices"]
        if args.task_id is None:
            idxs = idxs[:args.n_points]
        wrong = [i for i in idxs if preds[i] != y[i]]
        if wrong:
            raise SystemExit(f"{args.model} misclassifies shared images {wrong[:5]}: "
                             "rebuild the list (scripts/select_mnist_pair.py)")
    else:
        idxs = [i for i in range(len(X)) if preds[i] == y[i]][:args.n_points]

    if method == "mipverify":
        from mipverify_bridge import solve_points
        todo = [i for i in idxs if i not in done]
        for k in range(0, len(todo), MIPVERIFY_CHUNK):
            pts = [{"idx": i, "x": X[i], "pred": int(y[i]),
                    "target": target_for(args.seed, i, int(y[i]), enc.n_classes)}
                   for i in todo[k:k + MIPVERIFY_CHUNK]]
            for rec, pt in zip(solve_points(MODELS[args.model], coefs, inter, model_id,
                                            pts, args.time_limit, args.feas_tol), pts):
                rec.update(idx=pt["idx"], label=pt["pred"], target=pt["target"])
                payload["points"].append(rec)
                print(f"  idx={pt['idx']} target={pt['target']} {rec['status']} "
                      f"r*={rec['distance']} pipe={rec['pipeline_s']:.1f}s", flush=True)
            atomic_write(path, payload)
        idxs = []

    for idx in idxs:
        if idx in done:
            continue
        x, label = X[idx], int(y[idx])
        target = target_for(args.seed, idx, label, enc.n_classes)
        if is_lgn:
            rec = solve_point(method, model, enc.in_dim, x, label, ns, cs, w,
                              args.time_limit, 0, n_classes=enc.n_classes,
                              target_class=target, feas_tol=args.feas_tol,
                              solver_stats=True)
            rec["root_bound"] = rec.get("root_relaxation_bound")
        else:
            rec = with_licence_retry(solve_relu, coefs, inter, enc, x, label, target,
                                     args.time_limit, onnx_path, model_id, args.relax, args.feas_tol)
        rec.update(idx=idx, label=label, target=target)
        payload["points"].append(rec)
        atomic_write(path, payload)
        print(f"  idx={idx} label={label} target={target} {rec.get('status')} "
              f"r*={rec.get('distance')} lower={rec.get('lower')} "
              f"build={rec.get('build_s') or 0:.1f}s solve={rec.get('solve_s') or 0:.1f}s "
              f"nodes={rec.get('node_count')}", flush=True)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
