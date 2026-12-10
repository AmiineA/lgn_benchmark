#!/usr/bin/env python3
"""
ReLU robustness: exact minimal adversarial distance, via OMLT + Gurobi.

    python scripts/run_robustness_relu.py
    python scripts/run_robustness_relu.py --dataset compas --rung small

Same instance set, same metric, same solver settings and the SAME output
schema as `run_robustness_lgn.py`, because the whole point of the comparison
is that only the model differs.

WHY THIS TALKS TO `omlt/entrypoint.py` AS DATA. The rest of the inherited ReLU
stack (`verify/relu/distance.py`, `schema.py`, `omlt/adapter.py`) imports a
`common` package that lives in the older `lgn_against_nn` tree and is not part
of this repository; it also carries per-dataset assumptions this project has
otherwise removed. The entrypoint is the one piece deliberately written to
import nothing from it -- the objective, the domain constraints and the
misclassification row all arrive as DATA in a job file -- so it is used
directly and the job is built here from the generic layout every family
already shares. Adding a dataset therefore needs no verification code on this
side either.

THE OBJECTIVE IS AFFINE, and identical to the LGN MILP's. For a thermometer
block at original level v0 with bits t[0..w-1], monotonicity (t is a
descending chain) means the level is the popcount, so

    |v - v0| = sum_{i < v0} (1 - t_i) + sum_{i >= v0} t_i

which is affine: a constant v0, coefficient -1 below v0 and +1 at or above it.
That identity is exactly why the thermometer encoding was chosen, and it is
what lets the same weighted-L1 metric be minimised in both families rather
than two metrics that merely resemble each other. A categorical block costs
`cat_switch_cost * (1 - x[c0])`, the same row `lgn_milp.py` builds.

THE TIE-BREAK. sklearn's binary rule is class 1 iff logit > 0, with an exact
zero resolving to class 0. Flipping 1 -> 0 is therefore the non-strict
`logit <= 0`, but flipping 0 -> 1 needs a STRICT inequality, which a MILP
cannot express; it becomes `logit >= eps` for a small eps scaled to the
model's own logit magnitude (`logit_scale`, recorded at training time). The
asymmetry is real and is recorded per point rather than hidden.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from lgnrob.config_lgn import CATEGORICAL_SWITCH_COST  # noqa: E402
from lgnrob.datasets.loaders import load_encoded  # noqa: E402
from lgnrob.datasets.ocean import DATASETS, seed_tag  # noqa: E402
from lgnrob.models.export import build_onnx  # noqa: E402

RUNGS = ("small", "mid", "large")
# Opt-in rungs, run only when named with --rung: the scaling study's large
# networks, kept out of the default sweep and the paper's main tables.
EXTRA_RUNGS = ("xl",)
SEL_ROOT = REPO / "results" / "selected_models"
# LGNROB_ROBUSTNESS_DIR lets the Narval rerun write beside, not over, earlier results.
OUT = REPO / os.environ.get("LGNROB_ROBUSTNESS_DIR", "results/robustness") / "relu"
ENTRYPOINT = REPO / "src" / "lgnrob" / "verify" / "relu" / "omlt" / "entrypoint.py"

# Relative to the model's own logit scale. Small enough to be a tie-break and
# not a margin; large enough to survive float64 round-off in the export (a
# float32 export moves logits by ~3.5e-5, which is why the export is double).
RELU_EPSILON_REL = 1e-6


def cost_terms(specs, x0) -> list[dict]:
    """Per-block affine cost, in the entrypoint's serialised form."""
    terms = []
    for s in specs:
        seg = x0[s.start:s.stop]
        if s.encoding == "thermometer":
            v0 = int(round(seg.sum()))
            w = s.weight
            coef = {str(s.start + i): (-w if i < v0 else w) for i in range(s.width)}
            terms.append({"constant": w * v0, "coefficients": coef})
        else:
            c0 = int(np.argmax(seg))
            terms.append({"constant": CATEGORICAL_SWITCH_COST,
                          "coefficients": {str(s.start + c0): -CATEGORICAL_SWITCH_COST}})
    return terms


def domain_constraints(specs) -> list[dict]:
    out = []
    for s in specs:
        idx = list(range(s.start, s.stop))
        out.append({"kind": "monotone" if s.encoding == "thermometer" else "sum_one",
                    "indices": idx})
    return out


def verify_witness(specs, x0, witness, coefs, inter, pred, reported, eps):
    """The solver's answer must be a REAL adversarial example, not just a
    number. Three things are checked, and any failure raises:

      1. the witness is a VALID encoding (thermometer monotone, one-hot sums
         to one) -- a point outside the encoded space is not reachable, so a
         distance to it means nothing;
      2. it actually FLIPS the model under sklearn's own rule;
      3. its distance under our metric EQUALS the reported objective.

    (3) is the one that catches the subtle failure: an objective assembled
    from the wrong coefficients would still optimise to something, and only
    recomputing the distance from the witness independently of the objective
    reveals it. The LGN side does this via ClearLgnRecord.witness_verified;
    without it here the ReLU column would be the only unchecked one.
    """
    w = np.asarray(witness, dtype=np.float64)
    for sp in specs:
        seg = w[sp.start:sp.stop]
        if sp.encoding == "thermometer":
            if any(seg[i + 1] > seg[i] + 1e-9 for i in range(len(seg) - 1)):
                raise AssertionError(f"witness violates thermometer monotonicity "
                                     f"in block {sp.name!r}: {seg}")
        elif abs(seg.sum() - 1.0) > 1e-9:
            raise AssertionError(f"witness one-hot block {sp.name!r} sums to "
                                 f"{seg.sum()}, not 1")

    a = w.copy()
    for W, b in zip(coefs[:-1], inter[:-1]):
        a = np.maximum(a @ W + b, 0.0)
    logit = float((a @ coefs[-1] + inter[-1]).ravel()[0])
    if int(logit > 0) == int(pred):
        raise AssertionError(f"witness does not flip: logit={logit:.6g}, "
                             f"still class {pred}")

    d = sum(t["constant"] + sum(c * w[int(i)] for i, c in t["coefficients"].items())
            for t in cost_terms(specs, x0))
    if reported is not None and abs(d - reported) > 1e-7:
        raise AssertionError(f"witness distance {d:.10g} != reported objective "
                             f"{reported:.10g}; the objective does not measure "
                             f"what the metric measures")
    return d, logit


def _atomic_write(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)


def run_model(dataset, rung, arch, specs, X, y, preds, logits, in_dim,
              indices, onnx_path, model_id, logit_scale, time_limit, seed, limit,
              coefs=None, inter=None):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{dataset}__{rung}__omlt{seed_tag(seed)}.json"
    payload = json.loads(path.read_text()) if path.is_file() else {
        "dataset": dataset, "rung": rung, "method": "omlt",
        "label": f"relu_{arch}", "arch": arch, "model_seed": seed,
        "objective": "l1", "time_limit_s": time_limit, "threads": 1,
        "formulation": "relu_bigm", "points": [],
    }
    done = {p["test_index"] for p in payload["points"]}
    todo = [i for i in indices if i not in done]
    if limit:
        todo = todo[:limit]
    if not todo:
        print(f"    omlt      already complete ({len(done)} pts)")
        return

    eps = RELU_EPSILON_REL * max(logit_scale, 1e-12)
    t_start = time.perf_counter()
    for n, i in enumerate(todo, 1):
        pred = int(preds[i])
        # 1 -> 0 is non-strict; 0 -> 1 needs a strict inequality a MILP cannot
        # express, hence the epsilon. See THE TIE-BREAK above.
        flip = ({"sense": "<=", "rhs": 0.0} if pred == 1
                else {"sense": ">=", "rhs": eps})
        job = {
            "instance": {"dataset": dataset, "test_index": int(i),
                         "norm": "L1", "pred_class": pred},
            "in_dim": int(in_dim),
            "onnx_path": str(onnx_path), "model_id": model_id,
            "formulation": "relu_bigm",
            "input_bounds": [[0.0, 1.0]] * int(in_dim),
            "binary_inputs": True,
            "domain_constraints": domain_constraints(specs),
            "flip_constraint": flip,
            "cost_terms": cost_terms(specs, X[i]),
            "norm": "L1",
            # Byte-identical to what lgn_milp.py's MilpSearch sets on its own
            # Gurobi model (OutputFlag 0, Threads 1, Seed, IntFeasTol 1e-9,
            # FeasibilityTol 1e-9, TimeLimit). Two exact solvers answering the
            # same question under different tolerances would not be one
            # protocol, so these are written out rather than defaulted.
            "solver": {"name": "gurobi", "output_flag": 0, "threads": 1,
                       "seed": seed, "int_feas_tol": 1e-9,
                       "feasibility_tol": 1e-9, "time_limit_s": time_limit},
        }
        with tempfile.TemporaryDirectory() as td:
            jp, rp = Path(td) / "job.json", Path(td) / "res.json"
            jp.write_text(json.dumps(job))
            t0 = time.perf_counter()
            proc = subprocess.run([sys.executable, str(ENTRYPOINT),
                                   "--job", str(jp), "--out", str(rp)],
                                  capture_output=True, text=True)
            wall = time.perf_counter() - t0
            # The entrypoint reports failures INSIDE the result file and
            # exits 1 with empty stderr, so reading the file first is what
            # turns "entrypoint failed" into an actual diagnosis.
            res = json.loads(rp.read_text()) if rp.is_file() else None
            if res is None:
                raise RuntimeError(
                    f"{dataset}/{rung}/idx={i}: entrypoint produced no result\n"
                    f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
            if res.get("status") == "error":
                raise RuntimeError(
                    f"{dataset}/{rung}/idx={i}: {res.get('error')}\n"
                    f"{(res.get('traceback') or '')[-1500:]}")

        # Map the entrypoint's schema onto the one the LGN side writes, so a
        # single aggregator reads both. `pipeline_s` is adapt + build + solve:
        # the cost of certifying this point, excluding witness extraction and
        # the subprocess launch, which are this runner's scaffolding. It is the
        # same accounting as ClearLgnRecord.pipeline_s, which likewise excludes
        # its own instrumentation.
        tm = res.get("timings", {}) or {}
        st = res.get("solver_stats", {}) or {}
        status = res.get("status")
        pipe = sum(tm.get(k) or 0.0 for k in ("t_adapt", "t_build", "t_solve"))
        rec = {
            "test_index": int(i), "true_label": int(y[i]), "pred_class": pred,
            "flip_sense": flip["sense"], "flip_rhs": flip["rhs"],
            # INFEASIBLE means no valid input of the other class exists at any
            # distance, i.e. the point is robust outright -- not a failure.
            "robust": status == "infeasible",
            "distance": res.get("objective_self_reported"),
            "lower": res.get("bound"),
            "status": status, "exact": status == "optimal",
            "mip_gap": res.get("mip_gap"),
            "t_adapt": tm.get("t_adapt"), "t_build": tm.get("t_build"),
            "t_solve_wall": tm.get("t_solve"),
            "t_solver": tm.get("t_solve_self_reported"),
            "work": st.get("gurobi_work"),
            "node_count": st.get("n_nodes"),
            "simplex_iterations": st.get("n_simplex_iterations"),
            "pipeline_s": pipe if pipe > 0 else wall,
            "t_total_wall": wall,
        }
        wit = res.get("witness_encoded")
        if wit is not None and not rec["robust"]:
            d_w, logit_w = verify_witness(specs, X[i], wit, coefs, inter, pred,
                                          rec["distance"], eps)
            rec["witness_verified"] = True
            rec["witness_logit"] = logit_w
        else:
            rec["witness_verified"] = None
        payload["points"].append(rec)
        _atomic_write(path, payload)
        if n % 10 == 0 or n == len(todo):
            el = time.perf_counter() - t_start
            print(f"    omlt      {n}/{len(todo)} pts  {el:6.1f}s "
                  f"({el/n:.2f}s/pt)", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", action="append")
    p.add_argument("--rung", action="append", choices=RUNGS + EXTRA_RUNGS)
    p.add_argument("--time-limit", type=float, default=60.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")

    sel = json.loads((REPO / "results" / "selected_relu.json").read_text())
    work = Path(tempfile.mkdtemp(prefix="relu_onnx_"))

    for ds in (args.dataset or list(DATASETS)):
        ip = REPO / "results" / "instances" / f"{ds}{seed_tag(args.seed)}.json"
        if not ip.is_file():
            print(f"{ds}: no instance set")
            continue
        idxs = json.loads(ip.read_text())["indices"]
        enc = load_encoded(ds, seed=args.seed)
        X, y, specs = enc.X_test.astype(np.float64), enc.y_test, enc.specs
        print(f"{ds}  ({len(idxs)} points, in_dim={enc.in_dim})")

        for rung in (args.rung or [r for r in RUNGS if r in sel[ds]]):
            e = sel[ds][rung]
            arch = e["arch"]
            d = SEL_ROOT / "relu" / rung / ds
            npz, recp = d / f"relu_{arch}_seed{args.seed}_weights.npz", \
                        d / f"relu_{arch}_seed{args.seed}.json"
            if not (npz.is_file() and recp.is_file()):
                print(f"  {rung}: missing artifact")
                continue
            with np.load(npz) as z:
                nL = sum(1 for k in z.files if k.startswith("W"))
                coefs = [z[f"W{i}"] for i in range(nL)]
                inter = [z[f"b{i}"] for i in range(nL)]
            trec = json.loads(recp.read_text())

            a = X
            for W, b in zip(coefs[:-1], inter[:-1]):
                a = np.maximum(a @ W + b, 0.0)
            logits = (a @ coefs[-1] + inter[-1]).ravel()
            preds = (logits > 0).astype(np.int64)

            model_id = f"{ds}_{rung}_{arch}_seed{args.seed}"
            onnx_path = work / f"{model_id}.onnx"
            # final_activation MUST be declared, not merely absent: the
            # entrypoint refuses any graph that does not assert it emits raw
            # pre-activation logits, because a baked-in sigmoid would load
            # fine and silently redefine "the logit" in the flip constraint.
            onnx_model = build_onnx(coefs, inter, int(enc.in_dim),
                                    metadata={"model_id": model_id,
                                              "final_activation": "none"})
            import onnx as _onnx
            _onnx.save(onnx_model, str(onnx_path))

            print(f"  {rung:<6} relu_{arch}  ({trec['n_parameters']} params)")
            run_model(ds, rung, arch, specs, X, y, preds, logits, enc.in_dim,
                      idxs, onnx_path, model_id, trec["logit_scale"],
                      args.time_limit, args.seed, args.limit,
                      coefs=coefs, inter=inter)
    print(f"\nwrote {OUT}/<dataset>__<rung>__omlt.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
