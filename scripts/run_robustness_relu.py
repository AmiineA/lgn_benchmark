#!/usr/bin/env python3
"""
ReLU robustness: exact minimal adversarial distance, via OMLT + Gurobi.

    python scripts/run_robustness_relu.py
    python scripts/run_robustness_relu.py --dataset compas --rung small

Same instance set, same metric, same solver settings and the SAME output
schema as `run_robustness_lgn.py`, because the whole point of the comparison
is that only the model differs.

THE SOLVER TAKES A JOB FILE. `verify/relu/omlt/entrypoint.py` knows nothing
about datasets: the objective, the domain constraints and the
misclassification row all arrive as DATA in a job file, built here from the
generic layout every family shares, and each job runs in its own process
(audit_common.run_omlt). Adding a dataset needs no verification code.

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
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from audit_common import atomic_write, run_omlt, with_licence_retry  # noqa: E402
from sizes import RUNGS, relu_models, relu_name  # noqa: E402
from lgnrob.config import CATEGORICAL_SWITCH_COST  # noqa: E402
from lgnrob.datasets.loaders import load_encoded  # noqa: E402
from lgnrob.datasets.ocean import DATASETS, seed_tag  # noqa: E402
from lgnrob.models.export import build_onnx  # noqa: E402
from lgnrob.models.relu import load_relu_npz, relu_classes, relu_forward  # noqa: E402

# Opt-in rungs, run only when named with --rung: the scaling study's large
# networks, kept out of the default sweep and the paper's main tables.
EXTRA_RUNGS = ("xl",)
SEL_ROOT = REPO / "results" / "selected_models"
# LGNROB_ROBUSTNESS_DIR lets a rerun write beside, not over, earlier results.
OUT = REPO / os.environ.get("LGNROB_ROBUSTNESS_DIR", "results/robustness") / "relu"

# Relative to the model's own logit scale. Small enough to be a tie-break and
# not a margin; large enough to survive float64 round-off in the export (a
# float32 export moves logits by ~3.5e-5, which is why the export is double).
RELU_EPSILON_REL = 1e-6

FEASIBILITY_TOL = 1e-9         # the benchmark's; --feasibility-tol is for checks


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


def verify_witness(specs, x0, witness, coefs, inter, pred, reported):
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
    reveals it.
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

    logit = float(relu_forward(coefs, inter, w[None])[0, 0])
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


def run_model(dataset, rung, arch, specs, X, y, preds, in_dim,
              indices, onnx_path, model_id, logit_scale, time_limit, seed, limit,
              coefs=None, inter=None, feasibility_tol=FEASIBILITY_TOL):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{dataset}__{rung}__omlt{seed_tag(seed)}.json"
    payload = json.loads(path.read_text()) if path.is_file() else {
        "dataset": dataset, "rung": rung, "method": "omlt",
        "label": relu_name(arch), "arch": arch, "model_seed": seed,
        "objective": "l1", "time_limit_s": time_limit, "threads": 1,
        "formulation": "relu_bigm", "feasibility_tol": feasibility_tol,
        "points": [],
    }
    if payload.get("feasibility_tol", FEASIBILITY_TOL) != feasibility_tol:
        raise SystemExit(f"{path} was run at another feasibility tolerance: "
                         f"set LGNROB_ROBUSTNESS_DIR to a new folder")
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
            # The settings clearlgn_solve gives the LGN MILP (OutputFlag 0,
            # Threads 1, Seed, IntFeasTol 1e-9, FeasibilityTol at its 1e-9
            # default, TimeLimit). Two exact solvers answering the
            # same question under different tolerances would not be one
            # protocol, so these are written out rather than defaulted.
            "solver": {"name": "gurobi", "output_flag": 0, "threads": 1,
                       "seed": seed, "int_feas_tol": 1e-9,
                       "feasibility_tol": feasibility_tol,
                       "time_limit_s": time_limit},
        }
        res, wall = with_licence_retry(run_omlt, job, f"{dataset}/{rung}/idx={i}")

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
            try:
                _, logit_w = verify_witness(specs, X[i], wit, coefs, inter, pred,
                                            rec["distance"])
                rec["witness_verified"] = True
                rec["witness_logit"] = logit_w
            except AssertionError as exc:
                # A looser tolerance can accept a point that flips only within
                # the tolerance: recorded, since it is what the check looks for.
                if feasibility_tol <= FEASIBILITY_TOL:
                    raise
                rec["witness_verified"] = False
                rec["witness_error"] = str(exc)[:200]
        else:
            rec["witness_verified"] = None
        payload["points"].append(rec)
        atomic_write(path, payload)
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
    p.add_argument("--feasibility-tol", type=float, default=FEASIBILITY_TOL,
                   help="Gurobi's FeasibilityTol; another value than the "
                        "default needs its own LGNROB_ROBUSTNESS_DIR")
    args = p.parse_args(argv)

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")

    sel = json.loads((REPO / "results" / "selected_relu.json").read_text())
    work = Path(tempfile.mkdtemp(prefix="relu_onnx_"))

    missing = []          # any missing input makes the run exit 1
    for ds in (args.dataset or list(DATASETS)):
        ip = REPO / "results" / "instances" / f"{ds}{seed_tag(args.seed)}.json"
        if not ip.is_file():
            print(f"{ds}: no instance set")
            missing.append(str(ip))
            continue
        idxs = json.loads(ip.read_text())["indices"]
        enc = load_encoded(ds, seed=args.seed)
        X, y, specs = enc.X_test.astype(np.float64), enc.y_test, enc.specs
        print(f"{ds}  ({len(idxs)} points, in_dim={enc.in_dim})")

        for rung in (args.rung or [r for r in RUNGS if r in sel[ds]]):
            e = sel[ds][rung]
            arch = e["arch"]
            d = SEL_ROOT / relu_models(e) / rung / ds
            stem = relu_name(arch, args.seed)
            npz, recp = d / f"{stem}_weights.npz", d / f"{stem}.json"
            if not (npz.is_file() and recp.is_file()):
                print(f"  {rung}: missing artifact")
                missing.append(str(npz))
                continue
            coefs, inter = load_relu_npz(npz)
            trec = json.loads(recp.read_text())
            preds = relu_classes(relu_forward(coefs, inter, X))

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
            run_model(ds, rung, arch, specs, X, y, preds, enc.in_dim,
                      idxs, onnx_path, model_id, trec["logit_scale"],
                      args.time_limit, args.seed, args.limit,
                      coefs=coefs, inter=inter,
                      feasibility_tol=args.feasibility_tol)
    print(f"\nwrote {OUT}/<dataset>__<rung>__omlt.json")
    if missing:
        print("\nMISSING INPUTS:\n  " + "\n  ".join(missing))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
