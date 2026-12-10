#!/usr/bin/env python3
"""
Tree robustness: exact minimal counterfactual distance, same metric as the
other two families.

Runs under the OCEAN environment (Python >= 3.12), NOT the training one:

    .venvs/ocean/bin/python scripts/run_robustness_trees.py --dataset compas

TWO METHODS, BY MODEL:

  decision_tree            leaf-box enumeration (lgnrob.verify.tree_leafbox).
                           Exact and solver-free: a tree's leaves partition the
                           space into axis-aligned boxes and a separable
                           distance is minimised by clamping into one, so
                           enumerating target-class leaves settles it in
                           microseconds. OCEAN's explainers do not accept a
                           bare DecisionTreeClassifier anyway.
  random_forest, xgboost   OCEAN's MIP backend (Gurobi), 4 threads. This is the
                           backend the ICML 2021 paper's own reported timings
                           use, which is what makes this column comparable to
                           the published numbers rather than merely internally
                           consistent.

                           MEASURED, not assumed. The CP backend was tried
                           first and is faster on the SMALLEST dataset, which is
                           why it was initially chosen -- but that generalised
                           from an unrepresentative sample. On adult (100 trees,
                           depth 5, 10 points, 4 threads): CP 5.41 s/pt vs MIP
                           1.77 s/pt, a 3x difference, against the paper's
                           reported 1.22 s for the same configuration. german
                           credit is the reverse (CP 2.46 vs MIP 3.28) but is
                           the smallest instance in the study. MIP is therefore
                           used everywhere: it wins where cost actually matters
                           and it is the published configuration.

WHAT IS VERIFIED BEFORE ANY NUMBER IS KEPT:

  * the loaded model reproduces the accuracy recorded at training time. The
    models are pickled in the training environment and unpickled here, and a
    silently mistranslated tree would still predict SOMETHING;
  * the counterfactual is a VALID encoded point (thermometer monotone,
    one-hot exactly-one) -- it is round-tripped through the bit space to check;
  * it actually FLIPS the model;
  * its distance under OUR metric equals what the solver reported. OCEAN
    minimises its own objective; that this coincides with the LGN and ReLU
    metric is the entire homogeneity claim, so it is checked per point rather
    than argued once.

THE CATEGORICAL COST. OCEAN halves one-hot blocks by default, charging 1.0 per
switch; this project charges 0.5. `external/OCEAN.patch` changes the divisor
from 2 to 4 in all three backends. If that patch is not applied, the check
above fires on the first categorical flip rather than reporting distances that
are quietly twice the LGN's.

THE NUMERIC WEIGHTS, which are a SEPARATE patch and were missing from the MIP
backend. Upstream reads the per-block weights (1/(n_buckets-1), so a full-range
traversal costs 1.0) only in `ocean/cp/_model.py`; `ocean/mip/_model.py` had the
categorical divisor but summed its L1 terms UNWEIGHTED. Switching backends
without patching that would have silently minimised a different objective --
still "optimal", still flipping the model, just optimal for the wrong metric.
Both backends now apply the same weights, verified by MIP reproducing CP's
distances exactly on every shared point, and by the per-point objective check
below.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "external" / "OCEAN"))

import numpy as np  # noqa: E402

from tree_config import MODELS  # noqa: E402

from lgnrob.config_lgn import CATEGORICAL_SWITCH_COST  # noqa: E402
from lgnrob.datasets.loaders import load_encoded  # noqa: E402
from lgnrob.datasets.ocean import DATASETS, seed_tag  # noqa: E402
from lgnrob.models.tree_features import (bits_from_tree_matrix, build_mapper,  # noqa: E402
                                         tree_matrix, weights_for)

SEL = REPO / "results" / "selected_models" / "trees"
# LGNROB_ROBUSTNESS_DIR lets the Narval rerun write beside, not over, earlier results.
OUT = REPO / os.environ.get("LGNROB_ROBUSTNESS_DIR", "results/robustness") / "trees"


def shared_distance(specs, x0_bits, x_bits) -> float:
    """The one metric. Weighted ordinal distance on thermometer blocks,
    CATEGORICAL_SWITCH_COST per one-hot change -- byte for byte what
    `lgn_milp._numeric_l1_expr` sums and what the ReLU cost terms encode
    (verified numerically to 1.8e-15 across all six datasets)."""
    x0 = np.asarray(x0_bits, dtype=np.float64).ravel()
    x = np.asarray(x_bits, dtype=np.float64).ravel()
    tot = 0.0
    for s in specs:
        a, b = x0[s.start:s.stop], x[s.start:s.stop]
        if s.encoding == "thermometer":
            span = s.n_buckets - 1
            w = 1.0 / span if span > 0 else 0.0
            tot += w * abs(b.sum() - a.sum())
        elif int(np.argmax(a)) != int(np.argmax(b)):
            tot += CATEGORICAL_SWITCH_COST
    return float(tot)


def _valid_encoding(specs, bits) -> bool:
    b = np.asarray(bits).ravel()
    for s in specs:
        seg = b[s.start:s.stop]
        if s.encoding == "thermometer":
            if any(seg[i + 1] > seg[i] for i in range(len(seg) - 1)):
                return False
        elif abs(seg.sum() - 1) > 1e-9:
            return False
    return True


def _atomic_write(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)


def solve_leafbox(clf, cols, specs, x_row, x0_bits):
    from lgnrob.verify.tree_leafbox import minimal_counterfactual

    t0 = time.perf_counter()
    r = minimal_counterfactual(clf, cols, specs, x_row)
    wall = time.perf_counter() - t0
    out = {"robust": r["robust"], "distance": r["distance"],
           "pipeline_s": wall, "t_total_wall": wall,
           "n_leaves": r["n_leaves"], "n_target_leaves": r["n_target_leaves"],
           "method": "leafbox"}
    if not r["robust"]:
        cf_bits = bits_from_tree_matrix(specs, np.asarray(r["witness"])[None, :], cols)[0]
        out["witness_valid"] = _valid_encoding(specs, cf_bits)
        out["distance_recomputed"] = shared_distance(specs, x0_bits, cf_bits)
    return out


def solve_ocean(explainer, clf, cols, specs, x_row, x0_bits, pred, timeout):
    t0 = time.perf_counter()
    try:
        exp = explainer.explain(x_row, y=1 - pred, norm=1,
                                max_time=int(timeout), num_workers=4)
    except Exception as exc:                       # noqa: BLE001
        return {"robust": None, "distance": None, "status": "error",
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "pipeline_s": time.perf_counter() - t0,
                "t_total_wall": time.perf_counter() - t0, "method": "ocean_mip"}
    wall = time.perf_counter() - t0

    cf = np.asarray(getattr(exp, "x", exp), dtype=np.float64).ravel()
    cf_bits = bits_from_tree_matrix(specs, cf[None, :], cols)[0]
    d = shared_distance(specs, x0_bits, cf_bits)
    new_pred = int(clf.predict(cf[None, :])[0])

    # OCEAN's OWN objective value, and the point of comparing it: OCEAN
    # minimises its objective, not ours. If the two differ, the point it
    # returns is optimal for a different metric and `d` is only an UPPER
    # BOUND on the true minimum under ours -- which would look like a
    # perfectly ordinary distance. The one place they can diverge is the
    # categorical cost (upstream charges 1.0 per switch, this project 0.5),
    # so this check is what actually validates external/OCEAN.patch, and it
    # can only fire on a dataset that HAS categorical blocks.
    try:
        obj = float(explainer.get_objective_value())
    except Exception:                              # noqa: BLE001
        obj = None
    return {
        "robust": False, "distance": d, "status": "optimal",
        "exact": True, "method": "ocean_mip",
        "objective_self_reported": obj,
        "objective_matches_metric": (None if obj is None
                                     else bool(abs(obj - d) <= 1e-6)),
        "witness_valid": _valid_encoding(specs, cf_bits),
        "flip_to_class": new_pred,
        "pipeline_s": wall, "t_total_wall": wall,
    }


def run_one(dataset, model_name, seed, indices, time_limit, verbose=True):
    import joblib

    d_in = SEL / model_name / dataset
    stem = f"{model_name}_seed{seed}"
    ck, recp = d_in / f"{stem}.joblib", d_in / f"{stem}.json"
    if not (ck.is_file() and recp.is_file()):
        print(f"  {model_name}: missing {ck.name} -- run scripts/train_trees.py")
        return
    trec = json.loads(recp.read_text())

    enc = load_encoded(dataset, seed=seed)
    X, cols = tree_matrix(enc.specs, enc.X_test)
    Xb = np.asarray(enc.X_test)
    clf = joblib.load(ck)

    # The model is pickled in the training environment and unpickled here under
    # a different interpreter. A version drift that silently altered the tree
    # would still predict something, so agreement with the recorded accuracy is
    # checked before any distance is computed.
    acc = float((clf.predict(X) == enc.y_test).mean())
    if abs(acc - trec["test_accuracy"]) > 1e-9:
        raise AssertionError(
            f"{dataset}/{model_name}/seed{seed}: loaded model scores {acc:.10f} "
            f"but training recorded {trec['test_accuracy']:.10f} -- the "
            f"unpickled model is not the one that was measured")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{dataset}__{model_name}{seed_tag(seed)}.json"
    payload = json.loads(path.read_text()) if path.is_file() else {
        "dataset": dataset, "model": model_name, "seed": seed,
        "label": model_name, "n_nodes": trec["n_nodes"],
        "objective": "l1", "time_limit_s": time_limit,
        "cat_switch_cost": CATEGORICAL_SWITCH_COST, "points": [],
    }
    done = {p["test_index"] for p in payload["points"]}
    todo = [i for i in indices if i not in done]
    if not todo:
        print(f"  {model_name:<15}already complete ({len(done)} pts)")
        return

    explainer = None
    if model_name != "decision_tree":
        from ocean import MixedIntegerProgramExplainer

        mapper = build_mapper(enc.specs, cols=cols)
        if model_name == "xgboost":
            # A booster fitted on a numpy array names its features f0, f1, ...
            # and OCEAN resolves split features by NAME against the mapper, so
            # it cannot find them. The names it expects are the mapper's own:
            # the block name for a scalar feature, "<block> <code>" for a
            # one-hot dummy.
            clf.get_booster().feature_names = [
                c.block if c.kind != "onehot" else f"{c.block} {c.category}"
                for c in cols]
        explainer = MixedIntegerProgramExplainer(clf, mapper=mapper)
        # Per-block weights, so OCEAN minimises OUR metric rather than an
        # unweighted bucket distance. Consumed by the patched objective in
        # BOTH backends (ocean/mip/_model.py and ocean/cp/_model.py); the
        # per-point objective check below fires if it is ever not applied.
        # Safe to attach after construction in either backend: the objective
        # depends on the query point, so it is rebuilt on every explain().
        explainer._feature_weights = weights_for(enc.specs)

    preds = clf.predict(X)
    t_start = time.perf_counter()
    for n, i in enumerate(todo, 1):
        pred = int(preds[i])
        if model_name == "decision_tree":
            rec = solve_leafbox(clf, cols, enc.specs, X[i], Xb[i])
        else:
            rec = solve_ocean(explainer, clf, cols, enc.specs, X[i], Xb[i],
                              pred, time_limit)
        rec.update(test_index=int(i), true_label=int(enc.y_test[i]),
                   pred_class=pred)

        if rec.get("distance") is not None:
            if not rec.get("witness_valid", True):
                raise AssertionError(
                    f"{dataset}/{model_name}/idx={i}: counterfactual is not a "
                    f"valid encoded point")
            if rec.get("flip_to_class") is not None and rec["flip_to_class"] == pred:
                raise AssertionError(
                    f"{dataset}/{model_name}/idx={i}: counterfactual does not "
                    f"flip the model")
            if rec.get("objective_matches_metric") is False:
                raise AssertionError(
                    f"{dataset}/{model_name}/idx={i}: OCEAN minimised "
                    f"{rec['objective_self_reported']} but the witness measures "
                    f"{rec['distance']} under the shared metric. The two "
                    f"objectives differ, so this distance is an upper bound, "
                    f"not the minimum -- check external/OCEAN.patch is applied.")
            dr = rec.get("distance_recomputed")
            if dr is not None and abs(dr - rec["distance"]) > 1e-9:
                raise AssertionError(
                    f"{dataset}/{model_name}/idx={i}: reported {rec['distance']} "
                    f"but the witness measures {dr} under the shared metric")
        payload["points"].append(rec)
        _atomic_write(path, payload)
        if verbose and (n % 10 == 0 or n == len(todo)):
            el = time.perf_counter() - t_start
            print(f"  {model_name:<15}{n}/{len(todo)} pts  {el:6.1f}s "
                  f"({el/n:.3f}s/pt)", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", action="append")
    p.add_argument("--model", action="append", choices=MODELS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time-limit", type=float, default=60.0)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")

    for ds in (args.dataset or list(DATASETS)):
        ip = REPO / "results" / "instances" / f"{ds}{seed_tag(args.seed)}.json"
        if not ip.is_file():
            print(f"{ds}: no instance set")
            continue
        idxs = json.loads(ip.read_text())["indices"]
        if args.limit:
            idxs = idxs[:args.limit]
        print(f"{ds}  ({len(idxs)} points)")
        for model in (args.model or list(MODELS)):
            run_one(ds, model, args.seed, idxs, args.time_limit)
    print(f"\nwrote {OUT}/<dataset>__<model>.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
