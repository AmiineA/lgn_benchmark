#!/usr/bin/env python3
"""
Train the tree family, with training time, inference time and footprint.

    python scripts/train_trees.py                      # every dataset
    python scripts/train_trees.py --dataset compas --seeds 2
    python scripts/train_trees.py --task-id 0          # one dataset, for SLURM

Needs no solver and no OCEAN, so it runs on the cluster alongside the other
two families' training. Robustness is a separate script and runs elsewhere --
see docs/TREES.md.

WHAT IT MEASURES, and why each is measured the way it is:

  accuracy        over N_SEEDS seeds, like the other two families.
  train_time_s    wall clock around `fit`, after a warm-up fit on synthetic
                  data absorbs BLAS thread-pool setup and first-touch page
                  faults -- the same treatment the LGN and ReLU trainers get,
                  so the three training columns are measured alike.
  infer_time      single-threaded, min over N_TIMING_REPS after a warm-up,
                  reusing `lgnrob.models.trees._infer`. That routes the RANDOM
                  FOREST through treelite's compiled GTIL rather than
                  sklearn's `predict`, which is 3-6x slower purely from Python
                  per-tree dispatch; timing that against XGBoost's compiled
                  booster would measure the dispatch layer, not the model.

                  TIMED ON A TILED TEST SET, same protocol as
                  benchmark_models.py's BENCH_MIN_SAMPLES: german_credit (200
                  test rows) and students (79) are small enough that a single
                  predict() call measures per-call overhead, not throughput --
                  first observed here as students/decision_tree reading
                  ~1100 ns/sample on a 41-NODE tree while adult/decision_tree
                  reads ~72 ns/sample on a 99-node tree, i.e. the SMALLER tree
                  timing SLOWER, which is only possible if the number being
                  measured isn't the tree at all. The test split is repeated
                  up to >= BENCH_MIN_SAMPLES rows and the timing is divided by
                  that count; accuracy is still computed on the true,
                  untiled split.
  n_nodes         total decision + leaf nodes, the tree analogue of gates and
                  parameters.
  footprint       bytes of the arrays inference actually needs, matching the
                  definition used for the other families: for a tree that is
                  the per-node feature index, threshold, children and leaf
                  value -- not the pickle, which carries the training state.

The models are saved because the robustness stage must attack the SAME fitted
models these numbers describe, not a refit of them.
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

import numpy as np  # noqa: E402

from tree_config import MAX_DEPTH, MODELS, N_ESTIMATORS, N_SEEDS, dt_max_leaves, model_specs  # noqa: E402

from lgnrob.datasets.loaders import load_encoded  # noqa: E402
from lgnrob.datasets.ocean import DATASETS  # noqa: E402
from lgnrob.models.tree_features import column_names, tree_matrix  # noqa: E402

OUT = REPO / "results" / "selected_models" / "trees"

# Same value and same reasoning as benchmark_models.py's BENCH_MIN_SAMPLES:
# per-sample cost is overhead-dominated below ~2048 rows and has plateaued by
# 8192 (see that module's docstring for the measured convergence curve).
# Reusing the same constant, not re-deriving one, keeps tree inference numbers
# comparable to the LGN/ReLU ones under the same protocol.
BENCH_MIN_SAMPLES = 8192


def _tile_to(X, min_n=BENCH_MIN_SAMPLES, multiple=64):
    """Repeat rows of X up to >= min_n, rounded up to `multiple`. Sound only
    because tree inference is data-independent in control flow per row --
    a repeated row costs exactly what a distinct one does."""
    n = len(X)
    target = max(min_n, n)
    target = ((target + multiple - 1) // multiple) * multiple
    return np.concatenate([X] * (-(-target // n)))[:target]


def warm_up(n_features: int) -> None:
    """Throwaway fits on synthetic data. Same reasoning as the LGN and ReLU
    trainers: the first fit in a process pays BLAS thread-pool setup and
    first-touch page faults, and charging that to whichever model happens to
    go first would make the training column depend on ordering. Uses its own
    RandomState, so it cannot perturb any seeded fit."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    rng = np.random.RandomState(0)
    X, y = rng.rand(64, max(2, n_features)), rng.randint(0, 2, 64)
    DecisionTreeClassifier(random_state=0, max_leaf_nodes=8).fit(X, y)
    RandomForestClassifier(random_state=0, n_estimators=4, max_depth=3,
                           n_jobs=1).fit(X, y)


def infer_rf_compiled(clf, X, reps: int = 20):
    """Random forest inference through tl2cgen's COMPILED C model.

    treelite 4.x split its two predictors: GTIL is an interpreter and is what
    `lgnrob.models.trees._infer_rf_treelite` uses; the C compiler moved to
    tl2cgen. The difference is not marginal -- measured on compas/random_forest
    (6254 nodes): GTIL 6774 ns/sample, compiled 2035 ns/sample, 3.3x. Against
    XGBoost's vectorised native predictor, timing the interpreter would report
    treelite's implementation rather than the model, which is the same mistake
    as timing sklearn's Python per-tree dispatch.

    Returns (preds, best_seconds, engine) and falls back to the caller's path
    if tl2cgen is unavailable, recording which engine actually ran. Predictions
    are checked against sklearn's own `predict`: tl2cgen currently bundles an
    older treelite than the one that serialises the model, and it warns about
    it, so agreement is verified rather than assumed.
    """
    import tempfile

    import tl2cgen
    import treelite

    X = np.ascontiguousarray(X, dtype=np.float64)
    ref = clf.predict(X)
    tl = treelite.sklearn.import_model(clf)
    lib = str(Path(tempfile.mkdtemp()) / "rf.so")
    tl2cgen.export_lib(tl, toolchain="gcc", libpath=lib,
                       params={"parallel_comp": 4}, verbose=False)
    predictor = tl2cgen.Predictor(lib, nthread=1)
    dm = tl2cgen.DMatrix(X, dtype="float64")

    out = predictor.predict(dm)
    flat = out.reshape(len(X), -1)
    preds = (flat[:, -1] > 0.5).astype(int) if flat.shape[1] > 1 else (flat[:, 0] > 0.5).astype(int)
    if not np.array_equal(preds, ref):
        raise AssertionError(
            f"tl2cgen disagrees with sklearn on "
            f"{int((preds != ref).sum())}/{len(ref)} rows; its timing would "
            f"describe a different model")

    predictor.predict(dm)                       # warm-up, discarded
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        predictor.predict(dm)
        best = min(best, time.perf_counter() - t0)
    return ref, best, "tl2cgen_compiled"


def node_count(name: str, clf) -> int:
    if name == "decision_tree":
        return int(clf.tree_.node_count)
    if name == "random_forest":
        return int(sum(e.tree_.node_count for e in clf.estimators_))
    return int(len(clf.get_booster().trees_to_dataframe()))


def footprint_bytes(name: str, clf) -> int:
    """The arrays a forward pass touches, consistent with the LGN/ReLU
    definition: never the pickle, which stores fitted training state."""
    def one(t):
        # feature index (int32) + threshold (float64) + two children (int32)
        # per node, plus one class score per leaf.
        return int(t.node_count * (4 + 8 + 4 + 4) + t.n_leaves * 8)

    if name == "decision_tree":
        return one(clf.tree_)
    if name == "random_forest":
        return int(sum(one(e.tree_) for e in clf.estimators_))
    df = clf.get_booster().trees_to_dataframe()
    # xgboost: split feature, threshold, two child ids, and a leaf value.
    return int(len(df) * (4 + 8 + 4 + 4 + 8))


def run_dataset(dataset: str, seeds, out_root: Path, verbose=True) -> None:
    from joblib import dump
    from sklearn.metrics import accuracy_score

    from lgnrob.models.trees import _infer, _train

    for seed in seeds:
        enc = load_encoded(dataset, seed=seed)
        Xtr, cols = tree_matrix(enc.specs, enc.X_train)
        Xte, _ = tree_matrix(enc.specs, enc.X_test)
        ytr, yte = enc.y_train, enc.y_test
        warm_up(Xtr.shape[1])

        for name, clf in model_specs(seed, len(ytr)).items():
            d = out_root / name / dataset
            d.mkdir(parents=True, exist_ok=True)
            stem = f"{name}_seed{seed}"
            if (d / f"{stem}.json").is_file() and (d / f"{stem}.joblib").is_file():
                if verbose:
                    print(f"  skip {dataset}/{name}/seed{seed}")
                continue

            clf, train_time = _train(clf, Xtr, ytr)
            # Accuracy comes from the TRUE test split; timing runs on a tiled
            # copy of it (see BENCH_MIN_SAMPLES above) so the two never share
            # a call and a small split can't silently corrupt both.
            preds = clf.predict(Xte)
            Xte_timed = _tile_to(Xte)
            n_timed = len(Xte_timed)
            if name == "random_forest":
                try:
                    _, infer_time, engine = infer_rf_compiled(clf, Xte_timed)
                except ImportError:
                    _, infer_time = _infer(clf, Xte_timed, time_inference=True)
                    engine = "treelite_gtil"
            else:
                _, infer_time = _infer(clf, Xte_timed, time_inference=True)
                engine = "native_predict"
            acc = float(accuracy_score(yte, preds))
            n_nodes = node_count(name, clf)
            rec = {
                "family": "trees", "model": name, "dataset": dataset,
                "seed": seed, "in_dim": int(enc.in_dim),
                "n_tree_columns": int(Xtr.shape[1]),
                "columns": column_names(cols),
                "n_train": int(len(ytr)), "n_test": int(len(yte)),
                "test_accuracy": acc,
                "train_accuracy": float(accuracy_score(ytr, clf.predict(Xtr))),
                "train_time_s": float(train_time),
                "infer_time_per_sample_ns": (
                    float(infer_time / n_timed * 1e9)
                    if infer_time is not None else None),
                "infer_engine": engine,
                "infer_n_timed": n_timed,
                "n_nodes": n_nodes,
                "footprint_bytes": footprint_bytes(name, clf),
                "n_estimators": N_ESTIMATORS if name != "decision_tree" else 1,
                "max_depth": MAX_DEPTH if name != "decision_tree" else None,
                "dt_max_leaf_nodes": (dt_max_leaves(len(ytr))
                                      if name == "decision_tree" else None),
            }
            dump(clf, d / f"{stem}.joblib")
            rec["checkpoint_bytes"] = (d / f"{stem}.joblib").stat().st_size
            (d / f"{stem}.json").write_text(json.dumps(rec, indent=1))
            if verbose:
                ins = rec["infer_time_per_sample_ns"]
                print(f"  {dataset:<15}{name:<15}seed{seed:<3}acc {acc:.4f}  "
                      f"train {train_time:6.2f}s  infer {ins:8.1f} ns/sample  "
                      f"{n_nodes} nodes", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", action="append")
    p.add_argument("--task-id", type=int,
                   help="index into DATASETS, for a SLURM array")
    p.add_argument("--seeds", type=int, default=N_SEEDS)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    # Single-threaded everywhere except the RF's own n_jobs, which is part of
    # what that learner IS; the inference timing forces n_jobs=1 separately.
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")

    datasets = (args.dataset if args.dataset
                else [DATASETS[args.task_id]] if args.task_id is not None
                else list(DATASETS))
    out_root = Path(args.out) if args.out else OUT
    for ds in datasets:
        print(f"{ds}")
        run_dataset(ds, range(args.seeds), out_root)
    print(f"\nwrote {out_root}/<model>/<dataset>/<model>_seed<N>.{{json,joblib}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
