"""
Trains the ReLU ladder on the ENCODED BINARY input space, and writes the
canonical artifact.

Design constraints, each with a reason:

  * Trained on the encoded bits, so the network's native inputs are exactly
    lgn_benchmark's thermometer/one-hot bits -- same bit ordering, same block
    boundaries. Anything else would need a preprocessing layer inside the
    verified model.
  * Plain Dense + ReLU only. No BatchNorm, no Dropout, no exotic operators:
    OMLT's ONNX parser and alpha-beta-CROWN both accept restricted operator
    sets, and anything else either fails at load time or -- far worse -- loads
    with different semantics. sklearn's MLPClassifier has no BatchNorm or
    Dropout at all, which is one of the reasons it is the canonical form.
  * SINGLE LOGIT output (D1). A binary MLPClassifier has n_outputs_ == 1 with
    a logistic output activation; `coefs_`/`intercepts_` describe the
    PRE-activation graph, and that is what every backend reasons about. The
    logistic is never exported. See models/export.py (Phase 3) -- a baked-in
    final activation is a silent correctness bug, not a load error.
  * A fixed ladder of architectures, IDENTICAL across datasets, so the
    scaling curve is comparable dataset to dataset. Accuracy-matched pairs
    against the LGN sizes are identified POST HOC from these runs rather than
    baked into the training, because parameter count is not a meaningful
    equaliser across model families (an LGN "parameter" is a 16-way gate
    choice; a ReLU parameter is a float).

Canonical artifact, per (dataset, seed, arch):
    model.joblib   the fitted MLPClassifier
    weights.npz    coefs_ / intercepts_, the transport format for every
                   derived export AND for MACE (whose pinned sklearn 0.22
                   cannot unpickle a 1.7 joblib -- see README)
    meta.json      architecture, seeds, accuracies, discretization_id,
                   input bit layout, output convention, logit_scale, model_id

Usage:
    python models/train_relu.py --dataset diabetes --seed 0
    python models/train_relu.py --all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lgnrob.config_lgn import DEFAULT_ENCODING_SIZE  # noqa: E402

from common.datasets import load_test_split  # noqa: E402
from common.encoding import DATASETS, discretization_id, in_dim, layout  # noqa: E402
from common.forward import forward_scalar_logit, logit_scale, predict  # noqa: E402

ARTIFACT_ROOT = REPO_ROOT / "models" / "artifacts"

# The ladder. Same rungs for every dataset (see module docstring).
# Each rung IS its hidden-layer spec: a single number is one hidden layer of
# that width, and every `x` adds a layer. `32x32` is two hidden layers of 32.
# The network is always in_dim -> [hidden] -> 1 logit.
#
# Centred on the ACCURACY-MATCHED regime, which is where the headline
# comparison lives. Measured on these datasets, accuracy saturates almost
# immediately: on diabetes a 4-unit network reaches .8182, above every LGN
# checkpoint, and every LGN size on adult/wdbc pairs to a rung of 16 or 32.
# Wider rungs cost 10-1000x more to verify while being no more accurate, so
# the ladder brackets the useful region rather than flooring at it.
#
# 64x64 and 64x64x64 were removed: 64x64 already needs ~51 s median and 159 s
# worst case per point on diabetes, and 64x64x64 did not finish four points in
# twenty-five minutes -- a full sweep would run for hours per dataset without
# adding an accuracy-matched pair.
LADDER: dict[str, tuple[int, ...]] = {
    "4":     (4,),
    "8":     (8,),
    "16":    (16,),
    "32":    (32,),
    "32x32": (32, 32),
}

# Outside the ladder: a fallback rung for cross-backend agreement if MACE
# cannot finish even the smallest real rung. MACE needs ~340 s per bisection
# iteration at two hidden units, so this exists purely so the agreement test
# the brief asks for has somewhere to run. Never enters a scaling curve.
# (`toy4` was retired: 4 units is now rung "4", a genuine accuracy-matched
# model rather than a toy -- see ledger B-19.)
TOY_LADDER: dict[str, tuple[int, ...]] = {
    "toy2": (2,),
}

ALL_ARCHS: dict[str, tuple[int, ...]] = {**LADDER, **TOY_LADDER}

OUTPUT_CONVENTION = "single_logit"


def _train_arrays(dataset: str, seed: int, encoding_size: int):
    """Encoded train/test arrays straight from lgn_benchmark's own loader.

    load_lgn_test_arrays only surfaces the test split, so the train split is
    pulled from the same load_for_lgn call -- the identical code path, not a
    parallel one.

    DETERMINISM. load_for_lgn builds its TRAIN DataLoader with shuffle=True,
    so flattening it yields rows in an order drawn from torch's GLOBAL RNG.
    The set of rows is identical every time; the order is not. That order
    changes what MLPClassifier's own seeded shuffle produces, and therefore
    changes the fitted network -- observed directly: diabetes/16 at seed 0
    trained to test accuracy 0.7857 in one process and 0.7792 in the next.

    Two fixes are applied, deliberately belt-and-braces because a
    non-reproducible canonical artifact would silently invalidate every
    derived export and every recorded model_id:

      1. torch's global RNG is seeded immediately before the call, making the
         DataLoader's permutation itself a function of `seed`;
      2. the flattened train rows are then restored to a canonical order
         (lexicographic by encoded bits, then label), so the result does not
         depend on torch's shuffling semantics at all -- including if a future
         torch release changes them.

    Row order carries no information here: MLPClassifier reshuffles internally
    from its own `random_state` regardless.
    """
    import torch

    from lgnrob.config_lgn import QUANTILE_BINNED_DATASETS
    from lgnrob.datasets import flatten_loader, get_dataset_module

    torch.manual_seed(seed)

    kwargs = dict(seed=seed, numeric_encoding="thermometer")
    if dataset in QUANTILE_BINNED_DATASETS:
        kwargs["encoding_size"] = encoding_size
    loaders, _, _, n_classes, dim = get_dataset_module(dataset).load_for_lgn(**kwargs)
    X_train, y_train = flatten_loader(loaders.train)
    X_test, y_test = flatten_loader(loaders.test)

    X_train, y_train = _canonical_order(X_train, y_train)
    # The test loader is built with shuffle=False, so its order is already
    # deterministic AND matches the order every Instance's sample_index refers
    # to. It must NOT be reordered.
    return (X_train.astype(np.float64), y_train.astype(np.int64),
            X_test.astype(np.float64), y_test.astype(np.int64), n_classes, dim)


def _canonical_order(X: np.ndarray, y: np.ndarray):
    """Stable lexicographic sort of (bits..., label). Removes any dependence
    on the order a shuffling DataLoader happened to emit."""
    X = np.asarray(X)
    y = np.asarray(y)
    # np.lexsort treats its LAST key as primary, so the bit columns are
    # appended in reverse and the label goes first (least significant).
    keys = [y] + [X[:, j] for j in range(X.shape[1] - 1, -1, -1)]
    order = np.lexsort(keys)
    return X[order], y[order]


def _model_id(coefs, intercepts, meta_core: dict) -> str:
    """Hash of the canonical artifact. Every derived export records it, so a
    stale export can never be used against a retrained model."""
    h = hashlib.sha256()
    h.update(json.dumps(meta_core, sort_keys=True, separators=(",", ":")).encode())
    for arr in list(coefs) + list(intercepts):
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def train_one(dataset: str, arch_name: str, seed: int = 0,
              encoding_size: int = DEFAULT_ENCODING_SIZE,
              max_iter: int = 2000, alpha: float = 1e-4,
              out_root: Path = ARTIFACT_ROOT, verbose: bool = True) -> dict:
    from joblib import dump
    from sklearn.metrics import accuracy_score
    from sklearn.neural_network import MLPClassifier

    hidden = ALL_ARCHS[arch_name]
    X_train, y_train, X_test, y_test, n_classes, dim = _train_arrays(
        dataset, seed, encoding_size)

    specs = layout(dataset, seed, encoding_size)
    if dim != in_dim(specs):
        raise AssertionError(
            f"{dataset}: loader says in_dim={dim}, layout tiles {in_dim(specs)}")
    if n_classes != 2:
        raise ValueError(f"{dataset}: n_classes={n_classes}; single-logit convention "
                         f"is binary only")

    clf = MLPClassifier(
        hidden_layer_sizes=hidden,
        activation="relu",              # Dense + ReLU only, by construction
        solver="adam",
        alpha=alpha,
        max_iter=max_iter,
        random_state=seed,              # recorded in meta.json
        early_stopping=False,           # deterministic given the seed
        shuffle=True,
    )
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(X_train, y_train)

    if clf.n_outputs_ != 1:
        raise AssertionError(
            f"expected a single output unit under the {OUTPUT_CONVENTION} "
            f"convention, got n_outputs_={clf.n_outputs_}")

    coefs = [np.asarray(c, dtype=np.float64) for c in clf.coefs_]
    intercepts = [np.asarray(b, dtype=np.float64) for b in clf.intercepts_]

    # The reference forward pass must reproduce sklearn's own decisions, or
    # the oracle every later contract test relies on is itself wrong.
    ref_pred = predict(coefs, intercepts, X_test)
    skl_pred = clf.predict(X_test)
    if not np.array_equal(ref_pred, skl_pred):
        n_bad = int((ref_pred != skl_pred).sum())
        raise AssertionError(
            f"{dataset}/{arch_name}: the numpy reference forward pass disagrees with "
            f"sklearn's own predict on {n_bad}/{len(skl_pred)} test points. The "
            f"reference is the validation oracle for every backend, so this must "
            f"be exact before anything downstream can be trusted."
        )

    scale = logit_scale(coefs, intercepts, X_test)
    train_acc = float(accuracy_score(y_train, clf.predict(X_train)))
    test_acc = float(accuracy_score(y_test, skl_pred))
    disc_id = discretization_id(dataset, seed, encoding_size)

    meta_core = {
        "dataset": dataset,
        "arch": arch_name,
        "hidden_layer_sizes": list(hidden),
        "seed": seed,
        "encoding_size": encoding_size,
        "discretization_id": disc_id,
        "output_convention": OUTPUT_CONVENTION,
        "in_dim": int(in_dim(specs)),
        "n_classes": 2,
    }
    meta = {
        **meta_core,
        "model_id": _model_id(coefs, intercepts, meta_core),
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        # The scale the ReLU tie-break epsilon is expressed relative to.
        # common/flip.py turns (logit_scale, relu_epsilon_rel) into the
        # absolute epsilon that every backend must use identically.
        "logit_scale": scale,
        "logit_abs_min": float(np.min(np.abs(forward_scalar_logit(coefs, intercepts, X_test)))),
        "logit_abs_max": float(np.max(np.abs(forward_scalar_logit(coefs, intercepts, X_test)))),
        "layer_shapes": [list(c.shape) for c in coefs],
        "n_parameters": int(sum(c.size for c in coefs) + sum(b.size for b in intercepts)),
        "input_bit_layout": [asdict(s) for s in specs],
        "sklearn_version": __import__("sklearn").__version__,
        "trained_by": "models/train_relu.py",
    }

    out_dir = out_root / dataset / f"seed{seed}" / arch_name
    out_dir.mkdir(parents=True, exist_ok=True)
    dump(clf, out_dir / "model.joblib")
    np.savez(
        out_dir / "weights.npz",
        n_layers=np.array(len(coefs)),
        **{f"coef_{i}": c for i, c in enumerate(coefs)},
        **{f"intercept_{i}": b for i, b in enumerate(intercepts)},
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True))

    if verbose:
        print(f"  {dataset:<14} {arch_name:<10} in_dim={meta['in_dim']:<4} "
              f"params={meta['n_parameters']:<7} train={train_acc:.4f} "
              f"test={test_acc:.4f} logit_scale={scale:.4g}")
    return meta


def load_artifact(dataset: str, arch_name: str, seed: int = 0,
                  out_root: Path = ARTIFACT_ROOT):
    """(coefs, intercepts, meta) from the canonical artifact's npz + meta.json.

    Reads the npz rather than the joblib on purpose: the npz is the transport
    format every derived export and every backend uses, so loading it here
    means the tests exercise the same path production does.
    """
    d = out_root / dataset / f"seed{seed}" / arch_name
    meta = json.loads((d / "meta.json").read_text())
    with np.load(d / "weights.npz") as z:
        n = int(z["n_layers"])
        coefs = [z[f"coef_{i}"] for i in range(n)]
        intercepts = [z[f"intercept_{i}"] for i in range(n)]
    return coefs, intercepts, meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--all", action="store_true", help="every dataset x every rung")
    p.add_argument("--arch", choices=sorted(ALL_ARCHS), action="append",
                   help="repeatable; default is the whole ladder")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encoding-size", type=int, default=DEFAULT_ENCODING_SIZE)
    p.add_argument("--max-iter", type=int, default=2000)
    args = p.parse_args(argv)

    if not args.all and not args.dataset:
        p.error("pass --dataset or --all")

    datasets = list(DATASETS) if args.all else [args.dataset]
    archs = args.arch or list(LADDER)

    metas = []
    for ds in datasets:
        print(f"[{ds}] seed={args.seed} encoding_size={args.encoding_size}")
        for arch in archs:
            metas.append(train_one(ds, arch, seed=args.seed,
                                   encoding_size=args.encoding_size,
                                   max_iter=args.max_iter))
    # MERGE rather than overwrite. A single-dataset run (`--dataset adult`)
    # previously clobbered the manifest with just that dataset's rungs,
    # silently dropping every other dataset from it -- which then looks like
    # the ladder is incomplete rather than like the manifest is wrong.
    manifest = ARTIFACT_ROOT / f"manifest_seed{args.seed}.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if manifest.is_file():
        for m in json.loads(manifest.read_text()):
            existing[(m["dataset"], m["arch"])] = m
    for m in metas:
        existing[(m["dataset"], m["arch"])] = m
    merged = [existing[k] for k in sorted(existing)]
    manifest.write_text(json.dumps(merged, indent=2, sort_keys=True))
    print(f"\nwrote {manifest} ({len(merged)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
