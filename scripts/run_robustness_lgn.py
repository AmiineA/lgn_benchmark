"""
LGN counterpart to run_robustness_trees.py -- computes the SAME robustness
variants (see robustness/lgn_circuit.py, robustness/variant_a.py,
robustness/variant_b.py for the full design rationale) directly against a
trained LGN checkpoint, homogeneous with the tree-side metrics by
construction (same per-feature bucket/category layout, same weighting
formula, same block-count definition for L0).

  Variant B -- "L0" (ALL datasets): exact minimal COUNT of feature blocks
  that must change to flip the prediction. Works with either numeric
  encoding, always computed. Reported as rob_l0_mean/std.

  Variant A -- "fixed categoricals, ordinal distance" (adult, diabetes, wdbc
  ONLY -- see run_robustness_trees.py's module docstring for why compas/
  breast_cancer's ordinal features don't support Variant A at all): requires
  a THERMOMETER-encoded checkpoint (Hamming distance == bucket distance only
  holds for thermometer, not one-hot numeric encoding). Reported as
  rob_inf_mean/std, saved to a separate `*_inf_*.json` file alongside Variant
  B's `*_l0_*.json`.

No checkpoint auto-discovery -- --lgn-checkpoint must be given explicitly,
since not every dataset has a trained checkpoint in saved_models/ yet.

Data reconstruction is driven by the CHECKPOINT's own meta (numeric_encoding,
data split seed, encoding_size), not by CLI flags -- diabetes/wdbc/compas's
train/test splits are seed-DEPENDENT, so reconstructing the test set under a
different seed than the one the checkpoint was trained with would silently
attack train points. --seed here controls ONLY which correctly-classified
points get sampled for attack, not the data split.

Usage:
    python scripts/run_robustness_lgn.py --dataset adult --lgn-checkpoint saved_models/adult/lgn_l5_k256_seed0_thermo.pt
    python scripts/run_robustness_lgn.py --dataset breast_cancer --lgn-checkpoint saved_models/breast_cancer/lgn_l5_k128_seed0_onehot.pt
"""

import os
import json
import argparse

import numpy as np

from lgn_benchmark.models.lgn import load_lgn_checkpoint
from lgn_benchmark.robustness.variant_a import compute_rob_inf_lgn
from lgn_benchmark.robustness.variant_b import compute_rob_l0_lgn
from lgn_benchmark.config import DEFAULT_ENCODING_SIZE as _DEFAULT_ENCODING_SIZE

_VARIANT_A_DATASETS = {"adult", "diabetes", "wdbc"}


def _flatten_test_loader(test_loader):
    """Concatenates every batch of a (shuffle=False) test DataLoader into
    flat numpy X/y arrays -- reuses each dataset's own load_for_lgn exactly
    (same download/encode/split code path the checkpoint was trained
    against) rather than re-deriving the encoding here."""
    Xs, ys = [], []
    for xb, yb in test_loader:
        Xs.append(xb.numpy())
        ys.append(yb.numpy())
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)


def _load_test_arrays(dataset, numeric_encoding, data_seed, encoding_size):
    import importlib
    ds_mod = importlib.import_module(f"lgn_benchmark.datasets.{dataset}")
    load_kwargs = dict(seed=data_seed, numeric_encoding=numeric_encoding)
    if dataset in ("diabetes", "wdbc"):
        load_kwargs["encoding_size"] = encoding_size
    loaders, _, _, n_classes, in_dim = ds_mod.load_for_lgn(**load_kwargs)
    X_test, y_test = _flatten_test_loader(loaders.test)
    assert X_test.shape[1] == in_dim, (X_test.shape, in_dim)
    return X_test.astype(np.float64), y_test, n_classes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["adult", "breast_cancer", "compas", "diabetes", "wdbc"],
                        required=True)
    parser.add_argument("--lgn-checkpoint", type=str, required=True,
                        help="Path to a train_lgn.py .pt checkpoint (no auto-discovery).")
    parser.add_argument("--variant", choices=["A", "B"], default="B",
                        help="A: fixed categoricals, ordinal distance (adult/diabetes/wdbc "
                             "only, requires a thermometer checkpoint). B (default): L0 "
                             "feature-block count (any dataset, either encoding).")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seeds ONLY the random subsample of correctly-classified "
                             "points to attack -- the data split itself always comes from "
                             "the checkpoint's own recorded training seed, see module "
                             "docstring.")
    parser.add_argument("--out", type=str, default="robustness_runs")
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--sample-indices", type=int, nargs="+", default=None)
    parser.add_argument("--max-time", type=float, default=5.0)
    parser.add_argument("--start-delta", type=float, default=1.5,
                        help="Variant A only.")
    parser.add_argument("--num-steps", type=int, default=10,
                        help="Variant A only.")
    parser.add_argument("--per-query-timeout", type=float, default=3.0,
                        help="Variant B (L0) only.")
    parser.add_argument("--k-scan", choices=["linear", "binary"], default="linear",
                        help="Variant B (L0) only: see run_robustness_trees.py --k-scan help "
                             "-- 'linear' (default) or 'binary' (O(log d) queries when no "
                             "per-query timeout occurs, identical result).")
    args = parser.parse_args()

    if args.variant == "A" and args.dataset not in _VARIANT_A_DATASETS:
        raise SystemExit(
            f"--variant=A is not defined for {args.dataset!r} (only "
            f"{sorted(_VARIANT_A_DATASETS)} have numeric features with a real continuous "
            f"span to weight -- see module docstring). Use --variant=B."
        )
    run_variant_a = args.variant == "A"
    run_variant_b = args.variant == "B"

    model, meta = load_lgn_checkpoint(args.lgn_checkpoint)
    numeric_encoding = meta["numeric_encoding"]
    data_seed = meta["seed"]
    encoding_size = meta.get("encoding_size")
    if encoding_size is None:
        encoding_size = _DEFAULT_ENCODING_SIZE
        if args.dataset in ("diabetes", "wdbc"):
            print(f"  WARNING: checkpoint meta has no 'encoding_size' (predates that field) "
                  f"-- assuming the default ({_DEFAULT_ENCODING_SIZE}). If this checkpoint "
                  f"was trained with a non-default --encoding-size, this reconstruction will "
                  f"be WRONG. Retrain to get a checkpoint with 'encoding_size' recorded.")
    if run_variant_a and numeric_encoding != "thermometer":
        raise SystemExit(
            f"Variant A ({args.dataset}) requires a thermometer-encoded checkpoint; "
            f"got numeric_encoding={numeric_encoding!r} in {args.lgn_checkpoint}"
        )
    print(f"Loading {args.dataset} test set (data_seed={data_seed} [from checkpoint], "
          f"numeric_encoding={numeric_encoding!r}, encoding_size={encoding_size}) ...")
    X_test, y_test, n_classes = _load_test_arrays(args.dataset, numeric_encoding, data_seed, encoding_size)
    assert X_test.shape[1] == meta["in_dim"], (
        f"reconstructed test data has {X_test.shape[1]} columns but the checkpoint's own "
        f"meta says in_dim={meta['in_dim']} -- this checkpoint does not match "
        f"datasets.{args.dataset}.load_for_lgn's current encoding (stale checkpoint, wrong "
        f"--dataset, or the dataset module's encoding has changed since training)"
    )
    print(f"  X_test={X_test.shape}, n_classes={n_classes}")

    out_dir = os.path.join(args.out, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    def _save(summary, tag):
        stem = f"lgn_{numeric_encoding}_{tag}_seed{args.seed}"
        results_path = os.path.join(out_dir, f"{stem}.json")
        with open(results_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved -> {results_path}")

    if run_variant_a:
        rob_a = compute_rob_inf_lgn(
            args.dataset, model, meta, X_test, y_test,
            n_samples=args.n_samples, seed=args.seed, sample_indices=args.sample_indices,
            start_delta=args.start_delta, max_time=args.max_time, num_steps=args.num_steps,
            encoding_size=encoding_size,
        )
        print(f"  rob_inf_mean={rob_a['rob_inf_mean']:.4f}  rob_inf_std={rob_a['rob_inf_std']:.4f}  "
              f"(sound, witnessed-only; optimistic mean={rob_a['rob_inf_mean_optimistic']:.4f})  "
              f"({rob_a['n_samples']}/{rob_a['n_correct']} correctly-classified points "
              f"attacked, {rob_a['n_witnessed']} witnessed, {rob_a['n_censored']} censored, "
              f"{rob_a['n_timeout_contaminated']} timeout-contaminated)")
        if rob_a["skipped_incorrect"]:
            print(f"  (skipped requested indices not correctly classified: {rob_a['skipped_incorrect']})")
        summary_a = {
            "dataset": args.dataset, "variant": "A", "lgn_checkpoint": args.lgn_checkpoint,
            "numeric_encoding": numeric_encoding, "data_seed": data_seed, "sample_seed": args.seed,
            "n_samples": args.n_samples, "max_time": args.max_time,
            "start_delta": args.start_delta, "num_steps": args.num_steps,
            **rob_a,
        }
        _save(summary_a, "inf")

    if run_variant_b:
        rob_b = compute_rob_l0_lgn(
            args.dataset, model, meta, X_test, y_test, n_classes=n_classes,
            n_samples=args.n_samples, seed=args.seed, sample_indices=args.sample_indices,
            max_time=args.max_time, per_query_timeout=args.per_query_timeout,
            encoding_size=encoding_size, k_scan=args.k_scan,
        )
        print(f"  rob_l0_mean={rob_b['rob_l0_mean']}  rob_l0_std={rob_b['rob_l0_std']}  "
              f"(censored mean={rob_b['rob_l0_mean_censored']})  "
              f"({rob_b['n_samples']}/{rob_b['n_correct']} correctly-classified points "
              f"attacked, {rob_b['n_witnessed']} witnessed, "
              f"{rob_b['n_unflippable_exhausted']} confirmed unflippable, "
              f"{rob_b['n_inconclusive_timeout']} inconclusive)")
        if rob_b["skipped_incorrect"]:
            print(f"  (skipped requested indices not correctly classified: {rob_b['skipped_incorrect']})")
        summary_b = {
            "dataset": args.dataset, "variant": "B", "lgn_checkpoint": args.lgn_checkpoint,
            "numeric_encoding": numeric_encoding, "data_seed": data_seed, "sample_seed": args.seed,
            "n_samples": args.n_samples, "max_time": args.max_time,
            "per_query_timeout": args.per_query_timeout, "k_scan": args.k_scan,
            **rob_b,
        }
        _save(summary_b, "l0")


if __name__ == "__main__":
    main()
