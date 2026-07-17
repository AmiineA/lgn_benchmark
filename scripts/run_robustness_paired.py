"""
Cross-model paired robustness comparison (item 1.9): loads/trains the tree
models AND a trained LGN checkpoint for the SAME dataset, intersects EVERY
model's correctly-classified test indices -- trees' own DT/RF/XGB plus the
LGN checkpoint together, not trees among themselves only -- samples once
from that full intersection, and attacks every model on the IDENTICAL
points, all in one combined output file.

run_robustness_trees.py/run_robustness_lgn.py each already intersect-then-sample
(see robustness/sampling.py), but only within their own process: they run
as separate CLIs with no shared state, so run_robustness_trees.py can pair
DT/RF/XGB against each other, and run_robustness_lgn.py has no peer to pair
against at all. This script is the "default for the benchmark" paired mode
that closes that gap, reusing the exact same compute_rob_inf/compute_rob_l0/
compute_rob_inf_lgn/compute_rob_l0_lgn entry points those two CLIs call,
just with sample_indices forced to the joint intersection.

test_index correspondence: load_for_trees(seed) and load_for_lgn(seed=seed,
...) split the SAME underlying row order under the SAME seed for every
dataset -- sklearn's train_test_split depends only on n_samples/
random_state/stratify, never on which or how many arrays are split
alongside it, and adult/breast_cancer's fixed-file/fixed-seed splits are
identical between the two loaders by construction (see datasets/*.py) -- so
a given test_index means the same physical row on both sides. Since the
data split is therefore only valid at ONE shared seed, this script uses the
LGN checkpoint's OWN recorded training seed (checkpoint meta, never a CLI
flag) to load the tree-side data too -- same reasoning as item 1.7 /
run_robustness_lgn.py's module docstring on why reconstructing under a
different seed than training would silently attack train points for the
seed-dependent datasets (compas/diabetes/wdbc).

Usage:
    python scripts/run_robustness_paired.py --dataset adult --variant A \
        --lgn-checkpoint saved_models/adult/lgn_l5_k256_seed0_thermo.pt
    python scripts/run_robustness_paired.py --dataset compas --variant B \
        --lgn-checkpoint saved_models/compas/lgn_l5_k81_seed0_thermo.pt
"""

import os
import json
import argparse
import importlib

import numpy as np
import torch

from lgn_benchmark.models.trees import load_or_train_models
from lgn_benchmark.models.lgn import load_lgn_checkpoint
from lgn_benchmark.robustness.variant_a import compute_rob_inf, compute_rob_inf_lgn
from lgn_benchmark.robustness.variant_b import compute_rob_l0, compute_rob_l0_lgn
from lgn_benchmark.robustness.sampling import intersect_correctly_classified, select_sample_indices
from run_robustness_lgn import _load_test_arrays

_VARIANT_A_DATASETS = {"adult", "diabetes", "wdbc"}
_DEFAULT_ENCODING_SIZE = 10
_FEATURE_ENCODING = "ordinal"  # see run_robustness_trees.py's module docstring


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["adult", "breast_cancer", "compas", "diabetes", "wdbc"],
                        required=True)
    parser.add_argument("--lgn-checkpoint", type=str, required=True,
                        help="Path to a train_lgn.py .pt checkpoint (no auto-discovery).")
    parser.add_argument("--variant", choices=["A", "B"], default="B")
    parser.add_argument("--sample-seed", type=int, default=0,
                        help="Seeds ONLY the random subsample from the joint intersection -- "
                             "the data split itself always comes from the LGN checkpoint's own "
                             "recorded training seed, see module docstring.")
    parser.add_argument("--out", type=str, default="robustness_runs")
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--max-time", type=float, default=5.0)
    parser.add_argument("--start-delta", type=float, default=1.5, help="Variant A only.")
    parser.add_argument("--num-steps", type=int, default=10, help="Variant A only.")
    parser.add_argument("--per-query-timeout", type=float, default=3.0, help="Variant B (L0) only.")
    parser.add_argument("--k-scan", choices=["linear", "binary"], default="linear",
                        help="Variant B (L0) only -- see run_robustness_trees.py --k-scan help.")
    parser.add_argument("--models-path", type=str, default=None,
                        help="Path to a *_models.joblib file for the tree side (bypasses "
                             "auto-discovery/retraining) -- see run_robustness_trees.py.")
    parser.add_argument("--models-dir", type=str, default="saved_models")
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    if args.variant == "A" and args.dataset not in _VARIANT_A_DATASETS:
        raise SystemExit(
            f"--variant=A is not defined for {args.dataset!r} (only "
            f"{sorted(_VARIANT_A_DATASETS)} have numeric features with a real continuous "
            f"span to weight -- see run_robustness_trees.py's module docstring). Use --variant=B."
        )
    run_variant_a = args.variant == "A"

    model, meta = load_lgn_checkpoint(args.lgn_checkpoint)
    numeric_encoding = meta["numeric_encoding"]
    data_seed = meta["seed"]
    encoding_size = meta.get("encoding_size") or _DEFAULT_ENCODING_SIZE
    if run_variant_a and numeric_encoding != "thermometer":
        raise SystemExit(
            f"Variant A ({args.dataset}) requires a thermometer-encoded checkpoint; "
            f"got numeric_encoding={numeric_encoding!r} in {args.lgn_checkpoint}"
        )

    print(f"Loading {args.dataset} (data_seed={data_seed} [from LGN checkpoint], "
          f"numeric_encoding={numeric_encoding!r}, encoding_size={encoding_size}) ...")
    X_test_lgn, y_test_lgn, n_classes = _load_test_arrays(
        args.dataset, numeric_encoding, data_seed, encoding_size)
    assert X_test_lgn.shape[1] == meta["in_dim"], (
        f"reconstructed test data has {X_test_lgn.shape[1]} columns but the checkpoint's own "
        f"meta says in_dim={meta['in_dim']} -- stale checkpoint or changed encoding"
    )

    ds_mod = importlib.import_module(f"lgn_benchmark.datasets.{args.dataset}")
    X_train, X_test, y_train, y_test = ds_mod.load_for_trees(seed=data_seed)
    assert np.array_equal(y_test, y_test_lgn), (
        "tree-side and LGN-side test labels disagree at the shared data_seed -- "
        "load_for_trees/load_for_lgn's splits are no longer aligned for this dataset, so "
        "test_index correspondence (this script's whole premise, see module docstring) does "
        "not hold. This should never happen; if it does, a dataset module's split logic has "
        "diverged between its two loaders."
    )
    print(f"  tree X_test={X_test.shape}, LGN X_test={X_test_lgn.shape}")

    tree_results = load_or_train_models(
        args.dataset, data_seed, X_train, X_test, y_train, y_test, _FEATURE_ENCODING,
        models_path=args.models_path, models_dir=args.models_dir, force_retrain=args.force_retrain,
    )

    correct_idx_by_model = {
        name: np.where(r["clf"].predict(X_test) == y_test)[0] for name, r in tree_results.items()
    }
    with torch.no_grad():
        X_t = torch.tensor(X_test_lgn, dtype=torch.float32).round()
        lgn_preds = model(X_t).argmax(-1).numpy()
    correct_idx_by_model["lgn"] = np.where(lgn_preds == y_test_lgn)[0]

    intersected = intersect_correctly_classified(correct_idx_by_model)
    paired_sample_indices, _ = select_sample_indices(intersected, args.n_samples, args.sample_seed)
    print(f"  paired sample: {len(paired_sample_indices)} points drawn from {len(intersected)} "
          f"correctly classified by all {len(correct_idx_by_model)} models (trees + LGN)")

    out_dir = os.path.join(args.out, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    def _save(summary, tag):
        stem = f"paired_{tag}_seed{data_seed}"
        results_path = os.path.join(out_dir, f"{stem}.json")
        with open(results_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved -> {results_path}")

    if run_variant_a:
        summary = {
            "dataset": args.dataset, "variant": "A", "data_seed": data_seed,
            "sample_seed": args.sample_seed, "lgn_checkpoint": args.lgn_checkpoint,
            "numeric_encoding": numeric_encoding, "feature_encoding": _FEATURE_ENCODING,
            "n_samples": args.n_samples,
            "paired_sample_indices": [int(i) for i in paired_sample_indices],
            "max_time": args.max_time, "start_delta": args.start_delta,
            "num_steps": args.num_steps, "models": {},
        }
        for name, r in tree_results.items():
            clf = r["clf"]
            print(f"\nAttacking {name} (tree, test_acc={r['test_acc']:.4f}) [Variant A] ...")
            rob = compute_rob_inf(
                args.dataset, clf, X_test, y_test, sample_indices=paired_sample_indices,
                start_delta=args.start_delta, max_time=args.max_time, num_steps=args.num_steps,
                n_params=r["n_params"],
            )
            if rob.get("skipped"):
                print(f"  SKIPPED: {rob['reason']}")
            else:
                print(f"  rob_inf_mean={rob['rob_inf_mean']:.4f}  n_witnessed={rob['n_witnessed']}")
            summary["models"][name] = {"kind": "tree", "test_acc": r["test_acc"],
                                       "n_params": r["n_params"], **rob}

        print(f"\nAttacking lgn (test_acc={float((lgn_preds == y_test_lgn).mean()):.4f}) [Variant A] ...")
        rob_lgn = compute_rob_inf_lgn(
            args.dataset, model, meta, X_test_lgn, y_test_lgn,
            sample_indices=paired_sample_indices, start_delta=args.start_delta,
            max_time=args.max_time, num_steps=args.num_steps, encoding_size=encoding_size,
        )
        print(f"  rob_inf_mean={rob_lgn['rob_inf_mean']:.4f}  n_witnessed={rob_lgn['n_witnessed']}")
        summary["models"]["lgn"] = {"kind": "lgn", **rob_lgn}
        _save(summary, "inf")

    else:
        summary = {
            "dataset": args.dataset, "variant": "B", "data_seed": data_seed,
            "sample_seed": args.sample_seed, "lgn_checkpoint": args.lgn_checkpoint,
            "numeric_encoding": numeric_encoding, "feature_encoding": _FEATURE_ENCODING,
            "n_samples": args.n_samples,
            "paired_sample_indices": [int(i) for i in paired_sample_indices],
            "max_time": args.max_time, "per_query_timeout": args.per_query_timeout,
            "k_scan": args.k_scan, "models": {},
        }
        for name, r in tree_results.items():
            clf = r["clf"]
            print(f"\nAttacking {name} (tree, test_acc={r['test_acc']:.4f}) [Variant B / L0] ...")
            rob = compute_rob_l0(
                args.dataset, clf, X_test, y_test, n_classes=n_classes,
                sample_indices=paired_sample_indices, max_time=args.max_time,
                per_query_timeout=args.per_query_timeout, n_params=r["n_params"],
                k_scan=args.k_scan,
            )
            if rob.get("skipped"):
                print(f"  SKIPPED: {rob['reason']}")
            else:
                print(f"  rob_l0_mean={rob['rob_l0_mean']}  n_witnessed={rob['n_witnessed']}")
            summary["models"][name] = {"kind": "tree", "test_acc": r["test_acc"],
                                       "n_params": r["n_params"], **rob}

        print(f"\nAttacking lgn (test_acc={float((lgn_preds == y_test_lgn).mean()):.4f}) [Variant B / L0] ...")
        rob_lgn = compute_rob_l0_lgn(
            args.dataset, model, meta, X_test_lgn, y_test_lgn, n_classes=n_classes,
            sample_indices=paired_sample_indices, max_time=args.max_time,
            per_query_timeout=args.per_query_timeout, encoding_size=encoding_size,
            k_scan=args.k_scan,
        )
        print(f"  rob_l0_mean={rob_lgn['rob_l0_mean']}  n_witnessed={rob_lgn['n_witnessed']}")
        summary["models"]["lgn"] = {"kind": "lgn", **rob_lgn}
        _save(summary, "l0")


if __name__ == "__main__":
    main()
