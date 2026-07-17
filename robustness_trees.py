"""
Compute the tree-side robustness metric for the models trained by
train_trees.py, using dtai-veritas (see robustness/tree_verifier.py,
robustness/variant_a.py, robustness/variant_b.py for the full design
rationale).

  Variant B -- "L0" (ALL datasets): exact minimal COUNT of feature blocks
    (numeric or categorical, counted uniformly) that must change to flip the
    prediction. Always computed -- it's well-defined for any set of feature
    blocks regardless of type, so unlike Variant A there's no dataset where
    it doesn't apply. Reported as rob_l0_mean/std.

  Variant A -- "fixed categoricals, ordinal distance" (adult, diabetes, wdbc
    ONLY): weighted-L-infinity attack distance over numeric features only
    (bucket-index distance, exactly matching an LGN's thermometer bit-flip
    count), categorical features always held fixed. Restricted to these
    three because it needs numeric features with a real continuous span to
    weight by -- compas's RecSupervisionLevel and breast_cancer's "ordered"
    features (age, tumor-size, ...) are atomic pre-binned codes with no such
    span, so Variant A simply isn't a well-defined metric for them, not
    merely unimplemented. Reported as rob_inf_mean/std, saved to a separate
    `*_inf_*.json` file alongside Variant B's `*_l0_*.json`.

Paired sample selection: by default (no explicit --sample-indices), this CLI
intersects the correctly-classified test indices across EVERY model trained
in this run (DT/RF/XGB and their tuned variants), samples once from that
intersection, and attacks every model on the SAME points -- so the reported
per-model means are directly comparable, not each computed on a different,
model-specific correctly-classified subset.

Model loading: by default this CLI looks for a *_models.joblib file
train_trees.py would have already saved for this exact --dataset/--seed
(under --models-dir, default "saved_models") and loads it instead of
retraining DT/RF/XGB from scratch -- retraining is fast for these small
models, but wasteful across repeated robustness runs against the same
trained models. Falls back to retraining (and prints a note saying so) if
no matching file is found. --models-path overrides this entirely with an
explicit joblib path.

`compas` (3-class) uses the pairwise class-decomposition in
robustness/multiclass.py automatically -- dtai-veritas's SMT Verifier is
hardcoded to single-output AddTrees, so each attacked point checks "does
class j overtake the predicted class" for each other class in turn.

Usage:
    python robustness_trees.py --dataset breast_cancer
    python robustness_trees.py --dataset adult --n-samples 100 --max-time 10
    python robustness_trees.py --dataset compas
    python robustness_trees.py --dataset wdbc
    python robustness_trees.py --dataset diabetes
"""

import os
import json
import argparse
import importlib

import numpy as np

from train_trees import train_all_models, _DT_MAX_LEAVES, _TUNED_KWARGS, _json_stem, _count_params
from robustness.variant_a import compute_rob_inf
from robustness.variant_b import compute_rob_l0
from robustness.sampling import intersect_correctly_classified, select_sample_indices

_VARIANT_A_DATASETS = {"adult", "diabetes", "wdbc"}

# Numeric feature encoding for tree models is always "ordinal" (bucket index)
# -- never a CLI choice -- for homogeneity with LGN, which only ever sees
# binned inputs. Embedded in the output filename stem for symmetry with the
# LGN CLI's lgn_{numeric_encoding}_{tag}_seed{seed}.json naming.
_FEATURE_ENCODING = "ordinal"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["adult", "breast_cancer", "compas", "diabetes", "wdbc"],
                        required=True)
    parser.add_argument("--variant", choices=["A", "B"], default="B",
                        help="A: fixed categoricals, ordinal distance (adult/diabetes/wdbc) "
                             "B (default): L0 feature-block count (any dataset).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="robustness_runs")
    parser.add_argument("--n-samples", type=int, default=50,
                        help="Correctly-classified test points to attack per model "
                             "(random subsample from the intersection of every trained "
                             "model's correctly-classified points; ignored if "
                             "--sample-indices is given).")
    parser.add_argument("--sample-indices", type=int, nargs="+", default=None,
                        help="Explicit test-set row indices to attack instead of a random "
                             "paired subsample, e.g. --sample-indices 12 47 803. Any index "
                             "that isn't correctly classified by a given model is skipped "
                             "for that model and reported.")
    parser.add_argument("--max-time", type=float, default=5.0,
                        help="Variant A: total time budget per attacked point, shared "
                             "across binary-search steps. Variant B (L0): total time "
                             "budget per attacked point across the whole k-scan.")
    parser.add_argument("--start-delta", type=float, default=1.5,
                        help="Variant A only: initial (maximum) weighted L-infinity "
                             "search budget.")
    parser.add_argument("--num-steps", type=int, default=10,
                        help="Variant A only: binary-search steps per attacked point.")
    parser.add_argument("--per-query-timeout", type=float, default=3.0,
                        help="Variant B (L0) only: timeout for each individual "
                             "(k, other-class) solver query.")
    parser.add_argument("--k-scan", choices=["linear", "binary"], default="linear",
                        help="Variant B (L0) only: 'linear' (default) scans k=1..d in "
                             "order; 'binary' integer-bisects k (O(log d) vs O(d) queries "
                             "when no per-query timeout occurs, identical result -- see "
                             "robustness/variant_b.py's attack_l0 docstring). Default stays "
                             "'linear' pending a real wall-clock comparison (small-k UNSATs "
                             "are often the cheapest queries here, so more queries isn't "
                             "necessarily slower in practice).")
    parser.add_argument("--models-path", type=str, default=None,
                        help="Path to a *_models.joblib file saved by train_trees.py -- "
                             "loads already-fitted classifiers instead of retraining or "
                             "auto-discovering one under --models-dir. Must have been "
                             "trained on the same --dataset/--seed.")
    parser.add_argument("--models-dir", type=str, default="saved_models",
                        help="Where to look for an already-trained *_models.joblib file "
                             "(train_trees.py's own --out default) before retraining -- "
                             "see module docstring. Ignored if --models-path is given.")
    parser.add_argument("--force-retrain", action="store_true",
                        help="Skip auto-discovery under --models-dir and always retrain "
                             "DT/RF/XGB from scratch, even if a matching *_models.joblib "
                             "file exists.")
    args = parser.parse_args()

    ds_mod = importlib.import_module(f"datasets.{args.dataset}")
    print(f"Loading {args.dataset} (seed={args.seed}) ...")
    X_train, X_test, y_train, y_test = ds_mod.load_for_trees(seed=args.seed)
    print(f"  train={X_train.shape}, test={X_test.shape}")

    auto_models_path = os.path.join(
        args.models_dir, args.dataset,
        f"{_json_stem(args.dataset, _FEATURE_ENCODING, args.seed)}_models.joblib",
    )
    models_path = args.models_path or (
        auto_models_path if (not args.force_retrain and os.path.exists(auto_models_path)) else None
    )

    if models_path:
        import joblib
        from sklearn.metrics import accuracy_score
        loaded = joblib.load(models_path)
        results = {}
        for name, clf in loaded.items():
            preds = clf.predict(X_test)
            results[name] = {
                "clf": clf,
                "test_acc": round(float(accuracy_score(y_test, preds)), 6),
                "n_params": _count_params(name, clf),
            }
        print(f"  Loaded {len(results)} fitted models from {models_path}")
    else:
        if not args.force_retrain:
            print(f"  No trained models found at {auto_models_path} -- retraining from "
                  f"scratch (run train_trees.py first to persist and reuse them next time).")
        dt_max_leaves = _DT_MAX_LEAVES.get(args.dataset, 50)
        tuned = _TUNED_KWARGS.get(args.dataset, {})
        results = train_all_models(X_train, X_test, y_train, y_test, args.seed,
                                   dt_max_leaf_nodes=dt_max_leaves,
                                   rf_tuned_kwargs=tuned.get("rf"),
                                   xgb_tuned_kwargs=tuned.get("xgb"),
                                   time_inference=False)

    out_dir = os.path.join(args.out, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    n_classes = len(set(y_train.tolist()))
    if args.variant == "A" and args.dataset not in _VARIANT_A_DATASETS:
        raise SystemExit(
            f"--variant=A is not defined for {args.dataset!r} (only "
            f"{sorted(_VARIANT_A_DATASETS)} have numeric features with a real continuous "
            f"span to weight -- see module docstring). Use --variant=B."
        )
    run_variant_a = args.variant == "A"
    run_variant_b = args.variant == "B"

    # Paired sample selection (see module docstring / item 1.9): intersect
    # every trained model's own correctly-classified indices, sample once,
    # attack every model on the SAME points -- unless the caller already
    # gave an explicit --sample-indices, which is used as-is per model.
    if args.sample_indices is not None:
        paired_sample_indices = args.sample_indices
    else:
        correct_idx_by_model = {
            name: np.where(r["clf"].predict(X_test) == y_test)[0]
            for name, r in results.items()
        }
        intersected = intersect_correctly_classified(correct_idx_by_model)
        paired_sample_indices, _ = select_sample_indices(intersected, args.n_samples, args.seed)
        print(f"  paired sample: {len(paired_sample_indices)} points correctly classified "
              f"by all {len(results)} trained models")

    def _save(summary, tag):
        stem = f"trees_{_FEATURE_ENCODING}_{tag}_seed{args.seed}"
        results_path = os.path.join(out_dir, f"{stem}.json")
        with open(results_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved -> {results_path}")

    if run_variant_a:
        summary_a = {
            "dataset": args.dataset, "variant": "A", "seed": args.seed,
            "feature_encoding": _FEATURE_ENCODING, "n_samples": args.n_samples,
            "max_time": args.max_time, "start_delta": args.start_delta,
            "num_steps": args.num_steps, "models": {},
        }
        for name, r in results.items():
            clf = r["clf"]
            print(f"\nAttacking {name} (test_acc={r['test_acc']:.4f}, n_params={r['n_params']}) "
                  f"[Variant A] ...")
            rob = compute_rob_inf(
                args.dataset, clf, X_test, y_test,
                n_samples=args.n_samples, seed=args.seed, sample_indices=paired_sample_indices,
                start_delta=args.start_delta, max_time=args.max_time,
                num_steps=args.num_steps, n_params=r["n_params"],
            )
            if rob.get("skipped"):
                print(f"  SKIPPED: {rob['reason']}")
            else:
                print(f"  rob_inf_mean={rob['rob_inf_mean']:.4f}  "
                      f"rob_inf_std={rob['rob_inf_std']:.4f}  "
                      f"(sound, witnessed-only; optimistic mean="
                      f"{rob['rob_inf_mean_optimistic']:.4f})  "
                      f"({rob['n_samples']}/{rob['n_correct']} correctly-classified points "
                      f"attacked, {rob['n_witnessed']} witnessed, {rob['n_censored']} censored, "
                      f"{rob['n_timeout_contaminated']} timeout-contaminated)")
                if rob["skipped_incorrect"]:
                    print(f"  (skipped requested indices not correctly classified: "
                          f"{rob['skipped_incorrect']})")
            summary_a["models"][name] = {"test_acc": r["test_acc"], "n_params": r["n_params"], **rob}
        _save(summary_a, "inf")

    if run_variant_b:
        summary_b = {
            "dataset": args.dataset, "variant": "B", "seed": args.seed,
            "n_samples": args.n_samples,
            "max_time": args.max_time, "per_query_timeout": args.per_query_timeout,
            "k_scan": args.k_scan, "models": {},
        }
        for name, r in results.items():
            clf = r["clf"]
            print(f"\nAttacking {name} (test_acc={r['test_acc']:.4f}, n_params={r['n_params']}) "
                  f"[Variant B / L0] ...")
            rob = compute_rob_l0(
                args.dataset, clf, X_test, y_test, n_classes=n_classes,
                n_samples=args.n_samples, seed=args.seed, sample_indices=paired_sample_indices,
                max_time=args.max_time, per_query_timeout=args.per_query_timeout,
                n_params=r["n_params"], k_scan=args.k_scan,
            )
            if rob.get("skipped"):
                print(f"  SKIPPED: {rob['reason']}")
            else:
                print(f"  rob_l0_mean={rob['rob_l0_mean']}  rob_l0_std={rob['rob_l0_std']}  "
                      f"(censored mean={rob['rob_l0_mean_censored']})  "
                      f"({rob['n_samples']}/{rob['n_correct']} correctly-classified points "
                      f"attacked, {rob['n_witnessed']} witnessed, "
                      f"{rob['n_unflippable_exhausted']} confirmed unflippable, "
                      f"{rob['n_inconclusive_timeout']} inconclusive)")
                if rob["skipped_incorrect"]:
                    print(f"  (skipped requested indices not correctly classified: "
                          f"{rob['skipped_incorrect']})")
            summary_b["models"][name] = {"test_acc": r["test_acc"], "n_params": r["n_params"], **rob}
        _save(summary_b, "l0")


if __name__ == "__main__":
    main()
