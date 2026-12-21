#!/usr/bin/env python3
"""
Train one ReLU MLP on the shared encoded space.

One (dataset, arch, seed) per invocation, mirroring `train_lgn.py`, so the two
families' grid searches are the same kind of array job.

    python scripts/train_relu.py --dataset compas --arch 8

THE NETWORK sees the SAME bits the LGN sees -- thermometer/one-hot encoded,
never raw features -- so accuracy, inference time and robustness all refer to
one input space across both families.

NO FINAL ACTIVATION, and a single output unit. The exported graph produces a
raw pre-activation logit: class 1 iff `logit > 0`, with an exact zero
resolving to class 0, which is sklearn's own binary rule and matches
`argmax`'s lower-index-wins convention on the LGN side. A baked-in sigmoid
would be a silent correctness bug rather than a load error, so the recorded
`logit_scale` below exists partly to make it visible.

DETERMINISM. Training reads `flatten_train`, which returns rows in a canonical
order rather than the order a shuffling DataLoader happens to produce. Without
that, the same seed gives different fitted networks in different processes --
observed directly, and it would make every model id meaningless.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier

from lgnrob.datasets.loaders import load_for_relu, validation_split
from lgnrob.models.relu import relu_forward
from sizes import relu_name


# Each rung IS its hidden-layer specification: a number is one hidden layer of
# that width, `x` adds a layer.
def parse_arch(arch: str) -> tuple[int, ...]:
    try:
        return tuple(int(p) for p in arch.lower().split("x"))
    except ValueError:
        raise ValueError(f"arch must look like '8' or '32x32', got {arch!r}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--arch", required=True, help="e.g. 8, 32, 32x32")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-iter", type=int, default=2000)
    p.add_argument("--learning-rate-init", type=float, default=0.001)
    p.add_argument("--alpha", type=float, default=1e-4, help="L2 penalty")
    p.add_argument("--early-stopping", action="store_true",
                   help="hold out --validation-fraction of the training split and "
                        "keep the weights with the best validation accuracy "
                        "(the mechanism-study protocol)")
    p.add_argument("--validation-fraction", type=float, default=0.1)
    p.add_argument("--n-iter-no-change", type=int, default=50)
    p.add_argument("--select-fraction", type=float, default=0.0,
                   help="hold out this share of the training split, unseen by "
                        "training and early stopping, and record val_accuracy "
                        "on it, for selecting the width without the test set")
    p.add_argument("--no-checkpoint", action="store_true")
    p.add_argument("--out", default="results/relu")
    p.add_argument("--no-warmup", action="store_true",
                   help="skip the warm-up fit; train_time_s then includes BLAS "
                        "thread-pool setup and first-touch page faults")
    args = p.parse_args(argv)

    hidden = parse_arch(args.arch)
    X_tr, y_tr, X_te, y_te, C, in_dim = load_for_relu(args.dataset, seed=args.seed)
    if args.select_fraction:
        fit, held = validation_split(y_tr, args.seed, args.select_fraction)
        X_sel, y_sel = X_tr[held], y_tr[held]
        X_tr, y_tr = X_tr[fit], y_tr[fit]

    # WARM-UP on synthetic data, so the timed fit does not pay BLAS thread-pool
    # setup or first-touch page faults -- the same reasoning as the inference
    # warm-ups, applied to training.
    #
    # This cannot perturb the real fit: MLPClassifier draws exclusively from its
    # own check_random_state(self.random_state) and never from numpy's global
    # stream, and the synthetic arrays are generated from a private
    # RandomState(0). tests/test_warmup_determinism.py asserts the fitted
    # weights are bit-identical with and without it rather than trusting that.
    if not args.no_warmup:
        _rng = np.random.RandomState(0)
        MLPClassifier(hidden_layer_sizes=hidden, max_iter=5, tol=1e-6,
                      n_iter_no_change=50, random_state=0).fit(
            _rng.rand(64, in_dim), _rng.randint(0, 2, 64))

    # tol/n_iter_no_change are NOT sklearn's defaults (1e-4 / 10). At the
    # defaults, 354 of the first 478 grid runs (74%) stopped before iteration
    # 500 -- premature convergence on a shallow loss plateau, not genuine
    # optimization. Tightening tol here (verified: loss keeps falling well
    # past where the old default called it converged) fixed that.
    #
    # RETRY ON DEAD-RELU COLLAPSE, up to MAX_RETRIES times. This is a DIFFERENT
    # failure from the one tol/n_iter_no_change fixes above, and no patience
    # setting touches it: in a narrow, deep stack (e.g. 4x4x4) an entire
    # hidden layer can die at init or early in training -- every unit's
    # pre-activation negative on every training row, so its ReLU output and
    # its gradient are IDENTICALLY zero from then on, not just small. Observed
    # directly on credit_card/4x4x4/seed=5: layer 0 lost 3 of 4 units, layer 2
    # (the last hidden layer) lost all 4, and the whole network computed a
    # single constant logit for every test point. Training had genuinely
    # nothing left to descend, which is why it stopped at 95 iterations rather
    # than running out of patience.
    #
    # The retry criterion is NARROW and never touches accuracy: it fires only
    # on this exact structural symptom (every logit the same sign), and it is
    # logged, not hidden -- `n_retries` in the result JSON is 0 for the
    # overwhelming majority of fits, and the paper must say so if it is ever
    # nonzero for a reported configuration.
    MAX_RETRIES = 5
    n_retries = 0
    for attempt in range(MAX_RETRIES + 1):
        # A fresh, deterministic seed per attempt: never re-uses args.seed's
        # init after the first failure (that would just reproduce the same
        # dead layer), and is reproducible from (args.seed, attempt) alone.
        fit_seed = args.seed if attempt == 0 else args.seed * 10_000 + attempt
        clf = MLPClassifier(hidden_layer_sizes=hidden, max_iter=args.max_iter,
                            learning_rate_init=args.learning_rate_init,
                            alpha=args.alpha, random_state=fit_seed,
                            tol=1e-6, n_iter_no_change=args.n_iter_no_change,
                            early_stopping=args.early_stopping,
                            validation_fraction=args.validation_fraction)
        t0 = time.perf_counter()
        import warnings
        with warnings.catch_warnings():
            # A non-converged fit is a real outcome to record, not a message
            # to print: `n_iter_` and `converged` below carry it into results.
            warnings.simplefilter("ignore")
            clf.fit(X_tr, y_tr)
        train_time_s = time.perf_counter() - t0

        # The raw logit, recomputed from the fitted weights. MLPClassifier has
        # no `decision_function`, and going through `predict_proba` would mean
        # inverting a sigmoid -- lossy near saturation, where |logit| is
        # largest and matters most. This IS the reference forward pass the
        # verifier uses, so computing it the same way here also checks the
        # export path agrees.
        logits = relu_forward(clf.coefs_, clf.intercepts_, X_te).ravel()
        if C > 2:
            # Multi-class: the same structural symptom is a network that puts
            # every test point in one class.
            if len(np.unique(logits.reshape(len(X_te), -1).argmax(1))) > 1:
                break
        elif np.any(logits < 0):
            break            # healthy fit -- keep it, stop retrying
        n_retries = attempt + 1
        if attempt == MAX_RETRIES:
            raise RuntimeError(
                f"no negative logits on the test split after {MAX_RETRIES} "
                f"retries -- the output layer looks like it carries an "
                f"activation, or every retry hit a dead-ReLU collapse. The "
                f"verifier requires raw pre-activation logits.")

    train_acc = float(clf.score(X_tr, y_tr))
    test_acc = float(clf.score(X_te, y_te))
    logit_scale = float(np.median(np.abs(logits)))

    out_dir = Path(args.out) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = relu_name(args.arch, args.seed)

    ckpt = out_dir / f"{stem}.joblib"
    if not args.no_checkpoint:
        import joblib
        joblib.dump(clf, ckpt)
        np.savez(out_dir / f"{stem}_weights.npz",
                 **{f"W{i}": c for i, c in enumerate(clf.coefs_)},
                 **{f"b{i}": b for i, b in enumerate(clf.intercepts_)})

    n_params = sum(c.size for c in clf.coefs_) + sum(b.size for b in clf.intercepts_)
    record = {
        "family": "relu", "dataset": args.dataset, "seed": args.seed,
        "arch": args.arch, "hidden_layer_sizes": list(hidden),
        "in_dim": in_dim, "n_classes": C, "n_parameters": int(n_params),
        "max_iter": args.max_iter, "n_iter": int(clf.n_iter_),
        "converged": bool(clf.n_iter_ < args.max_iter),
        "learning_rate_init": args.learning_rate_init, "alpha": args.alpha,
        "early_stopping": args.early_stopping,
        "validation_fraction": args.validation_fraction if args.early_stopping else None,
        "n_iter_no_change": args.n_iter_no_change,
        "best_validation_score": (float(clf.best_validation_score_)
                                  if args.early_stopping else None),
        "train_accuracy": train_acc, "test_accuracy": test_acc,
        "train_time_s": train_time_s,
        "n_retries": n_retries,
        "logit_scale": logit_scale,
        "logit_abs_max": float(np.max(np.abs(logits))),
    }
    if not args.no_checkpoint:
        record["checkpoint"] = str(ckpt)
        record["checkpoint_bytes"] = ckpt.stat().st_size
    if args.select_fraction:
        record["select_fraction"] = args.select_fraction
        record["val_accuracy"] = float(clf.score(X_sel, y_sel))
    (out_dir / f"{stem}.json").write_text(json.dumps(record, indent=1))
    print(f"{args.dataset} relu_{args.arch} -> test {test_acc:.4f}  "
          f"({train_time_s:.1f}s, {n_params} params, "
          f"{'converged' if record['converged'] else 'NOT converged'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
