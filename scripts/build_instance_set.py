#!/usr/bin/env python3
"""
The attacked point set: one list per dataset, shared by every model.

    python scripts/build_instance_set.py            # all datasets
    python scripts/build_instance_set.py --n 100 --sample-seed 0

WHY A SHARED LIST. Robustness is only defined on points a model classifies
correctly, and different models are correct on different points. If each model
drew its own sample, the per-model medians would be computed on different rows
and could not be compared per point -- and on the larger datasets the samples
would barely overlap at all: drawing 100 rows from adult's ~7600 correct rows
twice shares almost nothing by chance. So the sample is drawn ONCE, from the
INTERSECTION of every model's correctly-classified set, and every model attacks
exactly those rows.

This is `lgn_benchmark`'s own `intersect_correctly_classified` reasoning,
applied across families rather than across LGN sizes only: the intersection
here is over all six models of a dataset (3 LGN rungs + 3 ReLU rungs). Tree
models do not exist yet; when they do they replay this same list and record the
rows they misclassify as skipped, rather than the list being redrawn -- a
redraw would invalidate every LGN and ReLU number already computed.

ONE SET PER SEED. Every seed has its own train/test split, so a test-set
index means something different under each one and the correctly-classified
sets are not comparable across seeds. `--model-seed s` therefore builds the set
of seed s from the seed-s checkpoints and split, written to
<dataset>__seed<s>.json (seed 0 keeps <dataset>.json). Seed-to-seed variation
of robustness is then measured across sets, never point by point.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from lgnrob.datasets.loaders import load_encoded  # noqa: E402
from lgnrob.datasets.ocean import DATASETS, seed_tag  # noqa: E402
from lgnrob.models import inference_artifact as IA  # noqa: E402
from lgnrob.models.lgn import load_lgn_checkpoint  # noqa: E402

RUNGS = ("small", "mid", "large")
SEL_ROOT = REPO / "results" / "selected_models"
OUT = REPO / "results" / "instances"


def _lgn_correct(dataset: str, rung: str, cfg: dict, X: np.ndarray,
                 y: np.ndarray, seed: int) -> np.ndarray:
    stem = f"lgn_l{cfg['l']}_k{cfg['k']}_tau{cfg['tau']:g}_seed{seed}"
    ckpt = SEL_ROOT / "lgn" / rung / dataset / f"{stem}.pt"
    model, _ = load_lgn_checkpoint(ckpt, device="cpu")
    model.eval()
    arrays = IA.lgn_inference_arrays(model)
    # verify_lgn asserts the minimal artifact reproduces the torch model, so
    # the fast numpy path used here is the same function the checkpoint is.
    pred = IA.verify_lgn(model, arrays, X.astype(bool))
    return pred == y


def _relu_correct(dataset: str, rung: str, arch: str, X: np.ndarray,
                  y: np.ndarray, seed: int) -> np.ndarray:
    npz = SEL_ROOT / "relu" / rung / dataset / f"relu_{arch}_seed{seed}_weights.npz"
    with np.load(npz) as z:
        n = sum(1 for k in z.files if k.startswith("W"))
        coefs = [z[f"W{i}"] for i in range(n)]
        inter = [z[f"b{i}"] for i in range(n)]
    a = np.ascontiguousarray(X, dtype=np.float64)
    for W, b in zip(coefs[:-1], inter[:-1]):
        a = np.maximum(a @ W + b, 0.0)
    pred = ((a @ coefs[-1] + inter[-1]).ravel() > 0).astype(np.int64)
    return pred == y


def build(dataset: str, n: int, sample_seed: int, model_seed: int,
          stratified: bool = True) -> dict:
    sel = {f: json.loads((REPO / "results" / f"selected_{f}.json").read_text())
           for f in ("lgn", "relu")}
    enc = load_encoded(dataset, seed=model_seed)
    X, y = enc.X_test, enc.y_test
    n_test = len(y)

    per_model, mask = {}, np.ones(n_test, dtype=bool)
    for rung in (r for r in RUNGS if r in sel["lgn"][dataset]):
        e = sel["lgn"][dataset][rung]
        c = _lgn_correct(dataset, rung, e, X, y, model_seed)
        per_model[f"lgn_{rung}"] = int(c.sum())
        mask &= c
    for rung in (r for r in RUNGS if r in sel["relu"][dataset]):
        e = sel["relu"][dataset][rung]
        c = _relu_correct(dataset, rung, e["arch"], X, y, model_seed)
        per_model[f"relu_{rung}"] = int(c.sum())
        mask &= c

    correct = np.flatnonzero(mask)
    rng = np.random.default_rng(sample_seed)
    if len(correct) == 0:
        raise RuntimeError(f"{dataset}: no test point is classified correctly "
                           f"by all six models; nothing can be attacked")

    if stratified:
        # Equal points per true label, so BOTH flip directions are measured.
        #
        # Attacking a point asks how far it must move to flip; a point of label
        # 1 therefore measures the 1->0 direction and nothing else. Drawn
        # proportionally, german_credit gives 93 points of label 1 against 2 of
        # label 0 -- its correctly-classified pool is ~70% label 1 to begin
        # with, and requiring all six models to agree skews it further, since
        # models are more accurate on the majority class. The reported median
        # would then be one direction's median wearing both directions' name.
        #
        # The cost is that the sample is no longer representative of the
        # correctly-classified population; it is representative of the two
        # flip directions equally. That is the right trade for a robustness
        # comparison and it is stated in the report rather than implied.
        # Up to n/2 per class, decided INDEPENDENTLY per class. Truncating both
        # classes to the minority count would balance by throwing data away: on
        # german_credit only 2 correctly-classified points carry label 0, so
        # matching would cut the sample from 95 usable points to 4 and measure
        # neither direction well. Capping instead keeps every point the scarce
        # class has AND a full complement of the other, so the balanced
        # datasets come out exactly 50/50 while the scarce ones lose nothing.
        by_label = {int(c): correct[y[correct] == c] for c in np.unique(y[correct])}
        cap = max(1, n // max(1, len(by_label)))
        chosen = [rng.choice(v, size=min(cap, len(v)), replace=False)
                  for v in by_label.values()]
        idx = np.sort(np.concatenate(chosen))
        take = len(idx)
    else:
        take = min(n, len(correct))
        idx = np.sort(rng.choice(correct, size=take, replace=False))

    return {
        "dataset": dataset, "model_seed": model_seed, "sample_seed": sample_seed,
        "n_test": n_test,
        "n_correct_per_model": per_model,
        "n_intersection": int(len(correct)),
        "n_requested": n, "n_sample": int(take),
        "truncated": bool(take < n),
        "sampling": "stratified_by_label" if stratified else "uniform",
        "indices": [int(i) for i in idx],
        # Both classes must appear or a "flip the prediction" study is really a
        # study of one direction only.
        "label_counts": {str(int(c)): int((y[idx] == c).sum())
                         for c in np.unique(y[idx])},
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", action="append")
    p.add_argument("--n", type=int, default=100, help="points to attack per dataset")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--model-seed", type=int, default=0,
                   help="which trained checkpoint and which split to use")
    p.add_argument("--uniform", action="store_true",
                   help="draw uniformly from the intersection instead of equally "
                        "per label; leaves the minority flip direction barely "
                        "sampled on the imbalanced datasets")
    args = p.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{'dataset':<15}{'n_test':>8}{'∩ correct':>11}{'sample':>8}"
          f"{'labels':>14}   weakest model")
    for ds in (args.dataset or list(DATASETS)):
        r = build(ds, args.n, args.sample_seed, args.model_seed,
                  stratified=not args.uniform)
        (OUT / f"{ds}{seed_tag(args.model_seed)}.json").write_text(json.dumps(r, indent=1))
        worst = min(r["n_correct_per_model"], key=r["n_correct_per_model"].get)
        lab = "/".join(f"{k}:{v}" for k, v in sorted(r["label_counts"].items()))
        flag = "  TRUNCATED" if r["truncated"] else ""
        print(f"{ds:<15}{r['n_test']:>8}{r['n_intersection']:>11}"
              f"{r['n_sample']:>8}{lab:>14}   {worst}"
              f" ({r['n_correct_per_model'][worst]}){flag}")
    print(f"\nwrote {OUT}/<dataset>.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
