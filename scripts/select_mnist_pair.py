#!/usr/bin/env python3
"""
The MNIST matched pair, and the images both members are audited on.

    python scripts/select_mnist_pair.py

THE PAIR. The LGN is the small MNIST model of difflogic (Petersen et al.,
NeurIPS 2022): 6 layers of 8 000 gates, 48 000 gates. The ReLU network is the
SMALLEST network of the grid study_config.MNIST_PAIR_RELU, by parameter count,
whose test accuracy averaged over the three seeds is at least the LGN's. The
grid is fixed in advance and every member is reported.

Matching is on test accuracy because the LGN was trained on the whole training
split and has no validation score. The selection favours the ReLU side: the
smallest architecture that clears the bar is the easiest one to audit, and an
architecture that clears it by luck is still taken.

THE IMAGES. 50 drawn at random (seed 0) from the test images that all six
models (two architectures, three seeds) classify correctly, so every audit
answers the same question. Random rather than the first ones, because the
first half of the MNIST test set is easier than the second.

Written once to results/instances/mnist_pair.json, then never redrawn.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import torch  # noqa: E402
import study_config as cfg  # noqa: E402
from lgnrob.datasets.loaders import load_encoded  # noqa: E402
from lgnrob.models.lgn import load_lgn_checkpoint  # noqa: E402
from lgnrob.models.relu import load_relu_npz, relu_forward  # noqa: E402
from lgnrob.verify.gatenet import GateNet  # noqa: E402
from run_robustness_images_targeted import (MODELS, PAIR_FILE, PAIR_LGN,  # noqa: E402
                                            PAIR_RELU_GRID)

N, SAMPLE_SEED = 50, 0


def main() -> int:
    if PAIR_FILE.is_file():
        raise SystemExit(f"{PAIR_FILE} exists already")
    missing = [n for n in PAIR_LGN + PAIR_RELU_GRID if not MODELS[n].is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} models not trained yet: {missing}")
    torch.set_num_threads(1)
    enc = load_encoded("mnist")
    X, y = enc.X_test.astype(np.float64), enc.y_test.astype(int)
    pred, acc = {}, {}
    for n in PAIR_LGN:
        model, _ = load_lgn_checkpoint(MODELS[n], device="cpu")
        pred[n] = GateNet.from_torch(model.eval()).predict(X)
    params, by_arch = {}, defaultdict(list)
    for n in PAIR_RELU_GRID:
        coefs, inter = load_relu_npz(MODELS[n])
        pred[n] = relu_forward(coefs, inter, X).argmax(-1)
        arch = n[len("relu_"):n.rindex("_seed")]
        params[arch] = sum(W.size + b.size for W, b in zip(coefs, inter))
        by_arch[arch].append(n)
    for n in pred:
        acc[n] = float((pred[n] == y).mean())
    lgn_acc = float(np.mean([acc[n] for n in PAIR_LGN]))
    print(f"LGN, 3 seeds: mean test accuracy {lgn_acc:.4f}")
    rows = sorted((params[a], a, float(np.mean([acc[n] for n in by_arch[a]]))) for a in by_arch)
    for p, a, m in rows:
        print(f"  relu {a:<12} {p:>8,} parameters  mean accuracy {m:.4f}"
              f"{'  >= LGN' if m >= lgn_acc else ''}")
    ok = [(p, a, m) for p, a, m in rows if m >= lgn_acc]
    if not ok:
        raise SystemExit("no ReLU network of the grid reaches the LGN: widen the grid")
    p, arch, m = ok[0]
    chosen = PAIR_LGN + by_arch[arch]
    right = np.all([pred[n] == y for n in chosen], axis=0)
    pool = np.flatnonzero(right)
    idx = np.random.default_rng(SAMPLE_SEED).choice(pool, N, replace=False)
    PAIR_FILE.parent.mkdir(parents=True, exist_ok=True)
    PAIR_FILE.write_text(json.dumps({
        "dataset": "mnist", "relu_arch": arch, "relu_parameters": int(p),
        "lgn": f"l{cfg.MNIST_LGN[0]} k{cfg.MNIST_LGN[1]}", "lgn_mean_accuracy": lgn_acc,
        "relu_mean_accuracy": m, "test_accuracy": acc,
        "grid": [{"arch": a, "parameters": int(q), "mean_accuracy": mm} for q, a, mm in rows],
        "n": N, "sample_seed": SAMPLE_SEED, "pool_size": int(len(pool)),
        "indices": [int(i) for i in idx]}, indent=1))
    print(f"pair: LGN against relu {arch} ({p:,} parameters, {m:.4f});"
          f" {len(pool)} images right for all six models; wrote {N} to {PAIR_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
