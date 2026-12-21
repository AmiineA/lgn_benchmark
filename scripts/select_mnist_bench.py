#!/usr/bin/env python3
"""
MNIST benchmark: the LGN tau of the small and mid rungs, and the shared images.

    python scripts/select_mnist_bench.py

TAU, as on tabular data (select_models.select_lgn): for each rung, the tau of
the grid with the best test accuracy averaged over the ten seeds. The ten runs
at that tau are the benchmark models. The large rung is the published difflogic
model and keeps its tau of 10.

THE IMAGES. 50 drawn at random (seed 0) from the test images that all 60
benchmark models (3 rungs x 2 families x 10 seeds) classify correctly, so every
audit answers the same question. MNIST has one test set, so one list serves all
seeds. Random rather than the first images: the first half of the MNIST test
set is easier than the second.

Written once to results/instances/mnist_bench.json, then never redrawn.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import torch  # noqa: E402
import study_config as cfg  # noqa: E402
import run_robustness_images_targeted as R  # noqa: E402
from lgnrob.datasets.loaders import load_encoded  # noqa: E402
from lgnrob.models.lgn import load_lgn_checkpoint  # noqa: E402
from lgnrob.models.relu import load_relu_npz, relu_forward  # noqa: E402
from lgnrob.verify.gatenet import GateNet  # noqa: E402

N, SAMPLE_SEED = 50, 0
def main() -> int:
    if R.BENCH_FILE.is_file():
        raise SystemExit(f"{R.BENCH_FILE} exists already")
    torch.set_num_threads(1)
    enc = load_encoded("mnist")
    X, y = enc.X_test.astype(np.float64), enc.y_test.astype(int)

    def lgn_pred(path):
        model, _ = load_lgn_checkpoint(path, device="cpu")
        return GateNet.from_torch(model.eval()).predict(X)

    taus, grid = {"large": cfg.MNIST_LGN[2]}, {}
    for rung in ("small", "mid"):
        k = cfg.MNIST_BENCH_LGN_K[rung]
        grid[rung] = {}
        for t in cfg.mnist_tau_grid(k):
            accs = []
            for s in cfg.MNIST_SEEDS:
                rec = R.bench_lgn_path(k, t, s).with_suffix(".json")
                if not rec.is_file():
                    raise SystemExit(f"missing {rec}: the tau search is not finished")
                accs.append(json.loads(rec.read_text())["test_accuracy"])
            grid[rung][str(t)] = {"mean": st.fmean(accs), "std": st.stdev(accs)}
            print(f"lgn {rung:<5} k={k} tau={t:<8g} mean accuracy {st.fmean(accs):.4f}"
                  f" +/- {st.stdev(accs):.4f}")
        taus[rung] = float(max(grid[rung], key=lambda t: grid[rung][t]["mean"]))
    R.BENCH_FILE.parent.mkdir(parents=True, exist_ok=True)
    R.BENCH_FILE.write_text(json.dumps({"lgn_tau": taus}))   # resolves the model files
    models = R.bench_models()
    missing = [n for n, p in models.items() if not p.is_file()]
    if missing:
        R.BENCH_FILE.unlink()
        raise SystemExit(f"{len(missing)} models not trained yet: {missing[:6]}")

    right, acc = np.ones(len(y), bool), {}
    for n, p in sorted(models.items()):
        pred = lgn_pred(p) if n.startswith("lgn") else \
            relu_forward(*load_relu_npz(p), X).argmax(-1)
        acc[n] = float((pred == y).mean())
        right &= pred == y
    for f in ("lgn", "relu"):
        for r in R.RUNGS:
            v = [acc[f"{f}_{r}_seed{s}"] for s in cfg.MNIST_SEEDS]
            print(f"{f:<4} {r:<5} mean accuracy {st.fmean(v):.4f} +/- {st.stdev(v):.4f}")
    pool = np.flatnonzero(right)
    idx = np.random.default_rng(SAMPLE_SEED).choice(pool, N, replace=False)
    R.BENCH_FILE.write_text(json.dumps({
        "dataset": "mnist", "lgn_tau": taus, "lgn_k": cfg.MNIST_BENCH_LGN_K,
        "relu_arch": cfg.MNIST_BENCH_RELU, "tau_search": grid, "test_accuracy": acc,
        "n": N, "sample_seed": SAMPLE_SEED, "pool_size": int(len(pool)),
        "indices": [int(i) for i in idx]}, indent=1))
    print(f"tau {taus}; {len(pool)} images right for all 60 models; wrote {N} to {R.BENCH_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
