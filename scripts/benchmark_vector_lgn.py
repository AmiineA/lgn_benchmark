#!/usr/bin/env python3
"""
What wider words bring to LGN inference (lgnrob.models.vector_lgn).

    python scripts/benchmark_vector_lgn.py --out results/benchmark_vector_lgn.json
    python scripts/benchmark_vector_lgn.py --mnist --out results/benchmark_vector_lgn_mnist.json

For every benchmark network, time per sample on one thread, same protocol
(lgnrob.models.cbench), all measured by this one process:

  difflogic_64   difflogic's C code, 64 samples per int64
  vector_64      VectorLGN on 64 samples: the carry-save counting alone
  vector_256     VectorLGN on 256 samples, one AVX2 register: the paper's LGN time
  relu           the ReLU network of the same size name, in PyTorch float32

VectorLGN's predictions are checked against the trained model on the whole test
set before anything is timed. The time depends on the architecture and barely on
the weights, so one seed is timed by default.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import benchmark_models as BM  # noqa: E402  (first: it pins the thread counts)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from lgnrob.datasets.loaders import load_for_lgn, load_for_relu  # noqa: E402
from lgnrob.datasets.ocean import DATASETS  # noqa: E402
from lgnrob.models import cbench  # noqa: E402
from lgnrob.models.lgn import load_lgn_checkpoint  # noqa: E402
from lgnrob.models.relu import load_relu_npz, relu_classes, relu_forward  # noqa: E402
from lgnrob.models.vector_lgn import VectorLGN  # noqa: E402
from sizes import RUNGS  # noqa: E402


def bench(dataset: str, rung: str, sel: dict, seed: int) -> dict:
    art, _, _ = BM.model_files("lgn", dataset, rung, sel["lgn"][dataset][rung], seed)
    model, _ = load_lgn_checkpoint(art, device="cpu")
    loaders, _, _, n_classes, n_inputs = load_for_lgn(dataset, seed=seed, batch_size=512)
    X = torch.cat([x for x, _ in loaders.test]).numpy().astype(bool)
    with torch.no_grad():
        ref = torch.cat([model(x.float()).argmax(-1) for x, _ in loaders.test]).numpy()

    cb = BM.cbench_lgn(model, X, n_inputs, BM.compiler(), n_classes=n_classes)
    times = {"difflogic_64": BM.time_reported("lgn", art, X, X, ref, cb, n_classes)}
    for bits in (64, 256):
        fast = VectorLGN(model, bits=bits)
        wrong = int((fast.predict(X) != ref).sum())
        if wrong:
            raise AssertionError(f"{art}: VectorLGN differs on {wrong}/{len(X)} points")
        times[f"vector_{bits}"] = fast.measure(X)

    art, _, _ = BM.model_files("relu", dataset, rung, sel["relu"][dataset][rung], seed)
    _, _, X, _, n_classes, _ = load_for_relu(dataset, seed=seed)
    ref = relu_classes(relu_forward(*load_relu_npz(art), X))
    times["relu"] = BM.time_reported("relu", art, X, BM._tile_to(X), ref, {}, n_classes)
    return {"dataset": dataset, "rung": rung, "seed": seed, "times": times}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", action="append", choices=list(DATASETS))
    p.add_argument("--rung", action="append", choices=RUNGS)
    p.add_argument("--mnist", action="store_true", help="the MNIST networks instead")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    if args.mnist:
        sel, datasets = BM.mnist_selection(), ["mnist"]
    else:
        sel = {f: json.loads((REPO / "results" / f"selected_{f}.json").read_text())
               for f in ("lgn", "relu")}
        datasets = args.dataset or list(DATASETS)

    records = []
    print(f"{'ns per sample':<24}{'difflogic 64':>13}{'vector 64':>11}"
          f"{'vector 256':>12}{'ReLU':>10}")
    for ds in datasets:
        for rung in args.rung or RUNGS:
            for seed in range(args.seeds):
                r = bench(ds, rung, sel, seed)
                records.append(r)
                t = {k: v["ns_per_sample"] for k, v in r["times"].items()}
                print(f"{ds + ' ' + rung:<24}{t['difflogic_64']:>13.2f}{t['vector_64']:>11.2f}"
                      f"{t['vector_256']:>12.2f}{t['relu']:>10.1f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"environment": {"cpu": BM._cpu_model(), "threads": torch.get_num_threads(),
                         "pytorch": torch.__version__,
                         "pytorch_cpu": torch.backends.cpu.get_cpu_capability(),
                         "numpy": np.__version__, "runs": cbench.RUNS,
                         "min_run_s": cbench.MIN_RUN_S, "flags": "-O3 -march=native"},
         "records": records}, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
