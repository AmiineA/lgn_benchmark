"""
Models of the mechanism study (report/study/study.tex, Table "Sweeps"), plus
the tuned anchor, the 2k-iteration variant and the MNIST models.

One training run per cell. `cells(family)` returns them in a FIXED order, so a
SLURM array index always maps to the same run, across submissions and resumes.

Training protocol, one per family, no tuning per size:
  relu  sklearn MLPClassifier, early stopping on 10% of the training split
  lgn   difflogic, 20 000 iterations, batch 128, lr 0.01, tau fixed
"""

from __future__ import annotations

TAB_DATASETS = ("adult", "credit_card")
SEEDS = (0, 1, 2)
OUT = "results/study_models"

LGN_TAU = 1 / 0.075              # the tuned Adult value, fixed across the sweeps
LGN_ITERS = 20_000
LGN_BATCH = 128

# E1: depth at fixed width; E2: width at depth 3.
RELU_ARCHS = sorted({"x".join(["64"] * d) for d in range(1, 7)}
                    | {"x".join([str(w)] * 3) for w in (16, 32, 64, 128, 256, 512)},
                    key=lambda a: (len(a.split("x")), int(a.split("x")[0])))
LGN_ARCHS = sorted({(l, 256) for l in range(1, 7)}
                   | {(3, k) for k in (64, 128, 256, 512, 1024)})
# k stops at 1024: difflogic's 'unique' wiring gives the first layer at most
# C(n, 2) distinct input pairs (1653 on Adult, 1891 on Credit Card), so wider
# first layers cannot be built without changing the wiring scheme.

ANCHOR_RELU = "42x503x503x503x111"     # Gorishniy et al. tuned Adult MLP
ANCHOR_LGN_SHORT = (5, 256, 2_000)     # (l, k, iterations): training-length test

MNIST_RELU = ("20x20", "20x20x20", "500", "200x200")
MNIST_LGN = (6, 8000, 10.0, 120_000, 100)   # l, k, tau, iterations, batch


def _relu_cells() -> list[dict]:
    out = []
    for ds in TAB_DATASETS:
        for arch in RELU_ARCHS:
            for seed in SEEDS:
                out.append(dict(group="sweep", dataset=ds, arch=arch, seed=seed))
    for seed in SEEDS:
        out.append(dict(group="anchor", dataset="adult", arch=ANCHOR_RELU, seed=seed))
    for arch in MNIST_RELU:
        out.append(dict(group="mnist", dataset="mnist", arch=arch, seed=0))
    return out


def _lgn_cells() -> list[dict]:
    base = dict(tau=LGN_TAU, iters=LGN_ITERS, batch=LGN_BATCH)
    out = []
    for ds in TAB_DATASETS:
        for l, k in LGN_ARCHS:
            for seed in SEEDS:
                out.append(dict(group="sweep", dataset=ds, l=l, k=k, seed=seed, **base))
    l, k, iters = ANCHOR_LGN_SHORT
    for seed in SEEDS:
        out.append(dict(group=f"it{iters}", dataset="adult", l=l, k=k, seed=seed,
                        tau=LGN_TAU, iters=iters, batch=LGN_BATCH))
    l, k, tau, iters, batch = MNIST_LGN
    out.append(dict(group="mnist", dataset="mnist", l=l, k=k, seed=0,
                    tau=tau, iters=iters, batch=batch))
    return out


def cells(family: str) -> list[dict]:
    return {"relu": _relu_cells, "lgn": _lgn_cells}[family]()
