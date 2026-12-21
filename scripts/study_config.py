"""
Models of the mechanism study (depth and width sweeps), plus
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


# MNIST matched pair: the small difflogic LGN (MNIST_LGN, 48 000 gates) against
# the smallest ReLU network of this grid that reaches its accuracy
# (scripts/select_mnist_pair.py). Cells are appended after the older ones so
# that existing task ids never move.
MNIST_PAIR_RELU = tuple("x".join([str(w)] * d) for d in (1, 2, 3)
                        for w in (50, 100, 150, 200, 300, 500))


# MNIST benchmark, small / mid / large for both families, ten seeds, scaled
# down from the published model with the ratios of the tabular rule
# (scripts/sizes.py: mid = 2 small, large = 6 small):
#   LGN   large = the small difflogic MNIST model, 6 layers of 8000 gates, tau 10
#         (Petersen et al., 2022), as published; mid and small have 2660 and
#         1330 gates per layer (8000 / 6 rounded to a multiple of the 10
#         classes). Their tau is searched as on tabular data, ten seeds per
#         value and the best mean test accuracy wins, on a grid centred on the
#         published tau carried over by the tabular scaling rule (tau grows as
#         sqrt(k)): base = 10 sqrt(k / 8000), times 0.1, 0.3, 1, 3, 10.
#         The runs at the chosen tau are the benchmark models.
#   ReLU  small 50, mid 100, large 100x100 (the k, 2k, 2k x 2k rule, k = 50).
# Cells are appended after the older ones so that existing task ids never move.
MNIST_SEEDS = tuple(range(10))
MNIST_BENCH_LGN_K = {"small": 1330, "mid": 2660, "large": 8000}
MNIST_BENCH_RELU = {"small": "50", "mid": "100", "large": "100x100"}
MNIST_ALPHA_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)


def mnist_tau_grid(k: int) -> list[float]:
    base = round(MNIST_LGN[2] * (k / MNIST_LGN[1]) ** 0.5, 1)
    return [round(base * a, 6) for a in MNIST_ALPHA_GRID]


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
    for arch in MNIST_PAIR_RELU:
        for seed in SEEDS:
            if not (seed == 0 and arch in MNIST_RELU):       # trained above
                out.append(dict(group="mnist", dataset="mnist", arch=arch, seed=seed))
    for arch in MNIST_BENCH_RELU.values():
        for seed in MNIST_SEEDS[len(SEEDS):]:                # seeds 0-2 trained above
            out.append(dict(group="mnist", dataset="mnist", arch=arch, seed=seed))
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
    for seed in SEEDS[1:]:                                   # seed 0 trained above
        out.append(dict(group="mnist", dataset="mnist", l=l, k=k, seed=seed,
                        tau=tau, iters=iters, batch=batch))
    for rung in ("small", "mid"):
        kk = MNIST_BENCH_LGN_K[rung]
        for t in mnist_tau_grid(kk):
            for seed in MNIST_SEEDS:
                out.append(dict(group="mnist", dataset="mnist", l=l, k=kk, seed=seed,
                                tau=t, iters=iters, batch=batch))
    for seed in MNIST_SEEDS[len(SEEDS):]:                    # large: seeds 0-2 above
        out.append(dict(group="mnist", dataset="mnist", l=l, k=k, seed=seed,
                        tau=tau, iters=iters, batch=batch))
    return out


# Memory-matched sweeps (group "mem"): every LGN has the memory footprint
# (lgnrob.footprint) of the ReLU network it is compared with, so neither family
# is favoured by its size. Widths from scripts/memory_match.py, which
# `--check`s that these tables agree with the footprint definition.
#   width  ReLU 2 hidden layers of w units, LGN 4 layers of MEM_LGN_WIDTH[w]
#   depth  ReLU L hidden layers of 32 units, LGN L layers of
#          MEM_LGN_DEPTH_WIDTH gates (one width for all L, ratio closest to 1)
# Above n(n-1)/2 gates the first layer is wired at random (lgnrob.models.lgn).
# Cells are appended after all older ones so that existing task ids never move.
MEM_RELU_WIDTHS = (4, 8, 16, 32, 64, 128)
MEM_RELU_WIDTH_LAYERS = 2
MEM_LGN_WIDTH_LAYERS = 4
MEM_DEPTHS = tuple(range(1, 7))
MEM_RELU_DEPTH_UNITS = 32
MEM_LGN_WIDTH = {                                       # ReLU w -> LGN m
    "adult":       {4: 120, 8: 234, 16: 482, 32: 1026, 64: 2560, 128: 7304},
    "credit_card": {4: 128, 8: 246, 16: 506, 32: 1056, 64: 2642, 128: 7458},
}
# Footprint ratio LGN / ReLU 0.62 at L = 1 to 1.60 at L = 6 (Adult), 0.61 to
# 1.64 (Credit Card): the LGN's first layer indexes only n inputs, so it is
# cheaper than its other layers, and one width cannot match every depth.
MEM_LGN_DEPTH_WIDTH = {"adult": 2370, "credit_card": 2470}


def _mem_relu_cells() -> list[dict]:
    archs = (["x".join([str(MEM_RELU_DEPTH_UNITS)] * d) for d in MEM_DEPTHS]
             + ["x".join([str(w)] * MEM_RELU_WIDTH_LAYERS) for w in MEM_RELU_WIDTHS])
    archs = list(dict.fromkeys(archs))             # 32x32 is in both sweeps
    return [dict(group="mem", dataset=ds, arch=a, seed=seed)
            for ds in TAB_DATASETS for a in archs for seed in SEEDS]


def _mem_lgn_cells() -> list[dict]:
    base = dict(tau=LGN_TAU, iters=LGN_ITERS, batch=LGN_BATCH)
    out = []
    for ds in TAB_DATASETS:
        lk = ([(d, MEM_LGN_DEPTH_WIDTH[ds]) for d in MEM_DEPTHS]
              + [(MEM_LGN_WIDTH_LAYERS, MEM_LGN_WIDTH[ds][w]) for w in MEM_RELU_WIDTHS])
        for l, k in dict.fromkeys(lk):
            for seed in SEEDS:
                out.append(dict(group="mem", dataset=ds, l=l, k=k, seed=seed, **base))
    return out


def cells(family: str) -> list[dict]:
    return {"relu": lambda: _relu_cells() + _mem_relu_cells(),
            "lgn": lambda: _lgn_cells() + _mem_lgn_cells()}[family]()
