"""
The ReLU width/depth grid, as data -- same shape as lgn_grid_config.py so both
families share one task-runner pattern.

ARCHS is every architecture that needs a checkpoint; it includes cells from
an earlier, now-superseded accuracy-argmax selection (kept because they are
already trained and cost nothing to leave in place) alongside the three cells
K_GRID actually needs. K_GRID plus `triple_for` is the real size rule now in
effect -- see its docstring.
"""

from sizes import N_TAU_SEEDS

from lgnrob.datasets.ocean import DATASETS

ARCHS = ("4", "8", "16", "32", "64", "16x16", "32x32", "64x64",
        "4x4x4", "8x8x8", "16x16x16",
        # 8x8, 128, 128x128: the three cells the k-grid SIZE RULE below needs
        # that were not already in the ladder above.
        "8x8", "128", "128x128")

# The size RULE (mirrors the LGN side's fixed relation, l=5 / k=in_dim,2x,6x):
# small/mid/large are a FIXED structural relationship, not independently
# chosen architectures. Only the base width k is searched, per dataset, for
# the k whose triple has the best max(acc_small, acc_mid, acc_large) --
# see select_models.py::select_relu. Total ReLU units DOUBLE at each step
# (k -> 2k -> 4k), and "large" differs from "mid" by exactly one extra layer
# of the SAME width, so it isolates the depth question cleanly rather than
# conflating "deeper" with "also wider".
K_GRID = (4, 8, 16, 32, 64)


def triple_for(k: int) -> dict:
    return {"small": f"{k}", "mid": f"{2*k}", "large": f"{2*k}x{2*k}"}


SEEDS = list(range(N_TAU_SEEDS))


def dataset_grid(dataset: str) -> list[dict]:
    return [{"dataset": dataset, "arch": a} for a in ARCHS]


DATASET_GRIDS = {d: dataset_grid(d) for d in DATASETS}
N_COMBOS = len(DATASET_GRIDS[DATASETS[0]])
assert all(len(g) == N_COMBOS for g in DATASET_GRIDS.values())

if __name__ == "__main__":
    for d in DATASETS:
        print(f"{d}: {DATASET_GRIDS[d]}")
    print(f"\n{len(DATASETS)} datasets x {N_COMBOS} archs = "
          f"{len(DATASETS) * N_COMBOS} array tasks, "
          f"{len(DATASETS) * N_COMBOS * N_TAU_SEEDS} total training runs")
