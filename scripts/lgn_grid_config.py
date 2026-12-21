"""
The LGN tau grid, as data -- one deterministic combo list per dataset, so a
task-id decodes to the
same combo across submissions and resumes.

Sizes are NOT searched (see scripts/sizes.py): l = 5 fixed, k = in_dim,
2*in_dim, 6*in_dim. Tau is the only free parameter, and every size gets 7
values -- alpha * round(sqrt(k/2)) for alpha in sizes.ALPHA_GRID (0.1, 1, 3,
10, 33, 66, 100), i.e. a grid CENTERED on the theory value for a binary
GroupSum and scaling with k, not a fixed absolute list. alpha=1.0 already IS
the theory value, so it needs no separate fold-in. Every dataset has exactly
3*7 = 21 combos and one --array=0-20 works for all six.
"""

import math

from sizes import L_FIXED, N_TAU_SEEDS, RUNGS, k_for, tau_grid

from lgnrob.datasets.loaders import load_encoded
from lgnrob.datasets.ocean import DATASETS

SEEDS = list(range(N_TAU_SEEDS))

EPOCHS = 200
BATCH_SIZE = 128


def in_dim_of(dataset: str) -> int:
    return load_encoded(dataset, seed=0).in_dim


def n_train_of(dataset: str) -> int:
    return len(load_encoded(dataset, seed=0).X_train)


def train_cfg(dataset: str, val_fraction: float = 0.0) -> dict:
    """Iteration budget scales with the dataset, not a fixed constant --
    otherwise adult (36177 rows) and german_credit (800) would train for the
    same number of steps despite a 45x difference in epoch size."""
    n_train = round(n_train_of(dataset) * (1 - val_fraction))
    num_iterations = math.ceil(n_train / BATCH_SIZE) * EPOCHS
    return {"num_iterations": num_iterations, "batch_size": BATCH_SIZE,
            "eval_freq": max(num_iterations // 5, 1)}


def dataset_grid(dataset: str) -> list[dict]:
    """21 (rung, k, tau) combos: 3 rungs x 7 taus, l fixed at 5, in a fixed
    order so task-id -> combo is stable across runs and resumes."""
    ks = k_for(in_dim_of(dataset))
    combos = []
    for rung in RUNGS:
        k = ks[rung]
        for tau in tau_grid(k):
            combos.append({"dataset": dataset, "rung": rung, "l": L_FIXED,
                           "k": k, "tau": tau})
    return combos


DATASET_GRIDS = {d: dataset_grid(d) for d in DATASETS}
N_COMBOS = len(DATASET_GRIDS[DATASETS[0]])
assert all(len(g) == N_COMBOS for g in DATASET_GRIDS.values()), \
    "every dataset must have the same combo count for one --array bound to work"


def _validate_ks():
    """Always-on preflight: every k in the grid must satisfy difflogic's two
    hard constraints, checked HERE rather than discovered by a crash inside a
    forward pass 20 minutes into a cluster job.

    Both were violated once by a k rule that looked correct at every other
    check, and each cost a full submit/queue/fail cycle:

      * GroupSum asserts `x.shape[-1] % C == 0` at the first forward pass, not
        at construction. A small rung of 79 (odd; Students, a dataset since
        dropped) died with
        AssertionError: (torch.Size([128, 79]), 2).
      * 'unique' connections give each gate a distinct input PAIR, so a layer
        cannot hold more than C(in_dim, 2) gates. compas/large = 72 died with
        AssertionError: (66, 66, 72) against C(12,2) = 66.

    Because this runs at import, a STALE checkout on the cluster now fails in
    seconds with the numbers named, instead of crashing every array task.
    """
    n_classes = 2                      # every dataset in this study is binary
    for dataset, grid in DATASET_GRIDS.items():
        in_dim = in_dim_of(dataset)
        cap = in_dim * (in_dim - 1) // 2
        for combo in grid:
            k, rung = combo["k"], combo["rung"]
            if k % n_classes != 0:
                raise AssertionError(
                    f"{dataset}/{rung}: k={k} is not divisible by C={n_classes}. "
                    f"GroupSum will fail at the first forward pass. If you are "
                    f"seeing this on a cluster, scripts/sizes.py is STALE -- "
                    f"push the current code before resubmitting.")
            if k > cap:
                raise AssertionError(
                    f"{dataset}/{rung}: k={k} exceeds C({in_dim},2)={cap}, the "
                    f"maximum number of distinct input pairs. difflogic's "
                    f"'unique' connections will fail. If you are seeing this on "
                    f"a cluster, scripts/sizes.py is STALE -- push the current "
                    f"code before resubmitting.")
            if k * 2 < in_dim:
                raise AssertionError(
                    f"{dataset}/{rung}: k={k} too small for in_dim={in_dim} "
                    f"(each gate reads 2 inputs)")


_validate_ks()


def combo_dir(combo: dict) -> str:
    return f"{combo['rung']}_l{combo['l']}_k{combo['k']}_tau{combo['tau']:g}"


if __name__ == "__main__":
    import sys
    if "--verify-dims" in sys.argv:
        for d in DATASETS:
            print(f"{d:<15} in_dim={in_dim_of(d):<5} n_train={n_train_of(d):<7} "
                  f"iters={train_cfg(d)['num_iterations']}")
    else:
        for d in DATASETS:
            g = DATASET_GRIDS[d]
            print(f"=== {d}: {len(g)} combos, {train_cfg(d)} ===")
            for i, c in enumerate(g):
                print(f"  {i:2d} {c}")
        print(f"\n{len(DATASETS)} datasets x {N_COMBOS} combos = "
              f"{len(DATASETS) * N_COMBOS} array tasks, "
              f"{len(DATASETS) * N_COMBOS * N_TAU_SEEDS} total training runs")
