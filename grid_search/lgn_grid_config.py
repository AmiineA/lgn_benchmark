"""
Shared grid definition for the LGN hyperparameter search across all 5
datasets (adult, breast_cancer, compas, wdbc, diabetes). k = gates/layer
("width"), l = number of LogicLayers ("depth"), tau = GroupSum temperature.
Imported by both run_lgn_grid_task.py (executes one combo per SLURM array
task) and aggregate_lgn_grid.py, so the aggregation side can never drift
from what was actually run.

Every dataset gets the SAME combo count (3 depths x 10 widths x 5 tau
multipliers = 150), only the actual k/tau *values* differ per dataset --
this lets one SLURM array size (--array=0-149) work for every dataset, and
lets you run "one or two datasets per day" via
`sbatch --export=DATASET=wdbc slurm/lgn_grid_search.sh` (see that script).

TAU: heuristic center per WIDTH (not depth -- an earlier version of this
grid mistakenly scaled tau with l; GroupSum sums over k/C terms from the
*last* layer's output, which has dimension k at every depth since all
LogicLayers here are k->k, so the raw magnitude reaching tau is a function
of width, not depth). The rule of thumb (Petersen et al.): the optimal
temperature is proportional to sqrt(n_gates / n_classes), i.e.
tau_center(k, C) = sqrt(k / C), taken with proportionality constant 1
(the paper states proportionality, not an exact constant; our two
externally-anchored tau values -- compas's grid-search-validated 6.666 at
k=201,C=3 and adult's paper-matching 13.333 at k=256,C=2 -- imply
constants of ~0.81 and ~1.18 respectively, both comfortably inside the
x0.1-x10 sub-grid swept below, so leaving the center unscaled doesn't
leave either region unexplored). Around each width's center we sweep
x{0.1, 0.3, 1, 3.3, 10} (2 orders of magnitude) -- same sub-grid shape as
before, just centered on width now. tau no longer varies with l at all:
for a fixed k, the same 5 tau values are used at l=3, 4, and 5. Values are
rounded to 1 decimal.

K (width): spans [in_dim/2, in_dim*3] -- in_dim/2 is not an arbitrary
"small" floor, it's build_lgn's actual hard minimum (k*2 >= in_dim); the
upper end (3x in_dim, chosen to cover a wide enough range that small/mid/
large model-size buckets picked from this grid later are meaningfully
different, not just ~1.67x apart the way varying depth alone would be) --
geometrically spaced into N_WIDTH_POINTS points, each rounded to a
multiple of n_classes without dropping below the floor (GroupSum needs
k % n_classes == 0; this is the same constraint that forced compas's k to
be a multiple of 3 in train_lgn.py -- compas is the only dataset here with
C=3, the rest are binary). A validation pass re-checks both constraints at
import time, so a bad width fails loudly rather than some SLURM array
tasks quietly crashing deep inside build_lgn/GroupSum while others succeed.

DATASET SIZE / ITERATION COUNT: every combo trains for 200 epochs at
batch_size=100 (num_iterations = ceil(n_train/100) * 200). Per-iteration
compute cost is ~independent of dataset size (it's one batch of 100 rows
either way) -- the reason adult/compas normally use 100k/97.4k iterations
elsewhere in this project is that their *full* train sets are large
(30162/48638 rows), so reaching a given epoch count needs proportionally
more iterations, not that each iteration is slower. For this grid search
adult and compas are capped to a fixed MAX_TRAIN_SAMPLES=600-row subsample
(see datasets/adult.py, datasets/compas.py's max_train_samples param) --
one fixed subset for the whole grid search, not resampled per seed/combo
-- which is what actually shrinks their iteration count into the same
ballpark as the naturally-small datasets (breast_cancer: 207 rows,
wdbc: 455, diabetes: 614). Note this means adult/compas's 10-seed
averaging in this grid only captures model-init variance, not
train-split variance (compas normally reseeds its split per seed; adult's
split is already seed-independent everywhere in this project, so this is
no different from its normal behavior).

encoding is fixed to "onehot" (the pipeline default) to keep the combo
count tractable -- sweep thermometer separately once a good (k, l, tau)
region is found, if wanted.

Checkpoints are not saved for this grid (train_lgn.py --no-checkpoint) --
only the results JSON (accuracy etc.), matching "no need to save models,
just accuracy so a follow-up grid can zoom in around a promising region."
"""

import math

NUMERIC_ENCODING = "onehot"    # pinned: this grid search (IN_DIM/WIDTHS below) was run and
                                # validated under onehot; the per-dataset load_for_lgn default
                                # is now "thermometer", but flipping this constant without
                                # recomputing IN_DIM/WIDTHS would silently invalidate the
                                # already-completed 7500-run grid. A thermometer grid search
                                # would need its own IN_DIM values (thermometer's in_dim is
                                # smaller per dataset) and is a separate task, not done here.
EPOCHS = 200
BATCH_SIZE = 100

DEPTHS = [3, 4, 5]                 # codebase --l
TAU_SCALE = 1.0                    # proportionality constant in tau_center(k, C) = TAU_SCALE * sqrt(k/C)
TAU_MULTIPLIERS = [0.1, 0.3, 1.0, 3.3, 10.0]       # 2 orders of magnitude around that center
TAU_DECIMALS = 1

N_WIDTH_POINTS = 10
WIDTH_HI_MULTIPLIER = 3   # k grid upper bound = in_dim * WIDTH_HI_MULTIPLIER

DATASETS = ["adult", "breast_cancer", "compas", "wdbc", "diabetes"]

# in_dim / n_classes at numeric_encoding="onehot" (each dataset's default
# encoding_size where applicable) -- verified against the real loaders;
# re-check with `python lgn_grid_config.py --verify-dims` if any dataset's
# encoding ever changes.
IN_DIM = {"adult": 116, "breast_cancer": 51, "compas": 27, "wdbc": 300, "diabetes": 80}
NUM_CLASSES = {"adult": 2, "breast_cancer": 2, "compas": 3, "wdbc": 2, "diabetes": 2}

# Fixed train-set subsample size for the two large datasets (see module
# docstring). Datasets absent here use their natural full train split.
MAX_TRAIN_SAMPLES = {"adult": 600, "compas": 600}

# Natural train-split sizes (post max_train_samples cap where applicable),
# verified against the real loaders -- drives num_iterations below.
N_TRAIN = {"adult": 600, "breast_cancer": 207, "compas": 600, "wdbc": 455, "diabetes": 614}


def _width_grid(in_dim: int, n_classes: int, n_points: int = N_WIDTH_POINTS) -> list:
    """k grid spanning [in_dim/2, in_dim*WIDTH_HI_MULTIPLIER], geometrically
    spaced, each point rounded to the nearest multiple of n_classes without
    dropping below the in_dim/2 floor."""
    lo = math.ceil(in_dim / 2)
    hi = in_dim * WIDTH_HI_MULTIPLIER
    lo_valid = lo if lo % n_classes == 0 else lo + (n_classes - lo % n_classes)
    ratio = (hi / lo) ** (1 / (n_points - 1))
    widths = []
    for i in range(n_points):
        x = lo * ratio ** i
        k = int(round(x / n_classes)) * n_classes
        widths.append(max(k, lo_valid))
    return sorted(set(widths))


WIDTHS = {dataset: _width_grid(IN_DIM[dataset], NUM_CLASSES[dataset]) for dataset in DATASETS}


def _validate_widths():
    """Cheap, always-on (pure arithmetic, no data loading) guard against
    the two hard constraints described in the module docstring. Runs at
    import time so a bad width fails immediately and loudly, rather than
    most SLURM array tasks succeeding while one quietly crashes deep
    inside build_lgn/GroupSum."""
    for dataset, widths in WIDTHS.items():
        in_dim, n_classes = IN_DIM[dataset], NUM_CLASSES[dataset]
        min_k = math.ceil(in_dim / 2)
        for k in widths:
            assert k * 2 >= in_dim, (
                f"{dataset}: k={k} too small for in_dim={in_dim} (need k >= {min_k})")
            assert k % n_classes == 0, (
                f"{dataset}: k={k} not divisible by n_classes={n_classes} "
                f"(GroupSum requires the final layer's width to split evenly "
                f"into the output classes)")


_validate_widths()

SEEDS = list(range(10))


def _train_cfg(n_train: int) -> dict:
    num_iterations = math.ceil(n_train / BATCH_SIZE) * EPOCHS
    return {
        "num_iterations": num_iterations,
        "batch_size": BATCH_SIZE,
        "eval_freq": num_iterations // 5,   # always exact: num_iterations is always a multiple of 5
    }


TRAIN_CFG = {dataset: _train_cfg(N_TRAIN[dataset]) for dataset in DATASETS}


def tau_center(k: int, n_classes: int) -> float:
    return TAU_SCALE * math.sqrt(k / n_classes)


def tau_grid(k: int, n_classes: int) -> list:
    center = tau_center(k, n_classes)
    return sorted(round(center * m, TAU_DECIMALS) for m in TAU_MULTIPLIERS)


def dataset_grid(dataset: str) -> list:
    """The 150 (l, k, tau) combos for one dataset, in a fixed deterministic
    order so array-task-index -> combo mapping is stable across
    runs/resumes. tau depends only on (k, n_classes) -- the same 5 tau
    values are reused at every depth for a given k."""
    n_classes = NUM_CLASSES[dataset]
    combos = []
    for l in DEPTHS:
        for k in WIDTHS[dataset]:
            for tau in tau_grid(k, n_classes):
                combos.append({"dataset": dataset, "l": l, "k": k, "tau": tau})
    return combos


DATASET_GRIDS = {dataset: dataset_grid(dataset) for dataset in DATASETS}

# Flat view across all datasets, for aggregate_lgn_grid.py's convenience.
GRID = [combo for dataset in DATASETS for combo in DATASET_GRIDS[dataset]]


def combo_dir(combo: dict) -> str:
    """Output subdirectory name for one combo, e.g. l4_k300_tau10.0"""
    return f"l{combo['l']}_k{combo['k']}_tau{combo['tau']}"


def verify_dims():
    """Actually load each dataset and confirm IN_DIM/NUM_CLASSES/N_TRAIN
    above still match reality (encoding_size defaults, subsample sizes,
    etc. can silently drift). Not run automatically -- costs a real (fast)
    dataset load per dataset."""
    import importlib
    for dataset in DATASETS:
        mod = importlib.import_module(f"lgn_benchmark.datasets.{dataset}")
        kwargs = dict(seed=0, numeric_encoding=NUMERIC_ENCODING,
                      info_path=f"/tmp/_lgn_grid_dim_check_{dataset}")
        if dataset in MAX_TRAIN_SAMPLES:
            kwargs["max_train_samples"] = MAX_TRAIN_SAMPLES[dataset]
        loaders, _, _, C, in_dim = mod.load_for_lgn(**kwargs)
        n_train = len(loaders.train.dataset)
        ok = (in_dim == IN_DIM[dataset] and C == NUM_CLASSES[dataset] and n_train == N_TRAIN[dataset])
        print(f"{dataset}: recorded in_dim={IN_DIM[dataset]} n_classes={NUM_CLASSES[dataset]} "
              f"n_train={N_TRAIN[dataset]}  actual in_dim={in_dim} n_classes={C} n_train={n_train}  "
              f"[{'OK' if ok else 'MISMATCH'}]")


if __name__ == "__main__":
    import sys
    if "--verify-dims" in sys.argv:
        verify_dims()
    else:
        for dataset in DATASETS:
            g = DATASET_GRIDS[dataset]
            print(f"=== {dataset}: {len(g)} combos, widths={WIDTHS[dataset]}, "
                  f"train_cfg={TRAIN_CFG[dataset]} ===")
            for i, c in enumerate(g):
                print(f"  {i:2d} {c}")
        print(f"\n{len(DATASETS)} datasets x {len(DATASET_GRIDS[DATASETS[0]])} combos "
              f"x {len(SEEDS)} seeds = {len(GRID) * len(SEEDS)} total runs")
