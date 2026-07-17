# lgn_benchmark

Benchmarks Logic Gate Networks (LGNs) against tree ensembles (Decision Tree,
Random Forest, XGBoost) on tabular datasets: predictive accuracy, inference
latency, and formal adversarial robustness (Z3-verified minimal attack
distance).

## Setup

```bash
pip install -e .
```

Installs the `lgn_benchmark` package (`src/lgn_benchmark/`) in editable mode
with every pinned dependency from `pyproject.toml` -- `dtai-veritas` is the
tree-ensemble verification library (`pip install dtai-veritas` -- the plain
`pip install veritas` on PyPI is an unrelated package); `difflogic` is
Petersen et al.'s Logic Gate Network library.

Run the test suite before relying on a fresh checkout:

```bash
pytest tests/
```

## Layout

```
src/lgn_benchmark/   # the installable package: datasets/, models/ (LGN +
                      # tree model construction, checkpoint IO), robustness/
                      # (verification), config.py
scripts/              # thin CLIs -- train_lgn.py, train_trees.py,
                      # run_robustness_lgn.py, run_robustness_trees.py,
                      # run_robustness_paired.py, aggregate*.py, run_*.py
grid_search/          # LGN hyperparameter grid search (own runner/aggregator)
slurm/                # SLURM job scripts (invoke scripts/*.py from repo root)
tests/                # pytest suite
```

All CLIs are run from the repo root, e.g. `python scripts/train_lgn.py ...`
-- see each script's own module docstring for its full usage.

## Datasets

| Dataset | Type | Classes | Numeric features | Categorical features | Split |
|---|---|---|---|---|---|
| adult | UCI Adult Income | 2 | 4 (bucketed) | 8 (one-hot) | fixed UCI train/test files |
| breast_cancer | UCI Breast Cancer (Ljubljana) | 2 | 4 (pre-binned ordinal codes) | 5 (one-hot) | hardcoded `random_state=0`, 75/25 |
| compas | ProPublica COMPAS | 3 | 1 (raw ordinal code) | 5 (one-hot) | seed-dependent, 80/20 |
| diabetes | Pima Indians Diabetes | 2 | 8 (quantile-binned) | 0 | seed-dependent, 80/20 |
| wdbc | UCI Breast Cancer Wisconsin (Diagnostic) | 2 | 30 (quantile-binned) | 0 | seed-dependent, 80/20 |

## Seed semantics

`--seed` does not mean the same thing for every dataset:

| Dataset | What `--seed` controls |
|---|---|
| adult | Nothing -- the UCI `adult.data`/`adult.test` files are a fixed, predefined partition. Multi-seed std across this dataset measures init-only variance (model training randomness), not split variance. |
| breast_cancer | Nothing -- `load_for_trees`/`load_for_lgn` hardcode `random_state=0` regardless of the `seed` argument, matching the original paper's exact partition. Same init-only-variance caveat as adult. |
| compas, diabetes, wdbc | The train/test split itself (`train_test_split(..., random_state=seed)`), in addition to model init. Multi-seed std across these three measures BOTH split and init variance. |

Averaging a std across all five datasets as if it measured one consistent
thing would be misleading -- state which kind of variance a given number
represents.

## Robustness metrics

Two robustness variants (see `robustness/variant_a.py` and
`robustness/variant_b.py` module docstrings for the full design rationale):

- **Variant A** ("fixed categoricals, ordinal distance", adult/diabetes/wdbc
  only): weighted-L-infinity attack distance over numeric features, bucket-
  index distance -- exactly an LGN thermometer encoding's bit-flip count
  under the same per-feature weight. Categorical features always held
  fixed. Undefined for compas/breast_cancer: their "ordered" features are
  atomic pre-binned codes with no continuous span to weight by.
- **Variant B** ("L0", all datasets): exact minimal count of feature blocks
  (numeric or categorical, counted uniformly) that must change to flip the
  prediction.

Both report **per-sample** results (not just aggregate means) so
distributions/histograms can be built later, and two timers per sample:
`search_time_s` (total binary-search/k-scan time) and, via
`robustness/audit.py`'s cross-model comparison, `audit_query_time_s` (a
single query at a budget shared across every compared model -- an
"auditability" comparison of raw per-query solver cost, independent of each
model's own search convergence).

### Soundness: `_sound` vs `_optimistic`/censoring

A solver timeout during the search is treated optimistically ("a flip may
still exist") to keep the binary search progressing, but that means the raw
search result is not on its own a certified distance. Variant A therefore
reports `upper_sound` (the minimum distance actually realized by a
witnessed adversarial example -- the number `rob_inf_mean/std` are computed
from) alongside `upper_optimistic` (the raw, secondary/labeled bisection
result). Variant B reports `outcome`/`exact` per sample (`"flipped"` |
`"exhausted"` | `"timed_out"`, `exact` = no per-query timeouts occurred
anywhere in this point's search) and both `rob_l0_mean` (witnessed points
only) and `rob_l0_mean_censored` (additionally imputes `d+1`, the block
count, for every CONFIRMED-unbreakable point -- a lower bound on the true
mean, labeled as such).

### Reproduction

```bash
# Train models
python scripts/train_trees.py --dataset adult --feature-encoding ordinal
python scripts/train_lgn.py --dataset adult --k 256 --l 5 --numeric-encoding thermometer

# Robustness (Variant B / L0 is the default; --variant A for adult/diabetes/wdbc)
python scripts/run_robustness_trees.py --dataset adult --variant A
python scripts/run_robustness_lgn.py --dataset adult --lgn-checkpoint saved_models/adult/lgn_l5_k256_seed0_thermo.pt --variant A

python scripts/run_robustness_trees.py --dataset breast_cancer
python scripts/run_robustness_lgn.py --dataset breast_cancer --lgn-checkpoint saved_models/breast_cancer/lgn_l5_k128_seed0_onehot.pt

# Cross-model paired comparison (item 1.9): trees + LGN attacked on the
# identical points, one combined output file.
python scripts/run_robustness_paired.py --dataset adult --variant A \
    --lgn-checkpoint saved_models/adult/lgn_l5_k256_seed0_thermo.pt
```

`run_robustness_trees.py` auto-loads an already-trained `*_models.joblib`
(saved automatically by `train_trees.py`) instead of retraining DT/RF/XGB
from scratch, if one exists for the given `--dataset`/`--seed`; `--models-path`
points it at a specific file, `--force-retrain` bypasses auto-discovery.

## Timing conventions

All reported inference-latency numbers are **single-threaded**:
`train_lgn.py` calls `torch.set_num_threads(1)` at import time (matching
Petersen et al.'s own timing methodology); `lgn_benchmark.models.trees._infer`
temporarily forces `RandomForestClassifier.n_jobs = 1` for the timing
measurement specifically (its default is `n_jobs=-1`, all cores -- timing
it in parallel would make its per-sample latency incomparable to
DecisionTreeClassifier, which has no parallelism, and XGBoost, which is
already constructed with `n_jobs=1`). This restriction only applies to the
timing measurement itself, not to any other use of the fitted model (e.g.
robustness verification's repeated `.predict` calls).

## Citation

Logic Gate Networks:

> Felix Petersen, Christian Borgelt, Hilde Kuehne, Oliver Deussen.
> "Deep Differentiable Logic Gate Networks." NeurIPS 2022. arXiv:2210.08277.

The Variant A ordinal-distance design (fixed categoricals, thermometer
Hamming distance == bucket-index distance) follows the same convention used
for LGN robustness in:

> Fabian Kresse et al. "Logic Gate Neural Networks are Good for
> Verification." arXiv:2505.19932.

Tree-ensemble verification via `dtai-veritas` (KU Leuven DTAI research
group) -- see the package's own repository/documentation for its citation
and full list of supported converters/backends.
