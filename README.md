# Logic Gate Networks are verification-friendly

Code and experiments for the paper. Logic gate networks (LGNs), ReLU networks and tree ensembles are trained on the same discretised inputs and compared on accuracy, cost and adversarial robustness. Robustness is evaluated on the same points with the same distance for all models.

## Benchmark

The benchmark covers five tabular datasets and nine models: three LGN sizes, three ReLU sizes, a decision tree, a random forest and XGBoost. On MNIST, only LGNs and ReLU networks are compared. The reported quantities are:

- accuracy and training time;
- inference time and memory footprint of the object needed for inference;
- minimal adversarial distance (25th, 50th and 75th percentiles);
- time to compute this distance (10th, 50th and 90th percentiles).

`scripts/benchmark_models.py` measures accuracy, training time, inference time and footprint for LGNs and ReLU networks, and `scripts/train_trees.py` does so for trees.

## Verification methods

Three exact approaches compute the minimal adversarial distance of an LGN:

- **MILP** (`lgnrob.verify.milp`). Mixed-integer program in which only the input bits are binary variables. Gate variables are continuous, and the convex-hull constraints of the gates force them to integer values.
- **ClearLGN** (`lgnrob.verify.clearlgn`). Reduction applied before the MILP. A heuristic attack gives an upper bound `β` on the distance. Within distance `β`, most input bits cannot change, so many gates are constant and can be removed without changing the optimal value. The components can be enabled cumulatively (`base`, `freezing`, `box_fixing`, `pair_test`, `loop`) to measure the contribution of each, with five ways to initialise `β` (`solver_only`, `nearest_opposite`, `random_sampling`, `radius_enumeration`, `greedy_margin`).
- **MaxSAT and CP-SAT** (`lgnrob.verify.sat`). Direct minimisation of the distance with RC2 or CP-SAT, from the same clause encoding.

`scripts/compare_solvers.py` compares MILP, MaxSAT and CP-SAT on the same networks, points and time limits.

ReLU networks are verified with the big-M formulation of Fischetti & Jo (2018), as implemented in OMLT (`ReluBigMFormulation`) and solved with Gurobi. It uses the same feasible set, distance, tie-breaking rule, solver and settings as the LGN MILP. The mechanism study (`scripts/audit_study.py`) also includes MIPVerify.jl as a reference, with continuous inputs and LP-tightened bounds. The verification of tree models is described in [`docs/TREES.md`](docs/TREES.md).

## Datasets

The tabular datasets are five of the eight distributed with OCEAN (Parmentier & Vidal, 2021), copied without modification from [vidalt/OCEAN](https://github.com/vidalt/OCEAN), tag `v1.0.1`. MNIST images are binarised pixel by pixel.

| | Dataset | Rows | Features | Encoded bits |
|---|---|---:|---:|---:|
| AD | Adult | 45,222 | 11 | 58 |
| CC | Credit Card Default | 29,623 | 14 | 62 |
| CP | COMPAS | 5,278 | 5 | 12 |
| GC | German Credit | 1,000 | 9 | 48 |
| PH | Phishing | 11,055 | 30 | 44 |

The first two rows of each CSV give the type of each feature and its actionability. Actionability is read but not enforced, since the study measures the unconstrained adversarial distance.

**Encoding.** Numeric and discrete features are split into quantile bins and thermometer encoded: `n` bins give `n-1` bits, and bit `i` equals 1 if the bin index exceeds `i`. Categorical features are one-hot encoded and binary features are kept as one bit. Bin edges are computed on the training split and deduplicated, so a feature can have fewer than the nominal 10 bins.

**Distance.** Changing an ordinal feature by one bin costs `1/(n-1)`, where `n` is its effective number of bins, and changing a categorical feature costs 0.5. The L1 distance is the sum over features.

## Inference time

Times are per sample on one CPU thread, averaged over 10 runs of at least 0.5 s after a warm-up, following Petersen et al. (2022).

| Model | Implementation |
|---|---|
| LGN | Generated C code processing 256 samples per operation (AVX2), including the class decision |
| ReLU | PyTorch, float32, test set as one batch |
| Trees | `predict` of scikit-learn or XGBoost, test set as one batch |

For ReLU networks and trees, small test sets are repeated up to 8,192 rows. Inputs are prepared before timing starts; in particular, LGN times exclude the packing of inputs into bits. `results/benchmark*.json` also reports the library call of difflogic, which includes packing.

Petersen et al. do not state whether their times include packing. On networks of the same size as theirs, we measured the gates alone at 5.3 ns on Adult (5.1 ns in their paper) and 1.6 ns on Breast Cancer (2.8 ns), against 90–120 ns and 45–60 ns with packing. This suggests that packing is excluded for these two datasets. Their times on MONK and for the MNIST ReLU network are not reproduced under this assumption. Our measurements were made on a different CPU.

The LGN implementation can be used on its own and returns the same predictions as the trained model:

```python
from lgnrob.models.vector_lgn import VectorLGN

fast = VectorLGN(model)      # trained difflogic network
classes = fast.predict(X)    # boolean array, one row per sample
```

It requires gcc and a CPU with AVX2. Use `bits=512` for AVX-512 and `bits=64` if neither is available.

## Installation

Python 3.10 or later.

```bash
pip install -e ".[milp,sat]"
```

The MILP methods require a Gurobi licence. The ReLU verifier also requires OMLT, Pyomo and ONNX, and the tree verifier uses the copy of OCEAN in `external/`, which needs its own environment (Python 3.12 or later).

## Repository structure

```
src/lgnrob/
  datasets/      loading, binning and encoding
  models/        LGN, ReLU and tree models, export, inference benchmarks
  verify/        milp, clearlgn, sat, relu/omlt, decision-tree enumeration
  footprint.py   memory footprint of the inference object
scripts/         training, model selection, robustness runs, benchmarks
figures/         data and plotting script of each figure and table
tests/           unit and equivalence tests
external/OCEAN/  tree ensemble verifier (v2.0.7, changes listed in external/README.md)
```

## References

- M. Fischetti and J. Jo, "Deep neural networks and mixed integer linear optimization", *Constraints*, 2018.
- A. Parmentier and T. Vidal, "Optimal Counterfactual Explanations in Tree Ensembles", *ICML*, 2021.
- F. Petersen et al., "Deep Differentiable Logic Gate Networks", *NeurIPS*, 2022.
- Kresse et al., "Logic Gate Neural Networks are Good for Verification", arXiv:2505.19932, 2025. The LGN MILP and ClearLGN follow this work.
