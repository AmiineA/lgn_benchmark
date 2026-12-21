# Logic Gate Networks are verification-friendly

Code and experiments for the paper. One repository, one pipeline: every model
family is trained on the **same discretized inputs**, attacked on the **same
points**, under the **same distance metric**, and timed under the **same
convention** — so the numbers in the tables are comparable by construction
rather than by assertion.

---

## What is measured

Five tabular datasets × nine models × six columns, plus MNIST (LGN against
ReLU only).

| | |
|---|---|
| **Models** | 3 LGN sizes · 3 ReLU sizes · 3 tree methods (decision tree, random forest, XGBoost) |
| **Columns** | training time · memory footprint of the inference object · inference time · accuracy · robustness distance (p25/p50/p75) · robustness compute time (p10/p50/p90) |

Accuracy, training time, inference time and footprint are measured together:
`scripts/benchmark_models.py` writes them for the LGN and ReLU models to
`results/benchmark.json`, and `scripts/train_trees.py` into each tree's record.
The footprint is `lgnrob.footprint`'s size of the object inference needs,
checked against the model's own predictions on the whole test split
(`scripts/memory_footprint.py` measures a single file); `--footprint-only`
recomputes it for models already benchmarked.

### Inference time

The protocol follows Petersen et al., *Deep Differentiable Logic Gate Networks*
(NeurIPS 2022): one CPU thread, time per sample, averaged over 10 runs. Each run
lasts at least 0.5 s and comes after a warm-up (`src/lgnrob/models/cbench.py`).
One method per family, the same on every dataset:

| Family | Method |
|---|---|
| LGN | `lgnrob.models.vector_lgn`: bit-packed C code, 256 samples per operation, including the class decision |
| ReLU | PyTorch, float32, the test set as one batch |
| Trees | the library's own `predict` (scikit-learn, XGBoost), the test set as one batch |

Small test sets are repeated up to 8192 rows for the last two. Inputs are ready
in each method's own format before the clock starts: packed into bits for the
LGN, float32 for PyTorch. Packing the inputs is therefore not part of the LGN's
time; `results/benchmark*.json` also holds the times of difflogic's library call,
which packs inputs and unpacks outputs (`engines`, `compiled_c_bits*`).

The paper does not say what its times include, and its repository has no timing
script. We timed networks of its exact sizes under each option. On Adult (1280
gates, 5.1 ns in the paper) the gates alone on packed inputs take 5.3 ns and the
library call with packing about 90 to 120 ns; on Breast Cancer (640 gates,
2.8 ns), 1.6 and 45 to 60 ns. So packing is not in its times on these two. The
times on MONK (18 ns) and of its MNIST ReLU network (14 us) are not reproduced by
this reading. We add the binary adders, which the paper describes as part of
inference, since the gates alone give no class. Its ReLU times (635 and 130 ns)
need large batches: PyTorch takes about 30 us per sample at batch size 1. Its
baseline script evaluates tabular test sets as one batch, in PyTorch, on one
thread. These checks ran on a laptop CPU, the paper's on another one at 2.5 GHz.

### Faster LGN inference: 256 samples per operation

PyTorch computes with the CPU's 256-bit vector instructions (AVX2), while
difflogic's C code works on 64-bit integers. `src/lgnrob/models/vector_lgn.py`
evaluates an LGN on 256 samples at once and counts the output neurons with
carry-save adders. It returns exactly the trained model's predictions:

```python
from lgnrob.models.vector_lgn import VectorLGN

fast = VectorLGN(model)        # a trained difflogic network
classes = fast.predict(X)      # X: booleans, one row per sample
fast.source                    # the generated C code
```

It needs gcc and a CPU with AVX2 (`bits=512` for AVX-512, `bits=64` for neither).
`scripts/benchmark_vector_lgn.py` times it
against difflogic's code and PyTorch with the protocol above. Its
`vector_256` times are the LGN inference times of the paper.

## Verification methods

Exact ways to compute an LGN's minimal adversarial distance:

1. **MaxSAT and CP-SAT** (`lgnrob.verify.sat`) — `maxsat.py` (RC2) and
   `cpsat.py` minimise the distance directly, from the clauses of `encoding.py`.
2. **MILP** (`lgnrob.verify.milp`) — the mixed-integer program. Gate variables
   are continuous and forced integral by the convex-hull gate constraints, so
   the only true binaries are the input bits.
3. **ClearLGN** (`lgnrob.verify.clearlgn`) — a certified layerwise *reduction*
   on top of the MILP. An upper bound `β` from a cheap heuristic attack
   constrains the search: within distance `β` most input bits cannot change,
   so most gates are constant and can be deleted, leaving a much smaller
   circuit with the **same** optimal value.

ClearLGN is an ablation ladder, not a monolith —
`base → freezing → box_fixing → pair_test → loop` — with five interchangeable
initializers for `β` (`solver_only`, `nearest_opposite`, `random_sampling`,
`radius_enumeration`, `greedy_margin`), so any speedup is attributable to a
specific component.

The **ReLU baseline** (`lgnrob.verify.relu`) is OMLT's `ReluBigMFormulation`
solved with Gurobi — the big-M encoding of Fischetti & Jo (2018). It is the
ReLU method of the benchmark because it is the one that is homogeneous with
the LGN MILP: same discrete feasible set, same weighted metric, same
tie-break rule, same solver, same settings. MIPVerify.jl, used as it is
(continuous inputs, LP-tightened bounds), is a reference in the mechanism
study (`scripts/audit_study.py`, through `scripts/mipverify_bridge.py`).

MILP, MaxSAT and CP-SAT are compared on the same LGNs, points and clock by
`scripts/compare_solvers.py` (results in `results/solver_comparison/`).

## Datasets

Five of the eight benchmark datasets from **OCEAN** (Parmentier & Vidal, *Optimal
Counterfactual Explanations in Tree Ensembles*, 2021), vendored verbatim
from [github.com/vidalt/OCEAN](https://github.com/vidalt/OCEAN) at tag
`v1.0.1`.

| | dataset | rows | features | encoded bits |
|---|---|---:|---:|---:|
| AD | Adult | 45,222 | 11 | 58 |
| CC | Credit Card Default | 29,623 | 14 | 62 |
| CP | COMPAS | 5,278 | 5 | 12 |
| GC | German Credit | 1,000 | 9 | 48 |
| PH | Phishing | 11,055 | 30 | 44 |

MNIST is
binarized pixel by pixel (`lgnrob.datasets.images`).

The CSVs are self-describing — row 0 declares each feature's type
(`N`umeric / `D`iscrete / `C`ategorical / `B`inary), row 1 its actionability —
so one loader serves all of them. **Actionability is recorded but never enforced**:
this study measures unconstrained minimal adversarial distance, and applying
OCEAN's action constraints would make these numbers answer a different
question than the LGN and ReLU numbers beside them.

### The encoded space

Every model sees these bits and nothing else — training, inference, accuracy
and verification alike.

```
numeric / discrete   thermometer over quantile bins, n-1 bits for n buckets,
                     bit[i] = 1 iff bucket > i   (Hamming = bucket distance)
categorical          one-hot, one bit per observed category
binary               one bit, passed through
```

Bin edges are fit on the **train split only** and deduplicated, so the
*effective* bucket count can be smaller than the nominal 10 — every width,
weight and domain enumeration uses the effective count.

**Distance**: `w_j = 1/(n_buckets_j − 1)` per ordinal feature, 0.5 per
categorical switch; L1 sums over blocks.

## Layout

```
src/lgnrob/
  config.py               constants shared by every family
  datasets/               OCEAN CSVs and MNIST: read, split, bin, encode
  models/                 LGN checkpoints, ReLU weights and forward pass, tree
                          fitting and timing, ONNX export, the ReLU embedding of
                          an LGN, C inference benchmarks
  footprint.py            memory footprint of a model's inference object
  verify/milp/            the LGN MILP
  verify/clearlgn/        ClearLGN: the certified reduction and its loop
  verify/sat/             MaxSAT (RC2) and CP-SAT audits
  verify/relu/omlt/       OMLT + Gurobi, the ReLU verifier
  verify/witness.py       check of a counterexample on the trained network
  verify/tree_leafbox.py  exact decision-tree counterfactuals
scripts/                  CLIs (training, selection, robustness runs, footprint);
                          audit_common.py, sizes.py and bench_results.py are the
                          helpers they share
figures/                  every report figure: data.json + plot.py
docs/TREES.md             how the tree baselines are trained and verified
```

## Citing

The datasets are OCEAN's; the LGN MILP and ClearLGN follow Kresse et al.,
*Logic Gate Neural Networks are Good for Verification* (arXiv:2505.19932);
Logic Gate Networks are Petersen et al. (NeurIPS 2022). Full references in the
paper.
