# Logic Gate Networks are verification-friendly

Code and experiments for the paper. One repository, one pipeline: every model
family is trained on the **same discretized inputs**, attacked on the **same
points**, under the **same distance metric**, and timed under the **same
convention** — so the numbers in the tables are comparable by construction
rather than by assertion.

> **Status.** Consolidated from two working repositories (`lgn_benchmark`,
> `lgn_against_nn`). The LGN side (SAT / MILP / ClearLGN) and the OCEAN
> dataset pipeline are in place; see `docs/PORTING_STATUS.md` for what is
> wired and what is still being migrated.

---

## What is measured

Six datasets × nine models × six columns.

| | |
|---|---|
| **Models** | 3 LGN sizes · 3 ReLU sizes · 3 tree methods (decision tree, random forest, XGBoost) |
| **Columns** | training time · memory footprint of the saved model · inference time · accuracy · robustness distance (p25/p50/p75) · robustness compute time (p10/p50/p90) |

## Verification methods

The paper presents three ways to certify an LGN's minimal adversarial
distance, in increasing order of sophistication:

1. **SAT** (`lgnrob.verify.sat`) — encode the circuit into Z3 and binary-search
   the achievable-distance grid. `l1.py` sums block costs through an adder
   tree; `linf.py` maxes them.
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
only ReLU method in the study, chosen because it is the one that is
homogeneous with the LGN MILP: same discrete feasible set, same weighted
metric, same tie-break rule, same solver, same settings. Three other verifiers
(α,β-CROWN, MIPVerify.jl, MACE) were integrated and then excluded on stated
grounds — see [`docs/NON_EQUIVALENCES.md`](docs/NON_EQUIVALENCES.md).

## Datasets

Six of the eight benchmark datasets from **OCEAN** (Parmentier & Vidal, *Optimal
Counterfactual Explanations in Tree Ensembles*, ICML 2021), vendored verbatim
from [github.com/vidalt/OCEAN](https://github.com/vidalt/OCEAN) at tag
`v1.0.1`.

| | dataset | rows | features | encoded bits |
|---|---|---:|---:|---:|
| AD | Adult | 45,222 | 11 | 58 |
| CC | Credit Card Default | 29,623 | 14 | 62 |
| CP | COMPAS | 5,278 | 5 | 12 |
| GC | German Credit | 1,000 | 9 | 48 |
| PH | Phishing | 11,055 | 30 | 44 |
| ST | Students Performance | 395 | 30 | 79 |

Online News (~389 encoded bits) and Spambase (~513) are **excluded**: both
exceed the width the verification side can afford at the larger model sizes,
and neither adds a modelling regime the other six do not cover.

The CSVs are self-describing — row 0 declares each feature's type
(`N`umeric / `D`iscrete / `C`ategorical / `B`inary), row 1 its actionability —
so one loader serves all six. **Actionability is recorded but never enforced**:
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
categorical switch; L1 sums over blocks, L∞ maxes.

## Layout

```
src/lgnrob/
  datasets/ocean.py       the six OCEAN datasets: read, split, bin, encode
  datasets/raw/*.csv      vendored OCEAN CSVs (cited, unmodified)
  models/lgn.py           LGN training and checkpoints
  models/relu.py          MLP training on the encoded bits
  models/trees.py         decision tree / random forest / XGBoost
  verify/sat/             Z3 + binary search over the achievable grid
  verify/milp/            the LGN MILP
  verify/clearlgn/        the certified reduction + initializers
  verify/relu/            OMLT + Gurobi, the homogeneous ReLU baseline
  benchmark/              the unified table
scripts/                  CLIs
docs/NON_EQUIVALENCES.md  every declared non-homogeneity, with its bias
```

## Citing

The datasets are OCEAN's; the LGN MILP and ClearLGN follow Kresse et al.,
*Logic Gate Neural Networks are Good for Verification* (arXiv:2505.19932);
Logic Gate Networks are Petersen et al. (NeurIPS 2022). Full references in the
paper.
