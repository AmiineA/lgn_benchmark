# Porting status

This repository consolidates two working repositories into the one artifact
that accompanies the paper. This file records exactly what is wired and what
is not, so nothing is assumed to work that has not been run.

## Done

| | |
|---|---|
| **OCEAN dataset pipeline** | `datasets/ocean.py`. All six datasets parse, split, bin and encode. Encoding invariants verified: bits are 0/1, thermometers monotone, one-hots exactly-one, blocks tile `[0, in_dim)` with no gap or overlap, weights `= 1/(n_buckets-1)`, `discretization_id` deterministic and seed-sensitive. |
| **LGN verification imports** | SAT (`verify/sat/l1.py`, `linf.py`), MILP (`verify/milp/lgn_milp.py`), ClearLGN (5 ablation levels, 5 initializers) all import cleanly under the new package. |
| **ReLU pipeline (code)** | The whole homogeneous OMLT+Gurobi pipeline, ported from `lgn_against_nn`. |
| **Packaging** | `pyproject.toml`, editable install, package data (CSVs, `solver.yaml`). |

## Not yet wired

1. **The LGN and ReLU sides still read different encodings.** `datasets/ocean.py`
   produces the new OCEAN-based encoded space; the ported verification code
   still expects `lgn_benchmark`'s loaders (adult/compas/diabetes/wdbc with
   their bespoke layouts). Bridging these is the next task and the one that
   matters: until it is done, the two halves of the repo do not talk to each
   other.

2. **No models are trained on the OCEAN datasets.** No LGN checkpoints, no
   ReLU rungs, no trees. Every number in the paper's table depends on this.

3. **`scripts/` still uses the old layouts** (`runners.*` imports, `results/`
   paths from `lgn_against_nn`).

4. **Tests are the `lgn_against_nn` suite** and target the old package paths.
   They pass in their original repo; here they need repointing.

5. **Trees are the inherited Z3/Veritas verifier**, retained so the SAT
   modules import. To be replaced with OCEAN, per the paper plan.

## Deliberately excluded

- **Online News, Spambase** — ~389 and ~513 encoded bits, beyond the
  verification budget at the larger model sizes.
- **α,β-CROWN, MIPVerify.jl, MACE** — see `NON_EQUIVALENCES.md`; each is named
  with concrete reasons rather than silently dropped.
- **`lgn_benchmark`'s own datasets** (breast_cancer, diabetes, wdbc, and its
  3-class COMPAS) — superseded by the OCEAN six. OCEAN's COMPAS is *binary*,
  unlike `lgn_benchmark`'s, so it is usable here where the old one was not.
- **Grid search, xor-density study, encoding comparisons, scale ladders** —
  exploratory work from `lgn_benchmark` that does not appear in the paper.

---

## Update: loaders bridged, training wired

**Done since the last entry.**

| | |
|---|---|
| `datasets/loaders.py` | The single entry point for data. `load_encoded` is the source of truth; `load_for_lgn` / `load_for_relu` / `load_for_trees` are packaging over it, so an encoding change cannot reach one family and miss another. Encode/decode round-trip verified exact. |
| Caching | `.npz` per (dataset, seed, n_bins) under `$LGNROB_CACHE`, written atomically so a killed job cannot leave a half-written cache. Corrupt entries are discarded and recomputed rather than raising — the CSVs are vendored, so recomputing is always possible. |
| `scripts/train_lgn.py` | difflogic training on the shared bits. Skips `k*2 < in_dim` cells with the actual numbers rather than tripping an assertion inside the library. |
| `scripts/train_relu.py` | sklearn MLP on the same bits. Computes the raw logit by an explicit forward pass (`MLPClassifier` has no `decision_function`, and inverting `predict_proba`'s sigmoid is lossy exactly where `|logit|` is largest), and refuses to save a model with no negative logits. |
| `scripts/make_grid.py` | The grid as data: one cell per line, same file for cluster and local runs. |
| `scripts/select_sizes.py` | Grid → small/mid/large per dataset. |
| `slurm/` | `setup_env.sh`, `prefetch.sh` (login node); `grid_lgn.sh`, `grid_relu.sh` (array jobs). |

**Verified locally**: 6-cell LGN mini-grid and 3-cell ReLU grid on compas, both
selecting a small/mid/large triple.

## Still not wired

1. **The verification side still reads the old encodings.** Training now uses
   OCEAN; `verify/` does not. This is the remaining bridge.
2. **`scripts/run_one.py`, `report.py`, `compare_lgn.py`** still use
   `lgn_against_nn`'s package paths and result layout.
3. **Tests** target the old paths.
4. **Trees** not yet trained; the inherited Z3/Veritas verifier is retained
   only so the SAT modules import.
