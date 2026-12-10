# Tree ensembles: the plan

The third model family. Decision tree, random forest and XGBoost, trained on
the same discretised input space as the LGN and the MLP, with minimal
counterfactual distance computed **exactly** by OCEAN.

Status: decided, not yet implemented. This file is the specification.

---

## 1. Why OCEAN, and not the Veritas + Z3 path we inherited

`lgn_benchmark` verifies trees with dtai-veritas's Z3-backed SMT search. It
works, and it is the reason the tree side exists at all, but it carries two
limits its own comments record:

* **A 50,000-node ceiling.** Encoding a tree ensemble into Z3 costs time
  independent of the solve. Adult's default random forest has ~920k nodes and
  takes ~94 s to encode a *single* query, so anything that size is skipped
  rather than answered.
* **No MILP.** `KantchelianAttack` / `MilpRobustnessSearch` were unavailable
  for want of a licensed `gurobipy`, so the strongest exact method was off the
  table.

[OCEAN](https://github.com/vidalt/OCEAN) (Parmentier & Vidal, ICML 2021) is the
state of the art for exact counterfactual search in tree ensembles, and now
ships **three** exact backends — MIP, CP, and weighted MaxSAT — over one parsed
ensemble. The 2026 paradigm study (arXiv:2605.06561) benchmarks them: **CP is
fastest in 58.8%** of configurations, **MaxSAT in 27.7%** (and dominant on
hard-voting random forests, whose Boolean majority constraint it encodes
natively), MILP in 13.5%.

## 2. The reason it fits: OCEAN's discrete encoding *is* the thermometer encoding

This is the finding the whole plan rests on, and it is not an analogy.
`ocean/mip/_variables/_feature.py`:

```python
vtype = gp.GRB.CONTINUOUS if self.is_continuous else gp.GRB.BINARY
n = len(self.levels) - 1                      # n-1 variables for n levels
mu = model.addMVar(shape=n, vtype=vtype, ...)
for j in range(n - 1):
    model.addConstr(mu[j + 1] <= mu[j])       # monotone chain
...
x = np.min(self.levels) + (mu * np.diff(self.levels)).sum()
```

Point for point, that is the encoding this project uses on the LGN side:

| property | our thermometer | OCEAN `DISCRETE` |
|---|---|---|
| bits per feature | n−1 for n buckets | n−1 for n levels |
| validity polytope | monotone chain | `mu[j+1] <= mu[j]` |
| integrality | binary bits | `vtype = BINARY` when discrete |
| value ↔ code | popcount | `min + Σ mu·diff` |
| cost in the code | linear | linear |

`_dset` snaps every tree threshold onto the level grid with `searchsorted`, so
a counterfactual can only land on an admissible level. Integrality is enforced
by enumeration, which is stronger than an integer variable with bounds.

**Consequence.** With `levels = 0..n-1`, `np.diff(levels)` is all ones, so
`x = Σ mu_j` is the popcount and `|x − x₀|` is the Hamming distance between two
thermometer codes. OCEAN's L1 objective over discrete features *is* the LGN's
bit-flip distance. No translation layer, no approximation.

## 3. The data already suits it

The OCEAN CSVs are self-describing (`N` numeric / `D` discrete / `C`
categorical / `B` binary — see `src/lgnrob/datasets/ocean.py`), and our six
datasets are overwhelmingly discrete already:

| dataset | B | C | D | N (continuous) |
|---|---|---|---|---|
| adult | 3 | 4 | 3 | 2 |
| compas | 4 | – | 2 | **0** |
| credit_card | 4 | – | 11 | **0** |
| german_credit | 1 | 3 | 5 | 1 |
| phishing | 23 | – | 8 | **0** |
| students | 14 | 4 | 13 | **0** |

Four of six have no continuous feature at all, and only three continuous
features exist in the entire study (adult's `CapitalGain`/`CapitalLoss`,
german_credit's `CreditAmount`). Those three are binned like everything else
and then declared `DISCRETE`, so nothing is treated as continuous anywhere.

## 4. The mapping

One `FeatureSpec` block in our layout becomes one OCEAN feature:

| our block | OCEAN `Feature.Type` | payload |
|---|---|---|
| thermometer (numeric / discrete) | `DISCRETE` | `levels` = the bucket grid, scaled (§5) |
| one-hot (categorical) | `ONE_HOT_ENCODED` | `codes` |
| binary | `BINARY` | — |

Trees consume **one integer per block** (`load_for_trees(...,
feature_encoding="ordinal")`) rather than the raw bits, with categoricals
one-hot. This is not a departure from the shared input space: a split on
thermometer bit *i* is the test `level > i`, and a threshold split on the level
is the same test, so the two representations induce the **same family of
axis-aligned splits** on thermometer blocks. Categoricals stay one-hot because
an ordinal index would impose a false order on them.

> **To verify before relying on it:** train each tree model both ways
> (`feature_encoding="encoded"` vs `"ordinal"` + one-hot) and confirm test
> accuracy matches. The argument above says it should; the ledger should record
> the measurement, not the argument.

## 5. Per-feature weights and the categorical cost: one small patch

OCEAN's `weights` argument is **tree** weights (`ensemble.estimator_weights_`),
not per-feature costs, and no backend exposes a per-feature coefficient.

**The tempting trick does not survive contact with the CP backend.** Because
the MIP reconstruction is `x = min(levels) + Σ mu·diff(levels)`, scaling a
feature's levels scales its distance contribution exactly, so
`levels_f = [0, w_f, 2·w_f, …]` would give weighted L1 with an unmodified
OCEAN. That works for MIP, whose levels are `float64`. It **breaks CP**, which
is integer throughout — `model.Add(x <= int(threshold))`,
`cp.Domain.FromValues(values)`, `AddAbsEquality(obj_expr, int(x) - v.xget())`.
Fractional levels are truncated. Since CP is the fastest backend and the
intended default, the trick is not usable.

Nor can the categorical cost be recovered by rescaling under CP: the one-hot
weight is pinned at exactly **one level-unit** (`_obj_scale // 2` per dummy,
two dummies flip per switch), so its ratio to a numeric step cannot be moved
without changing the numeric step itself — which is the weight we are trying
to set independently.

**So both knobs come from the same small patch.** Each backend expresses the
one-hot halving in exactly one line:

| backend | file | line |
|---|---|---|
| MIP | `ocean/mip/_model.py` | 452 `gp.LinExpr(u) / 2.0 if is_ohe …` |
| CP | `ocean/cp/_model.py` | 436 `obj_coefs.append(self._obj_scale // 2)` |
| MaxSAT | `ocean/maxsat/_model.py` | 218 `weight = int(self._obj_scale / 2)` |

and the per-feature weight enters the same expressions (`obj_coefs.append(
self._obj_scale)` for numeric, and its MIP/MaxSAT counterparts).

Parameterise rather than hardcode: an `ohe_cost_factor` (default 2, ours 4)
and an optional per-feature weight vector. CP and MaxSAT carry
`_obj_scale = int(1e8)`, so a factor of 4 lands exactly on `2.5e7` — the
fixed-point grid has ample headroom and nothing is rounded.

Every local change to the vendored v2.0.7 is listed in `external/README.md`,
so it can be re-applied on upgrade and offered upstream.

## 6. Distance conventions — one change required

**Norm: L1 only.** No L∞. MIP supports norms 0/1/2 and **MaxSAT supports only
norm 1**, so L1 is the sole norm all three backends share — and it is what the
LGN MILP already minimises, so this costs nothing.

**Categorical cost: keep ours at 0.5, patch OCEAN to match.** OCEAN halves
one-hot blocks already (`ocean/mip/_model.py::L1`: *"If so, the returned term
is halved"*), so out of the box a categorical switch costs `2 bits / 2 = 1.0`,
while `config_lgn.CATEGORICAL_SWITCH_COST` is **0.5** (applied as
`cat_switch_cost * (1 - bits[c0])` in `lgn_milp.py`). Left alone, tree
distances would be exactly twice the LGN's on every categorical change.

The convention that moves is OCEAN's, not ours: halving again (factor 4, §5)
gives 0.5 and leaves the LGN/ReLU metric — already implemented, tested and
documented — untouched. It also keeps the original rationale intact: a
categorical switch costs half a full-range numeric traversal.

**Unconstrained.** No actionability, no isolation-forest plausibility. We
measure minimal adversarial distance, and OCEAN's actionability would answer a
different question than the LGN and ReLU numbers beside it. Consistent with the
loader, which already reads OCEAN's actionability row and deliberately ignores
it.

## 7. Backends

Default **CP** (fastest overall, needs no licence). **MaxSAT** for hard-voting
random forests. **MIP** as a cross-check on a sample — a licence is available —
since three exact methods agreeing on a distance is the strongest evidence the
encoding is right. Any disagreement is a bug, not a tie, and goes in the
non-equivalence ledger.

## 8. Order of work

1. Patch OCEAN: `ohe_cost_factor` (4, giving a 0.5 categorical switch) and
   per-feature weights, one line per backend; list the change in
   `external/README.md`. `CATEGORICAL_SWITCH_COST` stays 0.5 and the LGN
   side is not touched.
2. Build the `Mapper` from our `FeatureSpec` layout (§4, §5), with INTEGER
   level grids so the CP backend is usable.
3. Verify `encoded` vs `ordinal` tree accuracy agrees (§4).
4. Verify on one instance that OCEAN's L1 equals
   `verify.relu.distance.distance(..., norm="L1")` on the same pair of points.
   This is the gate: until it holds exactly, nothing downstream is meaningful.
5. Size selection for the three tree models, mirroring the LGN/ReLU rungs.
6. Benchmark columns (accuracy, train time, inference time, footprint) through
   `scripts/benchmark_models.py`; inference timing already has a treelite path
   in `lgn_benchmark/models/trees.py` worth reusing.
7. Robustness sweep across all three families.
