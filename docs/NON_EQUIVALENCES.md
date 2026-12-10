# Non-equivalence ledger

> **Note.** Some entries below cite tests (`tests/test_ledger.py`,
> `tests/test_distance_agreement.py`, `tests/test_train_artifact.py`,
> `tests/test_export_contract.py`) and a MACE patch from the earlier
> `lgn_benchmark` package. They were not carried over in the consolidation,
> so those claims are not currently guarded by a test in this repository.

Every comparison in this harness is either **homogeneous** or **explicitly
declared non-homogeneous**. Silent asymmetries are the main way a benchmark
like this becomes wrong-but-plausible, and they are what reviewers attack.

Each entry is written to be quotable directly. The machine-readable mirror is
`non_equivalences.json`; the two are kept in sync by hand and
`tests/` asserts the ids match.

**Scope.** This ledger covers only the methods that answer the problem under
study: exact minimal-distance robustness over the *discrete* valid encoded
set, under the LGN weighted metric. Methods that cannot express that problem
are named, with their reasons, in "Considered and excluded" at the end --
they are not silently absent, and several of them are state of the art.

Classification:

* **(A) Avoidable** — a free design choice. Homogenised, and the ledger
  records *that* it was homogenised and *to what*.
* **(B) Intrinsic** — cannot be removed. Declared, with its direction of bias.

Status legend: `homogenised`, `declared`, `open`, plus two narrower forms
used where homogenisation required more than a configuration choice —
`homogenised_by_patch` (a disclosed change to a vendored tool's problem
specification, **B-3**) and `homogenised_by_orchestration` (achieved by how we
drive the tool rather than by changing it, **B-4**). Those two strings are
load-bearing: `tests/test_ledger.py::test_mace_distance_is_never_trusted`
asserts them exactly, so that neither entry can be quietly downgraded to a
bare `declared` while the harness goes on trusting MACE's number.

---

## (A) Avoidable — homogenised

### A-1 · Misclassification constraint form · homogenised
**Affects:** LGN, OMLT, MACE, MIPVerify, α,β-CROWN

`lgn_benchmark` does **not** write the generic multiclass form on these
datasets. `robustness/milp_lgn.py` branches on `n_classes == 2` and emits a
single row, `s_rival ≥ s_pred + δ`, with no indicator binaries and no big-M;
the generic `u_c`-plus-big-M form is reached only at `C ≥ 3`, i.e. for compas,
which is excluded. The ReLU backends therefore emit the same single row. This
is not a specialisation we chose — it is the form the LGN side actually uses,
mirrored.

*Bias:* none. Both families report identical constraint-shape statistics
(one row, zero indicator binaries) for the misclassification condition.

### A-2 · Distance metric · homogenised
**Affects:** all

One implementation, `common/distance.py`, restating lgn_benchmark's:
per-numeric weight `w_j = 1/(n_buckets_j − 1)`, categorical switch cost 0.5
(`config.CATEGORICAL_SWITCH_COST`), L1 = sum over blocks, L∞ = max over
blocks. `tests/test_distance_agreement.py` does not merely assert this in
prose: it builds the actual Gurobi objective `milp_lgn.py` builds, using that
module's own expression builders, pins the variables to a candidate point, and
compares Gurobi's objective value against ours. See also **B-3** for the one
backend that could not be homogenised without a patch.

### A-3 · Discretization and splits · homogenised
**Affects:** all

Read from `lgn_benchmark`, never re-derived. Every `Instance` carries a
`discretization_id`: a SHA-256 over the dataset, the nominal bucket count, the
fitted quantile **bin edges** (not merely their count — two seeds can produce
edge sets of identical size but different position), the per-feature effective
bucket counts and the full block layout. Asserted against the artifact before
every run; a mismatch aborts rather than warns.

The id keys on the *discrete input space*, so it deliberately ignores the seed
for adult and breast_cancer, whose discretization is seed-independent (see
**B-9**). Run identity is `Instance.split_seed` plus `model_id`, recorded
separately.

### A-4 · Attacked-point selection · homogenised
**Affects:** all

`lgn_benchmark.robustness.sampling.select_sample_indices` is *imported and
called*, not reimplemented, so at a given seed and sample count the ReLU runs
attack the same test rows the LGN runs attacked. Only correctly-classified
points are eligible, matching the LGN drivers.

### A-5 · Solver parameters · homogenised
**Affects:** LGN, OMLT, MIPVerify

`Threads=1`, fixed `Seed`, `IntFeasTol = FeasibilityTol = 1e-9`, configurable
`TimeLimit`, all read from `config/solver.yaml` — the single file that exists
so no backend can define its own default. Values copied verbatim from
`milp_lgn.py::MilpSearch.search`.

### A-6 · Timing attribution · homogenised
**Affects:** all

One convention: `t_build` is model construction only, `t_solve` is the
optimiser call, and each tool's own phase split is recorded *alongside* rather
than instead (`t_build_self_reported`, `t_solve_self_reported`). Warm-up runs
are discarded, never averaged in. Repeats are aggregated by median and MAD,
never mean and standard deviation. See **B-7** for why the self-reported
numbers cannot simply be reconciled.

**The repeat count is not uniform, and the exception is declared rather than
incidental.** OMLT and MIPVerify run the full protocol — two discarded
warm-ups and three measured repeats. α,β-CROWN and MACE run zero warm-ups and
a single repeat, set in `config/solver.yaml` under `timing.warmups` and
`timing.repeats_override` rather than in any adapter. Both are *bisection*
backends: a single instance already costs many solver calls (recorded per
result as `n_solver_calls`), and both are excluded from headline timing
comparisons in any case — α,β-CROWN because process startup dominates its wall
clock at this model scale (**B-16**), MACE because it needs minutes per
bisection iteration (**B-19**). Repeating them would multiply an hours-long
sweep to refine numbers that may not be quoted.

Nothing above is false for those two — discarding zero warm-ups and taking the
median of one repeat are vacuously consistent with the convention — but a
single repeat carries **no dispersion information**, so their `timing_mad` is
zero by construction and must not be read as evidence of stable timing.

### A-7 · Training determinism · homogenised
**Affects:** all ReLU backends

`lgn_benchmark`'s `load_for_lgn` builds its **train** DataLoader with
`shuffle=True`, so flattening it returns rows in an order drawn from torch's
global RNG. The set of rows is identical every time; the order is not — and
that order changes what `MLPClassifier`'s own seeded shuffle produces, and
therefore changes the fitted network. Observed directly during Phase 2:
`diabetes/16` at seed 0 trained to test accuracy 0.7857 in one process and
0.7792 in the next.

Had this survived, every `model_id` would have been meaningless and the
staleness check on derived exports would have checked nothing. Fixed by
seeding torch before the loader call *and* restoring the flattened train rows
to a canonical lexicographic order, so the artifact does not depend on torch's
shuffling semantics at all. The **test** split is left untouched: its loader
is already `shuffle=False`, and its order is what every `sample_index` refers
to. Guarded by `tests/test_train_artifact.py::test_training_is_deterministic`.

### A-9 · Export precision · homogenised
**Affects:** OMLT, α,β-CROWN

sklearn trains in float64, so a float32 ONNX export rounds every weight and
the exported network is *not* the canonical network. Measured on this ladder,
a float32 round trip moved the logits by up to **3.5e-5** — larger than the
tie-break epsilon, which is `relu_epsilon_rel` (1e-6) times a `logit_scale`
between roughly 1.6 and 11.6, i.e. 1.6e-6 to 1.2e-5. A witness certified
against the rounded network could therefore sit on the wrong side of the
decision boundary in the canonical one, and validation would reject a result
the solver considered proven.

OMLT reads ONNX initialisers directly into Pyomo constraint coefficients and
accepts DOUBLE tensors without complaint — verified, weights round-trip with
exactly 0.0 error — so the export is float64 and the round-trip error is
8.5e-14. float32 remains available for a backend that requires it
(α,β-CROWN is torch-based); any such use is a declared precision
non-equivalence rather than a default.
`tests/test_export_contract.py::test_float32_export_would_break_the_tolerance`
asserts the float32 error still exceeds the epsilon, so the requirement can be
revisited deliberately rather than lapsing by accident.

### A-10 · MILP solver identity · homogenised, with a declared fallback
**Affects:** OMLT vs LGN

The LGN reference numbers in `lgn_benchmark/lgn_sat_vs_milp_on_datasets/` were
produced by **Gurobi** under `Threads=1`, a fixed seed and
`IntFeasTol = FeasibilityTol = 1e-9`. The OMLT backend uses the same solver
with the same settings, read from `config/solver.yaml`.

A HiGHS path exists in the OMLT entrypoint and is **not** a second reported
backend. It is a verification fallback for when Gurobi's node-locked academic
licence becomes unusable — under WSL2 the virtual machine's MAC address can be
reassigned across restarts, which changes the Gurobi hostid and invalidates
the licence outright. Correctness properties (witness validity, the achievable
grid, monotonicity under relaxation) are solver-independent and so remain
checkable; timings are not. Any result produced this way carries the
`solver_highs_fallback` caveat, and the runner prints a warning. No HiGHS
timing may appear in a table beside the Gurobi-produced LGN reference.

### A-11 · `lgn_benchmark` is a live dependency, and it changed mid-project · homogenised
**Affects:** all

`../lgn_benchmark` is a sibling working repo, not a frozen dependency. It
changed during this project: `adult`'s categorical widths moved from a fixed
`_NOMINAL_OPTION_LIST` allocation to the train-fit tree vocabulary, so
`workclass` went from 8 bits to 7 and `in_dim` from **112 to 111**. The LGN
side was retrained accordingly.

Two independent guards caught it rather than one, and both matter:

* **Our artifacts.** `discretization_id` stopped matching and the `in_dim`
  assertion in `train_one` fired, so 30 tests failed loudly instead of the
  harness quietly training and verifying against a changed encoding. The adult
  ladder was retrained and re-exported; the other three datasets were
  unaffected and their ids still match exactly.
* **The committed LGN reference runs.** These are the subtler problem. The
  adult `z3_vs_gurobi_*` files predate the change, still parse perfectly, and
  still contain entirely plausible distances — nothing about them announces
  that they describe a different encoding. They are detected by a property
  specific to this benchmark: the LGN MILP's binary variables are exactly its
  input bits (its gate variables are continuous, **B-2**), so a run's recorded
  `n_binary_vars` *is* the `in_dim` it was produced under. The adult files
  record 112 against a current 111. `common/reference.py` refuses to return a
  stale reference, so adult L1 falls back to independent sampling with
  `aligned=False` rather than printing an LGN column that means nothing.

*Consequence, now resolved:* the three adult `z3_vs_gurobi_*` runs were
regenerated against the retrained checkpoints and record `n_binary_vars=111`,
matching the current encoding. Adult per-point comparison is available again —
`instances.build("adult", …, "L1")` returns `aligned=True`, and the staleness
guard passes them. The stale originals were kept aside rather than deleted.

The guard itself stays, and is not adult-specific: any future encoding change
in `lgn_benchmark` will withhold the affected per-point column and say so,
rather than quietly comparing against numbers from a different input space.
`breast_cancer`, `wdbc` and `diabetes` were never affected.

---

## (B) Intrinsic — declared

### B-1 · Tie semantics · declared
**Affects:** LGN vs all ReLU backends · **avoidable: no**

LGN class scores are integer popcounts, so the smallest meaningful separation
is one count, and `lgn_benchmark` uses a direction-dependent integer margin —
1 when the rival has the higher class index, 0 when it has the lower —
mirroring `argmax`'s lower-index-wins rule. ReLU logits are real-valued, so
ties have measure zero and the corresponding margin is a small epsilon in the
first direction and exactly zero in the second.

The two families therefore apply the *same* tie-breaking rule under different
arithmetic, and the margin values are not comparable. Both are recorded per
result. Note the rule genuinely does carry over: sklearn's binary classifier
predicts class 1 iff the logit exceeds zero, and resolves an exact-zero logit
to class 0 — the same lower-index-wins convention. The epsilon is expressed
*relative* to each model's own recorded logit scale rather than as an absolute
constant, because an absolute 1e-6 means something different on a network
whose logits span [−2, 2] than on one spanning [−12, 12]; both occur in this
ladder.

*Bias:* negligible in magnitude, but asymmetric in principle — the ReLU side's
strict direction excludes a measure-zero band the LGN side excludes exactly.

### B-2 · Branching structure · declared
**Affects:** LGN vs all ReLU backends · **avoidable: no**

An LGN's gate variables are continuous and forced integral by the convex-hull
gate constraints, so the only true binaries are the input bits. A ReLU network
requires one binary per unstable neuron in addition to the input bits.
"Number of binary variables" is consequently not a like-for-like column
between the two families, and neither is branch-and-bound node count.

*Bias:* favours neither systematically, but makes any per-binary-variable
normalisation meaningless across families.

### B-7 · Bound-tightening attribution · declared
**Affects:** OMLT/LGN vs MIPVerify vs α,β-CROWN · **avoidable: no**

Gurobi performs bound tightening inside its own presolve, which our convention
counts as solve time. MIPVerify runs tightening as an explicit prior phase —
its default `tightening_algorithm` solves a MIP per nonlinear unit. α,β-CROWN
performs bound propagation as a separate incomplete-verification pass before
branch-and-bound. We report a single wall-clock `t_solve` per backend under
one convention and, separately, each tool's own breakdown where it exposes one.

*Bias:* a single-number comparison understates OMLT's tightening cost relative
to MIPVerify's, since Gurobi's is hidden inside presolve.

### B-8 · Model statistics are measured at different stages · declared
**Affects:** all · **avoidable: no**

Our Gurobi statistics are read pre-presolve, matching `milp_lgn.py`'s
`_model_size`. MIPVerify's `collect_stats` reports formulation structure after
its tightening phase. α,β-CROWN reports neuron counts, not MILP counts. Every
result carries `stats_stage`, and no table mixes stages in one column.

### B-9 · Seed semantics differ by dataset · declared
**Affects:** all · **avoidable: no**

For `adult` the split is the fixed UCI train/test partition, and for
`breast_cancer` the loaders hardcode `random_state=0` regardless of the seed
argument; on those two the seed therefore controls model initialisation alone,
so variance across seeds measures initialisation variance. For `diabetes` and
`wdbc` the seed also moves the train/test split, so variance there measures
both. Averaging a standard deviation across all four datasets would combine
two different quantities.

### B-10 · Number of output units · declared
**Affects:** LGN vs ReLU · **avoidable: no longer worth avoiding**

The LGN produces two class scores; the ReLU networks produce a single logit.
This does not change the encoding statistics — all conventions produce one
misclassification row and zero indicator binaries. The single-logit choice was
originally forced by MACE's model conversion (since excluded); it is kept
because it is sklearn's native binary form and changing it would invalidate
every trained artifact for no gain. The residual difference is one column of
the final **linear** layer, which contributes no binary variables and no
additional constraints.

### B-11 · OMLT's block introduces auxiliary input variables · declared
**Affects:** OMLT vs LGN · **avoidable: no, short of not using OMLT**

`OmltBlock` declares three variables per input coordinate — `inputs`,
`scaled_inputs`, and the input layer's `z` — linked by two equality
constraints, where `milp_lgn.py` declares one variable per input bit. Binary
counts are unaffected (integrality is set on `inputs` and propagates through
the equalities, so the binary count is exactly input bits plus ReLU neurons,
verified by test), but pre-presolve **continuous variable and constraint**
counts carry OMLT's modelling overhead and are not directly comparable to the
LGN MILP's.

Since `lgn_benchmark` reports pre-presolve counts, we report those too — and
additionally record post-presolve counts, where Gurobi has substituted the
aliases out and the two families are much closer to like-for-like. Every
result carries `stats_stage`, and the post-presolve fields are separate
columns rather than a replacement.

*Bias:* a pre-presolve model-size comparison overstates the ReLU model's size
relative to the LGN's by OMLT's aliasing, not by anything about ReLU
verification.

### B-12 · LGN reference norm coverage is not uniform · declared
**Affects:** every per-point comparison against the LGN · **avoidable: no,
without re-running the LGN campaign**

The committed LGN runs cover **L1 for `adult`, `breast_cancer` and
`diabetes`, and L∞ for `wdbc`** — there is no committed run of the other norm
for any of the four. Per-point comparison against the LGN is therefore
available only for those pairs. `common/reference.py` returns `None` for an
uncovered pair rather than falling back to the other norm, and instance sets
built without a reference are flagged `aligned=False` so no downstream table
can claim a per-point comparison it cannot support.

The ReLU side still computes both norms everywhere; it is only the *paired*
comparison that is norm-restricted.

### B-13 · Attacked-point sets overlap but do not coincide · declared
**Affects:** every per-point comparison against the LGN · **avoidable: no**

Robustness is defined only over correctly-classified points, and the LGN and
a ReLU network do not classify the same test rows correctly. We replay the
LGN reference run's exact `test_index` list and restrict it to points the
ReLU model also classifies correctly, using `lgn_benchmark`'s own
`select_sample_indices` with the reference list as an explicit override — the
same mechanism `lgn_benchmark` uses to intersect across models. The remainder
is recorded as `skipped_incorrect` and reported, never silently dropped.

Concretely, on `diabetes`/`16` at seed 0, 91 of the LGN's 100 points survive
the intersection and 9 are skipped. A mean taken over the surviving points is
therefore conditioned on both models being correct there, which is a slightly
different population from the LGN paper's own mean over its 100.

---

## Considered and excluded

These are not oversights. Each is a serious, published, actively maintained
verifier; each was integrated and run in this harness before being excluded.
They are named here because a reader is entitled to know they were considered
and why they are not in the tables.

### α,β-CROWN — state of the art, not applicable here

Multi-year winner of the International Verification of Neural Networks
Competition (VNN-COMP), and the strongest available complete verifier for
ReLU networks under continuous L∞ perturbation. It cannot answer this
benchmark's question, for three independent reasons, any one of which is
sufficient:

1. **The domain is inexpressible.** `read_vnnlib.py` returns per-coordinate
   interval boxes and nothing else, so integrality, thermometer monotonicity
   (`t[i+1] ≤ t[i]`) and one-hot validity (a block summing to one) are *all*
   inexpressible. The set it reasons over is a strict superset of the valid
   encoded set on three counts, not one.
2. **L1 is inexpressible.** An L1 budget is a sum over blocks; a sum is not a
   box. The tightest box it implies is the L∞ box at the same budget, so an
   "L1 bound" from it would be the L∞ bound wearing a different label.
3. **It returns a bound, not `r*`.** It decides a property at a fixed
   epsilon. A `safe` verdict gives a valid lower bound; a `falsified` verdict
   carries *no* information about the discrete problem, because the
   counterexample may be non-integral, non-monotone, or not one-hot.

It is also untimeable at this model scale: roughly 4.5 s of interpreter and
torch import per probe against a sub-second solve, so a wall clock measures
Python rather than verification.

*Retained evidence.* Its results are kept under `excluded_results/`. They
contain one genuinely interesting observation — on all 8 instances where both
had run, its lower bound was **exactly** equal to OMLT's proven optimum, so on
these instances the triple relaxation costs nothing. That is a finding about
the relaxation, not a robustness measurement, and it is why the numbers were
kept rather than deleted.

### MIPVerify.jl — excluded; retained only as a one-off validation record

Tjeng, Xiao & Tedrake's MILP verifier, the published reference this style of
encoding descends from. It is excluded as a *baseline* because it answers a
different problem: it exposes no facility for declaring inputs integral, and
it minimises the plain **unweighted** norm over raw coordinates rather than
the bucket-span-weighted metric the LGN side uses. Its feasible set is a
superset of ours and its objective is a different function on it.

*Retained use.* It did one valuable job and it is kept for exactly that: run
against OMLT in a deliberately matched regime (continuous inputs, unweighted
bit-space norm, same margin), the two agreed on the optimum to
**9.16 × 10⁻¹⁶** — machine precision, from two entirely independent stacks
(Julia/JuMP versus Python/Pyomo). That is the cross-validation of our MILP
encoding, and it is reported once in the methodology rather than as a row in
a results table.

### MACE — integrated, verified, and excluded when the scope narrowed

Karimi et al.'s SMT counterfactual search (AISTATS 2020) was fully integrated:
its 2021 dependency stack in an isolated Python 3.8 environment, its
thermometer-width mismatch homogenised in the export, and its objective
patched (two constants, in the two files that each express its metric) to
minimise our distance rather than its own. The integration *worked*: with the
patch, MACE's witness distance recomputed under `common/distance.py` agreed
exactly with OMLT's proven `r*` on shared instances.

It is excluded for three reasons, in decreasing order of importance:

1. **Scope.** The study was narrowed to exactly one ReLU method — the MILP
   homogeneous with the LGN MILP. A second solving paradigm on the ReLU side
   was dropped by decision, not by failure.
2. **Scale.** One Z3 bisection iteration takes ≈340 s on a *two*-hidden-unit
   network and does not finish in 480 s at 16 units — against 0.038 s for a
   proven-optimal MILP answer on the same instance. It could never have
   reached the reported rungs.
3. **The patch.** Homogenising its metric required editing a vendored tool's
   problem specification. Disclosed and validated, but a standing liability
   for a method contributing no reported number.

*Retained evidence:* `external/patches/mace-objective-metric.patch` and the
exact-agreement record above.

### The bound-propagation family generally

The same first objection applies to every incomplete or bound-propagation
verifier in the VNN-COMP lineage (CROWN, auto_LiRPA, DeepPoly, and the
interval/zonotope methods): they reason over convex relaxations of a
*continuous* input region. Robustness on a thermometer/one-hot encoded space
is a question about a finite, non-convex, integral set. These tools are not
weaker here — they are answering a different question, and the honest thing
is to say so rather than to report their numbers beside exact ones.
