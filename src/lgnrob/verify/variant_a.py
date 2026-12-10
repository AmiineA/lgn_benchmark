"""
Variant A -- "fixed categoricals, ordinal distance": weighted-L-infinity
attack distance over numeric features only (bucket-index distance, exactly
matching an LGN's thermometer bit-flip count under the SAME per-feature
weight, see robustness/tree_verifier.py's compute_feature_weights /
robustness/lgn_circuit.py's compute_feature_weights_lgn), categorical
features always held fixed. Restricted to adult/diabetes/wdbc -- see
robustness_trees.py's module docstring for why compas/breast_cancer's
"ordered" features don't support this metric at all.

The tree-side search (WeightedSMTRobustnessSearch) and LGN-side search
(LgnVariantASearch) are placed side by side in this one file because they
are mirror images of the same procedure; the only difference is the
feasibility oracle (a cached AddTree Verifier vs. a cached Z3 gate circuit).

Verdict semantics -- every attacked point ends in exactly ONE of two states:

  robust      -- the FIRST query probes the saturation budget
                 (saturation_delta: the budget at which every numeric
                 feature's full value range is reachable, i.e. the ENTIRE
                 Variant A perturbation space at once). A conclusive UNSAT
                 there is a PROOF that no adversarial example exists with
                 the categoricals pinned -- not a search truncation. One
                 solver query settles it.
  not robust  -- the saturation query is SAT, yielding a concrete
                 adversarial example; the remaining query budget
                 (num_steps - 1 queries) bisects downward to tighten the
                 certified bounds. `distance` is the minimal weighted
                 distance actually REALIZED by a witnessed adversarial
                 example (certified upper bound on the true minimum);
                 `lower` is the largest budget confirmed UNSAT (certified:
                 no flip at or below it).

There is no censored and no timed-out result state. Per-query safety
timeouts (per_query_timeout, default 60s -- orders of magnitude above
typical query cost) exist purely to stop a pathological query from hanging
the run: if one ever fires, the search RAISES RuntimeError instead of
recording a partial result, so a result set never contains a point that is
neither proven robust nor witnessed-flipped. max_time (default None =
uncapped) is an optional wall cap that can only truncate the post-verdict
refinement, never the verdict query itself.
"""

import time

import numpy as np
import torch
import z3
from veritas.smt import VerifierTimeout
import veritas

from lgnrob.verify.sampling import select_sample_indices
from lgnrob.verify.tree_verifier import (
    get_layout, compute_feature_weights, _numeric_feature_constraint, _cat_pin_constraint,
    build_verifier_cache, calibrate_addtree, validate_adversarial_example,
    bucket_move_cost, max_bucket_moves, extract_xs, DEFAULT_MAX_NODES,
)
from lgnrob.verify.lgn_circuit import (
    CachedLgnCircuit, lgn_layout, compute_feature_weights_lgn,
    numeric_domain_constraint, numeric_popcount, cat_pin_constraint, flip_constraint,
    validate_adversarial_example_lgn,
)
from lgnrob.verify.feature_importance import changed_feature_names, changed_feature_names_lgn


def saturation_delta(numeric_feats, weights):
    """
    The smallest budget at which every numeric feature's FULL value range is
    reachable -- probing here covers the entire Variant A perturbation space
    in one query, so a conclusive UNSAT is a proof of robustness. Since the
    weights are 1/span by construction, each feature's maximum cost is
    span * (1/span) = 1.0, making this 1.0 whenever any feature can move at
    all. Works for both tree NumericFeatures and LGN NumericBitSpecs (both
    carry .name/.values), so the two sides compute the identical value. The
    epsilon absorbs float rounding in span * (1/span).
    """
    costs = [(max(f.values) - min(f.values)) * weights[f.name] for f in numeric_feats]
    return (max(costs) if costs else 0.0) + 1e-6


_TIMEOUT_ERROR = (
    "safety per-query timeout ({timeout:.0f}s) fired during a Variant A {side} "
    "query at budget {delta:.4g} -- Variant A results must be conclusive "
    "(robust or not robust), so this run cannot continue. Raise "
    "--per-query-timeout if the model/machine is legitimately this slow."
)


# ---------------------------------------------------------------------------
# Tree side
# ---------------------------------------------------------------------------

class WeightedSMTRobustnessSearch:
    """
    Certifies one point as robust or not against a pre-built
    CachedTreeVerifier (see build_verifier_cache) -- see the module
    docstring for the verdict semantics. Query 1 probes saturation_delta;
    on SAT, up to num_steps - 1 further queries bisect [0, realized
    distance] to tighten the certified distance/lower bounds. Every query
    is conclusive: a solver timeout raises RuntimeError.

    Does NOT use veritas's RobustnessSearch driver or its AddTree.prune():
    the prune step reasons in unweighted units, but this search's budget is
    WEIGHTED -- pruning could wrongly discard buckets that are cheap under
    a small per-feature weight (and would also invalidate the saturation
    query's whole-space coverage).
    """

    def __init__(self, example, pred_class, cached_verifier, predict_fn,
                 numeric_features, cat_blocks, weights,
                 num_steps=10, max_time=None, per_query_timeout=60.0):
        self.example = list(example)
        self.pred_class = pred_class
        self.predict_fn = predict_fn  # independent class predictor, used only
                                       # for the post-hoc validation cross-check
        self.numeric_features = numeric_features
        self.cat_blocks = cat_blocks
        self.weights = weights  # keyed by feature NAME
        self.num_steps = num_steps
        self.max_time = max_time
        self.per_query_timeout = per_query_timeout
        self.cached_verifier = cached_verifier
        self.generated_examples = []
        self.n_queries = 0
        self.search_time_s = None
        # Categorical features are always fixed (never perturbed) -- see
        # module docstring. The pin constraints depend only on the sample,
        # never on the budget, so build them once here.
        self._cat_constraints = [
            _cat_pin_constraint(cached_verifier, block, self.example) for block in cat_blocks
        ]

    def _query(self, delta, timeout_s):
        """One conclusive feasibility query at budget delta: returns the
        validated adversarial example on SAT, None on UNSAT, and raises
        RuntimeError on a safety-timeout (never a third result state)."""
        constraints = [
            _numeric_feature_constraint(self.cached_verifier, feat, delta,
                                        self.weights[feat.name], self.example[feat.index])
            for feat in self.numeric_features
        ]
        constraints += self._cat_constraints
        try:
            res = self.cached_verifier.check(constraints, timeout_s)
        except VerifierTimeout:
            raise RuntimeError(_TIMEOUT_ERROR.format(
                timeout=timeout_s, side="tree", delta=delta)) from None
        self.n_queries += 1
        if str(res) != "SAT":
            return None
        xp = extract_xs(self.cached_verifier)
        validate_adversarial_example(
            xp, self.pred_class, self.predict_fn, self.numeric_features, self.cat_blocks,
            orig_example=np.asarray(self.example),
        )
        self.generated_examples.append(xp)
        return xp

    def search(self):
        """Returns {"robust", "distance", "lower"} -- see module docstring."""
        t_start = time.perf_counter()
        d_sat = saturation_delta(self.numeric_features, self.weights)

        # Verdict query: the whole perturbation space at once. Always runs
        # with the full safety timeout -- max_time only truncates refinement.
        xp = self._query(d_sat, self.per_query_timeout)
        if xp is None:
            self.search_time_s = time.perf_counter() - t_start
            return {"robust": True, "distance": None, "lower": float(d_sat)}

        upper = self._weighted_delta(xp)   # realized -> certified upper bound
        lower = 0.0
        while self.n_queries < self.num_steps:
            if upper - lower <= 1e-9 or (upper - lower) / upper < 1e-5:
                break
            if self.max_time is not None:
                remaining = self.max_time - (time.perf_counter() - t_start)
                if remaining < 0.01:
                    break  # wall cap: verdict already decided, stop refining
                step_timeout = min(self.per_query_timeout, remaining)
            else:
                step_timeout = self.per_query_timeout
            delta = 0.5 * (lower + upper)
            xp = self._query(delta, step_timeout)
            if xp is None:
                lower = delta
            else:
                # Realized distance <= delta (the budget constraint caps
                # every move), so upper strictly decreases.
                upper = min(upper, self._weighted_delta(xp))

        self.search_time_s = time.perf_counter() - t_start
        return {"robust": False, "distance": float(upper), "lower": float(lower)}

    def _weighted_delta(self, xp):
        costs = [0.0]
        for feat in self.numeric_features:
            target_bucket = int(round(xp[feat.index]))
            cost = bucket_move_cost(self.example[feat.index], target_bucket, feat)
            costs.append(cost * self.weights[feat.name])
        # Categorical blocks are always pinned, so they never contribute.
        return max(costs)


def _tree_query_constraints(cached_verifier, numeric_features, cat_blocks, weights, x_row, budget_t):
    constraints = [
        _numeric_feature_constraint(cached_verifier, feat, budget_t, weights[feat.name], x_row[feat.index])
        for feat in numeric_features
    ]
    constraints += [_cat_pin_constraint(cached_verifier, block, x_row) for block in cat_blocks]
    return constraints


def single_query_at_budget(cached_verifier, predict_fn, x_row, pred_class,
                            numeric_features, cat_blocks, weights, budget_t, timeout_s):
    """
    Timer 2 (audit query): a single, standalone, timed feasibility query at a
    caller-supplied fixed budget, reusing an already-built CachedTreeVerifier
    -- no search loop, no re-encoding. Used to compare different models' raw
    per-query cost ("auditability") at a shared budget, independent of each
    model's own search convergence.

    Returns a TRI-STATE result: ("sat", xp, elapsed_s) | ("unsat", None,
    elapsed_s) | ("timeout", None, elapsed_s). Unlike the robustness search
    itself, a timeout here is a legitimate DATA POINT (the audit measures
    per-query cost), so it is reported rather than raised.

    Constraints are pre-translated to raw z3 ASTs (CachedTreeVerifier.
    encode) BEFORE the timer starts, so elapsed_s measures solver work
    only -- the same boundary the LGN-side single_query functions have.
    """
    constraints = _tree_query_constraints(cached_verifier, numeric_features, cat_blocks, weights, x_row, budget_t)
    encs = cached_verifier.encode(constraints)
    if any(c is False for c in encs):
        return "unsat", None, 0.0
    t0 = time.perf_counter()
    try:
        res = cached_verifier.check(encs, timeout_s)
    except VerifierTimeout:
        return "timeout", None, time.perf_counter() - t0
    elapsed = time.perf_counter() - t0
    if str(res) != "SAT":
        return "unsat", None, elapsed
    xp = extract_xs(cached_verifier)
    validate_adversarial_example(xp, pred_class, predict_fn, numeric_features, cat_blocks,
                                  orig_example=np.asarray(x_row))
    return "sat", xp, elapsed


def attack_distance(cached_verifier, predict_fn, x_row, pred_class,
                     numeric_features, cat_blocks, weights,
                     num_steps=10, max_time=None, per_query_timeout=60.0):
    """
    Certifies a single point against a single, already-selected
    CachedTreeVerifier. x_row can be ANY valid point -- not necessarily a
    test-set row -- as long as it's in the same bucket/one-hot layout the
    model was trained on and pred_class is its model-predicted class.
    predict_fn(xp) -> int is the independent class predictor used by the
    automatic validation check. See compute_rob_inf for the test-set-driven
    convenience wrapper (binary).

    Returns {"robust", "distance", "lower", "n_examples", "n_queries",
    "search_time_s", "changed_features"} -- see the module docstring's
    verdict semantics. changed_features (see
    robustness/feature_importance.py): the numeric feature / categorical
    block NAMES that differ between x_row and the FINAL witnessed
    adversarial example (search.generated_examples[-1], which always
    equals the example certifying "distance" -- see WeightedSMTRobustnessSearch.
    search's invariant that upper strictly decreases on every SAT step), or
    None if robust (no counterfactual exists).
    """
    search = WeightedSMTRobustnessSearch(
        example=x_row, pred_class=pred_class, cached_verifier=cached_verifier,
        predict_fn=predict_fn, numeric_features=numeric_features, cat_blocks=cat_blocks,
        weights=weights, num_steps=num_steps, max_time=max_time,
        per_query_timeout=per_query_timeout,
    )
    verdict = search.search()
    changed_features = (
        None if verdict["robust"]
        else changed_feature_names(x_row, search.generated_examples[-1], numeric_features, cat_blocks)
    )
    return {
        **verdict,
        "n_examples": len(search.generated_examples),
        "n_queries": search.n_queries,
        "search_time_s": search.search_time_s,
        "changed_features": changed_features,
    }


def compute_rob_inf(dataset, clf, X_test_bucket, y_test,
                     n_samples=50, seed=0, sample_indices=None,
                     num_steps=10, max_time=None,
                     per_query_timeout=60.0, n_params=None,
                     max_nodes=DEFAULT_MAX_NODES, caches_out=None):
    """
    Certifies a set of test points as robust / not robust under the
    weighted-L-infinity metric (fixed categoricals, ordinal-only numeric
    distance) via WeightedSMTRobustnessSearch. Returns per-sample verdicts
    plus summary stats -- see the module docstring's verdict semantics.

    sample_indices: explicit list of row indices into X_test_bucket to
    attack (e.g. a paired cross-model sample, see robustness.sampling).
    Overrides n_samples/seed random subsampling. Any requested index that
    isn't correctly classified is skipped and reported in "skipped_incorrect".

    Attacked points additionally require the calibrated AddTree's own
    prediction to AGREE with clf.predict there: the Z3 search runs over the
    AddTree, not clf, and calibrate_addtree only guarantees >= 99.9%
    agreement -- attacking one of the rare disagreeing points would make the
    solver trivially SAT at the original point and report a spurious ~0
    attack distance that even the validation cross-check (also
    AddTree-based) cannot catch. The count of such excluded points is
    reported as "n_addtree_disagreements" (usually 0).

    caches_out: optional dict; if given, the built per-model search
    infrastructure (verifier_cache, predict_fn, preds, layout, weights) is
    stored into it so a caller can issue additional queries against the SAME
    encodings without rebuilding -- used by scripts/run_robustness_paired.py
    to run the shared-budget audit (robustness/audit.py) after the search
    pass. Never included in the returned (JSON-serializable) summary.
    """
    if n_params is not None and n_params > max_nodes:
        return {
            "skipped": True,
            "reason": (
                f"AddTree too large for Z3 encoding (n_params={n_params} > "
                f"max_nodes={max_nodes}); a single query took ~94s on a "
                f"similarly-sized model in testing"
            ),
            "n_samples": 0, "n_correct": None, "n_total": int(len(y_test)),
            "rob_inf_mean": None, "rob_inf_std": None, "per_sample": [],
        }

    numeric_features, cat_blocks = get_layout(dataset, seed=seed)
    weights = compute_feature_weights(numeric_features)

    at = veritas.get_addtree(clf)
    calibrate_addtree(clf, at, X_test_bucket)

    preds = clf.predict(X_test_bucket)
    # Only attack points where the AddTree surrogate agrees with clf.predict
    # -- see docstring on n_addtree_disagreements.
    at_preds = (at.eval(np.asarray(X_test_bucket, dtype=np.float64)).ravel() > 0).astype(int)
    n_addtree_disagreements = int((at_preds != preds).sum())
    correct_idx = np.where((preds == y_test) & (at_preds == preds))[0]
    chosen, skipped_incorrect = select_sample_indices(correct_idx, n_samples, seed, sample_indices)

    # Built once per (model, flip-direction) and shared across every sample.
    verifier_cache = build_verifier_cache(at, X_test_bucket.shape[1], base_timeout=per_query_timeout)
    predict_fn = lambda xp: int(at.eval(xp.reshape(1, -1))[0, 0] > 0)

    if caches_out is not None:
        caches_out.update(
            verifier_cache=verifier_cache, predict_fn=predict_fn, preds=preds,
            numeric_features=numeric_features, cat_blocks=cat_blocks, weights=weights,
        )

    per_sample = []
    for i in chosen:
        pred_i = int(preds[i])
        res = attack_distance(
            verifier_cache[pred_i], predict_fn, X_test_bucket[i], pred_i,
            numeric_features, cat_blocks, weights,
            num_steps=num_steps, max_time=max_time,
            per_query_timeout=per_query_timeout,
        )
        res["test_index"] = int(i)
        per_sample.append(res)

    summary = _summarize_variant_a(per_sample, y_test, correct_idx, skipped_incorrect)
    summary["n_addtree_disagreements"] = n_addtree_disagreements
    return summary


def _summarize_variant_a(per_sample, y_test, correct_idx, skipped_incorrect):
    distances = np.array([r["distance"] for r in per_sample if not r["robust"]])
    search_times = np.array([r["search_time_s"] for r in per_sample])
    n_robust = sum(1 for r in per_sample if r["robust"])
    return {
        "n_samples": len(per_sample),
        "n_correct": int(len(correct_idx)),
        "n_total": int(len(y_test)),
        # Mean/std of the certified minimal witnessed distances, over the
        # NOT-robust (flipped) points only -- robust points have no finite
        # distance to average; report their count/fraction instead.
        "rob_inf_mean": float(distances.mean()) if len(distances) else None,
        "rob_inf_std": float(distances.std()) if len(distances) else None,
        "n_robust": n_robust,
        "n_flipped": len(per_sample) - n_robust,
        "robust_fraction": (n_robust / len(per_sample)) if per_sample else None,
        "search_time_mean_s": float(search_times.mean()) if len(search_times) else None,
        "skipped_incorrect": skipped_incorrect,
        "per_sample": per_sample,
    }


# ---------------------------------------------------------------------------
# LGN side
# ---------------------------------------------------------------------------

def numeric_budget_constraint(circuit, feat, orig_popcount, weight, budget_t):
    """Bounds |popcount(xp) - popcount(x)| <= max_bucket_moves(budget_t,
    weight) -- the SAME integer bound robustness.tree_verifier.
    reachable_buckets enumerates against (equal quantities for thermometer
    encoding: popcount == bucket index), computed by the same shared helper
    so the tree and LGN oracles admit exactly the same move set at every
    budget."""
    xp_popcount = numeric_popcount(circuit, feat)
    if weight <= 0:
        return xp_popcount == orig_popcount
    m = max_bucket_moves(budget_t, weight)
    return z3.And(xp_popcount - orig_popcount <= m,
                  orig_popcount - xp_popcount <= m)


def _orig_popcount(example, feat):
    return int(round(float(np.sum(example[feat.start:feat.start + feat.width]))))


def _weighted_delta_a(example, xp, numeric_specs, weights):
    """Weighted L-infinity distance actually realized by a found xp -- the
    max over numeric features of |bucket_move| * w_j."""
    costs = [0.0]
    for feat in numeric_specs:
        orig_pc = _orig_popcount(example, feat)
        xp_pc = int(round(float(np.sum(xp[feat.start:feat.start + feat.width]))))
        costs.append(abs(xp_pc - orig_pc) * weights[feat.name])
    return max(costs)


class LgnVariantASearch:
    """
    LGN counterpart to WeightedSMTRobustnessSearch, mirroring it
    step-for-step against a plain-z3 CachedLgnCircuit -- same verdict
    semantics (saturation query first, then downward refinement; timeouts
    raise), see the module docstring.
    """

    def __init__(self, circuit, model, in_dim, example_bits, pred_class, other_class,
                 numeric_specs, cat_specs, weights,
                 num_steps=10, max_time=None, per_query_timeout=60.0):
        self.circuit = circuit
        self.model = model
        self.in_dim = in_dim
        self.example = np.asarray(example_bits, dtype=np.float64)
        self.pred_class = pred_class
        self.other_class = other_class
        self.numeric_specs = numeric_specs
        self.cat_specs = cat_specs
        self.weights = weights
        self.num_steps = num_steps
        self.max_time = max_time
        self.per_query_timeout = per_query_timeout
        self.generated_examples = []
        self.n_queries = 0
        self.search_time_s = None
        # Budget-independent pieces, built once per attacked point:
        # original popcounts, categorical pins, the flip constraint, and
        # (fallback only) numeric domain constraints for a circuit built
        # without numeric_specs (they are asserted permanently in
        # CachedLgnCircuit.__init__ otherwise).
        self._orig_pcs = {feat.name: _orig_popcount(self.example, feat)
                          for feat in numeric_specs}
        self._static_constraints = []
        for feat in numeric_specs:
            if not circuit.numeric_domain_already_asserted(feat.name):
                self._static_constraints.append(numeric_domain_constraint(circuit, feat))
        self._static_constraints += [
            cat_pin_constraint(circuit, block, self.example) for block in cat_specs
        ]
        self._static_constraints.append(flip_constraint(circuit, pred_class, other_class))

    def _query(self, delta, timeout_s):
        """Mirror of WeightedSMTRobustnessSearch._query: xp on SAT, None on
        UNSAT, RuntimeError on a safety-timeout."""
        cs = [
            numeric_budget_constraint(self.circuit, feat, self._orig_pcs[feat.name],
                                       self.weights[feat.name], delta)
            for feat in self.numeric_specs
        ]
        cs += self._static_constraints
        res = self.circuit.check(cs, timeout_s)
        if res == z3.unknown:
            raise RuntimeError(_TIMEOUT_ERROR.format(
                timeout=timeout_s, side="LGN", delta=delta))
        self.n_queries += 1
        if res != z3.sat:
            return None
        m = self.circuit.model()
        xp = np.array([
            1.0 if z3.is_true(m.eval(self.circuit.xvar(i), model_completion=True)) else 0.0
            for i in range(self.in_dim)
        ])
        validate_adversarial_example_lgn(
            xp, self.pred_class, self.model, self.in_dim,
            self.numeric_specs, self.cat_specs, orig_example=self.example,
        )
        self.generated_examples.append(xp)
        return xp

    def search(self):
        """Returns {"robust", "distance", "lower"} -- identical driver to
        WeightedSMTRobustnessSearch.search."""
        t_start = time.perf_counter()
        d_sat = saturation_delta(self.numeric_specs, self.weights)

        xp = self._query(d_sat, self.per_query_timeout)
        if xp is None:
            self.search_time_s = time.perf_counter() - t_start
            return {"robust": True, "distance": None, "lower": float(d_sat)}

        upper = _weighted_delta_a(self.example, xp, self.numeric_specs, self.weights)
        lower = 0.0
        while self.n_queries < self.num_steps:
            if upper - lower <= 1e-9 or (upper - lower) / upper < 1e-5:
                break
            if self.max_time is not None:
                remaining = self.max_time - (time.perf_counter() - t_start)
                if remaining < 0.01:
                    break
                step_timeout = min(self.per_query_timeout, remaining)
            else:
                step_timeout = self.per_query_timeout
            delta = 0.5 * (lower + upper)
            xp = self._query(delta, step_timeout)
            if xp is None:
                lower = delta
            else:
                upper = min(upper, _weighted_delta_a(self.example, xp,
                                                     self.numeric_specs, self.weights))

        self.search_time_s = time.perf_counter() - t_start
        return {"robust": False, "distance": float(upper), "lower": float(lower)}


def single_query_at_budget_lgn(circuit, model, in_dim, example_bits, pred_class, other_class,
                                numeric_specs, cat_specs, weights, budget_t, timeout_s):
    """
    Timer 2 (audit query): one timed query at a caller-supplied fixed
    budget, reusing an already-built CachedLgnCircuit. Tri-state -- like
    single_query_at_budget, a timeout here is a legitimate audit data
    point, reported rather than raised.

    Returns ("sat", xp, elapsed_s) | ("unsat", None, elapsed_s) |
    ("timeout", None, elapsed_s).
    """
    example = np.asarray(example_bits, dtype=np.float64)
    cs = []
    for feat in numeric_specs:
        if not circuit.numeric_domain_already_asserted(feat.name):
            cs.append(numeric_domain_constraint(circuit, feat))
        orig_pc = _orig_popcount(example, feat)
        w = weights[feat.name]
        cs.append(numeric_budget_constraint(circuit, feat, orig_pc, w, budget_t))
    for block in cat_specs:
        cs.append(cat_pin_constraint(circuit, block, example))
    cs.append(flip_constraint(circuit, pred_class, other_class))

    t0 = time.perf_counter()
    res = circuit.check(cs, timeout_s)
    elapsed = time.perf_counter() - t0
    if res == z3.unknown:
        return "timeout", None, elapsed
    if res != z3.sat:
        return "unsat", None, elapsed
    m = circuit.model()
    xp = np.array([
        1.0 if z3.is_true(m.eval(circuit.xvar(i), model_completion=True)) else 0.0
        for i in range(in_dim)
    ])
    validate_adversarial_example_lgn(xp, pred_class, model, in_dim, numeric_specs, cat_specs,
                                      orig_example=example)
    return "sat", xp, elapsed


def attack_distance_lgn(circuit, model, in_dim, example_bits, pred_class, other_class,
                         numeric_specs, cat_specs, weights,
                         num_steps=10, max_time=None, per_query_timeout=60.0):
    """Single-point Variant A entry, mirroring attack_distance's returned
    dict shape ({"robust", "distance", "lower", ..., "changed_features"},
    see module docstring / attack_distance's docstring)."""
    search = LgnVariantASearch(
        circuit, model, in_dim, example_bits, pred_class, other_class,
        numeric_specs, cat_specs, weights,
        num_steps=num_steps, max_time=max_time, per_query_timeout=per_query_timeout,
    )
    verdict = search.search()
    changed_features = (
        None if verdict["robust"]
        else changed_feature_names_lgn(search.example, search.generated_examples[-1],
                                        numeric_specs, cat_specs)
    )
    return {
        **verdict,
        "n_examples": len(search.generated_examples),
        "n_queries": search.n_queries,
        "search_time_s": search.search_time_s,
        "changed_features": changed_features,
    }


def compute_rob_inf_lgn(dataset, model, meta, X_test_bits, y_test,
                         n_samples=50, seed=0, sample_indices=None,
                         num_steps=10, max_time=None,
                         per_query_timeout=60.0, encoding_size=10, caches_out=None):
    """
    LGN counterpart to compute_rob_inf. Requires a THERMOMETER-encoded
    checkpoint -- Hamming distance == bucket distance only holds for
    thermometer, not one-hot, numeric encoding.

    Takes an already-loaded (model, meta) pair (see
    lgn_benchmark.models.lgn.load_lgn_checkpoint) rather than a checkpoint
    path, so callers that already loaded the checkpoint to inspect its meta
    (e.g. to decide numeric_encoding/seed/encoding_size, see
    robustness_lgn.py) don't reload it a second time here.

    caches_out: optional dict receiving the built circuit/preds/layout/
    weights for follow-up queries against the same encoding -- same audit
    rationale as compute_rob_inf's caches_out.
    """
    numeric_encoding = meta["numeric_encoding"]
    if numeric_encoding != "thermometer":
        raise ValueError(
            f"Variant A (fixed categoricals, ordinal distance) requires a "
            f"THERMOMETER-encoded checkpoint -- Hamming distance == bucket "
            f"distance only holds for thermometer encoding, not one-hot. "
            f"Got numeric_encoding={numeric_encoding!r} in checkpoint meta."
        )
    in_dim = meta["in_dim"]

    numeric_specs, cat_specs = lgn_layout(
        dataset, numeric_encoding=numeric_encoding, seed=seed, encoding_size=encoding_size,
    )
    weights = compute_feature_weights_lgn(numeric_specs)

    X_test_bits = np.asarray(X_test_bits, dtype=np.float64)
    with torch.no_grad():
        X_t = torch.tensor(X_test_bits, dtype=torch.float32).round()
        preds = model(X_t).argmax(-1).numpy()
    correct_idx = np.where(preds == y_test)[0]
    chosen, skipped_incorrect = select_sample_indices(correct_idx, n_samples, seed, sample_indices)

    circuit = CachedLgnCircuit(model, in_dim, base_timeout_s=per_query_timeout, numeric_specs=numeric_specs)

    if caches_out is not None:
        caches_out.update(
            circuit=circuit, preds=preds, numeric_specs=numeric_specs,
            cat_specs=cat_specs, weights=weights, in_dim=in_dim,
        )

    per_sample = []
    for i in chosen:
        pred_i = int(preds[i])
        other = 1 - pred_i  # binary datasets only (adult/diabetes/wdbc)
        res = attack_distance_lgn(
            circuit, model, in_dim, X_test_bits[i], pred_i, other,
            numeric_specs, cat_specs, weights,
            num_steps=num_steps, max_time=max_time,
            per_query_timeout=per_query_timeout,
        )
        res["test_index"] = int(i)
        per_sample.append(res)

    return _summarize_variant_a(per_sample, y_test, correct_idx, skipped_incorrect)
