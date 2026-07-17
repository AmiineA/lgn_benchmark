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
are mirror images of the same binary search over a weighted budget `t`; the
only difference is the feasibility oracle (a cached AddTree Verifier vs. a
cached Z3 gate circuit).

Soundness of the reported distance (both sides): a solver timeout at budget
`delta` is treated OPTIMISTICALLY during the search itself (as "a flip may
still exist here", so the bisection keeps narrowing toward smaller budgets
rather than giving up) -- this is a reasonable SEARCH heuristic, but it means
the raw bisection midpoint is not a sound upper bound on its own: a timeout
with no witnessed example provides zero evidence a flip actually exists at
that budget. Each search therefore reports TWO numbers:
  upper_optimistic -- the raw bisection result (kept for continuity).
  upper_sound      -- the minimum weighted distance actually REALIZED by a
                       concrete witnessed adversarial example, or None if
                       the search never found one (the point is "censored":
                       its true robustness could be anywhere >= start_delta,
                       we only know it hasn't been broken within budget).
compute_rob_inf/compute_rob_inf_lgn's headline rob_inf_mean/std are computed
over upper_sound (witnessed samples only) -- the only value that is
actually a certified attack distance. rob_inf_mean_optimistic/std_optimistic
are kept as a secondary, clearly-labeled statistic. Per-sample
"timeout_contaminated" (aggregated as n_timeout_contaminated) flags a
witnessed sample whose OWN upper_optimistic may still have been pulled
below its upper_sound by an unwitnessed timeout step elsewhere in its
search -- upper_sound itself is unaffected (it never depends on
upper_optimistic), but upper_optimistic/std_optimistic should not be read
as certified for those samples.
"""

import time

import numpy as np
import torch
import z3
from veritas.smt import VerifierTimeout
from veritas.robustness import RobustnessSearch
import veritas

from lgn_benchmark.robustness.sampling import select_sample_indices
from lgn_benchmark.robustness.tree_verifier import (
    get_layout, compute_feature_weights, _numeric_feature_constraint, _cat_pin_constraint,
    build_verifier_cache, calibrate_addtree, validate_adversarial_example,
    bucket_move_cost, DEFAULT_MAX_NODES,
)
from lgn_benchmark.robustness.lgn_circuit import (
    CachedLgnCircuit, lgn_layout, compute_feature_weights_lgn,
    numeric_domain_constraint, numeric_popcount, cat_pin_constraint, flip_constraint,
    validate_adversarial_example_lgn,
)


# ---------------------------------------------------------------------------
# Tree side
# ---------------------------------------------------------------------------

class WeightedSMTRobustnessSearch(RobustnessSearch):
    """
    Binary-searches a weighted L-infinity budget `t` at which an adversarial
    flip becomes reachable. Reuses RobustnessSearch's binary-search-over-delta
    driver (search(), unmodified) -- only the per-step feasibility oracle
    (get_max_output_difference) and the example-distance calculation
    (_calc_example_delta) are specialized to respect ordinal ("fixed
    categoricals, bucket-index distance") semantics. See module docstring
    for how the search's own optimistic bisection result (upper_optimistic)
    differs from the sound reported distance (upper_sound), computed
    AFTER search() returns from self.generated_examples.

    Takes a pre-built CachedTreeVerifier (see build_verifier_cache) instead
    of encoding its own.

    Deliberately does NOT call the parent's automatic AddTree.prune(): that
    prune step reasons in unweighted units, but our search budget `t` is
    WEIGHTED -- pruning with the unweighted start_delta could wrongly discard
    buckets that are actually cheap under a small per-feature weight.
    """

    def __init__(self, example, pred_class, cached_verifier, predict_fn,
                 numeric_features, cat_blocks, weights,
                 start_delta, num_steps=10, max_time=5.0, guard=0.0,
                 search_guard=1e-4, silent=True):
        self.example = list(example)
        self.pred_class = pred_class
        self.predict_fn = predict_fn  # independent class predictor, used only
                                       # for the post-hoc validation cross-check below
        self.numeric_features = numeric_features
        self.cat_blocks = cat_blocks
        self.weights = weights  # keyed by feature NAME
        self.start_delta = start_delta + guard
        self.num_steps = num_steps
        self.guard = guard
        self.max_time = max_time
        self.stop_condition = RobustnessSearch.NO_STOP_COND
        self.search_guard = search_guard
        self.silent = silent
        self.generated_examples = []
        self.delta_log = []
        self.total_time = None
        self.total_time_p = None
        self.n_timeouts = 0
        self.cached_verifier = cached_verifier

    def _feature_constraint(self, feat, budget_t):
        current = self.example[feat.index]
        w = self.weights[feat.name]
        return _numeric_feature_constraint(self.cached_verifier, feat, budget_t, w, current)

    def _cat_constraint(self, block, budget_t):
        # Categorical features are always fixed (never perturbed) -- see
        # module docstring. Always pin to the original one-hot assignment.
        return _cat_pin_constraint(self.cached_verifier, block, self.example)

    def get_max_output_difference(self, delta, max_time):
        constraints = [self._feature_constraint(feat, delta) for feat in self.numeric_features]
        constraints += [self._cat_constraint(block, delta) for block in self.cat_blocks]
        try:
            res = self.cached_verifier.check(constraints, max_time)
        except VerifierTimeout:
            self.n_timeouts += 1
            return 1.0, []  # unknown within budget -> treat as "may exist" (search heuristic only)
        if str(res) == "SAT":
            m = self.cached_verifier.model()
            xs = m["xs"]
            xp = np.array([xs[i] for i in range(self.cached_verifier.n_features)])
            validate_adversarial_example(
                xp, self.pred_class, self.predict_fn, self.numeric_features, self.cat_blocks,
                orig_example=np.asarray(self.example),
            )
            return 1.0, [xp]
        return -1.0, []

    def _calc_example_delta(self, generated_example):
        return self._weighted_delta(generated_example)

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
    elapsed_s) | ("timeout", None, elapsed_s) -- collapsing "timeout" into
    "not sat" (as an older version of this function did) would make an
    LGN/tree audit comparison silently compare a completed solve against a
    truncated one as if they were the same kind of event.
    """
    constraints = _tree_query_constraints(cached_verifier, numeric_features, cat_blocks, weights, x_row, budget_t)
    t0 = time.time()
    try:
        res = cached_verifier.check(constraints, timeout_s)
    except VerifierTimeout:
        return "timeout", None, time.time() - t0
    elapsed = time.time() - t0
    if str(res) != "SAT":
        return "unsat", None, elapsed
    m = cached_verifier.model()
    xs = m["xs"]
    xp = np.array([xs[i] for i in range(cached_verifier.n_features)])
    validate_adversarial_example(xp, pred_class, predict_fn, numeric_features, cat_blocks,
                                  orig_example=np.asarray(x_row))
    return "sat", xp, elapsed


def attack_distance(cached_verifier, predict_fn, x_row, pred_class,
                     numeric_features, cat_blocks, weights,
                     start_delta=1.0, max_time=5.0, num_steps=10):
    """
    Attacks a single point against a single, already-selected CachedTreeVerifier.
    x_row can be ANY valid point -- not necessarily a test-set row -- as long
    as it's in the same bucket/one-hot layout the model was trained on and
    pred_class is its model-predicted class. predict_fn(xp) -> int is the
    independent class predictor used by the automatic validation check.
    See compute_rob_inf for the test-set-driven convenience wrapper (binary).
    """
    search = WeightedSMTRobustnessSearch(
        example=x_row, pred_class=pred_class, cached_verifier=cached_verifier,
        predict_fn=predict_fn, numeric_features=numeric_features, cat_blocks=cat_blocks,
        weights=weights, start_delta=start_delta, num_steps=num_steps, max_time=max_time,
        silent=True,
    )
    upper_optimistic, lower, upper_from_parent = search.search()
    witnessed = len(search.generated_examples) > 0
    upper_sound = (
        float(min(search._weighted_delta(xp) for xp in search.generated_examples))
        if witnessed else None
    )
    return {
        "lower": float(lower),
        "upper_optimistic": float(upper_optimistic),
        "upper_sound": upper_sound,
        "gap": float(upper_optimistic - lower),
        "n_examples": len(search.generated_examples),
        "witnessed": witnessed,
        # censored: the search never confirmed a flip within [0, start_delta]
        # -- upper_sound is None, and the true minimal distance could be
        # anywhere >= start_delta (a lower bound only, not a measured value).
        "censored": not witnessed,
        # timeout_contaminated: this sample IS witnessed (upper_sound is a
        # real certified distance, unaffected by timeouts), but at least one
        # z3.unknown/VerifierTimeout also occurred somewhere in its search --
        # upper_optimistic for this sample may have been pulled below
        # upper_sound by an unwitnessed timeout step (see module docstring),
        # so it should not be treated as certified even though the sample as
        # a whole is witnessed.
        "timeout_contaminated": witnessed and search.n_timeouts > 0,
        "n_timeouts": search.n_timeouts,
        "search_time_s": search.total_time,
    }


def compute_rob_inf(dataset, clf, X_test_bucket, y_test,
                     n_samples=50, seed=0, sample_indices=None,
                     start_delta=1.5, max_time=5.0,
                     num_steps=10, n_params=None, max_nodes=DEFAULT_MAX_NODES):
    """
    Computes the weighted-L-infinity attack distance (fixed categoricals,
    ordinal-only numeric distance) for a set of test points via
    WeightedSMTRobustnessSearch. Returns per-sample distances plus summary
    stats -- see module docstring for upper_sound vs. upper_optimistic.

    sample_indices: explicit list of row indices into X_test_bucket to
    attack (e.g. a paired cross-model sample, see robustness.sampling).
    Overrides n_samples/seed random subsampling. Any requested index that
    isn't correctly classified is skipped and reported in "skipped_incorrect".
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
    correct_idx = np.where(preds == y_test)[0]
    chosen, skipped_incorrect = select_sample_indices(correct_idx, n_samples, seed, sample_indices)

    # Built once per (model, flip-direction) and shared across every sample.
    verifier_cache = build_verifier_cache(at, X_test_bucket.shape[1], base_timeout=max_time)
    predict_fn = lambda xp: int(at.eval(xp.reshape(1, -1))[0, 0] > 0)

    per_sample = []
    for i in chosen:
        pred_i = int(preds[i])
        res = attack_distance(
            verifier_cache[pred_i], predict_fn, X_test_bucket[i], pred_i,
            numeric_features, cat_blocks, weights,
            start_delta=start_delta, max_time=max_time, num_steps=num_steps,
        )
        res["test_index"] = int(i)
        per_sample.append(res)

    return _summarize_variant_a(per_sample, y_test, correct_idx, skipped_incorrect)


def _summarize_variant_a(per_sample, y_test, correct_idx, skipped_incorrect):
    sound = np.array([r["upper_sound"] for r in per_sample if r["upper_sound"] is not None])
    optimistic = np.array([r["upper_optimistic"] for r in per_sample])
    gaps = np.array([r["gap"] for r in per_sample])
    search_times = np.array([r["search_time_s"] for r in per_sample])
    n_witnessed = sum(1 for r in per_sample if r["witnessed"])
    n_censored = sum(1 for r in per_sample if r["censored"])
    n_timeout_contaminated = sum(1 for r in per_sample if r["timeout_contaminated"])
    return {
        "n_samples": len(per_sample),
        "n_correct": int(len(correct_idx)),
        "n_total": int(len(y_test)),
        "rob_inf_mean": float(sound.mean()) if len(sound) else None,
        "rob_inf_std": float(sound.std()) if len(sound) else None,
        "rob_inf_mean_optimistic": float(optimistic.mean()) if len(optimistic) else None,
        "rob_inf_std_optimistic": float(optimistic.std()) if len(optimistic) else None,
        "max_gap": float(gaps.max()) if len(gaps) else None,
        "n_witnessed": n_witnessed,
        "n_censored": n_censored,
        # n_unwitnessed is exactly n_censored (every non-witnessed sample IS
        # censored, and vice versa, see attack_distance/attack_distance_lgn)
        # -- reported under both names since item 1.1 asks for
        # n_unwitnessed specifically alongside n_timeout_contaminated.
        "n_unwitnessed": len(per_sample) - n_witnessed,
        "n_timeout_contaminated": n_timeout_contaminated,
        "n_timeouts_total": sum(r["n_timeouts"] for r in per_sample),
        "search_time_mean_s": float(search_times.mean()) if len(search_times) else None,
        "skipped_incorrect": skipped_incorrect,
        "per_sample": per_sample,
    }


# ---------------------------------------------------------------------------
# LGN side
# ---------------------------------------------------------------------------

def numeric_budget_constraint(circuit, feat, orig_popcount, weight, budget_t):
    """Bounds |popcount(xp) - popcount(x)| <= budget_t / weight -- same
    two-inequality shape as robustness.tree_verifier.reachable_buckets, just
    phrased over popcounts instead of bucket indices (equal quantities for
    thermometer encoding)."""
    xp_popcount = numeric_popcount(circuit, feat)
    if weight <= 0:
        return xp_popcount == orig_popcount
    allowed = budget_t / weight
    return z3.And(xp_popcount - orig_popcount <= allowed,
                  orig_popcount - xp_popcount <= allowed)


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
    Binary search over a weighted thermometer bit-flip budget `t`, mirroring
    WeightedSMTRobustnessSearch step-for-step -- reimplemented directly
    against plain z3 rather than inheriting veritas's RobustnessSearch,
    since LGN doesn't go through veritas at all. See module docstring for
    upper_sound vs. upper_optimistic.
    """

    def __init__(self, circuit, model, in_dim, example_bits, pred_class, other_class,
                 numeric_specs, cat_specs, weights,
                 start_delta=1.5, num_steps=10, max_time=5.0, guard=0.0):
        self.circuit = circuit
        self.model = model
        self.in_dim = in_dim
        self.example = np.asarray(example_bits, dtype=np.float64)
        self.pred_class = pred_class
        self.other_class = other_class
        self.numeric_specs = numeric_specs
        self.cat_specs = cat_specs
        self.weights = weights
        self.start_delta = start_delta + guard
        self.num_steps = num_steps
        self.guard = guard
        self.max_time = max_time
        self.generated_examples = []
        self.n_timeouts = 0
        self.search_time_s = None

    def _constraints_at(self, budget_t):
        cs = []
        for feat in self.numeric_specs:
            # numeric_domain_constraint is asserted PERMANENTLY once in
            # CachedLgnCircuit.__init__ when built with numeric_specs (see
            # item 2.1 / that class's docstring), since it depends only on
            # the layout, never on budget_t -- only re-added here as a
            # fallback for a circuit that wasn't given numeric_specs.
            if not self.circuit.numeric_domain_already_asserted(feat.name):
                cs.append(numeric_domain_constraint(self.circuit, feat))
            orig_pc = _orig_popcount(self.example, feat)
            w = self.weights[feat.name]
            cs.append(numeric_budget_constraint(self.circuit, feat, orig_pc, w, budget_t))
        for block in self.cat_specs:
            cs.append(cat_pin_constraint(self.circuit, block, self.example))
        cs.append(flip_constraint(self.circuit, self.pred_class, self.other_class))
        return cs

    def _extract_xp(self, m):
        return np.array([
            1.0 if z3.is_true(m.eval(self.circuit.xvar(i), model_completion=True)) else 0.0
            for i in range(self.in_dim)
        ])

    def get_max_output_difference(self, budget_t, timeout_s):
        cs = self._constraints_at(budget_t)
        res = self.circuit.check(cs, timeout_s)
        if res == z3.unknown:
            self.n_timeouts += 1
            return 1.0, []
        if res == z3.sat:
            xp = self._extract_xp(self.circuit.model())
            validate_adversarial_example_lgn(
                xp, self.pred_class, self.model, self.in_dim,
                self.numeric_specs, self.cat_specs, orig_example=self.example,
            )
            return 1.0, [xp]
        return -1.0, []

    def search(self):
        t_start = time.time()
        upper = self.start_delta
        lower = 0.0
        delta = self.start_delta
        for i in range(self.num_steps):
            elapsed = time.time() - t_start
            remaining_steps = self.num_steps - i
            step_time = (self.max_time - elapsed) / remaining_steps
            # Below ~10ms there's no meaningful time left to run a bounded
            # query (and z3 treats a 0ms timeout as UNBOUNDED, not
            # "return immediately" -- see CachedLgnCircuit.check), so stop
            # rather than issue a query that can't be trusted to respect
            # the remaining budget.
            if step_time < 0.01:
                break
            max_output_diff, generated = self.get_max_output_difference(delta, step_time)
            best_example_delta = delta
            for xp in generated:
                xp_delta = _weighted_delta_a(self.example, xp, self.numeric_specs, self.weights) + self.guard
                best_example_delta = min(best_example_delta, xp_delta)
                self.generated_examples.append(xp)
            if max_output_diff >= 0.0:
                upper = min(delta, best_example_delta)
                delta = upper - 0.5 * (upper - lower)
                if abs(delta) < 1e-9:
                    break
            else:
                if upper <= 0.0 or (upper - lower) / upper < 1e-5:
                    break
                lower = delta
                delta = lower + 0.5 * (upper - lower)
        self.search_time_s = time.time() - t_start
        return delta, lower, upper


def single_query_at_budget_lgn(circuit, model, in_dim, example_bits, pred_class, other_class,
                                numeric_specs, cat_specs, weights, budget_t, timeout_s):
    """
    Timer 2 (audit query): one timed query at a caller-supplied fixed
    budget, reusing an already-built CachedLgnCircuit -- calls circuit.check
    directly (NOT through a search object's optimistic get_max_output_difference,
    whose z3.unknown -> "may exist" convention is a SEARCH heuristic, not a
    query-result semantics -- reusing it here would report an inconclusive
    timeout as a completed SAT, corrupting the audit's tree-vs-LGN
    comparison, see module docstring's tri-state note on single_query_at_budget).

    Returns ("sat", xp, elapsed_s) | ("unsat", None, elapsed_s) |
    ("timeout", None, elapsed_s).
    """
    example = np.asarray(example_bits, dtype=np.float64)
    cs = []
    for feat in numeric_specs:
        # numeric_domain_constraint is asserted PERMANENTLY once in
        # CachedLgnCircuit.__init__ when built with numeric_specs (see item
        # 2.1) -- only re-added here as a fallback otherwise.
        if not circuit.numeric_domain_already_asserted(feat.name):
            cs.append(numeric_domain_constraint(circuit, feat))
        orig_pc = _orig_popcount(example, feat)
        w = weights[feat.name]
        cs.append(numeric_budget_constraint(circuit, feat, orig_pc, w, budget_t))
    for block in cat_specs:
        cs.append(cat_pin_constraint(circuit, block, example))
    cs.append(flip_constraint(circuit, pred_class, other_class))

    t0 = time.time()
    res = circuit.check(cs, timeout_s)
    elapsed = time.time() - t0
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
                         start_delta=1.5, max_time=5.0, num_steps=10):
    """Single-point Variant A entry, mirroring attack_distance's returned-dict
    shape (upper_sound/upper_optimistic/censored, see module docstring)."""
    search = LgnVariantASearch(
        circuit, model, in_dim, example_bits, pred_class, other_class,
        numeric_specs, cat_specs, weights,
        start_delta=start_delta, num_steps=num_steps, max_time=max_time,
    )
    upper_optimistic, lower, _ = search.search()
    witnessed = len(search.generated_examples) > 0
    upper_sound = (
        float(min(_weighted_delta_a(search.example, xp, numeric_specs, weights)
                   for xp in search.generated_examples))
        if witnessed else None
    )
    return {
        "lower": float(lower),
        "upper_optimistic": float(upper_optimistic),
        "upper_sound": upper_sound,
        "gap": float(upper_optimistic - lower),
        "n_examples": len(search.generated_examples),
        "witnessed": witnessed,
        "censored": not witnessed,
        "timeout_contaminated": witnessed and search.n_timeouts > 0,
        "n_timeouts": search.n_timeouts,
        "search_time_s": search.search_time_s,
    }


def compute_rob_inf_lgn(dataset, model, meta, X_test_bits, y_test,
                         n_samples=50, seed=0, sample_indices=None,
                         start_delta=1.5, max_time=5.0, num_steps=10,
                         encoding_size=10):
    """
    LGN counterpart to compute_rob_inf. Requires a THERMOMETER-encoded
    checkpoint -- Hamming distance == bucket distance only holds for
    thermometer, not one-hot, numeric encoding.

    Takes an already-loaded (model, meta) pair (see
    lgn_benchmark.models.lgn.load_lgn_checkpoint) rather than a checkpoint
    path, so callers that already loaded the checkpoint to inspect its meta
    (e.g. to decide numeric_encoding/seed/encoding_size, see
    robustness_lgn.py) don't reload it a second time here.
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

    circuit = CachedLgnCircuit(model, in_dim, base_timeout_s=max_time, numeric_specs=numeric_specs)

    per_sample = []
    for i in chosen:
        pred_i = int(preds[i])
        other = 1 - pred_i  # binary datasets only (adult/diabetes/wdbc)
        res = attack_distance_lgn(
            circuit, model, in_dim, X_test_bits[i], pred_i, other,
            numeric_specs, cat_specs, weights,
            start_delta=start_delta, max_time=max_time, num_steps=num_steps,
        )
        res["test_index"] = int(i)
        per_sample.append(res)

    return _summarize_variant_a(per_sample, y_test, correct_idx, skipped_incorrect)
