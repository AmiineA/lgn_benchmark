"""
L_1 -- internally module "variant_d" (see robustness/variant_c.py's module
docstring for the four-variant naming convention). Identical per-feature
cost model to L_inf (robustness/variant_c.py): numeric features cost
|bucket_move| * w_j (w_j = 1/span, rescaled to [0, 1]), a categorical block
switching to any other valid category costs a fixed
config.CATEGORICAL_SWITCH_COST (0.5) -- but aggregated by SUM instead of
MAX: distance = sum(numeric costs) + sum(categorical costs). Defined and
computed for every dataset, same as L_inf -- including multiclass (compas):
see the "Multiclass" section below.

Verdict semantics: identical two-state contract to fix_cat_L_inf/L_inf --
see variant_a.py's module docstring for the full rationale, unchanged here.

Integer-tick reformulation (the key design difference from L_inf): unlike
max-aggregation, whose reachable TOTAL set is a cheap UNION across features
(see variant_c.py's reachable_distance_levels docstring), sum-aggregation's
reachable TOTAL set is a Minkowski SUM across features -- combinatorially
large for datasets with many numeric features (wdbc: 30, diabetes: 8) and
therefore intractable to enumerate exactly. Instead, every real-valued cost
(w_j fractions, 0.5) is re-expressed EXACTLY as an integer count of "ticks"
in one common resolution:

    L = lcm(2, *(n_buckets_j - 1 for every numeric feature with
                 n_buckets_j > 1))                          (tick_denominator)

-- the smallest integer making every w_j = 1/(n_buckets_j - 1) AND
CATEGORICAL_SWITCH_COST = 1/2 an exact integer number of ticks (math.lcm,
exact integer arithmetic, no floating point). Every numeric feature's own
worst-case cost is then exactly L ticks (matching the [0, 1] rescaling: its
real worst cost is always 1.0); a categorical switch is L // 2 ticks.

Once costs are integers, the "sum of per-feature costs <= budget"
constraint becomes a BINARY-ADDER + COMPARATOR problem -- see
robustness/adder_network.py (ported from ../difflogic_verify's adder_tree/
binary_le, chosen there specifically to avoid Z3's own arithmetic/
pseudo-boolean tactics, which are opaque to the Tseitin CNF conversion --
see that module's docstring). Structural simplification versus that source
repo's own use (comparing two DYNAMIC totals): every query here compares
one dynamic total (this point's realized cost, built ONCE and reused across
every budget probed for it -- see SumBudgetSearch) against a budget that is
always a known Python integer at encoding time (the bisection loop only
ever probes constant candidate budgets), so the comparator's constant side
is just fixed bits (adder_network.int_to_bits).

Search: EXACT integer bisection over [0, saturation_ticks] -- integers have
a natural minimum step of 1, so no epsilon/resolution stopping rule is
needed (contrast a naive continuous bisection over real-valued budgets,
which would need an explicit resolution-aware stopping criterion to avoid
wasting queries below the finest reachable step). Structurally identical to
robustness/variant_b.py's _bisect_l0 index-bisection pattern, just over
ticks instead of block-count k (simplified: no timeout-contamination
fallback branch, since a safety-timeout always raises RuntimeError here).
`distance`/`lower` are converted back to real units (ticks / L) only at the
JSON/reporting boundary -- all solver-facing work stays in exact integers.

Multiclass (compas): the tick budget is a property of the POINT and its
layout, never of which other class is targeted, so a single budget can be
probed once per candidate other_class, first-SAT-wins -- exactly mirroring
robustness/variant_b.py's attack_l0/_probe design and
robustness/variant_c.py's identical Multiclass section. Tree side needs a
pairwise AddTree + its own CachedTreeVerifier PER (pred_class, other_class)
ordered pair (robustness/multiclass.py), and since each pairwise verifier
has its own Z3 context, the cost-bit total (_build_cost_totals_tree) must
be built SEPARATELY against each one's own xvars -- SumBudgetSearch keeps
one total_bits/static-constraints pair per other_class. LGN side needs no
such decomposition (one shared circuit, only flip_constraint changes), so
its cost-bit total is built once and reused across every other_class tried.
"""

import math
import time

import numpy as np
import torch
import z3
from veritas.smt import VerifierTimeout
import veritas

from lgnrob.config_lgn import CATEGORICAL_SWITCH_COST
from lgnrob.verify.adder_network import adder_tree, binary_le, int_to_bits
from lgnrob.verify.sampling import select_sample_indices
from lgnrob.verify.tree_verifier import (
    get_layout, compute_feature_weights, calibrate_addtree, validate_adversarial_example,
    cat_domain_constraint as tree_cat_domain_constraint,
    build_verifier_cache, extract_xs, CachedTreeVerifier, DEFAULT_MAX_NODES,
)
from lgnrob.verify.lgn_circuit import (
    CachedLgnCircuit, lgn_layout, compute_feature_weights_lgn, _bits_of,
    numeric_domain_constraint, cat_domain_constraint as lgn_cat_domain_constraint,
    flip_constraint, validate_adversarial_example_lgn,
)
from lgnrob.verify.feature_importance import changed_feature_names, changed_feature_names_lgn


def _orig_popcount(example, feat):
    return int(round(float(np.sum(example[feat.start:feat.start + feat.width]))))


_TIMEOUT_ERROR = (
    "safety per-query timeout ({timeout:.0f}s) fired during an L_1 {side} "
    "query at budget {delta:.4g} -- L_1 results must be conclusive (robust "
    "or not robust), so this run cannot continue. Raise --per-query-timeout "
    "if the model/machine is legitimately this slow."
)


# ---------------------------------------------------------------------------
# Shared: tick resolution, saturation budget, indicator-to-cost-bit encoding
# -- identical on both the tree and LGN side (see module docstring).
# ---------------------------------------------------------------------------

def tick_denominator(numeric_features):
    """
    L = lcm(2, *(n_buckets_j - 1 for every feature with n_buckets_j > 1)) --
    the smallest common tick resolution making every numeric weight AND
    CATEGORICAL_SWITCH_COST an exact integer number of ticks. The leading 2
    always covers the categorical-switch denominator, regardless of whether
    this dataset actually has categorical blocks (harmless: an unused
    factor of at most 2 in L). Features with n_buckets<=1 (span 0, weight
    0) are excluded -- they never move, and n_buckets-1=0 would zero out
    the lcm entirely. Works identically for tree NumericFeatures and LGN
    NumericBitSpecs (both expose .values).
    """
    denominators = [len(feat.values) - 1 for feat in numeric_features if len(feat.values) > 1]
    return math.lcm(2, *denominators)


def saturation_delta_sum_ticks(numeric_features, weights, cat_blocks, L):
    """
    The tick budget at which EVERY feature reaches its own maximum cost
    SIMULTANEOUSLY (every numeric feature's own max real cost is 1.0 by the
    [0, 1] rescaling, i.e. L ticks; every categorical block's max is
    CATEGORICAL_SWITCH_COST, i.e. L // 2 ticks) -- UNSAT there proves
    robust, the SUM-aggregated analogue of fix_cat_L_inf/L_inf's
    saturation_delta (there, the budget covering the whole perturbation
    space is the MAX of the per-feature maxes; here, since costs ADD, it is
    their SUM).
    """
    total = sum(L for feat in numeric_features if weights[feat.name] > 1e-12)
    total += (L // 2) * len(cat_blocks)
    return total


def _cost_bits_from_indicators(indicators_and_costs, n_bits, ctx=None):
    """
    Given [(indicator_bool_expr, cost_ticks_int), ...] where the indicators
    are mutually exclusive and exactly one holds (a domain-validity
    invariant enforced by a separate constraint, see _build_cost_totals_*),
    returns an n_bits-wide LSB-first Bool list: bit i is True iff the
    SELECTED indicator's cost_ticks has bit i set. Lets a feature's realized
    integer tick-cost be expressed as a binary number with NO Z3 Int
    arithmetic at all, so it can feed directly into adder_network.adder_tree.
    """
    bits = []
    for bi in range(n_bits):
        active = [ind for ind, cost in indicators_and_costs if (cost >> bi) & 1]
        if not active:
            bits.append(z3.BoolVal(False, ctx))
        elif len(active) == 1:
            bits.append(active[0])
        else:
            bits.append(z3.Or(*active))
    return bits


def _summarize_variant_d(per_sample, y_test, correct_idx, skipped_incorrect):
    distances = np.array([r["distance"] for r in per_sample if not r["robust"]])
    search_times = np.array([r["search_time_s"] for r in per_sample])
    n_robust = sum(1 for r in per_sample if r["robust"])
    return {
        "n_samples": len(per_sample),
        "n_correct": int(len(correct_idx)),
        "n_total": int(len(y_test)),
        "rob_l1_mean": float(distances.mean()) if len(distances) else None,
        "rob_l1_std": float(distances.std()) if len(distances) else None,
        "n_robust": n_robust,
        "n_flipped": len(per_sample) - n_robust,
        "robust_fraction": (n_robust / len(per_sample)) if per_sample else None,
        "search_time_mean_s": float(search_times.mean()) if len(search_times) else None,
        "skipped_incorrect": skipped_incorrect,
        "per_sample": per_sample,
    }


# ---------------------------------------------------------------------------
# Tree side
# ---------------------------------------------------------------------------

def _build_cost_totals_tree(cached_verifier, example, numeric_features, cat_blocks, weights, L, n_bits):
    """
    Builds the QUERY-INDEPENDENT constraints (domain validity, changed_b/
    cost-bit definitions) for one attacked point AGAINST ONE VERIFIER, plus
    the single combined total_bits binary number (this point's realized
    L_1 cost, in ticks) -- built ONCE per (point, verifier) pair
    (SumBudgetSearch.__init__, once per other_class) and reused across
    every budget probed for it; only the final comparator against a
    specific budget is rebuilt per query (SumBudgetSearch._query).

    Uses cached_verifier.xvar(i).get() to unwrap veritas's expression
    wrapper into a raw z3 term before combining with
    robustness/adder_network.py's pure z3.And/Or/Xor/Not expressions --
    mirrors robustness/variant_b.py's _changed_defs/_domain_constraint,
    which unwrap the same way for the same reason (building raw z3.Bool/
    z3.AtMost constraints that mix into check()/encode() alongside
    veritas-wrapped ones, see CachedTreeVerifier.ctx's docstring).
    """
    ctx = cached_verifier.ctx
    static = []
    cost_bit_lists = []
    for feat in numeric_features:
        w = weights[feat.name]
        if w <= 1e-12:
            continue
        xvar = cached_verifier.xvar(feat.index).get()
        static.append(z3.Or(*[xvar == float(v) for v in feat.values]))
        current = example[feat.index]
        ticks_per_step = L // (len(feat.values) - 1)
        indicators_and_costs = [
            (xvar == float(v), int(round(abs(v - current))) * ticks_per_step)
            for v in feat.values
        ]
        cost_bit_lists.append(_cost_bits_from_indicators(indicators_and_costs, n_bits, ctx))

    half_L = L // 2
    for b_idx, block in enumerate(cat_blocks):
        static.append(tree_cat_domain_constraint(cached_verifier, block, example))
        xvars = [cached_verifier.xvar(block.start + i).get() for i in range(block.length)]
        orig = [float(example[block.start + i]) for i in range(block.length)]
        unchanged = z3.And(*[xv == ov for xv, ov in zip(xvars, orig)])
        cb = z3.Bool(f"l1_cat_changed_{b_idx}", ctx)
        static.append(cb == z3.Not(unchanged))
        cost_bit_lists.append([cb if (half_L >> bi) & 1 else z3.BoolVal(False, ctx)
                               for bi in range(n_bits)])

    aux = []
    total_bits = adder_tree(cost_bit_lists, aux, "l1_sum", ctx)
    static += aux
    return static, total_bits


class SumBudgetSearch:
    """
    Certifies one point as robust or not via EXACT integer bisection over
    ticks (see module docstring). pairwise_cache: dict[(pred_class,
    other_class)] -> CachedTreeVerifier (binary: the 2-entry
    {(0,1):...,(1,0):...} case; multiclass: every ordered pair, see
    robustness/multiclass.py). other_classes: the specific other-class
    values to try for THIS point's pred_class, in order; at every probed
    budget, each is tried in turn, first SAT wins (see module docstring's
    Multiclass section). The per-point cost-bit total is built ONCE per
    other_class in __init__ (own Z3 context per pairwise verifier) and
    reused across every query; each query only adds a fresh comparator.
    """

    def __init__(self, example, pred_class, pairwise_cache, predict_fn,
                 numeric_features, cat_blocks, weights, L, other_classes,
                 max_time=None, per_query_timeout=60.0):
        self.example = list(example)
        self.pred_class = pred_class
        self.predict_fn = predict_fn
        self.numeric_features = numeric_features
        self.cat_blocks = cat_blocks
        self.weights = weights
        self.L = L
        self.other_classes = list(other_classes)
        self.max_time = max_time
        self.per_query_timeout = per_query_timeout
        self.verifiers = {other: pairwise_cache[(pred_class, other)] for other in self.other_classes}
        self.generated_examples = []
        self.n_queries = 0
        self.search_time_s = None
        self.flip_to_class = None

        self.saturation_ticks = saturation_delta_sum_ticks(numeric_features, weights, cat_blocks, L)
        self.n_bits = max(1, self.saturation_ticks.bit_length())
        self._static_by_other = {}
        self._total_bits_by_other = {}
        for other, verifier in self.verifiers.items():
            static, total_bits = _build_cost_totals_tree(
                verifier, self.example, numeric_features, cat_blocks, weights, L, self.n_bits)
            self._static_by_other[other] = static
            self._total_bits_by_other[other] = total_bits

    def _query(self, budget_ticks, timeout_s):
        for other in self.other_classes:
            verifier = self.verifiers[other]
            aux = []
            budget_bits = int_to_bits(budget_ticks, self.n_bits, verifier.ctx)
            le_bool = binary_le(self._total_bits_by_other[other], budget_bits, aux,
                                 f"l1_q{self.n_queries}", verifier.ctx)
            constraints = self._static_by_other[other] + aux + [le_bool]
            try:
                res = verifier.check(constraints, timeout_s)
            except VerifierTimeout:
                raise RuntimeError(_TIMEOUT_ERROR.format(
                    timeout=timeout_s, side="tree", delta=budget_ticks / self.L)) from None
            self.n_queries += 1
            if str(res) == "SAT":
                xp = extract_xs(verifier)
                validate_adversarial_example(
                    xp, self.pred_class, self.predict_fn, self.numeric_features, self.cat_blocks,
                    orig_example=np.asarray(self.example),
                )
                self.generated_examples.append(xp)
                self.flip_to_class = other
                return xp
        return None

    def search(self):
        """Returns {"robust", "distance", "lower"} (real units) -- see
        module docstring. Exact once bisection completes (max_time doesn't
        cut it short), by the same argument as variant_c.py's discrete
        level search: every achievable total is an integer tick count, and
        integer bisection converges to the exact boundary between the
        largest UNSAT and smallest SAT tick value."""
        t_start = time.perf_counter()
        top = self.saturation_ticks

        xp = self._query(top, self.per_query_timeout)
        if xp is None:
            self.search_time_s = time.perf_counter() - t_start
            return {"robust": True, "distance": None, "lower": float(top) / self.L}

        lo, hi = 0, top
        while lo + 1 < hi:
            if self.max_time is not None and time.perf_counter() - t_start > self.max_time:
                break
            mid = (lo + hi) // 2
            xp_mid = self._query(mid, self.per_query_timeout)
            if xp_mid is None:
                lo = mid
            else:
                hi = mid

        self.search_time_s = time.perf_counter() - t_start
        return {"robust": False, "distance": float(hi) / self.L, "lower": float(lo) / self.L}


def single_query_at_budget_sum(pairwise_cache, predict_fn, x_row, pred_class, other_class,
                                numeric_features, cat_blocks, weights, L, budget_real, timeout_s):
    """
    Timer 2 (audit query): builds the cost-bit total for this point FRESH
    (not cached across calls, unlike SumBudgetSearch's per-point-cached
    total -- audit queries are one-off per model per shared sample, see
    robustness/audit.py), then one timed comparator query at budget_real
    (a real-valued distance, converted to this model's own tick unit L).
    Binary only (a single other_class), matching robustness/audit.py's own
    binary-only restriction. Tri-state, mirrors variant_c.py's
    single_query_at_budget_mixed.
    """
    cached_verifier = pairwise_cache[(pred_class, other_class)]
    saturation_ticks = saturation_delta_sum_ticks(numeric_features, weights, cat_blocks, L)
    n_bits = max(1, saturation_ticks.bit_length())
    static, total_bits = _build_cost_totals_tree(
        cached_verifier, x_row, numeric_features, cat_blocks, weights, L, n_bits)
    budget_ticks = max(0, min(saturation_ticks, int(round(budget_real * L))))

    aux = []
    budget_bits = int_to_bits(budget_ticks, n_bits, cached_verifier.ctx)
    le_bool = binary_le(total_bits, budget_bits, aux, "l1_audit", cached_verifier.ctx)
    constraints = static + aux + [le_bool]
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


def attack_distance_sum(pairwise_cache, predict_fn, x_row, pred_class, n_classes,
                         numeric_features, cat_blocks, weights, L,
                         max_time=None, per_query_timeout=60.0):
    """Certifies a single point -- see compute_rob_l1 for the test-set
    driven convenience wrapper. pairwise_cache: dict[(pred_class,
    other_class)] -> CachedTreeVerifier (binary: the 2-entry
    {(0,1):...,(1,0):...} case; multiclass: every ordered pair, see
    robustness/multiclass.py). Returns {"robust", "distance", "lower",
    "flip_to_class", "n_examples", "n_queries", "search_time_s",
    "changed_features"}. changed_features (see
    robustness/feature_importance.py): the feature/block NAMES that differ
    between x_row and the FINAL witnessed adversarial example
    (search.generated_examples[-1], which always equals the example
    certifying "distance" once bisection completes -- see
    SumBudgetSearch.search's docstring), or None if robust."""
    other_classes = [c for c in range(n_classes) if c != pred_class]
    search = SumBudgetSearch(
        example=x_row, pred_class=pred_class, pairwise_cache=pairwise_cache,
        predict_fn=predict_fn, numeric_features=numeric_features, cat_blocks=cat_blocks,
        weights=weights, L=L, other_classes=other_classes,
        max_time=max_time, per_query_timeout=per_query_timeout,
    )
    verdict = search.search()
    changed_features = (
        None if verdict["robust"]
        else changed_feature_names(x_row, search.generated_examples[-1], numeric_features, cat_blocks)
    )
    return {
        **verdict,
        "flip_to_class": search.flip_to_class,
        "n_examples": len(search.generated_examples),
        "n_queries": search.n_queries,
        "search_time_s": search.search_time_s,
        "changed_features": changed_features,
    }


def compute_rob_l1(dataset, clf, X_test_bucket, y_test, n_classes=2,
                    n_samples=50, seed=0, sample_indices=None,
                    max_time=None, per_query_timeout=60.0, n_params=None,
                    max_nodes=DEFAULT_MAX_NODES, caches_out=None):
    """
    Certifies a set of test points under L_1 (sum-aggregated, numeric +
    categorical costs). Defined and computed for EVERY dataset -- no
    fix_cat_L_inf-style restriction -- including multiclass (n_classes > 2,
    e.g. compas), via the SAME pairwise-AddTree decomposition
    robustness/variant_b.py's compute_rob_l0 uses (robustness/multiclass.py).
    See attack_distance_sum / module docstring for verdict semantics; see
    variant_a.py's compute_rob_inf docstring for the n_addtree_disagreements
    / caches_out conventions, reused identically here.
    """
    if n_params is not None and n_params > max_nodes:
        return {
            "skipped": True,
            "reason": (
                f"AddTree too large for Z3 encoding (n_params={n_params} > "
                f"max_nodes={max_nodes})"
            ),
            "n_samples": 0, "n_correct": None, "n_total": int(len(y_test)),
            "rob_l1_mean": None, "rob_l1_std": None, "per_sample": [],
        }

    numeric_features, cat_blocks = get_layout(dataset, seed=seed)
    weights = compute_feature_weights(numeric_features)
    L = tick_denominator(numeric_features)
    n_features = X_test_bucket.shape[1]

    if n_classes == 2:
        at = veritas.get_addtree(clf)
        calibrate_addtree(clf, at, X_test_bucket)
        predict_fn = lambda xp: int(at.eval(xp.reshape(1, -1))[0, 0] > 0)
        at_preds = (at.eval(np.asarray(X_test_bucket, dtype=np.float64)).ravel() > 0).astype(int)
        vc = build_verifier_cache(at, n_features, base_timeout=per_query_timeout)
        pairwise_cache = {(0, 1): vc[0], (1, 0): vc[1]}
    else:
        from lgnrob.verify.multiclass import (
            get_multiclass_addtree, verify_multiclass_addtree, build_pairwise_addtree,
        )
        at = get_multiclass_addtree(clf)
        verify_multiclass_addtree(clf, at, X_test_bucket)
        predict_fn = lambda xp: int(np.argmax(at.eval(xp.reshape(1, -1))[0]))
        at_preds = np.argmax(at.eval(np.asarray(X_test_bucket, dtype=np.float64)), axis=1)
        pairwise_cache = {}
        for i_cls in range(n_classes):
            for j_cls in range(n_classes):
                if i_cls == j_cls:
                    continue
                # Same strict/non-strict tie-break convention as
                # compute_rob_l0's identical loop -- see that function/
                # robustness/multiclass.py's docstring.
                pairwise_cache[(i_cls, j_cls)] = CachedTreeVerifier(
                    build_pairwise_addtree(at, i_cls, j_cls), n_features,
                    base_timeout=per_query_timeout, strict=(j_cls > i_cls),
                )

    preds = clf.predict(X_test_bucket)
    n_addtree_disagreements = int((at_preds != preds).sum())
    correct_idx = np.where((preds == y_test) & (at_preds == preds))[0]
    chosen, skipped_incorrect = select_sample_indices(correct_idx, n_samples, seed, sample_indices)

    if caches_out is not None:
        caches_out.update(
            pairwise_cache=pairwise_cache, predict_fn=predict_fn, preds=preds,
            numeric_features=numeric_features, cat_blocks=cat_blocks, weights=weights, L=L,
        )

    per_sample = []
    for i in chosen:
        pred_i = int(preds[i])
        res = attack_distance_sum(
            pairwise_cache, predict_fn, X_test_bucket[i], pred_i, n_classes,
            numeric_features, cat_blocks, weights, L,
            max_time=max_time, per_query_timeout=per_query_timeout,
        )
        res["test_index"] = int(i)
        per_sample.append(res)

    summary = _summarize_variant_d(per_sample, y_test, correct_idx, skipped_incorrect)
    summary["n_addtree_disagreements"] = n_addtree_disagreements
    summary["tick_denominator"] = L
    return summary


# ---------------------------------------------------------------------------
# LGN side
# ---------------------------------------------------------------------------

def _numeric_rank_indicators_lgn(circuit, feat):
    """indicators[m] is True iff this numeric bit-span encodes RANK m
    (0..n_buckets-1) -- the same per-bucket patterns
    lgn_circuit.numeric_domain_constraint ORs together, exposed
    individually here so each can gate a specific cost-tick bit."""
    bits = _bits_of(circuit, feat.start, feat.width)
    indicators = []
    if feat.encoding == "thermometer":
        for b in range(feat.n_buckets):
            indicators.append(z3.And(*[bits[i] if i < b else z3.Not(bits[i])
                                       for i in range(feat.width)]))
    else:  # onehot
        for b in range(feat.n_buckets):
            indicators.append(z3.And(*[bits[i] == (i == b) for i in range(feat.width)]))
    return indicators


def _build_cost_totals_lgn(circuit, example, numeric_specs, cat_specs, weights, L, n_bits):
    """LGN counterpart to _build_cost_totals_tree -- no .get() unwrapping
    needed: circuit.xvar(i) is already a raw z3.Bool (lgn_circuit.py never
    uses veritas), matching variant_b.py's _changed_defs_lgn convention.
    Built ONCE per point (not per other_class): the SAME shared circuit
    serves every class, so this total is reused across every other_class
    tried, unlike the tree side's per-verifier rebuild."""
    static = []
    cost_bit_lists = []
    for feat in numeric_specs:
        w = weights[feat.name]
        if w <= 1e-12:
            continue
        if not circuit.numeric_domain_already_asserted(feat.name):
            static.append(numeric_domain_constraint(circuit, feat))
        orig_pc = _orig_popcount(example, feat)
        ticks_per_step = L // (len(feat.values) - 1)
        indicators = _numeric_rank_indicators_lgn(circuit, feat)
        indicators_and_costs = [
            (ind, abs(m - orig_pc) * ticks_per_step) for m, ind in enumerate(indicators)
        ]
        cost_bit_lists.append(_cost_bits_from_indicators(indicators_and_costs, n_bits))

    half_L = L // 2
    for b_idx, block in enumerate(cat_specs):
        orig = example[block.start:block.start + block.length]
        static.append(lgn_cat_domain_constraint(circuit, block, orig=orig))
        bits = _bits_of(circuit, block.start, block.length)
        orig_bools = [bool(round(float(v))) for v in orig]
        unchanged = z3.And(*[b == o for b, o in zip(bits, orig_bools)])
        cb = z3.Bool(f"l1_cat_changed_{b_idx}")
        static.append(cb == z3.Not(unchanged))
        cost_bit_lists.append([cb if (half_L >> bi) & 1 else z3.BoolVal(False)
                               for bi in range(n_bits)])

    aux = []
    total_bits = adder_tree(cost_bit_lists, aux, "l1_sum")
    static += aux
    return static, total_bits


class LgnVariantDSearch:
    """LGN counterpart to SumBudgetSearch, mirroring it step-for-step
    against a plain-z3 CachedLgnCircuit -- see that class's docstring and
    the module docstring's Multiclass section. Unlike the tree side, ONE
    circuit and ONE cost-bit total serve every class, so other_classes just
    selects which flip_constraint to try at each query."""

    def __init__(self, circuit, model, in_dim, example_bits, pred_class, other_classes,
                 numeric_specs, cat_specs, weights, L,
                 max_time=None, per_query_timeout=60.0):
        self.circuit = circuit
        self.model = model
        self.in_dim = in_dim
        self.example = np.asarray(example_bits, dtype=np.float64)
        self.pred_class = pred_class
        self.other_classes = list(other_classes)
        self.numeric_specs = numeric_specs
        self.cat_specs = cat_specs
        self.weights = weights
        self.L = L
        self.max_time = max_time
        self.per_query_timeout = per_query_timeout
        self.generated_examples = []
        self.n_queries = 0
        self.search_time_s = None
        self.flip_to_class = None

        self.saturation_ticks = saturation_delta_sum_ticks(numeric_specs, weights, cat_specs, L)
        self.n_bits = max(1, self.saturation_ticks.bit_length())
        self._static_constraints, self.total_bits = _build_cost_totals_lgn(
            circuit, self.example, numeric_specs, cat_specs, weights, L, self.n_bits)
        self._flip_constraints = {
            other: flip_constraint(circuit, pred_class, other) for other in self.other_classes
        }

    def _query(self, budget_ticks, timeout_s):
        aux = []
        budget_bits = int_to_bits(budget_ticks, self.n_bits)
        le_bool = binary_le(self.total_bits, budget_bits, aux, f"l1_q{self.n_queries}")
        cs_common = self._static_constraints + aux + [le_bool]

        for other in self.other_classes:
            cs = cs_common + [self._flip_constraints[other]]
            res = self.circuit.check(cs, timeout_s)
            if res == z3.unknown:
                raise RuntimeError(_TIMEOUT_ERROR.format(
                    timeout=timeout_s, side="LGN", delta=budget_ticks / self.L))
            self.n_queries += 1
            if res == z3.sat:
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
                self.flip_to_class = other
                return xp
        return None

    def search(self):
        t_start = time.perf_counter()
        top = self.saturation_ticks

        xp = self._query(top, self.per_query_timeout)
        if xp is None:
            self.search_time_s = time.perf_counter() - t_start
            return {"robust": True, "distance": None, "lower": float(top) / self.L}

        lo, hi = 0, top
        while lo + 1 < hi:
            if self.max_time is not None and time.perf_counter() - t_start > self.max_time:
                break
            mid = (lo + hi) // 2
            xp_mid = self._query(mid, self.per_query_timeout)
            if xp_mid is None:
                lo = mid
            else:
                hi = mid

        self.search_time_s = time.perf_counter() - t_start
        return {"robust": False, "distance": float(hi) / self.L, "lower": float(lo) / self.L}


def single_query_at_budget_sum_lgn(circuit, model, in_dim, example_bits, pred_class, other_class,
                                    numeric_specs, cat_specs, weights, L, budget_real, timeout_s):
    """LGN counterpart to single_query_at_budget_sum -- binary only (a
    single other_class), matching robustness/audit.py's own restriction;
    see that function's docstring."""
    example = np.asarray(example_bits, dtype=np.float64)
    saturation_ticks = saturation_delta_sum_ticks(numeric_specs, weights, cat_specs, L)
    n_bits = max(1, saturation_ticks.bit_length())
    static, total_bits = _build_cost_totals_lgn(circuit, example, numeric_specs, cat_specs, weights, L, n_bits)
    static.append(flip_constraint(circuit, pred_class, other_class))
    budget_ticks = max(0, min(saturation_ticks, int(round(budget_real * L))))

    aux = []
    budget_bits = int_to_bits(budget_ticks, n_bits)
    le_bool = binary_le(total_bits, budget_bits, aux, "l1_audit")
    cs = static + aux + [le_bool]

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


def attack_distance_sum_lgn(circuit, model, in_dim, example_bits, pred_class, n_classes,
                             numeric_specs, cat_specs, weights, L,
                             max_time=None, per_query_timeout=60.0):
    """LGN counterpart to attack_distance_sum -- n_classes (not a single
    other_class) mirroring robustness/variant_b.py's attack_l0_lgn
    signature exactly; other_classes computed internally."""
    other_classes = [c for c in range(n_classes) if c != pred_class]
    search = LgnVariantDSearch(
        circuit, model, in_dim, example_bits, pred_class, other_classes,
        numeric_specs, cat_specs, weights, L,
        max_time=max_time, per_query_timeout=per_query_timeout,
    )
    verdict = search.search()
    changed_features = (
        None if verdict["robust"]
        else changed_feature_names_lgn(search.example, search.generated_examples[-1],
                                        numeric_specs, cat_specs)
    )
    return {
        **verdict,
        "flip_to_class": search.flip_to_class,
        "n_examples": len(search.generated_examples),
        "n_queries": search.n_queries,
        "search_time_s": search.search_time_s,
        "changed_features": changed_features,
    }


def compute_rob_l1_lgn(dataset, model, meta, X_test_bits, y_test, n_classes=2,
                        n_samples=50, seed=0, sample_indices=None,
                        max_time=None, per_query_timeout=60.0,
                        encoding_size=10, caches_out=None):
    """
    LGN counterpart to compute_rob_l1. Requires a THERMOMETER-encoded
    checkpoint, same rationale as compute_rob_inf_lgn/compute_rob_mixed_lgn
    (Hamming distance == bucket distance only holds for thermometer, not
    one-hot). n_classes: see attack_distance_sum_lgn -- multiclass (compas)
    needs no separate code path here (unlike the tree side), since one
    shared circuit serves every class.
    """
    numeric_encoding = meta["numeric_encoding"]
    if numeric_encoding != "thermometer":
        raise ValueError(
            f"L_1 requires a THERMOMETER-encoded checkpoint -- Hamming "
            f"distance == bucket distance only holds for thermometer "
            f"encoding, not one-hot. Got numeric_encoding={numeric_encoding!r} "
            f"in checkpoint meta."
        )
    in_dim = meta["in_dim"]

    numeric_specs, cat_specs = lgn_layout(
        dataset, numeric_encoding=numeric_encoding, seed=seed, encoding_size=encoding_size,
    )
    weights = compute_feature_weights_lgn(numeric_specs)
    L = tick_denominator(numeric_specs)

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
            cat_specs=cat_specs, weights=weights, in_dim=in_dim, L=L,
        )

    per_sample = []
    for i in chosen:
        pred_i = int(preds[i])
        res = attack_distance_sum_lgn(
            circuit, model, in_dim, X_test_bits[i], pred_i, n_classes,
            numeric_specs, cat_specs, weights, L,
            max_time=max_time, per_query_timeout=per_query_timeout,
        )
        res["test_index"] = int(i)
        per_sample.append(res)

    summary = _summarize_variant_d(per_sample, y_test, correct_idx, skipped_incorrect)
    summary["tick_denominator"] = L
    return summary
