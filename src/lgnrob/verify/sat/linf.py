"""
L_inf -- new default robustness variant, internally module "variant_c" (see
naming note below): weighted-L-infinity attack distance over BOTH numeric
and categorical features. Numeric features are costed exactly like
fix_cat_L_inf/variant_a.py (bucket-index distance rescaled to [0, 1] by
1/span, see robustness/tree_verifier.py's compute_feature_weights /
robustness/lgn_circuit.py's compute_feature_weights_lgn); a categorical
block switching to any OTHER valid category costs a fixed
config.CATEGORICAL_SWITCH_COST (0.5), 0 if left unchanged. Aggregated by
MAX, mirroring fix_cat_L_inf's L-infinity structure exactly. Unlike
fix_cat_L_inf (which always pins categoricals and is therefore restricted
to adult/diabetes/wdbc, see variant_a.py's module docstring), giving
categoricals a defined finite cost instead of pinning them removes the
restriction entirely -- L_inf is defined, and computed, for every dataset,
including multiclass (compas): see the "Multiclass" section below.

Naming: the four robustness variants in this project are, user-facing,
fix_cat_L_inf / L_0 / L_inf / L_1 -- internally still the four original
module files variant_a.py / variant_b.py / variant_c.py (this file) /
variant_d.py, to avoid renaming already-heavily-cross-referenced files for
no functional reason. This module is L_inf; robustness/variant_d.py is L_1
(identical per-feature cost model, aggregated by SUM instead of MAX).

The tree-side search (DiscreteMixedSearch) and LGN-side search
(LgnVariantCSearch) are placed side by side, mirroring variant_a.py's
layout: the only difference is the feasibility oracle.

Verdict semantics: identical two-state contract to fix_cat_L_inf (robust:
UNSAT at the saturation level is a proof; not robust: SAT yields a
certified minimal distance, no third/censored/timed-out state; a firing
per-query safety timeout raises RuntimeError) -- see variant_a.py's module
docstring for the full rationale, which applies unchanged here.

Search algorithm -- EXACT discrete-level index bisection, not continuous
bisection with a fixed epsilon: since max-aggregation's total distance is
always exactly the value of WHICHEVER feature attains the max, the full set
of totals reachable from a given point is exactly the UNION of every
feature's own achievable per-feature cost values (never a product or sum of
sets, so this stays cheap regardless of feature count) -- see
reachable_distance_levels's docstring. Bisecting over ARRAY INDICES into
this sorted, deduped array (mirroring robustness/variant_b.py's
_bisect_l0 index-bisection control flow, simplified since a safety-timeout
here always raises rather than requiring a timeout-contamination fallback)
means every probed budget corresponds to a REAL reachable configuration --
the search converges to the EXACT minimal distance (not just a tight upper
bound) in the minimal number of queries, with no wasted probes at
budgets that could never change the answer.

Multiclass (compas): the budget (a distance LEVEL) is a property of the
POINT and its layout, never of which other class is targeted, so a single
level can be probed once per candidate other_class, first-SAT-wins --
exactly mirroring robustness/variant_b.py's attack_l0/_probe design (see
that module's docstring). Tree side needs a pairwise AddTree + its own
CachedTreeVerifier PER (pred_class, other_class) ordered pair
(robustness/multiclass.py's build_pairwise_addtree, reused identically to
compute_rob_l0), since each pairwise comparison is algebraically a
different single-output AddTree with its own Z3 context. LGN side needs no
such decomposition: CachedLgnCircuit already encodes every class's popcount
from the SAME shared gate circuit, so only flip_constraint(circuit,
pred_class, other) changes per candidate other_class.
"""

import time

import numpy as np
import torch
import z3
from veritas.smt import VerifierTimeout
import veritas

from lgnrob.config_lgn import CATEGORICAL_SWITCH_COST
from lgnrob.verify.sampling import select_sample_indices
from lgnrob.verify.tree_verifier import (
    get_layout, compute_feature_weights, _numeric_feature_constraint, _cat_pin_constraint,
    cat_domain_constraint as tree_cat_domain_constraint,
    build_verifier_cache, calibrate_addtree, validate_adversarial_example,
    bucket_move_cost, extract_xs, CachedTreeVerifier, DEFAULT_MAX_NODES,
)
from lgnrob.verify.lgn_circuit import (
    CachedLgnCircuit, lgn_layout, compute_feature_weights_lgn,
    numeric_domain_constraint, cat_pin_constraint,
    cat_domain_constraint as lgn_cat_domain_constraint,
    flip_constraint, validate_adversarial_example_lgn,
)
from lgnrob.verify.variant_a import numeric_budget_constraint
from lgnrob.verify.feature_importance import changed_feature_names, changed_feature_names_lgn


def _orig_popcount(example, feat):
    return int(round(float(np.sum(example[feat.start:feat.start + feat.width]))))


_TIMEOUT_ERROR = (
    "safety per-query timeout ({timeout:.0f}s) fired during an L_inf {side} "
    "query at budget {delta:.4g} -- L_inf results must be conclusive (robust "
    "or not robust), so this run cannot continue. Raise --per-query-timeout "
    "if the model/machine is legitimately this slow."
)


# ---------------------------------------------------------------------------
# Tree side
# ---------------------------------------------------------------------------

def reachable_distance_levels(numeric_features, weights, example, cat_blocks):
    """
    EXACT set of total-distance values reachable from THIS specific point:
    {0.0} union every numeric feature's own achievable bucket-move cost
    (abs(v - current) * weight, for every valid v) union
    {CATEGORICAL_SWITCH_COST} if any categorical block exists. Cheap
    regardless of feature count -- a UNION across features, never a
    product/sum-of-sets (contrast robustness/variant_d.py's reachable-SUM
    set, which IS combinatorially large) -- because max-aggregation's total
    is always exactly the value of whichever single feature attains the
    max, so every reachable total is itself a member of some feature's own
    per-feature value set.
    """
    levels = {0.0}
    for feat in numeric_features:
        w = weights[feat.name]
        current = example[feat.index]
        for v in feat.values:
            levels.add(abs(v - current) * w)
    if cat_blocks:
        levels.add(CATEGORICAL_SWITCH_COST)
    return np.array(sorted(levels))


def _mixed_delta(example, xp, numeric_features, cat_blocks, weights):
    """Realized L_inf distance of a found xp -- max over numeric bucket-move
    costs and (0.5 if changed else 0) per categorical block. Used only as a
    cross-check (tests) that a witnessed level matches the certified
    `distance` exactly; production code trusts the certified level itself
    (see module docstring on why discrete-level bisection gives an EXACT
    answer, not just a realized-upper-bound like fix_cat_L_inf's continuous
    search)."""
    costs = [0.0]
    for feat in numeric_features:
        target = int(round(xp[feat.index]))
        cost = bucket_move_cost(example[feat.index], target, feat)
        costs.append(cost * weights[feat.name])
    for block in cat_blocks:
        orig = [float(example[block.start + i]) for i in range(block.length)]
        new = [float(xp[block.start + i]) for i in range(block.length)]
        if any(abs(o - n) > 1e-6 for o, n in zip(orig, new)):
            costs.append(CATEGORICAL_SWITCH_COST)
    return max(costs)


class DiscreteMixedSearch:
    """
    Certifies one point as robust or not via EXACT discrete-level index
    bisection over reachable_distance_levels (see module docstring). Every
    query is conclusive: a solver timeout raises RuntimeError.

    pairwise_cache: dict[(pred_class, other_class)] -> CachedTreeVerifier
    (see robustness/multiclass.py; binary is just the 2-entry case
    {(0,1):..., (1,0):...}). other_classes: the specific other-class values
    to try for THIS point's pred_class, in order -- at every probed level,
    each is tried in turn, first SAT wins (see module docstring's
    Multiclass section); n_queries counts every sub-query, win or not.

    Per-query categorical constraint: pinned (_cat_pin_constraint) below
    CATEGORICAL_SWITCH_COST, domain-constrained (tree_cat_domain_constraint,
    allowed to switch to any valid category) at or above it -- exactly the
    max-aggregation meaning of "this block's cost (0 or 0.5) must not
    exceed the budget".
    """

    def __init__(self, example, pred_class, pairwise_cache, predict_fn,
                 numeric_features, cat_blocks, weights, other_classes,
                 max_time=None, per_query_timeout=60.0):
        self.example = list(example)
        self.pred_class = pred_class
        self.predict_fn = predict_fn
        self.numeric_features = numeric_features
        self.cat_blocks = cat_blocks
        self.weights = weights
        self.other_classes = list(other_classes)
        self.max_time = max_time
        self.per_query_timeout = per_query_timeout
        # Keyed by other_class -- each pairwise verifier has its own Z3
        # context, so per-query constraints must be built separately
        # against each one (mirrors variant_b.py's per-other_class
        # _changed_defs rebuild).
        self.verifiers = {other: pairwise_cache[(pred_class, other)] for other in self.other_classes}
        self.generated_examples = []
        self.n_queries = 0
        self.search_time_s = None
        self.flip_to_class = None
        self.levels = reachable_distance_levels(numeric_features, weights, self.example, cat_blocks)
        self._pin_constraints = {
            other: [_cat_pin_constraint(verifier, block, self.example) for block in cat_blocks]
            for other, verifier in self.verifiers.items()
        }

    def _query(self, delta, timeout_s):
        """One conclusive feasibility query at budget delta -- tries every
        other_class in turn, returning the validated adversarial example on
        the first SAT (recording which other_class it flipped to in
        self.flip_to_class), None if every other_class is UNSAT, and
        raising RuntimeError on a safety-timeout (never a third result
        state)."""
        for other in self.other_classes:
            verifier = self.verifiers[other]
            constraints = [
                _numeric_feature_constraint(verifier, feat, delta,
                                            self.weights[feat.name], self.example[feat.index])
                for feat in self.numeric_features
            ]
            if delta >= CATEGORICAL_SWITCH_COST - 1e-9:
                constraints += [
                    tree_cat_domain_constraint(verifier, block, self.example)
                    for block in self.cat_blocks
                ]
            else:
                constraints += self._pin_constraints[other]
            try:
                res = verifier.check(constraints, timeout_s)
            except VerifierTimeout:
                raise RuntimeError(_TIMEOUT_ERROR.format(
                    timeout=timeout_s, side="tree", delta=delta)) from None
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
        """Returns {"robust", "distance", "lower"} -- see module docstring.
        distance/lower are always exact entries of self.levels (not merely
        tight bounds) whenever bisection runs to completion (max_time
        doesn't cut it short)."""
        t_start = time.perf_counter()
        levels = self.levels
        top = len(levels) - 1

        xp = self._query(float(levels[top]), self.per_query_timeout)
        if xp is None:
            self.search_time_s = time.perf_counter() - t_start
            return {"robust": True, "distance": None, "lower": float(levels[top])}

        lo, hi = 0, top
        while lo + 1 < hi:
            if self.max_time is not None and time.perf_counter() - t_start > self.max_time:
                break
            mid = (lo + hi) // 2
            xp_mid = self._query(float(levels[mid]), self.per_query_timeout)
            if xp_mid is None:
                lo = mid
            else:
                hi = mid

        self.search_time_s = time.perf_counter() - t_start
        return {"robust": False, "distance": float(levels[hi]), "lower": float(levels[lo])}


def single_query_at_budget_mixed(pairwise_cache, predict_fn, x_row, pred_class, other_class,
                                  numeric_features, cat_blocks, weights, budget_t, timeout_s):
    """
    Timer 2 (audit query): a single, standalone, timed feasibility query at
    a caller-supplied budget (not necessarily one of this point's own
    reachable_distance_levels -- an audit budget may come from another
    model's own witnessed distance), reusing an already-built
    pairwise_cache. Binary only (a single other_class), matching
    robustness/audit.py's own binary-only restriction -- see
    robustness/variant_b.py's single_query_at_k, which has the identical
    restriction for the same reason. Tri-state, mirrors variant_a.py's
    single_query_at_budget.
    """
    cached_verifier = pairwise_cache[(pred_class, other_class)]
    constraints = [
        _numeric_feature_constraint(cached_verifier, feat, budget_t, weights[feat.name], x_row[feat.index])
        for feat in numeric_features
    ]
    if budget_t >= CATEGORICAL_SWITCH_COST - 1e-9:
        constraints += [tree_cat_domain_constraint(cached_verifier, block, x_row) for block in cat_blocks]
    else:
        constraints += [_cat_pin_constraint(cached_verifier, block, x_row) for block in cat_blocks]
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


def attack_distance_mixed(pairwise_cache, predict_fn, x_row, pred_class, n_classes,
                           numeric_features, cat_blocks, weights,
                           max_time=None, per_query_timeout=60.0):
    """Certifies a single point -- see compute_rob_mixed for the test-set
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
    DiscreteMixedSearch.search's docstring), or None if robust."""
    other_classes = [c for c in range(n_classes) if c != pred_class]
    search = DiscreteMixedSearch(
        example=x_row, pred_class=pred_class, pairwise_cache=pairwise_cache,
        predict_fn=predict_fn, numeric_features=numeric_features, cat_blocks=cat_blocks,
        weights=weights, other_classes=other_classes,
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


def compute_rob_mixed(dataset, clf, X_test_bucket, y_test, n_classes=2,
                       n_samples=50, seed=0, sample_indices=None,
                       max_time=None, per_query_timeout=60.0, n_params=None,
                       max_nodes=DEFAULT_MAX_NODES, caches_out=None):
    """
    Certifies a set of test points under L_inf (weighted-L-infinity over
    numeric AND categorical features, fixed 0.5 categorical-switch cost).
    Defined and computed for EVERY dataset -- no fix_cat_L_inf-style
    restriction -- including multiclass (n_classes > 2, e.g. compas), via
    the SAME pairwise-AddTree decomposition robustness/variant_b.py's
    compute_rob_l0 uses (robustness/multiclass.py). See attack_distance_mixed
    / module docstring for verdict semantics; see variant_a.py's
    compute_rob_inf docstring for the n_addtree_disagreements / caches_out
    conventions, reused identically here.
    """
    if n_params is not None and n_params > max_nodes:
        return {
            "skipped": True,
            "reason": (
                f"AddTree too large for Z3 encoding (n_params={n_params} > "
                f"max_nodes={max_nodes})"
            ),
            "n_samples": 0, "n_correct": None, "n_total": int(len(y_test)),
            "rob_mixed_mean": None, "rob_mixed_std": None, "per_sample": [],
        }

    numeric_features, cat_blocks = get_layout(dataset, seed=seed)
    weights = compute_feature_weights(numeric_features)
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
            numeric_features=numeric_features, cat_blocks=cat_blocks, weights=weights,
        )

    per_sample = []
    for i in chosen:
        pred_i = int(preds[i])
        res = attack_distance_mixed(
            pairwise_cache, predict_fn, X_test_bucket[i], pred_i, n_classes,
            numeric_features, cat_blocks, weights,
            max_time=max_time, per_query_timeout=per_query_timeout,
        )
        res["test_index"] = int(i)
        per_sample.append(res)

    summary = _summarize_variant_c(per_sample, y_test, correct_idx, skipped_incorrect)
    summary["n_addtree_disagreements"] = n_addtree_disagreements
    return summary


def _summarize_variant_c(per_sample, y_test, correct_idx, skipped_incorrect):
    distances = np.array([r["distance"] for r in per_sample if not r["robust"]])
    search_times = np.array([r["search_time_s"] for r in per_sample])
    n_robust = sum(1 for r in per_sample if r["robust"])
    return {
        "n_samples": len(per_sample),
        "n_correct": int(len(correct_idx)),
        "n_total": int(len(y_test)),
        "rob_mixed_mean": float(distances.mean()) if len(distances) else None,
        "rob_mixed_std": float(distances.std()) if len(distances) else None,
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

def reachable_distance_levels_lgn(numeric_specs, weights, example, cat_specs):
    """LGN counterpart to reachable_distance_levels -- identical in spirit,
    but computes each numeric feature's achievable cost from RANK
    (popcount) distance rather than a raw value lookup, mirroring
    variant_a.py's numeric_budget_constraint / max_bucket_moves convention
    (see that module's saturation_delta docstring: rank distance == value
    distance here since every dataset's bucket codes are consecutive
    integers, so both sides compute the identical level set)."""
    levels = {0.0}
    for feat in numeric_specs:
        w = weights[feat.name]
        orig_pc = _orig_popcount(example, feat)
        for m in range(len(feat.values)):
            levels.add(abs(m - orig_pc) * w)
    if cat_specs:
        levels.add(CATEGORICAL_SWITCH_COST)
    return np.array(sorted(levels))


def _mixed_delta_lgn(example, xp, numeric_specs, cat_specs, weights):
    """LGN counterpart to _mixed_delta -- see that function's docstring."""
    costs = [0.0]
    for feat in numeric_specs:
        orig_pc = _orig_popcount(example, feat)
        xp_pc = int(round(float(np.sum(xp[feat.start:feat.start + feat.width]))))
        costs.append(abs(xp_pc - orig_pc) * weights[feat.name])
    for block in cat_specs:
        orig = example[block.start:block.start + block.length]
        new = xp[block.start:block.start + block.length]
        if not np.allclose(orig, new, atol=1e-6):
            costs.append(CATEGORICAL_SWITCH_COST)
    return max(costs)


class LgnVariantCSearch:
    """LGN counterpart to DiscreteMixedSearch, mirroring it step-for-step
    against a plain-z3 CachedLgnCircuit -- see that class's docstring and
    the module docstring's Multiclass section. Unlike the tree side, ONE
    circuit serves every class, so other_classes just selects which
    flip_constraint to try at each query, no separate verifier per pair."""

    def __init__(self, circuit, model, in_dim, example_bits, pred_class, other_classes,
                 numeric_specs, cat_specs, weights,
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
        self.max_time = max_time
        self.per_query_timeout = per_query_timeout
        self.generated_examples = []
        self.n_queries = 0
        self.search_time_s = None
        self.flip_to_class = None
        self._orig_pcs = {feat.name: _orig_popcount(self.example, feat) for feat in numeric_specs}
        self.levels = reachable_distance_levels_lgn(numeric_specs, weights, self.example, cat_specs)
        self._numeric_domain_constraints = [
            numeric_domain_constraint(circuit, feat) for feat in numeric_specs
            if not circuit.numeric_domain_already_asserted(feat.name)
        ]
        self._pin_constraints = [cat_pin_constraint(circuit, block, self.example) for block in cat_specs]
        self._flip_constraints = {
            other: flip_constraint(circuit, pred_class, other) for other in self.other_classes
        }

    def _query(self, delta, timeout_s):
        cs_common = [
            numeric_budget_constraint(self.circuit, feat, self._orig_pcs[feat.name],
                                       self.weights[feat.name], delta)
            for feat in self.numeric_specs
        ]
        cs_common += self._numeric_domain_constraints
        if delta >= CATEGORICAL_SWITCH_COST - 1e-9:
            cs_common += [
                lgn_cat_domain_constraint(self.circuit, block,
                                          orig=self.example[block.start:block.start + block.length])
                for block in self.cat_specs
            ]
        else:
            cs_common += self._pin_constraints

        for other in self.other_classes:
            cs = cs_common + [self._flip_constraints[other]]
            res = self.circuit.check(cs, timeout_s)
            if res == z3.unknown:
                raise RuntimeError(_TIMEOUT_ERROR.format(
                    timeout=timeout_s, side="LGN", delta=delta))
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
        levels = self.levels
        top = len(levels) - 1

        xp = self._query(float(levels[top]), self.per_query_timeout)
        if xp is None:
            self.search_time_s = time.perf_counter() - t_start
            return {"robust": True, "distance": None, "lower": float(levels[top])}

        lo, hi = 0, top
        while lo + 1 < hi:
            if self.max_time is not None and time.perf_counter() - t_start > self.max_time:
                break
            mid = (lo + hi) // 2
            xp_mid = self._query(float(levels[mid]), self.per_query_timeout)
            if xp_mid is None:
                lo = mid
            else:
                hi = mid

        self.search_time_s = time.perf_counter() - t_start
        return {"robust": False, "distance": float(levels[hi]), "lower": float(levels[lo])}


def single_query_at_budget_mixed_lgn(circuit, model, in_dim, example_bits, pred_class, other_class,
                                      numeric_specs, cat_specs, weights, budget_t, timeout_s):
    """LGN counterpart to single_query_at_budget_mixed -- binary only (a
    single other_class), matching robustness/audit.py's own restriction;
    see that function's docstring."""
    example = np.asarray(example_bits, dtype=np.float64)
    cs = []
    for feat in numeric_specs:
        if not circuit.numeric_domain_already_asserted(feat.name):
            cs.append(numeric_domain_constraint(circuit, feat))
        orig_pc = _orig_popcount(example, feat)
        cs.append(numeric_budget_constraint(circuit, feat, orig_pc, weights[feat.name], budget_t))
    if budget_t >= CATEGORICAL_SWITCH_COST - 1e-9:
        cs += [
            lgn_cat_domain_constraint(circuit, block, orig=example[block.start:block.start + block.length])
            for block in cat_specs
        ]
    else:
        cs += [cat_pin_constraint(circuit, block, example) for block in cat_specs]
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


def attack_distance_mixed_lgn(circuit, model, in_dim, example_bits, pred_class, n_classes,
                               numeric_specs, cat_specs, weights,
                               max_time=None, per_query_timeout=60.0):
    """LGN counterpart to attack_distance_mixed -- n_classes (not a single
    other_class) mirroring robustness/variant_b.py's attack_l0_lgn
    signature exactly; other_classes computed internally."""
    other_classes = [c for c in range(n_classes) if c != pred_class]
    search = LgnVariantCSearch(
        circuit, model, in_dim, example_bits, pred_class, other_classes,
        numeric_specs, cat_specs, weights,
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


def compute_rob_mixed_lgn(dataset, model, meta, X_test_bits, y_test, n_classes=2,
                           n_samples=50, seed=0, sample_indices=None,
                           max_time=None, per_query_timeout=60.0,
                           encoding_size=10, caches_out=None):
    """
    LGN counterpart to compute_rob_mixed. Requires a THERMOMETER-encoded
    checkpoint, same rationale as compute_rob_inf_lgn (Hamming distance ==
    bucket distance only holds for thermometer, not one-hot). n_classes:
    see attack_distance_mixed_lgn -- multiclass (compas) needs no separate
    code path here (unlike the tree side), since one shared circuit serves
    every class.
    """
    numeric_encoding = meta["numeric_encoding"]
    if numeric_encoding != "thermometer":
        raise ValueError(
            f"L_inf requires a THERMOMETER-encoded checkpoint -- Hamming "
            f"distance == bucket distance only holds for thermometer "
            f"encoding, not one-hot. Got numeric_encoding={numeric_encoding!r} "
            f"in checkpoint meta."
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
        res = attack_distance_mixed_lgn(
            circuit, model, in_dim, X_test_bits[i], pred_i, n_classes,
            numeric_specs, cat_specs, weights,
            max_time=max_time, per_query_timeout=per_query_timeout,
        )
        res["test_index"] = int(i)
        per_sample.append(res)

    return _summarize_variant_c(per_sample, y_test, correct_idx, skipped_incorrect)
