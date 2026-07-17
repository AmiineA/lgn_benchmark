"""
Variant B -- "L0" (feature-block count): the minimal number of feature
BLOCKS (a numeric feature or a one-hot categorical block, each counted as
exactly one unit regardless of type) that must change to flip a prediction.
Always computed for every dataset -- unlike Variant A, there's no dataset
where this metric is undefined (it doesn't need a per-feature weight or a
continuous span, just "how many blocks were touched").

The tree-side (_all_blocks/attack_l0/compute_rob_l0) and LGN-side
(_all_blocks_lgn/attack_l0_lgn/compute_rob_l0_lgn) implementations sit side
by side in this file for the same reason as robustness/variant_a.py: they
are the same linear k-scan over the same block abstraction, just encoded
against a CachedTreeVerifier vs. a CachedLgnCircuit.

Encoding: a cardinality constraint (z3.AtMost) over one "changed_b" boolean
per block, rather than enumerating which specific subset of blocks changes
(combinatorial in k). Per attacked point, k is scanned from 1 upward and the
search stops at the first SAT -- since d (block count) is small (6-9 here)
and SAT(k) is monotone in k (a flip achievable with a size-k changed-set is
also achievable with any superset), this gives the EXACT minimal L0 value,
not an approximated bound.

Incremental k-scan: the changed_b boolean DEFINITIONS (and their domain
constraints) don't depend on k or on which other_class is being tried --
only the final z3.AtMost(*changed_bools, k) term and the flip-direction
constraint do. Building the defs once per (point, [tree: other_class]) and
reusing them across the whole k range turns what would otherwise be a full
rebuild per query into a rebuild only when the verifier/context actually
changes (once per other_class for trees, since each pairwise AddTree has
its own Z3 context; once per point for LGN, since every class shares the
same gate circuit).

Censoring (see robustness/variant_a.py's module docstring for the parallel
Variant A treatment): exhausting every k up to d without a flip has two
different meanings that the raw "k=None" result used to conflate:
  - outcome="exhausted", exact=True  -- every (k', other) with k' <= d was
    CONCLUSIVELY resolved UNSAT (no timeouts anywhere): the point is
    unconditionally robust to any perturbation of the valid input space at
    all -- the best possible outcome, not a missing/failed result.
  - outcome="exhausted", exact=False -- the scan finished, but some
    per-query timeouts occurred along the way: likely robust, but not
    certain (a timed-out smaller k might have been a missed flip).
  - outcome="timed_out" -- the OUTER max_time wall-clock budget was hit
    mid-scan: fully inconclusive, unlike the two "exhausted" cases above.
compute_rob_l0/compute_rob_l0_lgn report rob_l0_mean/std over WITNESSED k
values only (as before), plus rob_l0_mean_censored/std_censored, which
additionally imputes d+1 for every "exhausted, exact" point -- a lower
bound on the true mean, since a truly-unbreakable point is at least as
robust as anything found, but its exact distance beyond d is unknown.
"""

import time

import numpy as np
import torch
import z3

from veritas.smt import VerifierTimeout
import veritas

from lgn_benchmark.robustness.sampling import select_sample_indices
from lgn_benchmark.robustness.tree_verifier import (
    get_layout, calibrate_addtree, validate_adversarial_example,
    CachedTreeVerifier, build_verifier_cache, DEFAULT_MAX_NODES,
)
from lgn_benchmark.robustness.lgn_circuit import (
    _bits_of, numeric_domain_constraint, cat_domain_constraint, flip_constraint,
    validate_adversarial_example_lgn, lgn_layout, CachedLgnCircuit,
)


def _l0_result(k, flip_to_class, outcome, n_timeouts, n_queries, d, start_time):
    return {
        "k": k, "flip_to_class": flip_to_class, "outcome": outcome,
        "exact": n_timeouts == 0, "witnessed": outcome == "flipped",
        "n_timeouts": n_timeouts, "n_queries": n_queries, "d": d,
        "search_time_s": time.time() - start_time,
    }


def _summarize_variant_b(per_sample, y_test, correct_idx, skipped_incorrect):
    ks_witnessed = np.array([r["k"] for r in per_sample if r["witnessed"]], dtype=np.float64)
    n_unflippable_exhausted = sum(
        1 for r in per_sample if r["outcome"] == "exhausted" and r["exact"]
    )
    n_inconclusive_timeout = sum(
        1 for r in per_sample
        if not r["witnessed"] and not (r["outcome"] == "exhausted" and r["exact"])
    )
    censored_values = list(ks_witnessed) + [
        r["d"] + 1 for r in per_sample if r["outcome"] == "exhausted" and r["exact"]
    ]
    censored_values = np.array(censored_values, dtype=np.float64)
    search_times = np.array([r["search_time_s"] for r in per_sample])
    return {
        "n_samples": len(per_sample),
        "n_correct": int(len(correct_idx)),
        "n_total": int(len(y_test)),
        "rob_l0_mean": float(ks_witnessed.mean()) if len(ks_witnessed) else None,
        "rob_l0_std": float(ks_witnessed.std()) if len(ks_witnessed) else None,
        "rob_l0_mean_censored": float(censored_values.mean()) if len(censored_values) else None,
        "rob_l0_std_censored": float(censored_values.std()) if len(censored_values) else None,
        "n_witnessed": sum(1 for r in per_sample if r["witnessed"]),
        "n_unflippable_exhausted": n_unflippable_exhausted,
        "n_inconclusive_timeout": n_inconclusive_timeout,
        "n_timeouts_total": sum(r["n_timeouts"] for r in per_sample),
        "search_time_mean_s": float(search_times.mean()) if len(search_times) else None,
        "skipped_incorrect": skipped_incorrect,
        "per_sample": per_sample,
    }


# ---------------------------------------------------------------------------
# Tree side
# ---------------------------------------------------------------------------

def _all_blocks(numeric_features, cat_blocks, example):
    blocks = []
    for feat in numeric_features:
        blocks.append({
            "name": feat.name, "kind": "numeric", "indices": [feat.index],
            "orig": [float(example[feat.index])],
            "valid_values": [float(v) for v in feat.values],
        })
    for block in cat_blocks:
        idx = list(range(block.start, block.start + block.length))
        blocks.append({
            "name": block.name, "kind": "categorical", "indices": idx,
            "orig": [float(example[i]) for i in idx], "length": block.length,
        })
    return blocks


def _domain_constraint(raw_vars, block):
    """A block that's allowed to change must still land on a VALID value --
    a valid ordinal bucket code (numeric) or a valid one-hot assignment
    (categorical) -- not just "anything differing from the original". Also
    allows the all-zero assignment IFF the block's original value was
    itself already all-zero: the tree layouts fit
    OneHotEncoder(handle_unknown="ignore") on a TRAIN-ONLY split, so a test
    row with a category absent from that split legitimately encodes as
    all-zero -- not a real one-hot category, but an unavoidable input the
    tree model can and does receive. Without this, "unchanged" would
    directly contradict the domain constraint for such a block, forcing the
    solver to always count it as changed regardless of k."""
    if block["kind"] == "numeric":
        return z3.Or(*[raw_vars[0] == v for v in block["valid_values"]])
    options = [
        z3.And(*[xv == (1.0 if i == c else 0.0) for i, xv in enumerate(raw_vars)])
        for c in range(block["length"])
    ]
    if all(abs(v) < 1e-9 for v in block["orig"]):
        options.append(z3.And(*[xv == 0.0 for xv in raw_vars]))
    return z3.Or(*options)


def _changed_defs(cached_verifier, blocks):
    """Per block: a fresh boolean 'changed_b' defined as NOT(block
    unchanged), AND a domain-validity constraint (see _domain_constraint).
    Built ONCE per (point, verifier) pair and reused across the whole
    k-scan for that verifier (see module docstring)."""
    ctx = cached_verifier.ctx
    changed_bools = []
    defs = []
    for b_idx, block in enumerate(blocks):
        raw_vars = [cached_verifier.xvar(i).get() for i in block["indices"]]
        unchanged = z3.And(*[xv == ov for xv, ov in zip(raw_vars, block["orig"])])
        cb = z3.Bool(f"changed_{b_idx}", ctx)
        defs.append(cb == z3.Not(unchanged, ctx))
        defs.append(_domain_constraint(raw_vars, block))
        changed_bools.append(cb)
    return changed_bools, defs


def _bisect_l0(d, probe):
    """
    Shared control flow for BOTH the tree and LGN k-scans (item 2.3):
    probe(k) -> (status, other_class_or_None, had_timeout_this_probe) where
    probe tries every other_class at this k, short-circuiting on the first
    SAT (same inner-loop body the linear scan below uses), and status is
    "sat" (some other_class flips within k changes), "unsat" (every
    other_class confirmed not-flippable within k), or "wall" (the overall
    max_time wall-clock budget was hit mid-probe). had_timeout_this_probe is
    True if a per-query solver timeout occurred anywhere during this probe,
    even if a LATER other_class then returned a genuine SAT.

    SAT(k) is monotone in k (module docstring), so ordinary integer
    bisection over [0, d] finds the smallest true k in O(log d) probes
    instead of the linear scan's O(d) -- PROVIDED every probe consulted is
    trustworthy. A timeout-contaminated "unsat" is NOT trustworthy (the real
    answer might be "sat"; a timeout just means the solver didn't resolve it
    in time), so bisection cannot safely narrow past one -- doing so anyway
    could report a k larger than the true minimum, the same "timeouts make
    the model look falsely more robust" failure item 1.1 eliminates on the
    Variant A side. Rather than patch a partially-resolved bisection back
    together, any such contamination aborts bisection entirely and asks the
    caller to re-run its already-proven-sound linear scan from k=1 (reusing
    the same probe/counters, so this redoes a few queries bisection already
    made -- acceptable, since per-query timeouts are the uncommon case these
    small circuits/small pairwise AddTrees are tuned to avoid).

    Returns (status, k, other, certified):
      ("exhausted", None, None, True)           -- k=d itself confirmed unsat.
      ("timed_out", None, None, True)            -- wall-clock hit, no witness yet.
      ("fallback_to_linear", None, None, False)  -- a timeout-contaminated
                                                     probe occurred; caller
                                                     should re-scan linearly
                                                     from k=1.
      ("flipped", k, other, certified)           -- witnessed flip at the
                                                     smallest k bisection
                                                     found; certified=False
                                                     only when the wall-clock
                                                     budget cut the
                                                     minimality search short
                                                     (a real witness, just
                                                     not proven smallest).
    """
    status, other, had_timeout = probe(d)
    if status == "wall":
        return "timed_out", None, None, True
    if status == "unsat":
        if had_timeout:
            return "fallback_to_linear", None, None, False
        return "exhausted", None, None, True

    best_k, best_other = d, other
    lo, hi = 0, d
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        status, other, had_timeout = probe(mid)
        if status == "wall":
            return "flipped", best_k, best_other, False
        if status == "sat":
            best_k, best_other = mid, other
            hi = mid
        elif had_timeout:
            return "fallback_to_linear", None, None, False
        else:
            lo = mid
    return "flipped", best_k, best_other, True


def attack_l0(pairwise_cache, predict_fn, example, pred_class, n_classes,
              numeric_features, cat_blocks, max_time=15.0, per_query_timeout=2.0,
              k_scan="linear"):
    """
    Finds the minimal L0 distance: for each k tries every other class in
    turn (binary: n_classes=2 has exactly one other class).

    k_scan="linear" (default): scans k = 1, 2, ..., d and returns the first
    (k, other_class) that is SAT -- the exact minimal L0 distance, O(d)
    solver queries in the worst case. This remains the default because it
    hasn't been benchmarked against "binary" on real per-query cost yet
    (small-k UNSATs are often the cheapest queries here, so a full linear
    scan isn't necessarily slower in practice despite the larger query
    count -- see item 2.3).

    k_scan="binary": integer-bisects k instead (see _bisect_l0) -- O(log d)
    queries when no per-query timeout occurs, identical (k, other_class,
    outcome) result to "linear" in that case (monotonicity of SAT(k) makes
    the two searches find the same minimum), falling back to "linear"'s own
    code path (not a re-derivation of it) the moment a timeout is hit, so it
    is never less sound than "linear".

    See module docstring for the outcome/exact fields' meaning when no flip
    is found.
    """
    blocks = _all_blocks(numeric_features, cat_blocks, example)
    d = len(blocks)
    other_classes = [c for c in range(n_classes) if c != pred_class]

    # changed_b defs depend only on the point and the verifier/context, not
    # on k -- built once per other_class, reused across the whole k-scan.
    defs_by_other = {}
    for other in other_classes:
        cached = pairwise_cache[(pred_class, other)]
        changed_bools, defs = _changed_defs(cached, blocks)
        defs_by_other[other] = (cached, changed_bools, defs)

    start = time.time()
    n_timeouts = 0
    n_queries = 0

    def _probe(k):
        nonlocal n_timeouts, n_queries
        had_timeout = False
        for other in other_classes:
            if time.time() - start > max_time:
                return "wall", None, had_timeout
            cached, changed_bools, defs = defs_by_other[other]
            constraints = defs + [z3.AtMost(*changed_bools, k)]
            try:
                res = cached.check(constraints, per_query_timeout)
            except VerifierTimeout:
                n_timeouts += 1
                n_queries += 1
                had_timeout = True
                continue
            n_queries += 1
            if str(res) == "SAT":
                m = cached.model()
                xp = np.array([m["xs"][i] for i in range(cached.n_features)])
                validate_adversarial_example(
                    xp, pred_class, predict_fn, numeric_features, cat_blocks,
                    orig_example=np.asarray(example),
                )
                return "sat", other, had_timeout
        return "unsat", None, had_timeout

    if k_scan == "binary":
        status, k, other, certified = _bisect_l0(d, _probe)
        if status == "exhausted":
            return _l0_result(None, None, "exhausted", n_timeouts, n_queries, d, start)
        if status == "timed_out":
            return _l0_result(None, None, "timed_out", n_timeouts, n_queries, d, start)
        if status == "flipped":
            res = _l0_result(k, other, "flipped", n_timeouts, n_queries, d, start)
            if not certified:
                res["exact"] = False
            return res
        # status == "fallback_to_linear": fall through to the linear scan,
        # reusing _probe/its counters (so no queries or bookkeeping are lost).

    for k in range(1, d + 1):
        status, other, _had_timeout = _probe(k)
        if status == "wall":
            return _l0_result(None, None, "timed_out", n_timeouts, n_queries, d, start)
        if status == "sat":
            return _l0_result(k, other, "flipped", n_timeouts, n_queries, d, start)
    # Exhausted every k up to d without a flip -- see module docstring for
    # what "exhausted" + exact/not-exact means.
    return _l0_result(None, None, "exhausted", n_timeouts, n_queries, d, start)


def single_query_at_k(pairwise_cache, predict_fn, example, pred_class, other_class,
                       numeric_features, cat_blocks, k, timeout_s):
    """
    Timer 2 (audit query): a single, standalone, timed query at a
    caller-supplied fixed k, reusing an already-built pairwise_cache -- no
    k-scan, no re-encoding.

    Returns a TRI-STATE result: ("sat", xp, elapsed_s) | ("unsat", None,
    elapsed_s) | ("timeout", None, elapsed_s).
    """
    blocks = _all_blocks(numeric_features, cat_blocks, example)
    cached = pairwise_cache[(pred_class, other_class)]
    changed_bools, defs = _changed_defs(cached, blocks)
    constraints = defs + [z3.AtMost(*changed_bools, k)]
    t0 = time.time()
    try:
        res = cached.check(constraints, timeout_s)
    except VerifierTimeout:
        return "timeout", None, time.time() - t0
    elapsed = time.time() - t0
    if str(res) != "SAT":
        return "unsat", None, elapsed
    m = cached.model()
    xp = np.array([m["xs"][i] for i in range(cached.n_features)])
    validate_adversarial_example(xp, pred_class, predict_fn, numeric_features, cat_blocks,
                                  orig_example=np.asarray(example))
    return "sat", xp, elapsed


def compute_rob_l0(dataset, clf, X_test_bucket, y_test, n_classes=2,
                    n_samples=50, seed=0, sample_indices=None,
                    max_time=15.0, per_query_timeout=2.0,
                    n_params=None, max_nodes=DEFAULT_MAX_NODES, k_scan="linear"):
    """L0 counterpart to robustness.variant_a.compute_rob_inf. Returns
    per-point exact minimal feature-touch counts plus summary stats -- see
    module docstring for the censored-mean/outcome fields. k_scan: see
    attack_l0's docstring ("linear" default, or "binary")."""
    if n_params is not None and n_params > max_nodes:
        return {
            "skipped": True,
            "reason": (
                f"AddTree too large for Z3 encoding (n_params={n_params} > "
                f"max_nodes={max_nodes})"
            ),
            "n_samples": 0, "n_correct": None, "n_total": int(len(y_test)),
            "rob_l0_mean": None, "rob_l0_std": None, "per_sample": [],
        }

    numeric_features, cat_blocks = get_layout(dataset, seed=seed)
    n_features = X_test_bucket.shape[1]

    if n_classes == 2:
        at = veritas.get_addtree(clf)
        calibrate_addtree(clf, at, X_test_bucket)
        predict_fn = lambda xp: int(at.eval(xp.reshape(1, -1))[0, 0] > 0)
        # Same direct/negated, strict/non-strict tie-break convention as
        # Variant A's build_verifier_cache -- reused directly since a
        # binary pairwise_cache IS exactly {(0,1): direct, (1,0): negated}.
        vc = build_verifier_cache(at, n_features, base_timeout=per_query_timeout)
        pairwise_cache = {(0, 1): vc[0], (1, 0): vc[1]}
    else:
        from lgn_benchmark.robustness.multiclass import (
            get_multiclass_addtree, verify_multiclass_addtree, build_pairwise_addtree,
        )
        at = get_multiclass_addtree(clf)
        verify_multiclass_addtree(clf, at, X_test_bucket)
        predict_fn = lambda xp: int(np.argmax(at.eval(xp.reshape(1, -1))[0]))
        pairwise_cache = {}
        for i_cls in range(n_classes):
            for j_cls in range(n_classes):
                if i_cls == j_cls:
                    continue
                # strict `>` when the OTHER class (j_cls) is a higher index
                # than pred (i_cls) -- a tie stays with the lower index, not
                # a flip; non-strict `>=` when j_cls < i_cls -- a tie
                # resolves TO the lower index j_cls, a real flip. Matches
                # robustness.lgn_circuit.flip_constraint's convention.
                pairwise_cache[(i_cls, j_cls)] = CachedTreeVerifier(
                    build_pairwise_addtree(at, i_cls, j_cls), n_features,
                    base_timeout=per_query_timeout, strict=(j_cls > i_cls),
                )

    preds = clf.predict(X_test_bucket)
    correct_idx = np.where(preds == y_test)[0]
    chosen, skipped_incorrect = select_sample_indices(correct_idx, n_samples, seed, sample_indices)

    per_sample = []
    for i in chosen:
        pred_i = int(preds[i])
        res = attack_l0(
            pairwise_cache, predict_fn, X_test_bucket[i], pred_i, n_classes,
            numeric_features, cat_blocks, max_time=max_time,
            per_query_timeout=per_query_timeout, k_scan=k_scan,
        )
        res["test_index"] = int(i)
        per_sample.append(res)

    return _summarize_variant_b(per_sample, y_test, correct_idx, skipped_incorrect)


# ---------------------------------------------------------------------------
# LGN side
# ---------------------------------------------------------------------------

def _all_blocks_lgn(numeric_specs, cat_specs, example):
    """Uniform block view over LGN bit-spans. Keeps the original spec
    object (NumericBitSpec/CatBitSpec) per block so domain constraints can
    be built via the canonical robustness.lgn_circuit functions directly,
    rather than re-deriving the same enumeration here."""
    blocks = []
    for feat in numeric_specs:
        blocks.append({
            "name": feat.name, "kind": "numeric", "spec": feat,
            "start": feat.start, "width": feat.width,
            "orig": example[feat.start:feat.start + feat.width].copy(),
        })
    for block in cat_specs:
        blocks.append({
            "name": block.name, "kind": "categorical", "spec": block,
            "start": block.start, "width": block.length,
            "orig": example[block.start:block.start + block.length].copy(),
        })
    return blocks


def _block_domain_constraint_lgn(circuit, block):
    if block["kind"] == "numeric":
        # Already asserted PERMANENTLY in CachedLgnCircuit.__init__ when the
        # circuit was built with numeric_specs (see that class's docstring
        # and item 2.1) -- re-adding it here would just waste formula-
        # construction time on an already-true fact. Falls back to building
        # it fresh (still correct, just not free) for a circuit that wasn't
        # given numeric_specs at construction time.
        if circuit.numeric_domain_already_asserted(block["spec"].name):
            return z3.BoolVal(True)
        return numeric_domain_constraint(circuit, block["spec"])
    return cat_domain_constraint(circuit, block["spec"], orig=block["orig"])


def _changed_defs_lgn(circuit, blocks):
    """Built ONCE per attacked point -- unlike trees, every class shares
    the same z3 context here, so (unlike the tree side) this is reused
    across BOTH the k-scan AND the other_class loop (see module docstring)."""
    changed_bools = []
    defs = []
    for b_idx, block in enumerate(blocks):
        bits = _bits_of(circuit, block["start"], block["width"])
        orig = [bool(round(float(v))) for v in block["orig"]]
        unchanged = z3.And(*[b == o for b, o in zip(bits, orig)])
        cb = z3.Bool(f"changed_{b_idx}")
        defs.append(cb == z3.Not(unchanged))
        defs.append(_block_domain_constraint_lgn(circuit, block))
        changed_bools.append(cb)
    return changed_bools, defs


def _extract_xp_lgn(circuit, m, in_dim):
    return np.array([
        1.0 if z3.is_true(m.eval(circuit.xvar(i), model_completion=True)) else 0.0
        for i in range(in_dim)
    ])


def attack_l0_lgn(circuit, model, in_dim, example_bits, pred_class, n_classes,
                   numeric_specs, cat_specs, max_time=15.0, per_query_timeout=2.0,
                   k_scan="linear"):
    """LGN counterpart to attack_l0 -- same block abstraction and same
    k_scan="linear"/"binary" choice (see attack_l0's docstring), encoded
    against the plain-z3 CachedLgnCircuit instead of a CachedTreeVerifier."""
    example = np.asarray(example_bits, dtype=np.float64)
    blocks = _all_blocks_lgn(numeric_specs, cat_specs, example)
    d = len(blocks)
    other_classes = [c for c in range(n_classes) if c != pred_class]

    changed_bools, defs = _changed_defs_lgn(circuit, blocks)

    start = time.time()
    n_timeouts = 0
    n_queries = 0

    def _probe(k):
        nonlocal n_timeouts, n_queries
        had_timeout = False
        for other in other_classes:
            if time.time() - start > max_time:
                return "wall", None, had_timeout
            cs = defs + [z3.AtMost(*changed_bools, k), flip_constraint(circuit, pred_class, other)]
            res = circuit.check(cs, per_query_timeout)
            n_queries += 1
            if res == z3.unknown:
                n_timeouts += 1
                had_timeout = True
                continue
            if res == z3.sat:
                xp = _extract_xp_lgn(circuit, circuit.model(), in_dim)
                validate_adversarial_example_lgn(
                    xp, pred_class, model, in_dim, numeric_specs, cat_specs, orig_example=example,
                )
                return "sat", other, had_timeout
        return "unsat", None, had_timeout

    if k_scan == "binary":
        status, k, other, certified = _bisect_l0(d, _probe)
        if status == "exhausted":
            return _l0_result(None, None, "exhausted", n_timeouts, n_queries, d, start)
        if status == "timed_out":
            return _l0_result(None, None, "timed_out", n_timeouts, n_queries, d, start)
        if status == "flipped":
            res = _l0_result(k, other, "flipped", n_timeouts, n_queries, d, start)
            if not certified:
                res["exact"] = False
            return res
        # status == "fallback_to_linear": fall through, reusing _probe/counters.

    for k in range(1, d + 1):
        status, other, _had_timeout = _probe(k)
        if status == "wall":
            return _l0_result(None, None, "timed_out", n_timeouts, n_queries, d, start)
        if status == "sat":
            return _l0_result(k, other, "flipped", n_timeouts, n_queries, d, start)
    return _l0_result(None, None, "exhausted", n_timeouts, n_queries, d, start)


def single_query_at_k_lgn(circuit, model, in_dim, example_bits, pred_class, other_class,
                           numeric_specs, cat_specs, k, timeout_s):
    """Timer 2 (audit query) for L0: one timed query at a caller-supplied
    fixed k, reusing an already-built CachedLgnCircuit. Tri-state, and
    validated the same way attack_l0_lgn's SAT results are (an earlier
    version of this function skipped validation, unlike the tree-side
    single_query_at_k -- fixed for symmetry)."""
    example = np.asarray(example_bits, dtype=np.float64)
    blocks = _all_blocks_lgn(numeric_specs, cat_specs, example)
    changed_bools, defs = _changed_defs_lgn(circuit, blocks)
    cs = defs + [z3.AtMost(*changed_bools, k), flip_constraint(circuit, pred_class, other_class)]
    t0 = time.time()
    res = circuit.check(cs, timeout_s)
    elapsed = time.time() - t0
    if res == z3.unknown:
        return "timeout", None, elapsed
    if res != z3.sat:
        return "unsat", None, elapsed
    xp = _extract_xp_lgn(circuit, circuit.model(), in_dim)
    validate_adversarial_example_lgn(xp, pred_class, model, in_dim, numeric_specs, cat_specs,
                                      orig_example=example)
    return "sat", xp, elapsed


def compute_rob_l0_lgn(dataset, model, meta, X_test_bits, y_test, n_classes=2,
                        n_samples=50, seed=0, sample_indices=None,
                        max_time=15.0, per_query_timeout=2.0,
                        encoding_size=10, k_scan="linear"):
    """LGN counterpart to compute_rob_l0 (Variant B). Either numeric
    encoding is valid here -- L0 counts blocks, not bit-flips.

    Takes an already-loaded (model, meta) pair (see
    lgn_benchmark.models.lgn.load_lgn_checkpoint), same rationale as
    compute_rob_inf_lgn."""
    numeric_encoding = meta["numeric_encoding"]
    in_dim = meta["in_dim"]

    numeric_specs, cat_specs = lgn_layout(
        dataset, numeric_encoding=numeric_encoding, seed=seed, encoding_size=encoding_size,
    )

    X_test_bits = np.asarray(X_test_bits, dtype=np.float64)
    with torch.no_grad():
        X_t = torch.tensor(X_test_bits, dtype=torch.float32).round()
        preds = model(X_t).argmax(-1).numpy()
    correct_idx = np.where(preds == y_test)[0]
    chosen, skipped_incorrect = select_sample_indices(correct_idx, n_samples, seed, sample_indices)

    circuit = CachedLgnCircuit(model, in_dim, base_timeout_s=per_query_timeout, numeric_specs=numeric_specs)

    per_sample = []
    for i in chosen:
        pred_i = int(preds[i])
        res = attack_l0_lgn(
            circuit, model, in_dim, X_test_bits[i], pred_i, n_classes,
            numeric_specs, cat_specs, max_time=max_time,
            per_query_timeout=per_query_timeout, k_scan=k_scan,
        )
        res["test_index"] = int(i)
        per_sample.append(res)

    return _summarize_variant_b(per_sample, y_test, correct_idx, skipped_incorrect)
