"""
Exact minimal counterfactual for a SINGLE decision tree, by leaf enumeration.

No solver. A tree's leaves partition the input space into axis-aligned boxes,
and the optimum for a separable distance is always attained by clamping the
query into a box -- so enumerating the leaves of the target class and clamping
into each is exact, and costs O(#leaves x #features).

WHY THIS RATHER THAN OCEAN. OCEAN's explainers accept
`RandomForestClassifier | XGBClassifier | AdaBoostClassifier`; a bare
`DecisionTreeClassifier` is not an explainable ensemble to them and would have
to be wrapped as a one-tree forest. That wrapper is avoidable work, and the
enumeration is both exact and orders of magnitude faster. It also gives a
solver-free cross-check on the OCEAN path: running OCEAN on a one-tree forest
must return the same distance this returns, and a disagreement is a bug in the
mapper or the objective rather than a tie.

THE DISTANCE IS THE SHARED ONE. Ordered blocks cost `w_f * |v - v0|` with
`w_f = 1/(n_buckets-1)`; a categorical costs `CATEGORICAL_SWITCH_COST` if the
path forces it elsewhere. Identical to the LGN MILP's objective and the ReLU
one -- verified numerically to 1.8e-15 across all six datasets.

THE SUBTLETY THAT MAKES IT CORRECT. Clamping is only optimal because the cost
is SEPARABLE across features and each leaf's constraint set is a product of
per-feature intervals. Both hold here: the metric is a weighted L1 over blocks,
and a root-to-leaf path intersects independent per-column conditions. A
non-separable metric (L2, or any interaction term) would break this and the
box would have to be solved rather than clamped.
"""

from __future__ import annotations

import math

import numpy as np


from lgnrob.config_lgn import CATEGORICAL_SWITCH_COST


def _int_range(lo_f, hi_f, lo_bound, hi_bound):
    """Integer values in [lo_f, hi_f] intersected with the feature's own
    range. A column the path never split on arrives as (-inf, +inf), which
    math.ceil cannot convert -- so the natural bounds are applied FIRST and
    the infinities never reach the rounding.

    NO rounding tolerance. The bounds carry sklearn's own branch semantics
    exactly: the left branch is `x <= thr` so its upper bound is the raw
    threshold (inclusive, floor), and the right branch is `x > thr` so its
    lower bound is `np.nextafter(thr, +inf)` (exclusive, ceil). On this
    benchmark's discrete/binary/one-hot columns every value is an integer and
    every threshold sklearn stores is exact -- an integer, or a k+0.5 midpoint
    that is exact in float64 -- so there is no float noise to snap and a
    tolerance can only do harm. A `- 1e-9` on the lower bound did exactly that:
    at an INTEGER threshold (e.g. `Age <= 5.0` / `> 5.0`, which separates
    Age<=5 from Age>=6) the right-branch bound is nextafter(5.0)=5.0+1ULP, and
    since 1e-9 dwarfs that ULP, `ceil(5.0+1ULP - 1e-9)` collapsed to 5 -- so
    the box admitted Age=5, whose `5 <= 5.0` routes LEFT, into the RIGHT leaf.
    The witness then did not flip the tree and the per-point guard fired.
    Plain ceil/floor keep the ULP that makes `> thr` mean `>= thr+1` here."""
    lo_f = lo_bound if lo_f == -math.inf else max(lo_bound, math.ceil(lo_f))
    hi_f = hi_bound if hi_f == math.inf else min(hi_bound, math.floor(hi_f))
    return int(lo_f), int(hi_f)


def _leaf_boxes(tree, n_features):
    """Every leaf, as (lower, upper, predicted_class).

    Bounds are the half-open interval sklearn actually branches on: `x <= thr`
    goes left, `x > thr` goes right.
    """
    t = tree.tree_
    boxes = []

    def walk(node, lo, hi):
        if t.children_left[node] == -1:
            cls = int(np.argmax(t.value[node][0]))
            boxes.append((lo.copy(), hi.copy(), cls))
            return
        f, thr = t.feature[node], t.threshold[node]
        lo_l, hi_l = lo.copy(), hi.copy()
        hi_l[f] = min(hi_l[f], thr)
        walk(t.children_left[node], lo_l, hi_l)
        lo_r, hi_r = lo.copy(), hi.copy()
        lo_r[f] = max(lo_r[f], np.nextafter(thr, np.inf))
        walk(t.children_right[node], lo_r, hi_r)

    walk(0, np.full(n_features, -np.inf), np.full(n_features, np.inf))
    return boxes


def _project(cols, specs_by_name, x0, lo, hi):
    """Cheapest point of the box, and its distance. None if the box is empty
    or unreachable in the encoded space."""
    x = x0.copy()
    cost = 0.0
    # Categorical blocks are handled per BLOCK, not per column: a one-hot block
    # must end up with exactly one active position, so a box that forces one
    # dummy to 1 also forces its siblings to 0, and the cost is a single
    # switch rather than a sum over columns.
    seen_blocks = {}
    for j, c in enumerate(cols):
        if c.kind == "discrete":
            n = c.n_levels
            lo_j, hi_j = _int_range(lo[j], hi[j], 0, n - 1)
            if lo_j > hi_j:
                return None
            v0 = int(round(x0[j]))
            v = min(max(v0, lo_j), hi_j)          # clamp
            x[j] = v
            s = specs_by_name[c.block]
            span = s.n_buckets - 1
            w = 1.0 / span if span > 0 else 0.0
            cost += w * abs(v - v0)
        elif c.kind == "binary":
            lo_j, hi_j = _int_range(lo[j], hi[j], 0, 1)
            if lo_j > hi_j:
                return None
            v0 = int(round(x0[j]))
            v = min(max(v0, lo_j), hi_j)
            x[j] = v
            if v != v0:
                cost += CATEGORICAL_SWITCH_COST
        else:
            seen_blocks.setdefault(c.block, []).append((j, c))

    for block, entries in seen_blocks.items():
        forced_on, forbidden = [], []
        for j, c in entries:
            lo_j, hi_j = _int_range(lo[j], hi[j], 0, 1)
            if lo_j > hi_j:
                return None
            if lo_j == 1:
                forced_on.append(j)
            if hi_j == 0:
                forbidden.append(j)
        if len(forced_on) > 1:
            return None                            # two categories at once
        orig = next(j for j, _ in entries if round(x0[j]) == 1)
        if forced_on:
            chosen = forced_on[0]
        elif orig not in forbidden:
            chosen = orig                          # free: keep the original
        else:
            allowed = [j for j, _ in entries if j not in forbidden]
            if not allowed:
                return None
            chosen = allowed[0]
        for j, _ in entries:
            x[j] = 1.0 if j == chosen else 0.0
        if chosen != orig:
            cost += CATEGORICAL_SWITCH_COST
    return x, cost


def minimal_counterfactual(clf, cols, specs, x0):
    """Exact minimal-distance counterfactual for one point.

    Returns {robust, distance, witness, n_leaves, n_target_leaves}. `robust`
    is True only when NO leaf of the other class is reachable, which for a
    binary tree means the tree is constant -- a real answer, not a failure.
    """
    specs_by_name = {s.name: s for s in specs}
    x0 = np.asarray(x0, dtype=np.float64)
    pred = int(clf.predict(x0[None, :])[0])
    boxes = _leaf_boxes(clf, len(cols))
    target = [b for b in boxes if b[2] != pred]

    best, best_x = None, None
    for lo, hi, _ in target:
        got = _project(cols, specs_by_name, x0, lo, hi)
        if got is None:
            continue
        x, cost = got
        if best is None or cost < best:
            best, best_x = cost, x

    if best is None:
        return {"robust": True, "distance": None, "witness": None,
                "pred_class": pred, "n_leaves": len(boxes),
                "n_target_leaves": len(target)}

    # The witness must actually flip the tree. Clamping uses the box the leaf
    # declares; if a bound were transcribed wrongly the point would land in a
    # neighbouring leaf and the distance would be a lower bound on nothing.
    got = int(clf.predict(best_x[None, :])[0])
    if got == pred:
        raise AssertionError(
            f"leaf-box witness does not flip the tree: still class {pred}. "
            f"The enumerated box does not match the path sklearn takes.")
    return {"robust": False, "distance": float(best), "witness": best_x.tolist(),
            "pred_class": pred, "flip_to_class": got,
            "n_leaves": len(boxes), "n_target_leaves": len(target)}
