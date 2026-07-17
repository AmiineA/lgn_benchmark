"""
Multiclass AddTree construction for compas (3 classes: Low/Medium/High).

dtai-veritas's SMT Verifier is hardcoded to single-output AddTrees --
Verifier._enc_tree always reads tree.get_leaf_value(node, 0), with the
library's own comment "@TODO does not work with multi-class ensembles yet".
The functions here decompose a multiclass model into pairwise "does class j
overtake class i" single-output AddTrees (same tree structure as the
original, leaf value = leaf_value[j] - leaf_value[i]), which reduces any
single-output search machinery to a per-class-pair binary problem. These
utilities are consumed by robustness/variant_b.py (the L0 search compas
actually uses -- Variant A is undefined for compas, see
robustness_trees.py's module docstring).

This pairwise-difference construction works uniformly across both multiclass
tree layouts dtai-veritas produces:
  - sklearn RandomForestClassifier: ONE addtree where every tree shares the
    SAME split structure with a C-dimensional leaf vector
    (SklRfAddTreeConverter) -- the difference is taken within each shared leaf.
  - XGBoost multiclass boosting: each individual tree belongs to exactly ONE
    class (see convert_xgb_json_tree's `t.set_leaf_value(j, clazz, ...)`);
    every other class-value slot on that tree is left at its default (0).
    The leaf-value-difference construction handles this automatically: a
    tree belonging to class k contributes 0 to any pairwise comparison that
    doesn't involve k, exactly as it should.

sklearn's plain DecisionTreeClassifier needs a workaround, not just a
decomposition: dtai-veritas's SklTreeAddTreeConverter hardcodes
num_leaf_values=1 and asserts i==0 inside its value extractor, always
reading a "class 1 count" -- this is silently WRONG for a >2-class tree, not
merely unsupported. build_multiclass_dt_addtree re-implements the same
node-walking pattern used by veritas's own addtree_sklearn_tree, but emits
all C leaf values instead of hardcoding one, so decision_tree gets full
compas support too.

Tie-breaking: build_pairwise_addtree's returned tree computes score_j -
score_i with no inherent threshold convention of its own -- the CALLER
(robustness/variant_b.py's compute_rob_l0) decides whether the persistent
flip constraint on the resulting CachedTreeVerifier is strict (`> 0`) or
non-strict (`>= 0`) based on whether j > i or j < i, matching numpy
argmax's lower-index-wins tie-break exactly (see
robustness.lgn_circuit.flip_constraint for the identical convention on the
LGN side). This module only builds the difference tree; it does not itself
assert a threshold.
"""

import numpy as np

import veritas
from veritas import AddTree, AddTreeType


# ---------------------------------------------------------------------------
# Multiclass AddTree construction
# ---------------------------------------------------------------------------

def build_multiclass_dt_addtree(clf):
    """
    Multiclass-correct replacement for veritas.get_addtree() on a
    DecisionTreeClassifier -- see module docstring for why the built-in
    SklTreeAddTreeConverter can't be used here. Mirrors
    veritas.sklearn_converter.addtree_sklearn_tree's node-walking exactly,
    except it sets every one of the C leaf values (v[k]/total for each class
    k) instead of hardcoding class 1.
    """
    C = int(clf.n_classes_)
    at = AddTree(C, AddTreeType.CLF_MEAN)
    tree = clf.tree_
    t = at.add_tree()
    stack = [(0, t.root())]
    while stack:
        n, m = stack.pop()
        is_internal = tree.children_left[n] != tree.children_right[n]
        if is_internal:
            feat_id = int(tree.feature[n])
            split_value = np.nextafter(np.float64(tree.threshold[n]), np.float64(np.inf))
            t.split(m, feat_id, split_value)
            stack.append((tree.children_right[n], t.right(m)))
            stack.append((tree.children_left[n], t.left(m)))
        else:
            v = tree.value[n][0]
            total = v.sum()
            for k in range(C):
                t.set_leaf_value(m, k, float(v[k] / total))
    return at


def get_multiclass_addtree(clf):
    """veritas.get_addtree, routed through build_multiclass_dt_addtree for
    DecisionTreeClassifier (see module docstring)."""
    from sklearn.tree import DecisionTreeClassifier
    if isinstance(clf, DecisionTreeClassifier):
        return build_multiclass_dt_addtree(clf)
    return veritas.get_addtree(clf)


def verify_multiclass_addtree(clf, at, X_calib, min_agreement=0.999):
    """
    Read-only sanity check (unlike calibrate_addtree's binary case, no
    shift is needed here: argmax is invariant to any per-class-uniform
    additive constant, and each conversion path -- RF's built-in converter,
    XGBoost's built-in converter, or build_multiclass_dt_addtree above --
    already computes all C classes on the same internal scale). Confirms
    argmax(at.eval(x)) matches clf.predict(x) on a calibration set; raises if
    it doesn't, since that would indicate a genuine conversion bug rather
    than a fixable scale/offset mismatch.
    """
    X_calib = np.asarray(X_calib, dtype=np.float64)
    preds_at = np.argmax(at.eval(X_calib), axis=1)
    preds_clf = clf.predict(X_calib)
    agree = (preds_at == preds_clf).mean()
    if agree < min_agreement:
        raise RuntimeError(
            f"multiclass AddTree conversion disagrees with clf.predict "
            f"(agreement={agree:.4f} < {min_agreement}) -- likely a conversion bug"
        )
    return at


def build_pairwise_addtree(at, class_i, class_j):
    """
    Returns a single-output AddTree computing score_j(x) - score_i(x) for
    the given multiclass `at` (num_leaf_values == C). Works uniformly
    whether `at`'s trees share structure across classes (RF/DT) or each
    tree belongs to one class only (XGBoost) -- see module docstring. See
    module docstring for the tie-breaking convention the CALLER must apply
    to the returned tree's threshold.
    """
    new_at = AddTree(1, AddTreeType.REGR)
    for tree_idx in range(len(at)):
        src = at[tree_idx]
        t = new_at.add_tree()
        stack = [(src.root(), t.root())]
        while stack:
            sn, dn = stack.pop()
            if src.is_leaf(sn):
                vi = src.get_leaf_value(sn, class_i)
                vj = src.get_leaf_value(sn, class_j)
                t.set_leaf_value(dn, 0, vj - vi)
            else:
                split = src.get_split(sn)
                t.split(dn, split.feat_id, split.split_value)
                stack.append((src.left(sn), t.left(dn)))
                stack.append((src.right(sn), t.right(dn)))
    new_at.set_base_score(0, at.get_base_score(class_j) - at.get_base_score(class_i))
    return new_at
