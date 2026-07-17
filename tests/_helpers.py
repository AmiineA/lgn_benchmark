"""Shared test helpers -- not collected as tests themselves."""

from veritas import AddTree, AddTreeType


def build_identity_score_tree():
    """A single-feature AddTree computing eval(x0) == x0 exactly, for
    x0 in {-1, 0, 1} (three-way split at -0.5/0.5). Used to test the
    strict-vs-non-strict flip threshold at an EXACT score of 0."""
    at = AddTree(1, AddTreeType.REGR)
    t = at.add_tree()
    t.split(t.root(), 0, -0.5)
    left = t.left(t.root())
    t.set_leaf_value(left, 0, -1.0)
    right = t.right(t.root())
    t.split(right, 0, 0.5)
    t.set_leaf_value(t.left(right), 0, 0.0)
    t.set_leaf_value(t.right(right), 0, 1.0)
    return at
