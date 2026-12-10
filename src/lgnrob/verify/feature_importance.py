"""
Robustness-derived feature importance: for an attacked point that was
FLIPPED (not robust), which numeric feature(s) / categorical block(s)
differ between the original point and the FINAL witnessed adversarial
example -- the one certifying the reported minimal distance, i.e. the
search's own last-accepted xp, not any intermediate example generated
along the way. A pure existence check (changed or not), not a direction
or magnitude -- exactly the "binary vote" scripts/plot_feature_importance.py
aggregates across every attacked sample into a per-feature count.

Every compute_rob_* function (variant_a/b/c/d.py, tree and LGN sides)
includes a "changed_features" field in each per-sample result: a list of
feature/block NAMES from this comparison, or None for a proven-robust
point (no counterfactual exists, so it contributes nothing to any count).

Why NAMES, not indices/a fixed-width vector: a name is stable across tree
vs. LGN representations of the "same" feature (different column index /
bit offset) and across datasets, so a name list is what
plot_feature_importance.py can aggregate against a canonical per-dataset
row order (robustness/tree_verifier.get_layout's own numeric_features/
cat_blocks order) without any extra bookkeeping.

The tree-side and LGN-side comparisons are separate functions (not a
shared block abstraction) because their "did this change" test differs in
representation: a tree numeric feature is a single scalar column (compare
rounded values), an LGN numeric feature is a bit span (compare bits
directly, which works uniformly for either thermometer or one-hot
encoding without needing to know which). Both categorical comparisons are
a direct segment comparison either way.
"""

import numpy as np


def changed_feature_names(orig_example, xp, numeric_features, cat_blocks, tol=1e-6):
    """
    Tree side. orig_example/xp: length-n_features arrays (bucket-index
    numeric columns, one-hot categorical columns) as used throughout
    robustness/tree_verifier.py. Returns a list of NumericFeature.name /
    CategoricalBlock.name values whose value differs, in layout order
    (numeric features first, then categorical blocks, matching
    get_layout's own return order -- callers wanting categorical-first
    should sort against their own canonical row order instead of relying
    on this list's order).
    """
    changed = []
    for feat in numeric_features:
        orig_v = round(float(orig_example[feat.index]))
        new_v = round(float(xp[feat.index]))
        if abs(new_v - orig_v) > tol:
            changed.append(feat.name)
    for block in cat_blocks:
        orig_seg = np.asarray(orig_example[block.start:block.start + block.length], dtype=np.float64)
        new_seg = np.asarray(xp[block.start:block.start + block.length], dtype=np.float64)
        if not np.allclose(orig_seg, new_seg, atol=tol):
            changed.append(block.name)
    return changed


def changed_feature_names_lgn(orig_example_bits, xp_bits, numeric_specs, cat_specs, tol=1e-6):
    """
    LGN side. orig_example_bits/xp_bits: length-in_dim bit arrays. A direct
    bit-segment comparison works uniformly for either numeric_encoding
    (thermometer or one-hot), unlike a popcount-based comparison, which
    only means "bucket index" for thermometer.
    """
    changed = []
    for feat in numeric_specs:
        orig_seg = orig_example_bits[feat.start:feat.start + feat.width]
        new_seg = xp_bits[feat.start:feat.start + feat.width]
        if not np.allclose(orig_seg, new_seg, atol=tol):
            changed.append(feat.name)
    for block in cat_specs:
        orig_seg = orig_example_bits[block.start:block.start + block.length]
        new_seg = xp_bits[block.start:block.start + block.length]
        if not np.allclose(orig_seg, new_seg, atol=tol):
            changed.append(block.name)
    return changed
