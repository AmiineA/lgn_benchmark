"""
Regression test for item 1.14e: compas's LGN nominal vocabulary
(datasets.compas.get_lgn_cat_map, consumed by both load_for_lgn and
robustness.lgn_circuit.lgn_layout) must match the SAME train-only
vocabulary the tree side observes (robustness.tree_verifier.compas_layout's
CategoricalBlock.categories) -- unlike adult/breast_cancer, compas has no
externally-fixed option list, so there is no reason for its LGN encoding to
see a wider vocabulary than the tree attacker ever gets to use.
"""

from lgn_benchmark.datasets.compas import get_lgn_cat_map, _NOMINAL
from lgn_benchmark.robustness.tree_verifier import compas_layout


def test_lgn_cat_map_matches_tree_observed_categories():
    for seed in (0, 1, 3):
        cat_map = get_lgn_cat_map(seed)
        _, cat_blocks = compas_layout(seed=seed)
        tree_cats_by_name = {b.name: list(b.categories) for b in cat_blocks}

        assert set(tree_cats_by_name.keys()) == set(_NOMINAL)
        for attr in _NOMINAL:
            assert list(cat_map[attr]) == tree_cats_by_name[attr], (
                f"seed={seed} attr={attr!r}: LGN vocab {cat_map[attr]} != "
                f"tree-observed vocab {tree_cats_by_name[attr]}"
            )


def test_lgn_layout_in_dim_matches_load_for_lgn_in_dim():
    from lgn_benchmark.robustness.lgn_circuit import lgn_layout
    from lgn_benchmark.datasets.compas import load_for_lgn

    for seed in (0, 2):
        for enc in ("thermometer", "onehot"):
            _, _, _, _, in_dim = load_for_lgn(seed=seed, numeric_encoding=enc)
            numeric_specs, cat_specs = lgn_layout("compas", numeric_encoding=enc, seed=seed)
            computed = sum(f.width for f in numeric_specs) + sum(b.length for b in cat_specs)
            assert computed == in_dim, (seed, enc, computed, in_dim)
