"""
Our dataset layout -> the verifier's spec objects, for any dataset.

The MILP and ClearLGN cores are already dataset-agnostic: `MilpSearch` and
`clearlgn_solve` take `numeric_specs`, `cat_specs` and `weights` as plain
arguments and never look at a dataset name. The only thing that was not
generic is how those arguments get BUILT -- `lgn_circuit.lgn_layout()`
branches on `dataset ==` and imports a per-dataset module
(`lgnrob.datasets.adult`, `...breast_cancer`, ...) that this project no
longer has. It raises for every dataset currently in scope, including the
one still called `adult`.

This module replaces it by reading the layout `load_encoded` already
computes from the OCEAN CSV's own type row, so a new dataset needs no
verification code at all -- drop the CSV in `datasets/raw/`, add the name to
`DATASETS`, and the attacker configures itself.

WHAT `values` MEANS, and why it is a bucket index. `compute_feature_weights_lgn`
defines a numeric feature's weight as `1 / (max(values) - min(values))`, so
`values` sets the unit distance is measured in. Using the bucket indices
`0..n_buckets-1` makes that span `n_buckets - 1` and the weight
`1/(n_buckets-1)` -- exactly `FeatureSpec.weight`, and exactly the tree
side's `compute_feature_weights`. One bucket of movement therefore costs
`1/(n_buckets-1)` in every family, and a full-range traversal costs 1.0,
which is what makes the numbers commensurable across LGN, ReLU and trees.

The bucket index is also the right unit for a thermometer block on its own
terms: flipping one thermometer bit moves the level by exactly one bucket,
so a Hamming distance over these bits IS a bucket distance. That equivalence
is the reason the encoding was chosen, and it holds only because `values` is
the index grid rather than the original feature's units.
"""

from __future__ import annotations

from dataclasses import dataclass

from lgnrob.verify.lgn_circuit import CatBitSpec


@dataclass
class NumBitSpec:
    """A thermometer block, in the shape the MILP/ClearLGN cores expect.

    Mirrors what `lgn_layout` used to return; the fields are exactly the ones
    those cores read (`name`, `start`, `width`, `encoding`, `values`).
    """

    name: str
    start: int
    width: int
    values: tuple
    encoding: str = "thermometer"

    @property
    def n_buckets(self) -> int:
        return len(self.values)


def layout_from_specs(specs):
    """(numeric_specs, cat_specs, weights) from our FeatureSpec list.

    `specs` comes from `load_encoded(dataset, seed).specs`, i.e. it is derived
    from the dataset file itself and carries no dataset-specific code.
    """
    numeric, cat, weights = [], [], {}
    for s in specs:
        if s.encoding == "thermometer":
            spec = NumBitSpec(name=s.name, start=s.start, width=s.width,
                              values=tuple(range(s.n_buckets)))
            numeric.append(spec)
            # Recomputed from `values` rather than copied from s.weight, so a
            # disagreement between the two is impossible by construction
            # rather than merely unlikely.
            span = max(spec.values) - min(spec.values)
            weights[s.name] = 1.0 / span if span > 0 else 0.0
        elif s.encoding == "onehot":
            # allowed_positions=None: every observed category is a valid
            # destination. The restriction existed to align an LGN's
            # categorical domain with a tree's when the two were encoded from
            # different vocabularies; here every family reads one encoding
            # built once by `load_encoded`, so the domains are equal by
            # construction and a restriction would be a no-op.
            cat.append(CatBitSpec(name=s.name, start=s.start, length=s.width,
                                  allowed_positions=None))
        else:
            raise ValueError(
                f"{s.name!r}: unknown encoding {s.encoding!r}; expected "
                f"'thermometer' or 'onehot'")
    return numeric, cat, weights


def layout_for(dataset: str, seed: int = 0):
    """Convenience: load the dataset's encoding and adapt it in one call."""
    from lgnrob.datasets.loaders import load_encoded

    return layout_from_specs(load_encoded(dataset, seed=seed).specs)
