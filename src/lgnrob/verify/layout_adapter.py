"""
The verifiers' feature specs, built from a dataset's encoding.

The MILP, ClearLGN and SAT cores take `numeric_specs`, `cat_specs` and
`weights` as plain arguments and never look at a dataset name. This module
builds them from the layout `load_encoded` computes from the CSV's own type
row, so a new dataset needs no verification code.

A numeric feature's `values` are its bucket indices 0..n_buckets-1, and its
weight is 1 / (n_buckets - 1): one bucket of movement costs 1/(n_buckets-1)
in every model family, and a full-range move costs 1. In a thermometer block,
flipping one bit moves the level by exactly one bucket.
"""

from __future__ import annotations

from dataclasses import dataclass



@dataclass
class NumBitSpec:
    """A thermometer block: the fields the MILP, ClearLGN and SAT cores read."""

    name: str
    start: int
    width: int
    values: tuple
    encoding: str = "thermometer"

    @property
    def n_buckets(self) -> int:
        return len(self.values)


@dataclass
class CatBitSpec:
    """A one-hot categorical block of `length` bits."""

    name: str
    start: int
    length: int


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
            span = max(spec.values) - min(spec.values)
            weights[s.name] = 1.0 / span if span > 0 else 0.0
        elif s.encoding == "onehot":
            cat.append(CatBitSpec(name=s.name, start=s.start, length=s.width))
        else:
            raise ValueError(
                f"{s.name!r}: unknown encoding {s.encoding!r}; expected "
                f"'thermometer' or 'onehot'")
    return numeric, cat, weights


def layout_for(dataset: str, seed: int = 0):
    """Convenience: load the dataset's encoding and adapt it in one call."""
    from lgnrob.datasets.loaders import load_encoded

    return layout_from_specs(load_encoded(dataset, seed=seed).specs)
