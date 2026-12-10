"""
The tree feature matrix, and the OCEAN Mapper that describes it.

Trees do not consume the raw bit vector the LGN and the MLP see. They consume
ONE COLUMN PER BLOCK for ordered features and one-hot columns for unordered
ones -- which is both what a tree naturally splits on and, not by coincidence,
exactly the shape OCEAN models.

WHY THIS IS NOT A DIFFERENT INPUT SPACE. A split on thermometer bit i is the
test `level > i`, and a threshold split on the bucket index is the same test,
so for a thermometer block the two representations induce the SAME family of
axis-aligned splits. Nothing is gained or lost; only the column count changes.
Categorical blocks stay one-hot precisely because the alternative WOULD change
the space: an integer category index would let a tree split on `index <= 2`,
inventing an order the data does not have.

The bijection is checked rather than asserted -- `tree_matrix` reconstructs the
bits from the columns and compares, so a layout change that silently broke the
correspondence fails here instead of producing quietly incomparable numbers.

DISTANCE. Bucket indices are used directly as the DISCRETE levels, so OCEAN's
L1 over a thermometer block is |v - v0|, the same ordinal distance the LGN
counts as thermometer bit flips. Per-feature weights are NOT baked into the
levels: OCEAN's CP backend is integer throughout (`model.Add(x <= int(thr))`,
`Domain.FromValues`), so fractional levels would be truncated. The weights are
applied to the reported distance instead -- see `weights_for`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TreeColumn:
    """One column of the tree matrix, and which block it came from."""

    name: str                 # column name, unique
    block: str                # the FeatureSpec it belongs to
    kind: str                 # "discrete" | "onehot" | "binary"
    n_levels: int | None      # discrete: number of buckets
    category: int | None      # onehot: which position within the block
    bit_start: int            # where the block starts in the bit vector
    bit_width: int


def tree_columns(specs) -> list[TreeColumn]:
    cols: list[TreeColumn] = []
    for s in specs:
        if s.encoding == "thermometer":
            cols.append(TreeColumn(name=s.name, block=s.name, kind="discrete",
                                   n_levels=s.n_buckets, category=None,
                                   bit_start=s.start, bit_width=s.width))
        else:
            # EVERY one-hot block stays one-hot, including 2-wide ones.
            # Collapsing those to a single BINARY column is tempting -- one
            # variable instead of two plus an exactly-one row -- and it
            # silently changes the metric: OCEAN charges a BINARY flip
            # `_obj_scale` (1.0) while a one-hot switch, after this project's
            # divisor patch, costs 0.5. Caught by the per-point objective
            # check on german_credit, where OCEAN minimised 1.5 against our
            # 1.0 for a `Sex` flip plus a `Housing` switch.
            #
            # Genuinely binary features are not affected: the loader encodes
            # ocean_type=B as a WIDTH-1 THERMOMETER block, which becomes
            # DISCRETE with levels (0,1) and costs 1.0 under both -- correct,
            # since its weight is 1/(2-1).
            for c in range(s.width):
                cols.append(TreeColumn(name=f"{s.name}={c}", block=s.name,
                                       kind="onehot", n_levels=None,
                                       category=c, bit_start=s.start,
                                       bit_width=s.width))
    return cols


def tree_matrix(specs, X_bits, verify: bool = True):
    """(X_tree, columns) from the shared bit matrix.

    `verify` reconstructs the bits from the columns and compares; the mapping
    must be a bijection or the tree is not being trained on the same points as
    everything else.
    """
    X_bits = np.asarray(X_bits)
    cols = tree_columns(specs)
    out = np.empty((len(X_bits), len(cols)), dtype=np.float64)
    for j, c in enumerate(cols):
        seg = X_bits[:, c.bit_start:c.bit_start + c.bit_width]
        if c.kind == "discrete":
            out[:, j] = seg.sum(axis=1)                 # popcount == level
        elif c.kind == "binary":
            out[:, j] = seg[:, 1]                       # position 1 == "is set"
        else:
            out[:, j] = seg[:, c.category]
    if verify:
        back = bits_from_tree_matrix(specs, out, cols)
        if not np.array_equal(back.astype(np.int8), X_bits.astype(np.int8)):
            n = int((back.astype(np.int8) != X_bits.astype(np.int8)).any(1).sum())
            raise AssertionError(
                f"tree matrix does not round-trip to the encoded bits on "
                f"{n}/{len(X_bits)} rows -- the tree would be trained on a "
                f"different input space than the LGN and the MLP")
    return out, cols


def bits_from_tree_matrix(specs, X_tree, cols=None) -> np.ndarray:
    """Inverse of `tree_matrix`: columns -> the shared bit vector.

    Used both by the round-trip check and by the robustness runner, which gets
    a counterfactual back from OCEAN in COLUMN space and must express it in bit
    space to score it with the shared metric.
    """
    cols = cols or tree_columns(specs)
    X_tree = np.atleast_2d(np.asarray(X_tree, dtype=np.float64))
    in_dim = specs[-1].stop
    bits = np.zeros((len(X_tree), in_dim), dtype=np.int8)
    by_block: dict[str, list[tuple[int, TreeColumn]]] = {}
    for j, c in enumerate(cols):
        by_block.setdefault(c.block, []).append((j, c))
    for s in specs:
        entries = by_block[s.name]
        j0, c0 = entries[0]
        if c0.kind == "discrete":
            v = np.rint(X_tree[:, j0]).astype(int)
            bits[:, s.start:s.stop] = (v[:, None] > np.arange(s.width)[None, :])
        elif c0.kind == "binary":
            b = np.rint(X_tree[:, j0]).astype(int)
            bits[:, s.start] = 1 - b
            bits[:, s.start + 1] = b
        else:
            block = np.stack([X_tree[:, j] for j, _ in entries], axis=1)
            pos = block.argmax(axis=1)
            bits[np.arange(len(X_tree)), s.start + pos] = 1
    return bits


def weights_for(specs) -> dict:
    """Per-block distance weight: 1/(n_buckets-1) for an ordered block, so a
    full-range traversal costs 1.0. Identical to `layout_adapter`'s and to the
    LGN MILP's, which is what makes the tree distances commensurable."""
    w = {}
    for s in specs:
        if s.encoding == "thermometer":
            span = s.n_buckets - 1
            w[s.name] = 1.0 / span if span > 0 else 0.0
    return w


def build_mapper(specs, cols=None):
    """An OCEAN `Mapper[Feature]` describing exactly the tree matrix columns.

    Built by hand rather than through `ocean.feature.parse_features` on
    purpose. parse_features derives one-hot codes with
    `tuple(set(series.map(str)))` -- a SET, so the column ORDER it produces is
    not stable across runs. The models are trained on the cluster without
    OCEAN installed, so the mapper has to describe a column order fixed
    elsewhere; deriving it from an unordered set would eventually mislabel
    which column is which feature and silently attack the wrong coordinate.

    `columns` is the (name, code) MultiIndex OCEAN expects: an empty code for
    scalar features, the category code for one-hot dummies.
    """
    import pandas as pd
    from ocean.abc import Mapper
    from ocean.feature import Feature

    cols = cols or tree_columns(specs)
    mapping: dict = {}
    tuples: list[tuple] = []
    by_block: dict[str, list[TreeColumn]] = {}
    for c in cols:
        by_block.setdefault(c.block, []).append(c)
        tuples.append((c.block, "" if c.kind != "onehot" else str(c.category)))

    for s_ in specs:
        entries = by_block[s_.name]
        c0 = entries[0]
        if c0.kind == "discrete":
            # Levels are the BUCKET GRID, so OCEAN's monotone mu chain over
            # n-1 binaries is the thermometer encoding and its L1 is the
            # ordinal distance the other two families measure.
            mapping[s_.name] = Feature(
                Feature.Type.DISCRETE,
                levels=tuple(float(v) for v in range(s_.n_buckets)),
                thresholds=[])
        elif c0.kind == "binary":
            mapping[s_.name] = Feature(Feature.Type.BINARY)
        else:
            mapping[s_.name] = Feature(
                Feature.Type.ONE_HOT_ENCODED,
                codes=tuple(str(c.category) for c in entries))

    index = pd.MultiIndex.from_tuples(tuples)
    return Mapper(mapping, columns=index)


def column_names(cols) -> list[str]:
    return [c.name for c in cols]
