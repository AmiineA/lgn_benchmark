"""
THE single source of bit layout, encoding and decoding for this harness.

Nothing here re-derives a layout. Every number comes from lgn_benchmark:

  lgnrob.verify.lgn_circuit.lgn_layout          -> block offsets/widths
  lgnrob.verify.lgn_circuit.compute_feature_weights_lgn -> w_j
  lgnrob.datasets.encoding.thermometer_bits/onehot_bits     -> bit order

lgn_layout returns two parallel lists (NumericBitSpec, CatBitSpec) whose bit
offsets already interleave in a dataset-specific order -- adult and
breast_cancer put every categorical block FIRST and the numeric blocks after,
diabetes and wdbc are numeric-only. This module flattens both into one list
sorted by bit offset, so downstream code never has to know which dataset put
what where.

Thermometer convention (lgn_benchmark's, mirrored exactly): a feature with n
buckets uses n-1 bits, bit[i] = 1 iff bucket > i. Bucket 0 is all zeros,
bucket n-1 is all ones, and no bit is constant. Validity is
t[i+1] <= t[i]. One-hot: n bits, exactly one set.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from typing import Literal

import numpy as np

from lgnrob.config_lgn import DEFAULT_ENCODING_SIZE, QUANTILE_BINNED_DATASETS
from lgnrob.verify.lgn_circuit import (
    lgn_layout,
    compute_feature_weights_lgn,
)

# The four datasets in scope. compas is deliberately excluded (it is the only
# multiclass one, and the prompt excludes it); it stays out of this tuple so a
# typo cannot quietly pull it in.
DATASETS = ("adult", "breast_cancer", "wdbc", "diabetes")

NUMERIC_ENCODING = "thermometer"

# Whether `seed` changes the DISCRETE INPUT SPACE, as opposed to merely
# changing model initialisation. adult's split is the fixed UCI train/test
# partition and breast_cancer's loaders hardcode random_state=0, so for those
# two the bucket edges -- and therefore the whole encoded space -- are the
# same at every seed. diabetes and wdbc re-fit quantile edges on a
# seed-dependent train split, so theirs are not.
#
# This distinction is what `discretization_id` keys on: it must answer "do
# these two runs share a discrete input space?", not "were these two runs
# configured identically". Run identity is `Instance.split_seed` plus
# `model_id`, which are recorded separately. Folding the seed in here
# unconditionally would make two genuinely identical encodings hash
# differently and defeat the cross-run comparison the id exists to enable.
SEED_AFFECTS_DISCRETIZATION = {
    "adult": False, "breast_cancer": False, "diabetes": True, "wdbc": True,
}


@dataclass(frozen=True)
class FeatureSpec:
    """One block of the encoded bit vector."""

    name: str
    kind: Literal["numeric", "categorical"]
    encoding: Literal["thermometer", "onehot"]
    start: int
    width: int          # bits occupied: n_buckets-1 (thermometer) else n_buckets
    n_buckets: int      # reachable levels: bucket count, or category count
    weight: float       # 1/(n_buckets-1) for numeric; 0.0 for categorical

    @property
    def stop(self) -> int:
        return self.start + self.width


def layout(dataset: str, seed: int = 0, encoding_size: int = DEFAULT_ENCODING_SIZE
           ) -> list[FeatureSpec]:
    """Flattened, offset-sorted bit layout for `dataset`.

    Delegates entirely to lgn_circuit.lgn_layout; the only work done here is
    the flattening and the attachment of the per-feature weight.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
    numeric_specs, cat_specs = lgn_layout(
        dataset, numeric_encoding=NUMERIC_ENCODING, seed=seed,
        encoding_size=encoding_size,
    )
    weights = compute_feature_weights_lgn(numeric_specs)

    specs: list[FeatureSpec] = []
    for feat in numeric_specs:
        if feat.encoding != "thermometer":
            raise ValueError(
                f"{dataset}/{feat.name}: this harness requires thermometer-encoded "
                f"numerics (Hamming distance == bucket distance only holds there), "
                f"got {feat.encoding!r}"
            )
        specs.append(FeatureSpec(
            name=feat.name, kind="numeric", encoding="thermometer",
            start=feat.start, width=feat.width, n_buckets=feat.n_buckets,
            weight=float(weights[feat.name]),
        ))
    for block in cat_specs:
        specs.append(FeatureSpec(
            name=block.name, kind="categorical", encoding="onehot",
            start=block.start, width=block.length, n_buckets=block.length,
            weight=0.0,
        ))

    specs.sort(key=lambda s: s.start)
    _assert_contiguous(dataset, specs)
    return specs


def _assert_contiguous(dataset: str, specs: list[FeatureSpec]) -> None:
    """Blocks must tile [0, in_dim) with no gap and no overlap. A gap would
    mean a bit the model reads that no feature owns -- which would be
    invisible in every result and wrong in all of them."""
    pos = 0
    for s in specs:
        if s.start != pos:
            raise AssertionError(
                f"{dataset}: block {s.name!r} starts at {s.start}, expected {pos} "
                f"-- lgn_layout's offsets are not contiguous, refusing to guess"
            )
        pos = s.stop
    if pos != in_dim(specs):
        raise AssertionError(f"{dataset}: layout tiles {pos} bits, in_dim says {in_dim(specs)}")


def in_dim(specs: list[FeatureSpec]) -> int:
    return specs[-1].stop if specs else 0


# ---------------------------------------------------------------------------
# encode / decode
# ---------------------------------------------------------------------------

def encode_block(spec: FeatureSpec, level: int) -> np.ndarray:
    if not 0 <= level < spec.n_buckets:
        raise ValueError(f"{spec.name}: level {level} out of range [0, {spec.n_buckets})")
    bits = np.zeros(spec.width, dtype=np.int8)
    if spec.encoding == "thermometer":
        bits[:level] = 1                      # bit[i] = 1 iff level > i
    else:
        bits[level] = 1
    return bits


def decode_block(spec: FeatureSpec, bits: np.ndarray) -> int:
    seg = np.asarray(bits, dtype=np.float64)
    if seg.shape != (spec.width,):
        raise ValueError(f"{spec.name}: expected {spec.width} bits, got {seg.shape}")
    if spec.encoding == "thermometer":
        return int(round(float(seg.sum())))   # popcount == bucket index
    return int(np.argmax(seg))


def encode(decoded: list[int] | np.ndarray, specs: list[FeatureSpec]) -> np.ndarray:
    decoded = np.asarray(decoded, dtype=np.int64)
    if decoded.shape != (len(specs),):
        raise ValueError(f"expected {len(specs)} levels, got {decoded.shape}")
    out = np.zeros(in_dim(specs), dtype=np.int8)
    for spec, level in zip(specs, decoded):
        out[spec.start:spec.stop] = encode_block(spec, int(level))
    return out


def decode(bits: np.ndarray, specs: list[FeatureSpec]) -> np.ndarray:
    bits = np.asarray(bits)
    if bits.shape != (in_dim(specs),):
        raise ValueError(f"expected {in_dim(specs)} bits, got {bits.shape}")
    return np.array([decode_block(s, bits[s.start:s.stop]) for s in specs], dtype=np.int64)


def block_problems(bits: np.ndarray, specs: list[FeatureSpec], tol: float = 1e-6
                   ) -> list[str]:
    """Every way `bits` fails to be a valid encoded input, as human-readable
    strings. Empty list means valid. Mirrors
    lgn_circuit.validate_adversarial_example_lgn's checks, restated over this
    module's flattened specs.

    Note the deliberate difference from the LGN Z3 side: an all-zero
    categorical block is NOT accepted here, matching robustness/milp_lgn.py's
    _add_cat_domain (`sum == 1`, unconditionally). The Z3 side's all-zero
    exception exists for parity with a tree-side OneHotEncoder artifact and
    the MILP path does not carry it; we mirror the MILP path.
    """
    problems: list[str] = []
    seg_all = np.asarray(bits, dtype=np.float64)
    if not np.all((np.abs(seg_all) < tol) | (np.abs(seg_all - 1.0) < tol)):
        problems.append("bit vector contains values that are neither 0 nor 1")
    for spec in specs:
        seg = seg_all[spec.start:spec.stop]
        if spec.encoding == "thermometer":
            ok = any(
                np.allclose(seg, [1.0] * b + [0.0] * (spec.width - b), atol=tol)
                for b in range(spec.n_buckets)
            )
            if not ok:
                problems.append(
                    f"numeric {spec.name!r}: {seg.tolist()} is not a monotone "
                    f"thermometer code over {spec.n_buckets} buckets"
                )
        else:
            ok = any(
                np.allclose(seg, [1.0 if i == c else 0.0 for i in range(spec.width)], atol=tol)
                for c in range(spec.n_buckets)
            )
            if not ok:
                problems.append(
                    f"categorical {spec.name!r}: {seg.tolist()} is not one-hot"
                )
    return problems


def is_valid(bits: np.ndarray, specs: list[FeatureSpec], tol: float = 1e-6) -> bool:
    return not block_problems(bits, specs, tol=tol)


# ---------------------------------------------------------------------------
# Domain constraints, as DATA
# ---------------------------------------------------------------------------

def domain_constraints(specs: list[FeatureSpec]) -> list[dict]:
    """The validity constraints, serialisable so a backend adapter in another
    environment can assemble them without reimplementing the encoding.

    Two kinds, matching robustness/milp_lgn.py's `_add_numeric_domain` and
    `_add_cat_domain` exactly:

      {"kind": "monotone", "indices": [...]}  ->  x[i+1] <= x[i] pairwise
      {"kind": "sum_one",  "indices": [...]}  ->  sum(x[i]) == 1

    Note the deliberate choice of `sum_one` for categorical blocks with no
    all-zero exception: that mirrors the MILP path. The Z3 path in
    lgn_circuit.cat_domain_constraint additionally permits an all-zero block
    when the original point's block was all-zero, for parity with a tree-side
    OneHotEncoder artifact; the MILP path does not carry that, and neither do
    we.
    """
    out: list[dict] = []
    for spec in specs:
        indices = list(range(spec.start, spec.stop))
        if spec.encoding == "thermometer":
            if spec.width >= 2:
                out.append({"kind": "monotone", "name": spec.name, "indices": indices})
        else:
            out.append({"kind": "sum_one", "name": spec.name, "indices": indices})
    return out


# ---------------------------------------------------------------------------
# discretization_id
# ---------------------------------------------------------------------------

def _bin_edges(dataset: str, seed: int, encoding_size: int):
    """The fitted quantile edges for the two quantile-binned datasets, or None
    for the two with fixed hand-written thresholds.

    Reaches into each dataset module's `_train_split` because that is the only
    way to get the EDGES themselves (the public `get_effective_n_bins` returns
    only the counts, which cannot distinguish two different edge sets of the
    same size). This is the same call `get_effective_n_bins` makes internally
    -- see lgn_benchmark/datasets/{diabetes,wdbc}.py.
    """
    if dataset not in QUANTILE_BINNED_DATASETS:
        return None
    import importlib
    from lgnrob.datasets.encoding import fit_bin_edges
    mod = importlib.import_module(f"lgnrob.datasets.{dataset}")
    X_train = mod._train_split(seed)[0]
    edges, _ = fit_bin_edges(X_train, encoding_size)
    return [e.tolist() for e in edges]


def discretization_id(dataset: str, seed: int = 0,
                      encoding_size: int = DEFAULT_ENCODING_SIZE) -> str:
    """Stable hash over everything that determines the discrete input space.

    Includes the bucket EDGES for the quantile-binned datasets, not just the
    bucket counts: two different seeds can produce edge sets of identical size
    but different position, and a harness that only hashed the counts would
    happily run a model against the wrong discretization and report plausible
    numbers.

    The seed enters the payload only for the datasets where it actually moves
    the discretization (see SEED_AFFECTS_DISCRETIZATION) -- for adult and
    breast_cancer every seed yields the same discrete input space, and saying
    otherwise would break the very comparison this id enables.
    """
    payload = {
        "dataset": dataset,
        "seed": int(seed) if SEED_AFFECTS_DISCRETIZATION[dataset] else None,
        "encoding_size": int(encoding_size),
        "numeric_encoding": NUMERIC_ENCODING,
        "layout": [asdict(s) for s in layout(dataset, seed, encoding_size)],
        "bin_edges": _bin_edges(dataset, seed, encoding_size),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()
