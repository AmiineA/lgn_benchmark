"""
Shared binary-encoding helpers used by every datasets/*.py module: one-hot
bits, cumulative thermometer bits, and quantile bin-edge fitting.

fit_bin_edges deduplicates its interior edges (np.unique): a feature whose
train-split distribution is dominated by a repeated value (e.g. the 0
sentinel diabetes.py uses for a missing measurement) would otherwise yield
duplicate quantile edges, which collapses several nominal buckets into one
empty, unreachable bucket while every downstream consumer still assumes the
full nominal bucket count. Deduplicating means the EFFECTIVE per-feature
bucket count (edges[j] length + 1) can be smaller than the nominal n_bins,
and callers must use that effective count -- not n_bins -- everywhere it
matters (encoding width, ordinal weight formulas, domain enumerations).
"""

import numpy as np
from typing import NamedTuple, Any


class Loaders(NamedTuple):
    train: Any
    val: Any
    test: Any


# ---------------------------------------------------------------------------
# Per-column bit encoders (vectorized: one call per feature column)
# ---------------------------------------------------------------------------

def thermometer_bits(bucket_idx: np.ndarray, n_bins: int) -> np.ndarray:
    """bucket_idx: (n_samples,) int array in [0, n_bins-1]. Returns
    (n_samples, n_bins-1) cumulative bits: bucket 0 -> all zeros, bucket
    n_bins-1 -> all ones. No bit is constant across all bucket values."""
    bucket_idx = np.asarray(bucket_idx)
    bits = np.zeros((len(bucket_idx), n_bins - 1), dtype=np.float32)
    for b in range(n_bins - 1):
        bits[:, b] = bucket_idx > b
    return bits


def onehot_bits(bucket_idx: np.ndarray, n_bins: int) -> np.ndarray:
    """bucket_idx: (n_samples,) int array in [0, n_bins-1]. Returns
    (n_samples, n_bins) one-hot rows."""
    bucket_idx = np.asarray(bucket_idx)
    out = np.zeros((len(bucket_idx), n_bins), dtype=np.float32)
    out[np.arange(len(bucket_idx)), bucket_idx] = 1.0
    return out


def encode_numeric_bins(bin_idx: np.ndarray, n_bins_per_feature, numeric_encoding: str) -> np.ndarray:
    """
    bin_idx: (n_samples, n_features) int array.
    n_bins_per_feature: scalar (same width for every feature) or a
    per-feature sequence of ints -- pass the EFFECTIVE per-feature bucket
    count from fit_bin_edges, not the nominal one, or a duplicate-edge
    feature will get more encoding bits than it has real buckets.
    Encodes every column with `numeric_encoding` ("onehot"/"thermometer")
    and concatenates column-major.
    """
    if np.isscalar(n_bins_per_feature):
        n_bins_per_feature = [n_bins_per_feature] * bin_idx.shape[1]
    parts = []
    for j in range(bin_idx.shape[1]):
        n_bins = int(n_bins_per_feature[j])
        if numeric_encoding == "onehot":
            parts.append(onehot_bits(bin_idx[:, j], n_bins))
        elif numeric_encoding == "thermometer":
            parts.append(thermometer_bits(bin_idx[:, j], n_bins))
        else:
            raise ValueError(f"unknown numeric_encoding: {numeric_encoding!r}")
    return np.concatenate(parts, axis=1)


# ---------------------------------------------------------------------------
# Quantile binning (diabetes, wdbc)
# ---------------------------------------------------------------------------

def fit_bin_edges(X_train: np.ndarray, n_bins: int):
    """
    Quantile interior bin edges per feature, fit on the train split only.

    Returns (edges, effective_n_bins):
      edges: list of length n_features, each a 1D np.ndarray of DEDUPLICATED
        interior edges (np.unique) -- may be shorter than n_bins-1 for a
        feature whose distribution has a repeated dominant value.
      effective_n_bins: np.ndarray, effective_n_bins[j] = len(edges[j]) + 1,
        the true number of distinct reachable buckets for feature j (<=
        the nominal n_bins).
    """
    quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
    raw_edges = np.quantile(X_train, quantiles, axis=0).T  # (n_features, n_bins-1)
    edges = [np.unique(raw_edges[j]) for j in range(raw_edges.shape[0])]
    effective_n_bins = np.array([len(e) + 1 for e in edges], dtype=np.int64)
    return edges, effective_n_bins


def bin_indices(X: np.ndarray, edges) -> np.ndarray:
    """Per-feature bucket index via searchsorted against that feature's
    fitted (deduplicated) edges. edges: ragged list from fit_bin_edges --
    feature j's index range is [0, len(edges[j])], i.e. up to
    effective_n_bins[j]-1, which may be less than n_bins-1."""
    idx = np.zeros(X.shape, dtype=np.int64)
    for j in range(X.shape[1]):
        idx[:, j] = np.searchsorted(edges[j], X[:, j], side="right")
    return idx
