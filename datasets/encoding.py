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

import functools
import inspect
import os

import numpy as np
from typing import NamedTuple, Any


class Loaders(NamedTuple):
    train: Any
    val: Any
    test: Any


# ---------------------------------------------------------------------------
# Encoded-array caching (item 2.5): load_for_trees/load_for_lgn re-parse and
# re-encode raw source data on EVERY call -- adult re-parses ~48k UCI rows,
# diabetes/wdbc re-fit quantile bin edges -- even though the result is a
# pure function of (dataset, seed, and whichever of feature_encoding/
# numeric_encoding/encoding_size/max_train_samples apply). A single
# robustness/training run already calls this multiple times (once per model
# trained), so caching the encoded arrays to disk turns every call after the
# first into a plain np.load. Content-affecting only: batch_size/info_path
# change how load_for_lgn packages its result, never what's IN it, so they
# are deliberately excluded from the cache key.
# ---------------------------------------------------------------------------

_CACHE_ROOT = os.path.join(os.path.expanduser("~"), ".cache", "lgn_benchmark", "encoded")

_KEY_FIELDS = ("seed", "feature_encoding", "numeric_encoding", "encoding_size", "max_train_samples")


def _bound_kwargs(fn, args, kwargs):
    bound = inspect.signature(fn).bind(*args, **kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


def _cache_key(dataset_name, kind, bound):
    parts = [dataset_name, kind]
    for field in _KEY_FIELDS:
        if field in bound and bound[field] is not None:
            parts.append(f"{field}-{bound[field]}")
    return "_".join(str(p) for p in parts)


def cache_trees_loader(fn):
    """Caches a load_for_trees function's 4 returned arrays to an .npz file
    keyed by (dataset, seed, feature_encoding, encoding_size) (item 2.5).
    Pass use_cache=False to bypass (read AND write) for a guaranteed-fresh
    call, e.g. in a test that must exercise the real parsing/encoding path."""
    @functools.wraps(fn)
    def wrapper(*args, use_cache=True, **kwargs):
        bound = _bound_kwargs(fn, args, kwargs)
        dataset_name = fn.__module__.rsplit(".", 1)[-1]
        key = _cache_key(dataset_name, "trees", bound)
        path = os.path.join(_CACHE_ROOT, f"{key}.npz")
        if use_cache and os.path.exists(path):
            with np.load(path) as data:
                return data["X_train"], data["X_test"], data["y_train"], data["y_test"]
        X_train, X_test, y_train, y_test = fn(*args, **kwargs)
        if use_cache:
            os.makedirs(_CACHE_ROOT, exist_ok=True)
            np.savez(path, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
        return X_train, X_test, y_train, y_test
    return wrapper


def _loader_arrays(loader):
    Xs, ys = [], []
    for xb, yb in loader:
        Xs.append(xb.numpy())
        ys.append(yb.numpy())
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)


def _build_loaders(X_train, y_train, X_test, y_test, batch_size):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train))
    test_ds  = TensorDataset(torch.tensor(X_test,  dtype=torch.float32), torch.tensor(y_test))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)
    return Loaders(train=train_loader, val=None, test=test_loader)


def cache_lgn_loader(fn):
    """Caches a load_for_lgn function's underlying encoded X/y arrays (the
    expensive part -- parsing/binarizing/bucketing) to an .npz file keyed by
    (dataset, seed, numeric_encoding, encoding_size, max_train_samples)
    (item 2.5), rebuilding fresh DataLoaders around the cached arrays on a
    hit. batch_size/shuffle behavior is unaffected: shuffling happens at
    DataLoader-iteration time from torch's own RNG, never baked into the
    cached arrays. Pass use_cache=False to bypass, same as
    cache_trees_loader."""
    @functools.wraps(fn)
    def wrapper(*args, use_cache=True, **kwargs):
        bound = _bound_kwargs(fn, args, kwargs)
        dataset_name = fn.__module__.rsplit(".", 1)[-1]
        key = _cache_key(dataset_name, "lgn", bound)
        path = os.path.join(_CACHE_ROOT, f"{key}.npz")
        batch_size = bound.get("batch_size", 128)
        # fn's own os.makedirs(info_path) side effect still runs even on a
        # cache hit (some callers write into info_path later without
        # creating it themselves first) -- cheap and idempotent either way.
        info_path = bound.get("info_path")
        if info_path:
            os.makedirs(info_path, exist_ok=True)
        if use_cache and os.path.exists(path):
            with np.load(path) as data:
                X_train, y_train = data["X_train"], data["y_train"]
                X_test, y_test = data["X_test"], data["y_test"]
                C, in_dim = int(data["C"]), int(data["in_dim"])
        else:
            loaders, _, _, C, in_dim = fn(*args, **kwargs)
            X_train, y_train = _loader_arrays(loaders.train)
            X_test, y_test = _loader_arrays(loaders.test)
            if use_cache:
                os.makedirs(_CACHE_ROOT, exist_ok=True)
                np.savez(path, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
                         C=C, in_dim=in_dim)
        loaders = _build_loaders(X_train, y_train, X_test, y_test, batch_size)
        return loaders, None, None, C, in_dim
    return wrapper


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
