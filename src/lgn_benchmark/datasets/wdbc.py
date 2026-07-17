"""
WDBC (Breast Cancer Wisconsin Diagnostic) dataset -- purely numeric.

Loaded directly from sklearn (`sklearn.datasets.load_breast_cancer`): no
download, no network dependency, no caching to worry about -- it ships
inside the scikit-learn package itself.

30 continuous features (10 measurements -- radius, texture, perimeter,
area, smoothness, compactness, concavity, concave points, symmetry,
fractal dimension -- each reported as mean / standard-error / worst).
There are no categorical features and no natural bucket thresholds (unlike
adult's age/hours, these are raw biological measurements), so every
feature goes through the same quantile-binning pipeline
(datasets/encoding.py's fit_bin_edges/bin_indices/encode_numeric_bins). Bin
edges (encoding_size quantiles) are fit on the TRAIN split only (no leakage)
and reused identically for LGN and for the tree "ordinal" mode, so the two
are a direct apples-to-apples comparison of the discretization question:

  LGN (`numeric_encoding`):
    "onehot"      - one bit per bin (effective_n_bins[j] bits/feature)
    "thermometer" - effective_n_bins[j]-1 cumulative bits/feature
  Trees (`feature_encoding`):
    "ordinal"    - bin index (same bins as LGN), 0..effective_n_bins[j]-1
    "continuous" - raw float value, no discretization

The requested `encoding_size` is a NOMINAL bucket count -- `fit_bin_edges`
deduplicates quantile edges, so a feature whose train-split values cluster
tightly enough for some quantiles to collide gets fewer EFFECTIVE buckets
than requested. get_effective_n_bins() exposes the true per-feature bucket
count so robustness/tree_verifier.py's wdbc_layout and
robustness/lgn_circuit.py's lgn_layout use the same real bucket counts these
loaders actually produce, not the nominal encoding_size.

Target: 0=malignant, 1=benign (357 benign / 212 malignant, 569 rows total).

load_for_lgn(seed, numeric_encoding="thermometer", encoding_size=10)
    -> (loaders, None, None, C=2, in_dim)
load_for_trees(seed, feature_encoding="ordinal", encoding_size=10)
    -> (X_train, X_test, y_train, y_test)
"""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from lgn_benchmark.datasets.encoding import (
    Loaders, fit_bin_edges, bin_indices, encode_numeric_bins, cache_trees_loader, cache_lgn_loader,
)

_DEFAULT_ENCODING_SIZE = 10


def _raw():
    d = load_breast_cancer()
    return d.data.astype(np.float64), d.target.astype(np.int64)


def _train_split(seed: int):
    X, y = _raw()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    return X_train, X_test, y_train, y_test


def get_effective_n_bins(seed: int = 42, encoding_size: int = _DEFAULT_ENCODING_SIZE) -> np.ndarray:
    """The TRUE per-feature bucket count (see module docstring) for the
    train split at this seed/encoding_size."""
    X_train, _, _, _ = _train_split(seed)
    _, effective_n_bins = fit_bin_edges(X_train, encoding_size)
    return effective_n_bins


@cache_lgn_loader
def load_for_lgn(seed: int = 42, batch_size: int = 128,
                 info_path: str = "saved_models/wdbc",
                 numeric_encoding: str = "thermometer",
                 encoding_size: int = _DEFAULT_ENCODING_SIZE):
    os.makedirs(info_path, exist_ok=True)
    X_train, X_test, y_train, y_test = _train_split(seed)

    edges, effective_n_bins = fit_bin_edges(X_train, encoding_size)
    X_tr_enc = encode_numeric_bins(bin_indices(X_train, edges), effective_n_bins, numeric_encoding)
    X_te_enc = encode_numeric_bins(bin_indices(X_test, edges),  effective_n_bins, numeric_encoding)

    train_ds = TensorDataset(torch.tensor(X_tr_enc, dtype=torch.float32), torch.tensor(y_train))
    test_ds  = TensorDataset(torch.tensor(X_te_enc, dtype=torch.float32), torch.tensor(y_test))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    loaders = Loaders(train=train_loader, val=None, test=test_loader)
    return loaders, None, None, 2, X_tr_enc.shape[1]


@cache_trees_loader
def load_for_trees(seed: int = 42, feature_encoding: str = "ordinal",
                   encoding_size: int = _DEFAULT_ENCODING_SIZE):
    X_train, X_test, y_train, y_test = _train_split(seed)

    if feature_encoding == "continuous":
        return X_train, X_test, y_train, y_test
    elif feature_encoding == "ordinal":
        edges, _ = fit_bin_edges(X_train, encoding_size)
        X_train_ord = bin_indices(X_train, edges).astype(np.float64)
        X_test_ord  = bin_indices(X_test, edges).astype(np.float64)
        return X_train_ord, X_test_ord, y_train, y_test
    else:
        raise ValueError(f"unknown feature_encoding: {feature_encoding!r}")
