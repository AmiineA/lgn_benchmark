"""
Pima Indians Diabetes dataset -- purely numeric, one of the standard
tabular benchmarks in the tree-ensemble adversarial-robustness literature
(Chen et al. 2019 "Robustness Verification of Tree-based Models"; used
directly, with the same Kaggle CSV, by Andriushchenko & Hein 2019 "Provably
Robust Boosted Decision Stumps and Trees against Adversarial Attacks" --
see their data.py: diabetes() loads this exact file, 614 train / 154 test).

8 numeric features: Pregnancies, Glucose, BloodPressure, SkinThickness,
Insulin, BMI, DiabetesPedigreeFunction, Age. Target: Outcome (0=no
diabetes, 1=diabetes), 768 rows total (500 negative / 268 positive).

Known data quirk (kept as-is to match the literature convention, not
"fixed"): Glucose/BloodPressure/SkinThickness/Insulin/BMI use 0 as a
missing-value placeholder in the source data (physiologically impossible
for those measurements) -- Andriushchenko & Hein's loader does not clean
this either, so this implementation doesn't either.

Source: a stable GitHub mirror of the exact Kaggle CSV
(uciml/pima-indians-diabetes-database) Andriushchenko & Hein cite -- same
768 rows, same header, no Kaggle auth required.

Split: Andriushchenko & Hein use a fixed *sequential* 80/20 split (no
shuffling). This benchmark instead uses a seeded stratified random split
(test_size=0.2, random_state=seed) to match the rest of this project's
multi-seed methodology (mean +/- std across seeds) -- same 80/20 ratio,
different split mechanism.

Every feature is continuous with no natural bucket thresholds, so (like
wdbc.py) all 8 go through the same quantile-binning pipeline
(datasets/encoding.py's fit_bin_edges/bin_indices/encode_numeric_bins), bin
edges fit on the TRAIN split only, shared between LGN and the tree
"ordinal" mode:

  LGN (`numeric_encoding`):
    "onehot"      - one bit per bin (effective_n_bins[j] bits/feature)
    "thermometer" - effective_n_bins[j]-1 cumulative bits/feature
  Trees (`feature_encoding`):
    "ordinal"    - bin index (same bins as LGN), 0..effective_n_bins[j]-1
    "continuous" - raw float value, no discretization

The requested `encoding_size` is a NOMINAL bucket count -- `fit_bin_edges`
deduplicates quantile edges, so a feature whose distribution is dominated by
a repeated value (Insulin/SkinThickness/Pregnancies here have a 0-sentinel
for missing data, see above) gets fewer EFFECTIVE buckets than requested.
get_effective_n_bins() exposes the true per-feature bucket count so
robustness/tree_verifier.py's diabetes_layout and robustness/lgn_circuit.py's
lgn_layout use the same real bucket counts these loaders actually produce,
not the nominal encoding_size.

load_for_lgn(seed, numeric_encoding="thermometer", encoding_size=10)
    -> (loaders, None, None, C=2, in_dim)
load_for_trees(seed, feature_encoding="ordinal", encoding_size=10)
    -> (X_train, X_test, y_train, y_test)
"""

import os
import urllib.request

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

from lgn_benchmark.datasets.encoding import (
    Loaders, fit_bin_edges, bin_indices, encode_numeric_bins, cache_trees_loader, cache_lgn_loader,
)

_URL = ("https://raw.githubusercontent.com/npradaschnor/"
        "Pima-Indians-Diabetes-Dataset/master/diabetes.csv")
_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "lgn_benchmark", "diabetes.csv")

_FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
             "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

_DEFAULT_ENCODING_SIZE = 10


def _download() -> pd.DataFrame:
    if not os.path.exists(_CACHE):
        os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
        urllib.request.urlretrieve(_URL, _CACHE)
    return pd.read_csv(_CACHE)


def _raw():
    df = _download()
    X = df[_FEATURES].values.astype(np.float64)
    y = df["Outcome"].values.astype(np.int64)
    return X, y


def _train_split(seed: int):
    X, y = _raw()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    return X_train, X_test, y_train, y_test


def get_effective_n_bins(seed: int = 42, encoding_size: int = _DEFAULT_ENCODING_SIZE) -> np.ndarray:
    """The TRUE per-feature bucket count (see module docstring) for the
    train split at this seed/encoding_size -- same fit_bin_edges call
    load_for_lgn/load_for_trees make internally, so this is guaranteed
    consistent with the actual encoded data."""
    X_train, _, _, _ = _train_split(seed)
    _, effective_n_bins = fit_bin_edges(X_train, encoding_size)
    return effective_n_bins


@cache_lgn_loader
def load_for_lgn(seed: int = 42, batch_size: int = 128,
                 info_path: str = "saved_models/diabetes",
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
