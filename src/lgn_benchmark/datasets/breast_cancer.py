"""
UCI Breast Cancer dataset (categorical, 9 features, 286 samples).

This is the original UCI breast cancer dataset (Ljubljana), NOT the Wisconsin dataset.

Features are split into two groups based on whether they have a natural
semantic order (ordinal-natured) or not (nominal/unordered):

  Ordered (ordinal-natured) — 4 features:
    age        : age range buckets, ascending  (9 categories)
    tumor-size : size range buckets, ascending (12 categories)
    inv-nodes  : involved-nodes range, ascending (13 categories)
    deg-malig  : degree of malignancy 1<2<3 (3 categories)

  Nominal (unordered) — 5 features:
    menopause  : menopausal status, no linear order (3 categories)
    node-caps  : binary yes/no (2 categories)
    breast     : left/right, no order (2 categories)
    breast-quad: location quadrant, no order (5 categories)
    irradiat   : binary yes/no (2 categories)

The category lists in _ATTRIBUTES are already written in the correct
ascending / semantic order — this is used directly for ordinal encoding
of the ordered features (no alphabetical-sort OrdinalEncoder).

load_for_lgn(seed, numeric_encoding="thermometer") -> (loaders, None, None, C=2, in_dim)
    Ordered features: bucket index encoded as one-hot or thermometer
                       (n-1 bits, no constant bit) depending on numeric_encoding.
    Nominal features: always one-hot.
    Total dims — onehot: 51 bits | thermometer: 47 bits.

load_for_trees(seed) -> (X_train, X_test, y_train, y_test)
    Ordered features: integer bucket index from position in _ATTRIBUTES list
                       (correct semantic order; no alphabetical OrdinalEncoder).
    Nominal features: one-hot (fit on train; unseen values ignored at test time).
    Fixed 75/25 split, random_state=0.
"""

import os
import urllib.request
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from lgn_benchmark.datasets.encoding import Loaders, thermometer_bits, onehot_bits, cache_trees_loader, cache_lgn_loader

_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer/breast-cancer.data"
_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "lgn_benchmark", "breast-cancer.data")

# All nine features with their categories listed in correct semantic order.
# The alphabetical (sklearn-default) sort of inv-nodes or tumor-size would
# scramble the order (e.g. "9-11" sorts before "12-14" alphabetically), so
# we always reference this list directly.
_ATTRIBUTES = {
    "age":        ["10-19","20-29","30-39","40-49","50-59","60-69","70-79","80-89","90-99"],
    "menopause":  ["lt40","ge40","premeno"],
    "tumor-size": ["0-4","5-9","10-14","15-19","20-24","25-29","30-34","35-39","40-44","45-49","50-54","55-59"],
    "inv-nodes":  ["0-2","3-5","6-8","9-11","12-14","15-17","18-20","21-23","24-26","27-29","30-32","33-35","36-39"],
    "node-caps":  ["yes","no"],
    "deg-malig":  ["1","2","3"],
    "breast":     ["left","right"],
    "breast-quad":["left_up","left_low","right_up","right_low","central"],
    "irradiat":   ["yes","no"],
}
_COLS = ["label"] + list(_ATTRIBUTES.keys())

# Ordered features — categories have true semantic rank given by their
# position in the _ATTRIBUTES list (not alphabetical).
_ORDERED = ["age", "tumor-size", "inv-nodes", "deg-malig"]

# Nominal features — no inherent order; one-hot encoded in all settings.
_NOMINAL = ["menopause", "node-caps", "breast", "breast-quad", "irradiat"]

_LABEL_MAP = {"no-recurrence-events": 0, "recurrence-events": 1}


def _download() -> pd.DataFrame:
    if not os.path.exists(_CACHE):
        os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
        urllib.request.urlretrieve(_URL, _CACHE)
    df = pd.read_csv(_CACHE, header=None, names=_COLS)
    df = df.replace("?", pd.NA).dropna()
    return df


def _in_dim(numeric_encoding: str) -> int:
    nominal_bits  = sum(len(_ATTRIBUTES[a]) for a in _NOMINAL)
    if numeric_encoding == "onehot":
        ordered_bits = sum(len(_ATTRIBUTES[a]) for a in _ORDERED)
    elif numeric_encoding == "thermometer":
        ordered_bits = sum(len(_ATTRIBUTES[a]) - 1 for a in _ORDERED)
    else:
        raise ValueError(f"unknown numeric_encoding: {numeric_encoding!r}")
    return nominal_bits + ordered_bits


def _nominal_onehot(df: pd.DataFrame, feat: str) -> np.ndarray:
    """Vectorized one-hot: unseen values (not expected in this dataset, but
    handled the same way OneHotEncoder(handle_unknown='ignore') would) get
    an all-zero row rather than raising."""
    options = _ATTRIBUTES[feat]
    codes = pd.Categorical(df[feat].astype(str), categories=options).codes
    out = np.zeros((len(df), len(options)), dtype=np.float32)
    valid = codes >= 0
    out[np.where(valid)[0], codes[valid]] = 1.0
    return out


def _ordered_bucket_idx(df: pd.DataFrame, feat: str) -> np.ndarray:
    """Vectorized bucket index: unseen values default to bucket 0 (matches
    this module's pre-vectorization fallback: `options.index(val) if val in
    options else 0`)."""
    options = _ATTRIBUTES[feat]
    codes = pd.Categorical(df[feat].astype(str), categories=options).codes
    return np.where(codes < 0, 0, codes).astype(np.int64)


def _encode_all(df: pd.DataFrame, numeric_encoding: str) -> np.ndarray:
    parts = [_nominal_onehot(df, feat) for feat in _NOMINAL]
    for feat in _ORDERED:
        bucket_idx = _ordered_bucket_idx(df, feat)
        n = len(_ATTRIBUTES[feat])
        if numeric_encoding == "onehot":
            parts.append(onehot_bits(bucket_idx, n))
        else:  # thermometer
            parts.append(thermometer_bits(bucket_idx, n))
    return np.concatenate(parts, axis=1)


@cache_lgn_loader
def load_for_lgn(seed: int = 42, batch_size: int = 128,
                 info_path: str = "saved_models/breast_cancer",
                 numeric_encoding: str = "thermometer"):
    """numeric_encoding: "onehot" (paper-matching, 51 bits) or
                          "thermometer" (order-preserving, 47 bits)."""
    os.makedirs(info_path, exist_ok=True)
    df = _download()
    y = df["label"].map(_LABEL_MAP).values.astype(np.int64)
    X = _encode_all(df, numeric_encoding)

    # Fixed split seed=0, no stratify — matches paper's exact partition
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0
    )

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_ds  = TensorDataset(torch.tensor(X_test),  torch.tensor(y_test))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    loaders = Loaders(train=train_loader, val=None, test=test_loader)
    return loaders, None, None, 2, _in_dim(numeric_encoding)


def fit_tree_cat_encoder():
    """The OneHotEncoder load_for_trees fits for the nominal columns (train
    split only, fixed random_state=0), factored out so
    robustness/tree_verifier.py's breast_cancer_layout can consume this
    SAME fitted encoder instead of independently re-fitting a copy-pasted
    duplicate that could silently drift out of sync (see that module's
    docstring)."""
    df = _download()
    y = df["label"].map(_LABEL_MAP).values
    X_nominal_str = df[_NOMINAL].astype(str).values
    X_nom_tr, _, _, _ = train_test_split(X_nominal_str, y, test_size=0.25, random_state=0)
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    enc.fit(X_nom_tr)
    return enc


@cache_trees_loader
def load_for_trees(seed: int = 42):
    """Ordered features -> integer bucket index (correct semantic order, not
    alphabetical). Nominal features -> one-hot (fit on train only).
    Fixed 75/25 split, random_state=0.

    NOTE: this split is row-level and does NOT deduplicate/group by any
    patient identifier -- the source UCI export has no such column, only
    the 9 listed attributes plus the label.
    """
    df = _download()
    y = df["label"].map(_LABEL_MAP).values

    # Ordered features: position in the predefined list is the correct ordinal rank.
    X_ordered = np.stack([_ordered_bucket_idx(df, feat).astype(np.float64) for feat in _ORDERED], axis=1)

    X_nominal_str = df[_NOMINAL].astype(str).values

    # Fixed split seed=0
    (X_ord_tr, X_ord_te,
     X_nom_tr, X_nom_te,
     y_train, y_test) = train_test_split(
        X_ordered, X_nominal_str, y,
        test_size=0.25, random_state=0
    )

    enc = fit_tree_cat_encoder()

    X_train = np.hstack([X_ord_tr, enc.transform(X_nom_tr)])
    X_test  = np.hstack([X_ord_te, enc.transform(X_nom_te)])

    return X_train, X_test, y_train, y_test
