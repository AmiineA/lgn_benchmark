"""
Adult Income dataset — UCI predefined train/test split.

Uses adult.data (train) and adult.test (test) from UCI, matching
Petersen et al. (2022) exactly: same source files, same fixed partition.

Binarization is identical to the paper (116 bits, same option list and
bucket thresholds; see _age_bucket/_capital_bucket/_hours_bucket for the
exact per-attribute thresholds).

Numeric features (age, capital-gain, capital-loss, hours-per-week) are
binned with the same thresholds as the paper. Two encodings are available
for LGN via `numeric_encoding`:
  "onehot"      - one bit per bucket (paper-matching, 116 bits total)
  "thermometer" - n-1 cumulative bits per feature with n buckets (112 bits total)
Nominal (unordered) categorical features are always one-hot.

load_for_lgn(seed, numeric_encoding="thermometer") -> (loaders, None, None, C=2, in_dim)
                        seed unused; UCI split is fixed.
load_for_trees(seed) -> (X_train, X_test, y_train, y_test)
                        seed unused; UCI split is fixed.
                        Drops fnlwgt and education-num (redundant).
                        Nominal categoricals -> one-hot.
                        Numeric features -> ordinal-encoded (same thresholds as
                        LGN).
"""

import os
import urllib.request
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

from lgn_benchmark.datasets.encoding import Loaders, thermometer_bits, cache_trees_loader, cache_lgn_loader

_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test",
]
_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "lgn_benchmark")

# Column order in the raw UCI files (14 attributes + label at index 14)
_ATTRIBUTES = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country',
]
_ATTR_IDX = {a: i for i, a in enumerate(_ATTRIBUTES)}

# Nominal (unordered) categorical attributes -> always one-hot.
_NOMINAL_ATTRS = ['workclass', 'education', 'marital-status', 'occupation',
                   'relationship', 'race', 'sex', 'native-country']

# 99-entry option list for nominal categoricals — identical ordering to Petersen et al.
_NOMINAL_OPTION_LIST = [
    # workclass (8)
    'Private', 'Self-emp-not-inc', 'Self-emp-inc', 'Federal-gov',
    'Local-gov', 'State-gov', 'Without-pay', 'Never-worked',
    # education (16)
    'Bachelors', 'Some-college', '11th', 'HS-grad', 'Prof-school',
    'Assoc-acdm', 'Assoc-voc', '9th', '7th-8th', '12th', 'Masters',
    '1st-4th', '10th', 'Doctorate', '5th-6th', 'Preschool',
    # marital-status (7)
    'Married-civ-spouse', 'Divorced', 'Never-married', 'Separated',
    'Widowed', 'Married-spouse-absent', 'Married-AF-spouse',
    # occupation (14)
    'Tech-support', 'Craft-repair', 'Other-service', 'Sales',
    'Exec-managerial', 'Prof-specialty', 'Handlers-cleaners',
    'Machine-op-inspct', 'Adm-clerical', 'Farming-fishing',
    'Transport-moving', 'Priv-house-serv', 'Protective-serv', 'Armed-Forces',
    # relationship (6)
    'Wife', 'Own-child', 'Husband', 'Not-in-family', 'Other-relative', 'Unmarried',
    # race (5)
    'White', 'Asian-Pac-Islander', 'Amer-Indian-Eskimo', 'Other', 'Black',
    # sex (2)
    'Female', 'Male',
    # native-country (41)
    'United-States', 'Cambodia', 'England', 'Puerto-Rico', 'Canada',
    'Germany', 'Outlying-US(Guam-USVI-etc)', 'India', 'Japan', 'Greece',
    'South', 'China', 'Cuba', 'Iran', 'Honduras', 'Philippines', 'Italy',
    'Poland', 'Jamaica', 'Vietnam', 'Mexico', 'Portugal', 'Ireland',
    'France', 'Dominican-Republic', 'Laos', 'Ecuador', 'Taiwan', 'Haiti',
    'Columbia', 'Hungary', 'Guatemala', 'Nicaragua', 'Scotland', 'Thailand',
    'Yugoslavia', 'El-Salvador', 'Trinadad&Tobago', 'Peru', 'Hong',
    'Holand-Netherlands',
]
_NOMINAL_OPTION_IDX = {v: i for i, v in enumerate(_NOMINAL_OPTION_LIST)}
_NOMINAL_DIM = len(_NOMINAL_OPTION_LIST)  # 99

_LABEL_MAP = {'>50K': 1, '<=50K': 0}

# Ordered (ordinal-natured) numeric attributes used as raw features for tree
# models, and binned for LGN. Bucket order is the true semantic order
# (e.g. "no-hours" < "mini-hours" < ... < "most-hours"), not alphabetical.
_ORDERED_ATTRS = ['age', 'capital-gain', 'capital-loss', 'hours-per-week']


def _age_bucket(v: int) -> int:
    if v < 21:    return 0  # minor
    elif v < 30:  return 1  # very-young
    elif v < 45:  return 2  # young
    elif v < 60:  return 3  # middle-aged
    else:         return 4  # senior


def _capital_bucket(v: int) -> int:
    if v == 0:     return 0  # no-gain / no-loss
    elif v < 5000: return 1  # small-gain / small-loss
    else:          return 2  # large-gain / large-loss


def _hours_bucket(v: int) -> int:
    if v == 0:    return 0  # no-hours
    elif v <= 12: return 1  # mini-hours
    elif v <= 25: return 2  # half-hours
    elif v <= 40: return 3  # full-hours
    elif v < 60:  return 4  # more-hours
    else:         return 5  # most-hours


# bucket-index function + bucket count, in the fixed concatenation order
_BUCKET_FN = {
    'age':             (_age_bucket,     5),
    'capital-gain':    (_capital_bucket, 3),
    'capital-loss':    (_capital_bucket, 3),
    'hours-per-week':  (_hours_bucket,   6),
}

# Tree-model raw feature set is identical to the LGN ordered/nominal split.
_TREE_CAT = _NOMINAL_ATTRS
_TREE_NUM = _ORDERED_ATTRS


def _ensure_downloaded():
    os.makedirs(_CACHE_DIR, exist_ok=True)
    for url in _URLS:
        path = os.path.join(_CACHE_DIR, url.split('/')[-1])
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)


def _read_file(filename):
    """Parse a UCI adult file; drop rows with missing values."""
    path = os.path.join(_CACHE_DIR, filename)
    samples = []
    with open(path) as f:
        for line in f:
            if line.startswith('|') or len(line.strip()) <= 2:
                continue
            fields = [d.strip() for d in line.strip().strip('.').split(',')]
            if len(fields) == 15 and '?' not in fields:
                samples.append(fields)
    return samples


def _to_binary(sample, numeric_encoding: str) -> np.ndarray:
    """Convert one parsed UCI row (15 fields) to a binary vector.

    Layout: [nominal one-hot (99 bits)] + [numeric encoding].
    """
    nominal_vec = np.zeros(_NOMINAL_DIM, dtype=np.float32)
    for attr in _NOMINAL_ATTRS:
        idx = _NOMINAL_OPTION_IDX.get(sample[_ATTR_IDX[attr]])
        if idx is not None:
            nominal_vec[idx] = 1.0

    numeric_parts = []
    for attr in _ORDERED_ATTRS:
        bucket_fn, n_buckets = _BUCKET_FN[attr]
        bucket_idx = bucket_fn(int(sample[_ATTR_IDX[attr]]))
        if numeric_encoding == "onehot":
            v = np.zeros(n_buckets, dtype=np.float32)
            v[bucket_idx] = 1.0
        else:  # thermometer
            v = thermometer_bits(np.array([bucket_idx]), n_buckets)[0]
        numeric_parts.append(v)

    return np.concatenate([nominal_vec] + numeric_parts)


def _in_dim(numeric_encoding: str) -> int:
    if numeric_encoding == "onehot":
        numeric_bits = sum(n for _, n in _BUCKET_FN.values())          # 17
    elif numeric_encoding == "thermometer":
        numeric_bits = sum(n - 1 for _, n in _BUCKET_FN.values())      # 13
    else:
        raise ValueError(f"unknown numeric_encoding: {numeric_encoding!r}")
    return _NOMINAL_DIM + numeric_bits


def _load_binary(filename, numeric_encoding):
    samples = _read_file(filename)
    X = np.stack([_to_binary(s, numeric_encoding) for s in samples])
    y = np.array([_LABEL_MAP[s[-1]] for s in samples], dtype=np.int64)
    return X, y


@cache_lgn_loader
def load_for_lgn(seed: int = 42, batch_size: int = 128, info_path: str = "saved_models/adult",
                 numeric_encoding: str = "thermometer", max_train_samples: int = None):
    """seed is accepted for API compatibility but does not affect the split
    (adult's train/test partition is always the fixed UCI adult.data/
    adult.test files).
    numeric_encoding: "onehot" (paper-matching, 116 bits) or
                       "thermometer" (order-preserving, 112 bits).
    max_train_samples: if set, cap the train split at this many rows (a
    fixed, seed-independent stratified subsample) -- for cheap large
    hyperparameter grid searches where dataset size, not model size, is
    what's driving iteration count at a fixed epoch budget.
    """
    _ensure_downloaded()
    os.makedirs(info_path, exist_ok=True)

    X_train, y_train = _load_binary("adult.data", numeric_encoding)
    X_test,  y_test  = _load_binary("adult.test", numeric_encoding)

    if max_train_samples is not None and len(X_train) > max_train_samples:
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=max_train_samples, random_state=0, stratify=y_train
        )

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_ds  = TensorDataset(torch.tensor(X_test),  torch.tensor(y_test))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    return Loaders(train=train_loader, val=None, test=test_loader), None, None, 2, _in_dim(numeric_encoding)


def fit_tree_cat_encoder():
    """The OneHotEncoder load_for_trees fits for the nominal categorical
    columns, factored out so robustness/tree_verifier.py's adult_layout can
    consume this SAME fitted encoder (same train_samples, same fit call)
    instead of independently re-fitting a copy-pasted duplicate that could
    silently drift out of sync (see that module's docstring)."""
    train_samples = _read_file("adult.data")
    X_cat = np.array([[s[_ATTR_IDX[a]] for a in _TREE_CAT] for s in train_samples])
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    enc.fit(X_cat)
    return enc


@cache_trees_loader
def load_for_trees(seed: int = 42, feature_encoding: str = "ordinal"):
    """seed is accepted for API compatibility but does not affect the split.

    feature_encoding:
      "ordinal"    — numeric features encoded as bucket index (same thresholds
                     as LGN; correctly ordered, not alphabetical). Default.
      "continuous" — numeric features kept as raw float values (no bucketing).
    Nominal categoricals are always one-hot in both cases.
    """
    _ensure_downloaded()

    train_samples = _read_file("adult.data")
    test_samples  = _read_file("adult.test")

    def _num_val(s, attr):
        v = int(s[_ATTR_IDX[attr]])
        return float(v) if feature_encoding == "continuous" else float(_BUCKET_FN[attr][0](v))

    def _make_X(samples):
        num = np.array([[_num_val(s, a) for a in _TREE_NUM] for s in samples], dtype=float)
        cat = np.array([[s[_ATTR_IDX[a]] for a in _TREE_CAT] for s in samples])
        return num, cat

    X_tr_num, X_tr_cat = _make_X(train_samples)
    X_te_num, X_te_cat = _make_X(test_samples)

    enc = fit_tree_cat_encoder()

    X_train = np.hstack([X_tr_num, enc.transform(X_tr_cat)])
    X_test  = np.hstack([X_te_num, enc.transform(X_te_cat)])

    y_train = np.array([_LABEL_MAP[s[-1]] for s in train_samples])
    y_test  = np.array([_LABEL_MAP[s[-1]] for s in test_samples])

    return X_train, X_test, y_train, y_test
