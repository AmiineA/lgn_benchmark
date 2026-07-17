"""
COMPAS recidivism dataset (ProPublica) — predicting the COMPAS risk category.

Source: propublica/compas-analysis GitHub repo, compas-scores-raw.csv
(Northpointe's raw assessment export — a person can appear in several rows,
one per scale: Risk of Recidivism / Risk of Violence / Risk of Failure to
Appear; possibly more than once per scale across screenings).

Columns kept (raw 0-based indices [7, 8, 11, 14, 18, 21, 24]):
    Sex_Code_Text    -> gender     nominal, 2 values
    Ethnic_Code_Text -> race       nominal, 9 values
    ScaleSet                       nominal, 2 values ("Risk and Prescreen" / "All Scales")
    LegalStatus                    nominal, 7 values
    RecSupervisionLevel            ordered, 1..4 (1=Low, 2=Medium,
                                    3=Medium with Override Consideration, 4=High)
    DisplayText                    nominal, 3 values (which scale this row scores)
    ScoreText        -> target     Low/Medium/High -> 0/1/2

gender, race, ScaleSet, LegalStatus, DisplayText have no natural order and are
always one-hot. RecSupervisionLevel is the one ordered/numeric-natured feature
(its integer code already *is* the correct semantic rank, so no bucketing is
needed — unlike adult's age/hours, there are no thresholds to choose). Two
encodings are available for LGN via `numeric_encoding`:
  "onehot"      - one bit per level (4 bits)
  "thermometer" - n-1 cumulative bits (3 bits), no bit constant across all values

Row-level split, no person-level grouping: the source columns kept above do
not retain a person identifier (dropped when the raw file is trimmed down to
the 7 columns above), and both load_for_lgn/load_for_trees's train_test_split
operate on these rows directly. Since a person can contribute multiple rows
(one per scale/screening, see above), the same individual's data can appear
in both the train and test split across different rows. This is a known,
accepted convention for this benchmark, not an oversight — matching this
dataset's common usage in the tabular-robustness literature, which typically
treats each COMPAS assessment row as an independent example.

load_for_lgn(seed, numeric_encoding="thermometer") -> (loaders, None, None, C=3, in_dim)
load_for_trees(seed) -> (X_train, X_test, y_train, y_test)
    RecSupervisionLevel kept as its raw integer code (1-4); already ordinal,
    so there is no separate "continuous" bucketing variant to expose here
    (breast_cancer's load_for_trees is the same way — no feature_encoding flag).
    Nominal categoricals -> one-hot, fit on the train split only.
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

_URL = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-raw.csv"
_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "lgn_benchmark", "compas-scores-raw.csv")

# 0-based raw column indices kept from the source file, then renamed.
_KEEP_COLS = [7, 8, 11, 14, 18, 21, 24]
_RENAME = {"Sex_Code_Text": "gender", "Ethnic_Code_Text": "race"}

# Nominal (unordered) features — always one-hot.
_NOMINAL = ["gender", "race", "ScaleSet", "LegalStatus", "DisplayText"]

# Ordered (ordinal-natured) feature — integer code is already the correct rank.
_ORDERED = "RecSupervisionLevel"

_LABEL_MAP = {"Low": 0, "Medium": 1, "High": 2}


def _download() -> pd.DataFrame:
    if not os.path.exists(_CACHE):
        os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
        urllib.request.urlretrieve(_URL, _CACHE)
    df = pd.read_csv(_CACHE)
    df = df[df.columns[_KEEP_COLS]].rename(columns=_RENAME)
    return df.dropna()


def _in_dim(numeric_encoding: str, cat_map: dict) -> int:
    nominal_bits = sum(len(cat_map[c]) for c in _NOMINAL)
    n_levels = len(cat_map[_ORDERED])
    if numeric_encoding == "onehot":
        ordered_bits = n_levels
    elif numeric_encoding == "thermometer":
        ordered_bits = n_levels - 1
    else:
        raise ValueError(f"unknown numeric_encoding: {numeric_encoding!r}")
    return nominal_bits + ordered_bits


def _nominal_onehot(df: pd.DataFrame, feat: str, cat_map: dict) -> np.ndarray:
    """Vectorized one-hot against cat_map[feat] (unseen -> all-zero row)."""
    options = cat_map[feat]
    codes = pd.Categorical(df[feat], categories=options).codes
    out = np.zeros((len(df), len(options)), dtype=np.float32)
    valid = codes >= 0
    out[np.where(valid)[0], codes[valid]] = 1.0
    return out


def _ordered_bucket_idx(df: pd.DataFrame, cat_map: dict) -> np.ndarray:
    """Vectorized bucket index for RecSupervisionLevel (unseen -> bucket 0)."""
    options = cat_map[_ORDERED]
    codes = pd.Categorical(df[_ORDERED], categories=options).codes
    return np.where(codes < 0, 0, codes).astype(np.int64)


def _encode_all(df: pd.DataFrame, cat_map: dict, numeric_encoding: str) -> np.ndarray:
    parts = [_nominal_onehot(df, feat, cat_map) for feat in _NOMINAL]
    bucket_idx = _ordered_bucket_idx(df, cat_map)
    n = len(cat_map[_ORDERED])
    if numeric_encoding == "onehot":
        parts.append(onehot_bits(bucket_idx, n))
    else:  # thermometer
        parts.append(thermometer_bits(bucket_idx, n))
    return np.concatenate(parts, axis=1)


def get_lgn_cat_map(seed: int) -> dict:
    """Train-only nominal vocabulary for LGN encoding, fit on the SAME
    train split load_for_trees(seed) uses (see fit_tree_cat_encoder) --
    single source of truth for both load_for_lgn's cat_map (encoding bit
    width) and robustness.lgn_circuit.lgn_layout's compas branch
    (verification bit layout), so the two can never independently drift,
    and so the LGN attacker's categorical domain is the SAME vocabulary the
    tree attacker's train-fit OneHotEncoder observed -- unlike
    adult/breast_cancer, compas has no externally-fixed option list to
    allocate bit width against (its "full vocabulary" is just whatever this
    particular download's rows happen to contain), so there's no offset-
    correctness reason to prefer full-data vocabulary over train-only here
    (contrast robustness/lgn_circuit.py's lgn_layout docstring on adult).

    Always uses the RAW seed (ignoring load_for_lgn's internal
    max_train_samples/split_seed=0 override for its own grid-search-only
    subsampling path, see load_for_lgn) -- the point is alignment with
    load_for_trees(seed)'s own train vocabulary, not with a completely
    separate grid-search convention.

    RecSupervisionLevel's range (cat_map[_ORDERED]) is intentionally left
    full-data-derived, unchanged: robustness.tree_verifier.compas_layout's
    numeric feature also reads its value range from the full download (see
    that function), so there is no tree/LGN asymmetry to fix there -- this
    item is scoped to the NOMINAL categorical blocks only.
    """
    df = _download()
    y = df["ScoreText"].map(_LABEL_MAP).values
    X_num = df[[_ORDERED]].values.astype(float)
    X_nom_str = df[_NOMINAL].astype(str).values
    (_, _, X_nom_tr, _, _, _) = train_test_split(
        X_num, X_nom_str, y, test_size=0.2, random_state=seed, stratify=y
    )
    cat_map = {feat: sorted(pd.unique(X_nom_tr[:, i])) for i, feat in enumerate(_NOMINAL)}
    cat_map[_ORDERED] = sorted(df[_ORDERED].unique())  # [1, 2, 3, 4], full-data range -- see docstring
    return cat_map


@cache_lgn_loader
def load_for_lgn(seed: int = 42, batch_size: int = 128,
                 info_path: str = "saved_models/compas",
                 numeric_encoding: str = "thermometer",
                 max_train_samples: int = None):
    """numeric_encoding: "onehot" (4 bits for RecSupervisionLevel) or
    "thermometer" (3 bits) — see module docstring.

    max_train_samples: if set, cap the train split at this many rows (a
    stratified subsample) -- for cheap large hyperparameter grid searches
    where dataset size, not model size, is what's driving iteration count
    at a fixed epoch budget. Setting this ALSO fixes the train/test split
    itself to a constant internal seed (not the `seed` argument), so every
    call with the same max_train_samples returns byte-identical train/test
    data regardless of `seed` -- one fixed subset for the whole grid
    search, with only model init/order varying across seeds. The nominal
    vocabulary (get_lgn_cat_map) still uses the raw `seed`, not this
    override -- see that function's docstring.
    """
    os.makedirs(info_path, exist_ok=True)
    df = _download()
    y = df["ScoreText"].map(_LABEL_MAP).values.astype(np.int64)

    cat_map = get_lgn_cat_map(seed)

    X = _encode_all(df, cat_map, numeric_encoding)

    split_seed = 0 if max_train_samples is not None else seed
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=split_seed, stratify=y
    )

    if max_train_samples is not None and len(X_train) > max_train_samples:
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=max_train_samples, random_state=0, stratify=y_train
        )

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_ds  = TensorDataset(torch.tensor(X_test),  torch.tensor(y_test))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    loaders = Loaders(train=train_loader, val=None, test=test_loader)
    return loaders, None, None, 3, _in_dim(numeric_encoding, cat_map)


def fit_tree_cat_encoder(seed: int):
    """The OneHotEncoder load_for_trees fits for the nominal columns (train
    split at THIS seed), factored out so robustness/tree_verifier.py's
    compas_layout can consume this SAME fitted encoder instead of
    independently re-fitting a copy-pasted duplicate that could silently
    drift out of sync (see that module's docstring). compas's split is
    seed-dependent (unlike adult/breast_cancer), so this must be re-fit per
    seed, same as load_for_trees itself."""
    df = _download()
    y = df["ScoreText"].map(_LABEL_MAP).values
    X_num = df[[_ORDERED]].values.astype(float)
    X_nom_str = df[_NOMINAL].astype(str).values
    (_, _, X_nom_tr, _, _, _) = train_test_split(
        X_num, X_nom_str, y, test_size=0.2, random_state=seed, stratify=y
    )
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    enc.fit(X_nom_tr)
    return enc


@cache_trees_loader
def load_for_trees(seed: int = 42):
    df = _download()
    y = df["ScoreText"].map(_LABEL_MAP).values

    X_num = df[[_ORDERED]].values.astype(float)     # raw ordinal code 1-4
    X_nom_str = df[_NOMINAL].astype(str).values

    (X_num_tr, X_num_te,
     X_nom_tr, X_nom_te,
     y_train, y_test) = train_test_split(
        X_num, X_nom_str, y, test_size=0.2, random_state=seed, stratify=y
    )

    enc = fit_tree_cat_encoder(seed)

    X_train = np.hstack([X_num_tr, enc.transform(X_nom_tr)])
    X_test  = np.hstack([X_num_te, enc.transform(X_nom_te)])

    return X_train, X_test, y_train, y_test
