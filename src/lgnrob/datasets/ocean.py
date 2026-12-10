"""
The OCEAN datasets, binned into the discrete input space every model in this
study shares.

SOURCE. The CSVs under `raw/` are taken verbatim from Parmentier & Vidal's
OCEAN repository (https://github.com/vidalt/OCEAN, tag v1.0.1, `datasets/`),
the artifact accompanying "Optimal Counterfactual Explanations in Tree
Ensembles" (ICML 2021). They are vendored rather than downloaded so a
checkout reproduces the paper without network access, and because the files
are the experiment: re-deriving them from the raw UCI sources would silently
change the preprocessing this study inherits.

Three of them (adult, credit_card, compas) are OCEAN's `*_processedMACE`
files, i.e. OCEAN itself reuses MACE's preprocessing. That lineage is
recorded here because it is the reason our Adult differs from the UCI Adult
used elsewhere in the LGN literature: 11 features rather than 12 blocks,
45222 rows rather than 48842.

THE FORMAT IS SELF-DESCRIBING, which is why one loader serves all six.
Every OCEAN CSV carries two header rows before the data:

    row 0   feature type       N numeric | D discrete | C categorical | B binary
    row 1   actionability      FREE | FIXED | INCREASING | ...

Actionability constrains which counterfactuals OCEAN considers admissible.
It is READ AND RECORDED here but never enforced: this study measures
unconstrained minimal adversarial distance, and silently applying OCEAN's
actionability would make our numbers answer a different question than the
LGN and ReLU numbers they sit beside. Recording it keeps the option open.

THE ENCODING is the one every model in this study consumes -- LGN, ReLU and
trees alike see these bits and nothing else:

    numeric / discrete   thermometer over quantile bins, n-1 bits for n
                         buckets, bit[i] = 1 iff bucket > i
    categorical          one-hot, one bit per observed category
    binary               one bit, passed through

Bucket edges are fit on the TRAIN SPLIT ONLY and deduplicated, so a feature
whose distribution is dominated by one repeated value yields fewer effective
buckets than the nominal count -- callers must use the effective count. This
mirrors `lgnrob.datasets.encoding.fit_bin_edges` exactly; the two must not
drift, and `tests/test_ocean_encoding.py` pins that.

WHY DISCRETE/NUMERIC ARE TREATED ALIKE. OCEAN distinguishes them because it
must decide whether a counterfactual may take a fractional value. We bin
both, so the distinction collapses: after binning, every non-categorical
feature is an ordinal bucket index either way. The original type is kept in
the spec so the distinction remains recoverable.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent / "raw"

# The eight OCEAN datasets, then the additions of this study, each chosen for
# a property the others lack. covtype (UCI Covertype, class 2 vs rest, built
# by scripts/build_covtype_csv.py): 581k rows and a 40-category feature. url
# (Hannousse & Yahiouche phishing URLs, built by scripts/build_url_csv.py):
# 62 features, the most of any dataset, mostly heavy-tailed counts.
DATASETS = ("adult", "credit_card", "compas", "german_credit", "phishing",
            "spambase", "online_news", "covtype", "url")



def seed_tag(seed: int) -> str:
    """File-name tag of a model seed for instance sets and robustness results:
    "" for seed 0, whose files predate the multi-seed runs and keep their
    names, "__seed<s>" otherwise."""
    return "" if seed == 0 else f"__seed{seed}"


# Online News and Spambase were once excluded on estimated widths of ~389 and
# ~513 bits. Measured after quantile deduplication they are 343 and 149
# (Spambase's word frequencies are mostly zero, so most bins collapse), and
# both were readmitted on 2026-10-28.
EXCLUDED: dict[str, str] = {}

TYPE_CODES = {"N": "numeric", "D": "discrete", "C": "categorical", "B": "binary"}
TARGET_COLUMN = "Class"

DEFAULT_N_BINS = 10


@dataclass(frozen=True)
class FeatureSpec:
    """One block of the encoded bit vector. Identical in meaning to the LGN
    side's layout spec, so downstream code needs no translation."""

    name: str
    kind: Literal["numeric", "categorical"]      # post-binning kind
    encoding: Literal["thermometer", "onehot"]
    start: int
    width: int              # bits occupied
    n_buckets: int          # reachable levels
    weight: float           # 1/(n_buckets-1) for numeric; 0.0 for categorical
    ocean_type: str         # the ORIGINAL N/D/C/B, kept so the distinction survives
    actionability: str      # recorded, never enforced -- see module docstring

    @property
    def stop(self) -> int:
        return self.start + self.width


def raw_path(dataset: str) -> Path:
    if dataset in EXCLUDED:
        raise ValueError(f"{dataset} is excluded from this study: {EXCLUDED[dataset]}")
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
    return RAW_DIR / f"{dataset}.csv"


def read_raw(dataset: str):
    """(X_df, y, types, actionability) straight off the OCEAN CSV.

    The two header rows are consumed here and nowhere else, so no other code
    has to know about OCEAN's format.
    """
    df = pd.read_csv(raw_path(dataset), low_memory=False)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]

    types = {c: str(df[c].iloc[0]).strip() for c in feature_cols}
    actionability = {c: str(df[c].iloc[1]).strip() for c in feature_cols}
    unknown = {c: t for c, t in types.items() if t not in TYPE_CODES}
    if unknown:
        raise ValueError(
            f"{dataset}: unrecognised OCEAN type codes {unknown}; expected "
            f"one of {sorted(TYPE_CODES)} in the first data row")

    body = df.drop(index=[0, 1]).reset_index(drop=True)
    y = pd.to_numeric(body[TARGET_COLUMN], errors="coerce").to_numpy(dtype=np.int64)

    # Categorical AND binary columns may hold STRING labels: the
    # MACE-processed files (adult, credit_card, compas) are fully numeric, but
    # german_credit has 'male'/'female' and students has 'yes'/'no', 'GP'/'MS',
    # 'GT3'/'LE3'. Both kinds are mapped to indices through a SORTED
    # vocabulary rather than order-of-appearance, so the mapping depends only
    # on the file's contents and not on its row order -- a reordered CSV must
    # not silently permute the one-hot columns or flip a binary feature's
    # polarity.
    X = pd.DataFrame(index=body.index)
    vocabularies: dict[str, list[str]] = {}
    for c in feature_cols:
        col = body[c]
        if types[c] in ("C", "B"):
            vocab = sorted(str(v) for v in col.dropna().unique())
            if types[c] == "B" and len(vocab) != 2:
                raise ValueError(
                    f"{dataset}: column {c!r} is declared binary but takes "
                    f"{len(vocab)} values {vocab}; the declared type and the "
                    f"data disagree")
            vocabularies[c] = vocab
            X[c] = col.astype(str).map({v: i for i, v in enumerate(vocab)})
        else:
            X[c] = pd.to_numeric(col, errors="coerce")

    if X.isna().to_numpy().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(
            f"{dataset}: values could not be parsed in {bad}. A non-categorical "
            f"column holding text, or a category absent from the vocabulary, "
            f"means the file or the header convention changed")
    if set(np.unique(y)) - {0, 1}:
        raise ValueError(f"{dataset}: expected a binary Class column, got {np.unique(y)}")
    return X, y, types, actionability, vocabularies


# ---------------------------------------------------------------------------
# binning
# ---------------------------------------------------------------------------

def fit_bin_edges(X_train: np.ndarray, n_bins: int):
    """Quantile bin edges, fit on the TRAIN SPLIT only, deduplicated.

    Deduplication is load-bearing, not tidying. A feature dominated by one
    repeated value (a 0 sentinel for a missing measurement, say) yields
    duplicate quantile edges, which would collapse several nominal buckets
    into one empty, unreachable bucket while every downstream consumer still
    assumed the nominal count. After `np.unique` the EFFECTIVE bucket count
    is `len(edges) + 1` and can be smaller than `n_bins`; every width, weight
    and domain enumeration must use the effective count.

    Identical in behaviour to the LGN side's own `fit_bin_edges`, which this
    study inherits its encoded space from.
    """
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = []
    for j in range(X_train.shape[1]):
        e = np.unique(np.quantile(X_train[:, j], qs))
        edges.append(e.astype(np.float64))
    return edges


def bin_indices(X: np.ndarray, edges) -> np.ndarray:
    """Bucket index per value: `searchsorted(edges, x, side="right")`.

    Values below every edge land in bucket 0 and values above every edge in
    bucket len(edges); a test-split value outside the train-split range is
    therefore clamped into the end buckets rather than creating a new one.
    """
    out = np.empty(X.shape, dtype=np.int64)
    for j in range(X.shape[1]):
        out[:, j] = np.searchsorted(edges[j], X[:, j], side="right")
    return out


def thermometer_bits(bucket_idx: np.ndarray, n_buckets: int) -> np.ndarray:
    """`n_buckets - 1` bits, bit[i] = 1 iff bucket > i.

    Bucket 0 is all-zeros and bucket n-1 all-ones, so no bit is constant and
    Hamming distance equals bucket distance -- the property the whole weighted
    metric rests on.
    """
    width = max(n_buckets - 1, 0)
    return (bucket_idx[:, None] > np.arange(width)[None, :]).astype(np.int8)


def onehot_bits(idx: np.ndarray, n_categories: int) -> np.ndarray:
    out = np.zeros((len(idx), n_categories), dtype=np.int8)
    out[np.arange(len(idx)), idx] = 1
    return out


# ---------------------------------------------------------------------------
# the encoded space
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Encoded:
    """One dataset, fully encoded, plus everything needed to interpret it."""

    dataset: str
    seed: int
    n_bins: int
    X_train: np.ndarray          # (n, in_dim) int8 bits
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    specs: list[FeatureSpec]
    bin_edges: dict              # feature -> edge list (numeric/discrete only)
    vocabularies: dict           # feature -> ordered category labels
    discretization_id: str

    @property
    def in_dim(self) -> int:
        return self.specs[-1].stop if self.specs else 0

    @property
    def n_classes(self) -> int:
        # Every tabular dataset here is binary; the image datasets have 10.
        # Read off the labels so one record type serves both.
        return int(max(self.y_train.max(), self.y_test.max())) + 1


def _split(X, y, seed: int, test_size: float = 0.2):
    """Stratified train/test split.

    Every dataset here is split the same way. Unlike the LGN side's inherited
    loaders -- where adult used a fixed UCI partition and breast_cancer
    hardcoded random_state=0 regardless of the seed -- the seed genuinely
    moves the split for all six, so seed variance means the same thing
    everywhere and can be averaged.
    """
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
    return X[tr], y[tr], X[te], y[te]


def load(dataset: str, seed: int = 0, n_bins: int = DEFAULT_N_BINS) -> Encoded:
    """Load, split, bin and encode one dataset into the shared bit space."""
    X_df, y, types, actionability, vocabularies = read_raw(dataset)
    names = list(X_df.columns)
    X_raw = X_df.to_numpy(dtype=np.float64)
    Xtr_raw, ytr, Xte_raw, yte = _split(X_raw, y, seed)

    ordinal_cols = [j for j, c in enumerate(names) if types[c] in ("N", "D")]
    edges_by_col = {}
    if ordinal_cols:
        fitted = fit_bin_edges(Xtr_raw[:, ordinal_cols], n_bins)
        edges_by_col = {names[j]: e for j, e in zip(ordinal_cols, fitted)}

    specs: list[FeatureSpec] = []
    train_blocks, test_blocks = [], []
    pos = 0
    for j, c in enumerate(names):
        t = types[c]
        if t in ("N", "D"):
            e = edges_by_col[c]
            n_buckets = len(e) + 1
            btr = np.searchsorted(e, Xtr_raw[:, j], side="right")
            bte = np.searchsorted(e, Xte_raw[:, j], side="right")
            width = max(n_buckets - 1, 0)
            if width == 0:
                # A feature with a single reachable bucket carries no
                # information and no bit. Dropped rather than encoded as a
                # constant, which would be a bit the model reads and can
                # never change.
                continue
            train_blocks.append(thermometer_bits(btr, n_buckets))
            test_blocks.append(thermometer_bits(bte, n_buckets))
            specs.append(FeatureSpec(
                name=c, kind="numeric", encoding="thermometer", start=pos,
                width=width, n_buckets=n_buckets,
                weight=1.0 / (n_buckets - 1), ocean_type=t,
                actionability=actionability[c]))
            pos += width
        elif t == "C":
            n_cat = len(vocabularies[c])
            train_blocks.append(onehot_bits(Xtr_raw[:, j].astype(np.int64), n_cat))
            test_blocks.append(onehot_bits(Xte_raw[:, j].astype(np.int64), n_cat))
            specs.append(FeatureSpec(
                name=c, kind="categorical", encoding="onehot", start=pos,
                width=n_cat, n_buckets=n_cat, weight=0.0, ocean_type=t,
                actionability=actionability[c]))
            pos += n_cat
        else:  # binary -- already one bit, and a 2-bucket thermometer IS one bit
            train_blocks.append(Xtr_raw[:, j].astype(np.int8)[:, None])
            test_blocks.append(Xte_raw[:, j].astype(np.int8)[:, None])
            specs.append(FeatureSpec(
                name=c, kind="numeric", encoding="thermometer", start=pos,
                width=1, n_buckets=2, weight=1.0, ocean_type=t,
                actionability=actionability[c]))
            pos += 1

    X_train = np.concatenate(train_blocks, axis=1).astype(np.int8)
    X_test = np.concatenate(test_blocks, axis=1).astype(np.int8)
    return Encoded(
        dataset=dataset, seed=seed, n_bins=n_bins,
        X_train=X_train, y_train=ytr, X_test=X_test, y_test=yte,
        specs=specs,
        bin_edges={k: v.tolist() for k, v in edges_by_col.items()},
        vocabularies=vocabularies,
        discretization_id=discretization_id(dataset, seed, n_bins, specs, edges_by_col),
    )


def discretization_id(dataset, seed, n_bins, specs, edges_by_col) -> str:
    """Stable hash over everything that determines the discrete input space.

    Includes the fitted EDGES, not merely their count: two seeds can produce
    edge sets of identical size but different position, and a harness that
    hashed only the counts would happily verify a model against the wrong
    discretization and report entirely plausible numbers.
    """
    import json
    payload = {
        "dataset": dataset, "seed": int(seed), "n_bins": int(n_bins),
        "layout": [asdict(s) for s in specs],
        "bin_edges": {k: list(map(float, v)) for k, v in sorted(edges_by_col.items())},
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()
