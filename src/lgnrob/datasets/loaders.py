"""
The one place data enters the study.

Every model family -- LGN, ReLU, trees -- and every verifier reads its data
through this module, so all of them see the identical discrete input space by
construction rather than by convention. `ocean.py` does the parsing, splitting,
binning and encoding; this module packages that one encoded space into the
shapes each consumer expects:

    load_for_lgn(...)     torch DataLoaders, for difflogic training
    load_for_relu(...)    numpy float arrays, for sklearn MLPs
    load_for_trees(...)   numpy arrays, ordinal OR encoded
    load_encoded(...)     the raw Encoded record, for verification

They differ only in packaging. `load_encoded` is the source of truth and the
other three call it, so a change to the encoding cannot reach one family and
miss another.

DETERMINISM. `load_for_lgn` builds its train DataLoader with `shuffle=True`,
so iterating it yields rows in an order drawn from torch's GLOBAL RNG. That
order changes what a seeded trainer produces, which previously made "the same
seed" mean two different fitted models across processes. Callers that flatten
the loader (rather than iterating it for SGD) must therefore use
`flatten_train`, which restores a canonical row order and does not depend on
torch's shuffling at all.

CACHING FOR OFFLINE COMPUTE NODES. The encoded arrays are a pure function of
(dataset, seed, n_bins), so they are cached to .npz under `LGNROB_CACHE`
(default `~/.cache/lgnrob`). On a cluster whose compute nodes have no network
this matters less than it looks -- the CSVs are vendored inside the package,
so nothing is ever downloaded -- but the cache still removes repeated parsing
of Adult's 45k rows across a large grid search.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple, Any

import numpy as np

from lgnrob.datasets import images, ocean
from lgnrob.datasets.ocean import DATASETS, DEFAULT_N_BINS, Encoded

CACHE_ROOT = Path(os.environ.get("LGNROB_CACHE",
                                 Path.home() / ".cache" / "lgnrob"))


class Loaders(NamedTuple):
    train: Any
    val: Any
    test: Any


# ---------------------------------------------------------------------------
# the source of truth
# ---------------------------------------------------------------------------

def load_encoded(dataset: str, seed: int = 0,
                 n_bins: int = DEFAULT_N_BINS,
                 use_cache: bool = True) -> Encoded:
    """The encoded dataset. Everything else in this module wraps this."""
    if dataset in images.DATASETS:
        # Fixed thresholds and a fixed split: n_bins and seed do not change
        # the bits, so one cache entry serves every seed.
        load_fn = lambda: images.load(dataset, seed=0)        # noqa: E731
        key = f"{dataset}.npz"
    else:
        load_fn = lambda: ocean.load(dataset, seed=seed, n_bins=n_bins)  # noqa: E731
        key = f"{dataset}_seed{seed}_bins{n_bins}.npz"
    if not use_cache:
        return load_fn()

    path = CACHE_ROOT / key
    if path.is_file():
        try:
            return _from_npz(path)
        except Exception:                       # noqa: BLE001
            # A corrupt or stale-format cache must never be fatal: the CSVs
            # are vendored, so recomputing is always possible and cheap
            # relative to a training run.
            path.unlink(missing_ok=True)

    enc = load_fn()
    try:
        _to_npz(path, enc)
    except OSError:
        pass                                    # read-only filesystem: fine
    return enc


def _to_npz(path: Path, enc: Encoded) -> None:
    import json
    from dataclasses import asdict
    path.parent.mkdir(parents=True, exist_ok=True)
    # The temp name must already end in .npz: np.savez_compressed appends the
    # suffix otherwise, the rename below then finds no file, and the OSError
    # it raises is swallowed by the caller -- the cache was silently never
    # written that way.
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        X_train=enc.X_train, y_train=enc.y_train,
        X_test=enc.X_test, y_test=enc.y_test,
        meta=np.array(json.dumps({
            "dataset": enc.dataset, "seed": enc.seed, "n_bins": enc.n_bins,
            "specs": [asdict(s) for s in enc.specs],
            "bin_edges": enc.bin_edges, "vocabularies": enc.vocabularies,
            "discretization_id": enc.discretization_id,
        })))
    tmp.replace(path)                           # atomic: a killed job cannot
                                                # leave a half-written cache


def _from_npz(path: Path) -> Encoded:
    import json
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return Encoded(
        dataset=meta["dataset"], seed=meta["seed"], n_bins=meta["n_bins"],
        X_train=z["X_train"], y_train=z["y_train"],
        X_test=z["X_test"], y_test=z["y_test"],
        specs=[ocean.FeatureSpec(**s) for s in meta["specs"]],
        bin_edges=meta["bin_edges"], vocabularies=meta["vocabularies"],
        discretization_id=meta["discretization_id"])


def prefetch(datasets=DATASETS, seeds=(0,), n_bins=DEFAULT_N_BINS) -> list[Path]:
    """Materialise every cache entry a job will need.

    Run this on a login node before submitting: cluster compute nodes often have no
    outbound network, and while nothing here downloads anything, doing the
    parse once on shared storage keeps hundreds of array jobs from each
    re-parsing Adult.
    """
    written = []
    for d in datasets:
        for s in seeds:
            load_encoded(d, seed=s, n_bins=n_bins)
            written.append(CACHE_ROOT / f"{d}_seed{s}_bins{n_bins}.npz")
    return written


# ---------------------------------------------------------------------------
# per-family packaging
# ---------------------------------------------------------------------------

def validation_split(y, seed: int, fraction: float):
    """(fit, val) row indices of a training split, stratified by class. Uses
    its own generator, so no global random state is touched."""
    rng = np.random.default_rng(seed)
    val = np.sort(np.concatenate([
        rng.permutation(rows)[:round(fraction * len(rows))]
        for rows in (np.flatnonzero(y == c) for c in np.unique(y))]))
    return np.setdiff1d(np.arange(len(y)), val), val


def load_for_lgn(dataset: str, seed: int = 0, batch_size: int = 128,
                 n_bins: int = DEFAULT_N_BINS, val_fraction: float = 0.0,
                 **_ignored):
    """`(loaders, None, None, n_classes, in_dim)` -- difflogic's training shape.

    The trailing return values are None to match the signature the LGN
    training code already expects.

    val_fraction > 0 holds out that share of the TRAINING split as
    `loaders.val`; the test split is the same either way.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    enc = load_encoded(dataset, seed=seed, n_bins=n_bins)
    # Image datasets stay int8 in memory (CIFAR-10 is 50k x 9216 bits, 1.8 GB
    # as float32); the training loop casts each batch with .float().
    xdt = torch.int8 if dataset in images.DATASETS else torch.float32
    X_tr, y_tr, val = enc.X_train, enc.y_train, None
    if val_fraction:
        fit, held = validation_split(y_tr, seed, val_fraction)
        val = DataLoader(
            TensorDataset(torch.tensor(X_tr[held], dtype=xdt),
                          torch.tensor(y_tr[held], dtype=torch.int64)),
            batch_size=batch_size, shuffle=False)
        X_tr, y_tr = X_tr[fit], y_tr[fit]
    tr = TensorDataset(torch.tensor(X_tr, dtype=xdt),
                       torch.tensor(y_tr, dtype=torch.int64))
    te = TensorDataset(torch.tensor(enc.X_test, dtype=xdt),
                       torch.tensor(enc.y_test, dtype=torch.int64))
    loaders = Loaders(
        train=DataLoader(tr, batch_size=batch_size, shuffle=True),
        val=val,
        test=DataLoader(te, batch_size=batch_size, shuffle=False))
    return loaders, None, None, enc.n_classes, enc.in_dim


def flatten_train(dataset: str, seed: int = 0, n_bins: int = DEFAULT_N_BINS):
    """The train split as arrays, in a CANONICAL order.

    Deliberately not "iterate the DataLoader and concatenate": that loader
    shuffles, so the row order would come from torch's global RNG and the
    resulting fitted model would differ between two processes at the same
    seed. Observed for real on the ReLU side before this existed.
    """
    enc = load_encoded(dataset, seed=seed, n_bins=n_bins)
    order = np.lexsort(np.concatenate([enc.X_train, enc.y_train[:, None]], axis=1).T)
    return enc.X_train[order], enc.y_train[order]


def load_for_relu(dataset: str, seed: int = 0, n_bins: int = DEFAULT_N_BINS):
    """`(X_train, y_train, X_test, y_test, n_classes, in_dim)` as float64.

    The MLP is trained on the SAME bits the LGN and the verifier see -- never
    on raw feature values -- so accuracy, inference and robustness all refer
    to one input space.
    """
    Xtr, ytr = flatten_train(dataset, seed=seed, n_bins=n_bins)
    enc = load_encoded(dataset, seed=seed, n_bins=n_bins)
    return (Xtr.astype(np.float64), ytr,
            enc.X_test.astype(np.float64), enc.y_test,
            enc.n_classes, enc.in_dim)
