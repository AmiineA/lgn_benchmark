"""
MNIST, Fashion-MNIST and CIFAR-10 as discrete bit vectors, in the same
`Encoded` record the tabular datasets use, so every model family and every
verifier reads them without new code paths.

THE ENCODING. Each pixel-channel value v in [0, 1] becomes a thermometer block
of T bits, bit t = [v > theta_t]:

    mnist, fashion_mnist   T = 1, theta = (0.5,)              784 bits
    cifar10                T = 3, theta = (0.25, 0.5, 0.75)   3072 * 3 = 9216 bits

MNIST at one bit per pixel is Petersen et al.'s binarized MNIST (difflogic,
NeurIPS 2022, and the MNIST LogicTreeNets of the convolutional LGN paper,
NeurIPS 2024), and it is the encoding the earlier SAT experiments in
~/difflogic_verify used (`x.round()`). CIFAR-10 at three thresholds is the
2-bit input of difflogic's CIFAR models and of LogicTreeNet-S/M.

THE DISTANCE this induces. Every block is a thermometer feature with
n_buckets = T + 1, so the shared weighted L1 (`layout_adapter`) gives a block
weight 1/T. For MNIST that weight is 1 and r* is the number of flipped
pixels, i.e. an L0 distance on the binarized image, which is the quantity
few-pixel verifiers (Calzone, CoVerD) bound. For CIFAR-10 one threshold step
of one channel costs 1/3 and a full 0 -> 1 swing of a channel costs 1.

BIT ORDER. A thermometer block must be contiguous, so bits are laid out
channel-major, then row, then column, then threshold:

    flat index = ((c * H + h) * W + w) * T + t

`to_image` turns a flat batch into the (N, C*T, H, W) tensor convolutional
models consume, with channel index c * T + t. Both directions live here so the
layout is defined once.

RAW DATA comes from torchvision and is downloaded into `LGNROB_DATA` (default
~/.cache/lgnrob/raw). Alliance compute nodes have no network, so run
`python -m lgnrob.datasets.images --prefetch` on a login node first.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from lgnrob.datasets.ocean import Encoded, FeatureSpec

DATA_ROOT = Path(os.environ.get("LGNROB_DATA",
                                Path.home() / ".cache" / "lgnrob" / "raw"))

# name -> (torchvision class name, channels, height, width, thresholds)
CONFIG = {
    "mnist":         ("MNIST",        1, 28, 28, (0.5,)),
    "fashion_mnist": ("FashionMNIST", 1, 28, 28, (0.5,)),
    "cifar10":       ("CIFAR10",      3, 32, 32, (0.25, 0.5, 0.75)),
}
DATASETS = tuple(CONFIG)
N_CLASSES = 10

# Validation images held out from the END of the official training split, for
# model selection. Petersen et al. use 50k/10k on MNIST and 45k/5k on CIFAR-10.
VAL_SIZE = {"mnist": 10_000, "fashion_mnist": 10_000, "cifar10": 5_000}


def shape_of(dataset: str) -> tuple[int, int, int, int]:
    """(C, H, W, T) of a dataset's encoding."""
    _, c, h, w, thr = CONFIG[dataset]
    return c, h, w, len(thr)


def _raw(dataset: str, train: bool) -> tuple[np.ndarray, np.ndarray]:
    """(images as float32 in [0, 1] with shape (N, C, H, W), labels int64)."""
    import torchvision

    cls_name = CONFIG[dataset][0]
    cls = getattr(torchvision.datasets, cls_name)
    ds = cls(root=str(DATA_ROOT), train=train, download=True)
    x = np.asarray(ds.data)
    # MNIST-like datasets store (N, H, W); CIFAR stores (N, H, W, C).
    x = x[:, None, :, :] if x.ndim == 3 else x.transpose(0, 3, 1, 2)
    y = np.asarray(ds.targets, dtype=np.int64)
    return x.astype(np.float32) / 255.0, y


def binarize(images: np.ndarray, thresholds) -> np.ndarray:
    """(N, C, H, W) floats -> (N, C*H*W*T) int8 bits in the flat order above."""
    thr = np.asarray(thresholds, dtype=np.float32)
    bits = images[..., None] > thr            # (N, C, H, W, T)
    return bits.reshape(len(images), -1).astype(np.int8)


def to_image(x, dataset: str):
    """Flat bits (N, C*H*W*T) -> (N, C*T, H, W), channel index c*T + t.

    Works on numpy arrays and torch tensors alike (only reshape/transpose)."""
    c, h, w, t = shape_of(dataset)
    x = x.reshape(-1, c, h, w, t)
    if hasattr(x, "permute"):
        return x.permute(0, 1, 4, 2, 3).reshape(-1, c * t, h, w)
    return x.transpose(0, 1, 4, 2, 3).reshape(-1, c * t, h, w)


def train_val_split(enc: Encoded):
    """(X_tr, y_tr, X_val, y_val): the last VAL_SIZE training images become the
    validation set. Fixed, so every family selects on the same images."""
    n_val = VAL_SIZE[enc.dataset]
    return (enc.X_train[:-n_val], enc.y_train[:-n_val],
            enc.X_train[-n_val:], enc.y_train[-n_val:])


def specs_for(dataset: str) -> list[FeatureSpec]:
    c, h, w, t = shape_of(dataset)
    specs = []
    start = 0
    for ci in range(c):
        for hi in range(h):
            for wi in range(w):
                specs.append(FeatureSpec(
                    name=f"c{ci}_{hi}_{wi}", kind="numeric",
                    encoding="thermometer", start=start, width=t,
                    n_buckets=t + 1, weight=1.0 / t, ocean_type="N",
                    actionability="FREE"))
                start += t
    return specs


def load(dataset: str, seed: int = 0) -> Encoded:
    """The standard train/test split, binarized. `seed` is recorded only: the
    split is the dataset's own fixed one, so every seed sees the same data."""
    if dataset not in CONFIG:
        raise ValueError(f"unknown image dataset {dataset!r}; expected one of {DATASETS}")
    thr = CONFIG[dataset][4]
    xtr, ytr = _raw(dataset, train=True)
    xte, yte = _raw(dataset, train=False)
    return Encoded(
        dataset=dataset, seed=seed, n_bins=len(thr) + 1,
        X_train=binarize(xtr, thr), y_train=ytr,
        X_test=binarize(xte, thr), y_test=yte,
        specs=specs_for(dataset),
        bin_edges={"thresholds": list(thr)}, vocabularies={},
        discretization_id=f"{dataset}_thr" + "-".join(f"{v:g}" for v in thr))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--prefetch", action="store_true",
                   help="download every raw dataset into LGNROB_DATA")
    args = p.parse_args()
    if args.prefetch:
        for d in DATASETS:
            enc = load(d)
            print(f"{d:<14} train {enc.X_train.shape}  test {enc.X_test.shape}  "
                  f"ones {enc.X_train.mean():.3f}")
