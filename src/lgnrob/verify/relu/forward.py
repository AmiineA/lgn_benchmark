"""
The numpy REFERENCE forward pass -- the oracle every export and every backend
is checked against.

This exists for exactly one reason: sklearn stores `coefs_` as (n_in, n_out)
and torch's nn.Linear stores weight as (n_out, n_in). A transposed export
produces a perfectly valid network that is simply a DIFFERENT network, and
every distance computed from it is wrong but entirely plausible. Nothing in a
solver's output reveals that. So one implementation, here, is declared
authoritative, and tests/ asserts that every export and every backend's own
loaded copy agrees with it to 1e-6 on random VALID encoded inputs.

Architecture contract (models/train_relu.py enforces it): Dense + ReLU only,
ReLU on every hidden layer, NO activation on the output. The output is a raw
pre-activation logit. sklearn's `out_activation_` is "logistic" for a binary
MLPClassifier, but that activation is applied only inside predict_proba --
`coefs_`/`intercepts_` describe the pre-activation graph, which is what we
export and what every backend reasons about.
"""

from __future__ import annotations

import numpy as np


def forward_logits(coefs: list[np.ndarray], intercepts: list[np.ndarray],
                   X: np.ndarray) -> np.ndarray:
    """Raw output-layer pre-activations for a batch.

    coefs[k]: (n_in_k, n_out_k), sklearn's orientation. ReLU after every layer
    except the last. Returns (n_samples, n_outputs); for the single-logit
    convention n_outputs == 1.
    """
    if len(coefs) != len(intercepts):
        raise ValueError(f"{len(coefs)} weight matrices vs {len(intercepts)} bias vectors")
    a = np.asarray(X, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[1] != coefs[0].shape[0]:
        raise ValueError(
            f"input width {a.shape[1]} does not match the first weight matrix's "
            f"{coefs[0].shape[0]} rows -- this is the transposition failure mode "
            f"this module exists to catch"
        )
    n = len(coefs)
    for k in range(n):
        a = a @ np.asarray(coefs[k], dtype=np.float64) + np.asarray(intercepts[k], dtype=np.float64)
        if k < n - 1:
            a = np.maximum(a, 0.0)
    return a


def forward_scalar_logit(coefs, intercepts, X) -> np.ndarray:
    """(n_samples,) scalar logit under the single-logit convention."""
    out = forward_logits(coefs, intercepts, X)
    if out.shape[1] != 1:
        raise ValueError(
            f"expected the single-logit convention (1 output unit), got "
            f"{out.shape[1]} -- output_convention in the model metadata disagrees "
            f"with the actual artifact"
        )
    return out[:, 0]


def predict(coefs, intercepts, X) -> np.ndarray:
    from common.flip import predicted_class_from_logit
    return predicted_class_from_logit(forward_scalar_logit(coefs, intercepts, X))


def logit_scale(coefs, intercepts, X) -> float:
    """The per-model scale the ReLU tie-break epsilon is expressed relative to
    (see common/flip.py): the median absolute logit over a reference batch,
    normally the test split. Recorded in model metadata at training time so
    every backend derives the SAME epsilon from the SAME number.

    Falls back to the mean absolute logit if the median is degenerate (a model
    that puts half its points exactly on the boundary), and refuses to return
    zero -- an epsilon of zero would silently turn the strict direction into
    the non-strict one.
    """
    z = np.abs(forward_scalar_logit(coefs, intercepts, X))
    scale = float(np.median(z))
    if scale <= 0:
        scale = float(np.mean(z))
    if scale <= 0:
        raise ValueError("model produces identically-zero logits; no decision boundary")
    return scale


def random_valid_inputs(specs, n: int, rng: np.random.Generator) -> np.ndarray:
    """A batch of uniformly random VALID encoded inputs.

    Used by the contract tests. Random 0/1 vectors would not do: they are
    almost never valid thermometer/one-hot codes, so a bug that only shows on
    the valid manifold would be missed.
    """
    from common.encoding import encode, in_dim
    out = np.zeros((n, in_dim(specs)), dtype=np.int8)
    for i in range(n):
        levels = [int(rng.integers(0, s.n_buckets)) for s in specs]
        out[i] = encode(levels, specs)
    return out
