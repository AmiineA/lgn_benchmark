"""
A trained ReLU network as plain arrays, and its forward pass.

Every ReLU model in this repository is saved by scripts/train_relu.py as an
.npz of W0, b0, W1, b1, ... in scikit-learn's layout (W_i has shape
(inputs, outputs)), and every consumer -- the audit runners, the instance
builder, the footprint and timing benchmarks -- reads it back through
`load_relu_npz` and evaluates it through `relu_forward`.

The orientation matters: torch's nn.Linear stores (outputs, inputs), and a
transposed matrix is a perfectly valid network that is simply a DIFFERENT
network, so every distance computed from it would be wrong but plausible.

The output layer is linear. A binary model has ONE logit and predicts class 1
iff logit > 0; a multi-class model predicts the argmax (`relu_classes`).
"""

from __future__ import annotations

import numpy as np


def load_relu_npz(path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(coefs, intercepts) as stored, one entry per layer."""
    with np.load(path) as z:
        n = sum(1 for k in z.files if k.startswith("W"))
        return [z[f"W{i}"] for i in range(n)], [z[f"b{i}"] for i in range(n)]


def relu_forward(coefs, intercepts, X) -> np.ndarray:
    """Output-layer pre-activations, shape (n_rows, n_outputs), in float64."""
    a = np.asarray(X, dtype=np.float64)
    for W, b in zip(coefs[:-1], intercepts[:-1]):
        a = np.maximum(a @ W + b, 0.0)
    return a @ coefs[-1] + intercepts[-1]


def relu_classes(out: np.ndarray) -> np.ndarray:
    """Predicted classes from `relu_forward`'s output."""
    out = np.atleast_2d(out)
    if out.shape[1] == 1:
        return (out[:, 0] > 0).astype(np.int64)
    return out.argmax(axis=1)
