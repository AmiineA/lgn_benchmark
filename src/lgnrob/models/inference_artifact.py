"""
The smallest representation of a trained model that can still run inference,
for both families, plus an evaluator that runs from exactly that representation.

This is what the benchmark's memory-footprint column measures. Neither training
checkpoint is a fair answer to "how big is this model":

  * An LGN .pt stores `weights` as [k, 16] float32 -- the SOFT MIXTURE over the
    sixteen binary ops that only exists so the network can be differentiated.
    Inference uses argmax over those sixteen, i.e. 4 bits per gate. It also
    stores `selected_inputs` as int64, where the index range never needs more
    than uint16. On students/small that is 32 kB of tensors standing in for a
    model that needs about 1 kB.
  * A ReLU .joblib pickles the whole fitted MLPClassifier -- optimiser moments,
    loss curve, the lot -- none of which a forward pass reads.

So both families are exported down to exactly the arrays a forward pass touches,
and `verify_*` re-runs the predictions from those arrays and refuses to return a
size unless they match the original model on every point. A footprint number for
a representation that cannot reproduce the model is not a measurement of
anything.

The headline number is the SUM OF ARRAY BYTES (what must be resident to
predict), not a file size: .npz is a zip container whose per-array headers cost
more than the payload for the smaller models, which would measure the container
rather than the model. File sizes are recorded alongside anyway.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# difflogic's sixteen binary ops (functional.py::bin_op) evaluated on booleans.
# Indices are difflogic's own and must not be reordered: they index the argmax
# of the trained `weights`, so a permutation here silently computes a different
# network.
_OPS = (
    lambda a, b: np.zeros_like(a),        # 0  FALSE
    lambda a, b: a & b,                   # 1  AND
    lambda a, b: a & ~b,                  # 2  a AND NOT b
    lambda a, b: a,                       # 3  a
    lambda a, b: ~a & b,                  # 4  NOT a AND b
    lambda a, b: b,                       # 5  b
    lambda a, b: a ^ b,                   # 6  XOR
    lambda a, b: a | b,                   # 7  OR
    lambda a, b: ~(a | b),                # 8  NOR
    lambda a, b: ~(a ^ b),                # 9  XNOR
    lambda a, b: ~b,                      # 10 NOT b
    lambda a, b: a | ~b,                  # 11 a OR NOT b
    lambda a, b: ~a,                      # 12 NOT a
    lambda a, b: ~a | b,                  # 13 NOT a OR b
    lambda a, b: ~(a & b),                # 14 NAND
    lambda a, b: np.ones_like(a),         # 15 TRUE
)


def _smallest_uint(max_value: int) -> type:
    for dt in (np.uint8, np.uint16, np.uint32):
        if max_value <= np.iinfo(dt).max:
            return dt
    return np.uint64


# ---------------------------------------------------------------------------
# LGN
# ---------------------------------------------------------------------------

def lgn_inference_arrays(model) -> dict:
    """{ops_i, conn_i} per LogicLayer: the 4-bit gate choice (as uint8) and the
    two input indices (in the smallest uint that holds them)."""
    from difflogic import GroupSum, LogicLayer

    arrays, n_layers, n_classes = {}, 0, None
    for module in model.modules():
        if isinstance(module, LogicLayer):
            ops = module.weights.detach().argmax(-1).cpu().numpy().astype(np.uint8)
            conn = module.selected_inputs.detach().cpu().numpy()
            arrays[f"ops_{n_layers}"] = ops
            arrays[f"conn_{n_layers}"] = conn.astype(_smallest_uint(int(conn.max())))
            n_layers += 1
        elif isinstance(module, GroupSum):
            n_classes = module.k
    arrays["n_layers"] = np.array(n_layers, dtype=np.uint8)
    arrays["n_classes"] = np.array(n_classes, dtype=np.uint8)
    return arrays


def lgn_predict(arrays: dict, X: np.ndarray) -> np.ndarray:
    """Forward pass from the minimal arrays alone. Booleans throughout: no
    floats appear anywhere in LGN inference, which is the whole point."""
    a = np.ascontiguousarray(X, dtype=bool)
    n_layers = int(arrays["n_layers"])
    for i in range(n_layers):
        ops, conn = arrays[f"ops_{i}"], arrays[f"conn_{i}"]
        x0, x1 = a[:, conn[:, 0]], a[:, conn[:, 1]]
        out = np.empty_like(x0)
        # One vectorised pass per DISTINCT op actually used, not per gate: a
        # trained layer typically uses a handful of the sixteen.
        for op in np.unique(ops):
            m = ops == op
            out[:, m] = _OPS[int(op)](x0[:, m], x1[:, m])
        a = out
    n_classes = int(arrays["n_classes"])
    # GroupSum: sum each class's contiguous block. tau only scales the sums and
    # cannot move an argmax, so it is absent from inference entirely.
    return a.reshape(a.shape[0], n_classes, -1).sum(-1).argmax(-1)


def verify_lgn(model, arrays: dict, X: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        ref = model(torch.tensor(np.asarray(X), dtype=torch.float32)).argmax(-1).numpy()
    got = lgn_predict(arrays, X)
    if not np.array_equal(ref, got):
        n = int((ref != got).sum())
        raise AssertionError(
            f"minimal LGN artifact disagrees with the torch model on {n}/{len(ref)} "
            f"points -- the exported gate ops or connections do not describe the "
            f"same network, so its size is not this model's footprint")
    return got


# ---------------------------------------------------------------------------
# ReLU
# ---------------------------------------------------------------------------

def relu_inference_arrays(coefs, intercepts, dtype=np.float32) -> dict:
    """Weights and biases only. float32 by default: it is what any real
    deployment ships, and `verify_relu` refuses it if it changes a single
    prediction."""
    out = {}
    for i, (W, b) in enumerate(zip(coefs, intercepts)):
        out[f"W{i}"] = np.ascontiguousarray(W, dtype=dtype)
        out[f"b{i}"] = np.ascontiguousarray(b, dtype=dtype)
    out["n_layers"] = np.array(len(coefs), dtype=np.uint8)
    return out


def relu_predict(arrays: dict, X: np.ndarray) -> np.ndarray:
    n = int(arrays["n_layers"])
    a = np.ascontiguousarray(X, dtype=arrays["W0"].dtype)
    for i in range(n - 1):
        a = np.maximum(a @ arrays[f"W{i}"] + arrays[f"b{i}"], 0)
    logit = (a @ arrays[f"W{n-1}"] + arrays[f"b{n-1}"]).ravel()
    return (logit > 0).astype(np.int64)


def verify_relu(coefs, intercepts, arrays: dict, X: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(X, dtype=np.float64)
    for W, b in zip(coefs[:-1], intercepts[:-1]):
        a = np.maximum(a @ W + b, 0.0)
    ref = ((a @ coefs[-1] + intercepts[-1]).ravel() > 0).astype(np.int64)
    got = relu_predict(arrays, X)
    if not np.array_equal(ref, got):
        n = int((ref != got).sum())
        raise AssertionError(
            f"the {arrays['W0'].dtype} ReLU artifact changes {n}/{len(ref)} "
            f"predictions against the float64 reference -- it is not a lossless "
            f"inference format for this model, so fall back to float64")
    return got


# ---------------------------------------------------------------------------

def array_bytes(arrays: dict) -> int:
    """What must be resident to predict. Scalars describing the shape
    (n_layers, n_classes) are counted too -- they are part of the format."""
    return int(sum(np.asarray(v).nbytes for v in arrays.values()))


def save_npz(path: Path, arrays: dict) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path.stat().st_size
