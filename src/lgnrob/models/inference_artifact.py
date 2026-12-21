"""
A hardened LGN as plain numpy arrays, and a forward pass that runs from them
alone: one uint8 operator per gate and its two input indices, booleans
throughout.

benchmark_models.py times this forward pass as the `numpy_bool` engine, and
build_instance_set.py uses it to find the test points every model classifies
correctly. `verify_lgn` refuses the arrays unless they reproduce the torch
model's prediction on every point.

(The memory footprint is lgnrob.footprint's, not the size of these arrays.)
"""

from __future__ import annotations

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
            f"same network")
    return got
