"""
The ReLU embedding of a hardened LGN (study, Proposition "Embedding").

Every two-input Boolean gate is an affine function of a, b and a*b, and on
{0,1}^2 the product is a*b = relu(a + b - 1):

    f(a, b) = alpha + beta a + gamma b + delta relu(a + b - 1)

with alpha = f00, beta = f10 - f00, gamma = f01 - f00,
delta = f11 - f10 - f01 + f00. Each logic layer becomes one hidden ReLU layer
whose units are

  * relu(z_p) for every node p of the previous layer that some gate reads
    (z_p is 0 or 1 on valid inputs, so relu(z_p) = z_p), and
  * relu(z_a + z_b - 1) for every gate with delta != 0,

so every gate value is affine in the new layer's units, and the next layer's
pre-activations are affine in them too. Weights lie in {-1, 0, 1} before the
affine maps are composed; the bias of an AND unit is -1 plus constants.

Output. Binary datasets get ONE logit, S1 - S0 - 1/2 in raw popcounts, so
"class 1 iff logit > 0" reproduces the LGN's argmax with ties to class 0, and
|logit| >= 1/2 on every input, so the ReLU runner's epsilon tie-break never
binds. Multi-class models get the C raw popcounts.

The embedding computes the LGN's function on {0,1}^n only; `check_embedding`
asserts that on a data set rather than trusting the construction.
"""

from __future__ import annotations

import numpy as np

from lgnrob.verify.gate_truth_table import OP_TABLE


def _poly(op: int) -> tuple[int, int, int, int]:
    f00, f01, f10, f11 = OP_TABLE[op]            # index 2a + b
    return f00, f10 - f00, f01 - f00, f11 - f10 - f01 + f00


def lgn_to_relu(gnet):
    """GateNet -> (coefs, intercepts), sklearn layout (n_in, n_out), float64."""
    # Each node of the current frontier is represented as c + w . h, where h
    # is the current layer's unit vector. Inputs: z_i = x_i.
    n_in = gnet.n_inputs
    rep_c = {i: 0.0 for i in range(n_in)}
    rep_w = {i: np.eye(n_in)[i] for i in range(n_in)}
    width_prev = n_in
    coefs, inter = [], []

    for layer in range(1, gnet.n_layers + 1):
        gates = list(gnet.gates_in_layer(layer))
        read = sorted({int(gnet.pred_a[g]) for g in gates}
                      | {int(gnet.pred_b[g]) for g in gates})
        polys = {g: _poly(int(gnet.op_ids[g])) for g in gates}
        and_gates = [g for g in gates if polys[g][3] != 0]

        n_units = len(read) + len(and_gates)
        W = np.zeros((width_prev, n_units))
        b = np.zeros(n_units)
        unit_of = {}
        for j, p in enumerate(read):
            W[:, j], b[j] = rep_w[p], rep_c[p]
            unit_of[p] = j
        and_unit = {}
        for j, g in enumerate(and_gates, start=len(read)):
            pa, pb = int(gnet.pred_a[g]), int(gnet.pred_b[g])
            W[:, j] = rep_w[pa] + rep_w[pb]
            b[j] = rep_c[pa] + rep_c[pb] - 1.0
            and_unit[g] = j
        coefs.append(W)
        inter.append(b)

        new_c, new_w = {}, {}
        for g in gates:
            al, be, ga, de = polys[g]
            w = np.zeros(n_units)
            w[unit_of[int(gnet.pred_a[g])]] += be
            w[unit_of[int(gnet.pred_b[g])]] += ga
            if de:
                w[and_unit[g]] += de
            node = gnet.node_of_gate(g)
            new_c[node], new_w[node] = float(al), w
        rep_c, rep_w, width_prev = new_c, new_w, n_units

    groups = gnet.output_groups()
    S_c = [sum(rep_c[n] for n in grp) for grp in groups]
    S_w = [np.sum([rep_w[n] for n in grp], axis=0) for grp in groups]
    if gnet.n_classes == 2:
        coefs.append((S_w[1] - S_w[0])[:, None])
        inter.append(np.array([S_c[1] - S_c[0] - 0.5]))
    else:
        coefs.append(np.stack(S_w, axis=1))
        inter.append(np.array(S_c, dtype=np.float64))
    return coefs, inter


def relu_forward(coefs, inter, X):
    a = np.asarray(X, dtype=np.float64)
    for W, b in zip(coefs[:-1], inter[:-1]):
        a = np.maximum(a @ W + b, 0.0)
    return a @ coefs[-1] + inter[-1]


def check_embedding(gnet, coefs, inter, X) -> int:
    """Assert the embedding equals the LGN on every row of X (0/1). Returns
    the number of rows checked."""
    S = gnet.class_scores(X).astype(np.float64)
    out = relu_forward(coefs, inter, X)
    want = (S[:, 1] - S[:, 0] - 0.5)[:, None] if gnet.n_classes == 2 else S
    if not np.array_equal(out, want):
        bad = int(np.argmax(np.abs(out - want).max(axis=1)))
        raise AssertionError(f"embedding differs from the LGN on row {bad}: "
                             f"{out[bad]} vs {want[bad]}")
    return len(X)
