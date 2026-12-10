"""
`GateNet`: a plain, solver-agnostic view of a HARDENED logic gate network --
the object the paper's Section 2 calls "the network" (layers, two named
predecessors per gate, an operator id per gate, output groups).

Why this exists
===============
robustness/lgn_circuit.py (z3) and robustness/milp_lgn.py (Gurobi) each walk
the live `torch.nn.Sequential(Flatten, LogicLayer..., GroupSum)` directly
while emitting their own constraints. That is fine as long as the circuit
being encoded IS the trained one, but ClearLGN (robustness/clearlgn/) needs
to hand a *reduced* circuit to the same builder, and a torch module cannot
represent "this gate was contracted into a wire". Extracting the wiring once
into a frozen dataclass decouples "what the circuit is" from "how it is
encoded", so exactly one model builder serves both the reduced and the
unreduced case (robustness/milp_lgn.build_milp_model).

This module is deliberately dependency-light and imports nothing from
milp_lgn/clearlgn, so there is no import cycle: milp_lgn imports GateNet,
clearlgn imports both.

Node numbering
==============
One flat id space, ordered so that every node's predecessors have STRICTLY
smaller ids (the layering the paper's Algorithm 1 iterates over):

    0 .. n_inputs-1                      input bits          (layer 0)
    n_inputs + gate_offset(1) .. ...     layer-1 gates       (layer 1)
    ...

`pred_a[gi]` / `pred_b[gi]` are global node ids of gate `gi`'s two
predecessors, and `node_of_gate(gi) = n_inputs + gi`. difflogic's
`LogicLayer.selected_inputs` already indexes the immediately preceding
layer only, so the strict-layering assertion in `from_torch` is a check on
the vendored library's invariant, not a re-derivation of one.

Prediction semantics match the rest of the package: class score = popcount
of the class's contiguous chunk of the final layer (GroupSum is a plain
reshape+sum), prediction = argmax with ties broken toward the SMALLER class
index (np.argmax's own rule, the same one lgn_circuit.flip_constraint and
milp_lgn._tie_delta encode).
"""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from difflogic import LogicLayer, GroupSum

from lgnrob.verify.gate_truth_table import apply_op_vec


@dataclass(frozen=True)
class GateNet:
    n_inputs: int
    layer_sizes: tuple           # gates per layer, layers 1..Lambda
    op_ids: np.ndarray           # (G,) int64, global gate order
    pred_a: np.ndarray           # (G,) int64, global NODE ids
    pred_b: np.ndarray           # (G,) int64, global NODE ids
    n_classes: int

    # -- structure ---------------------------------------------------------

    @property
    def n_gates(self):
        return int(len(self.op_ids))

    @property
    def n_nodes(self):
        return self.n_inputs + self.n_gates

    @property
    def n_layers(self):
        return len(self.layer_sizes)

    def gate_offset(self, layer):
        """Global gate index of the first gate of `layer` (1-based)."""
        return int(sum(self.layer_sizes[: layer - 1]))

    def gates_in_layer(self, layer):
        """Global gate indices of `layer` (1-based), as a range."""
        off = self.gate_offset(layer)
        return range(off, off + self.layer_sizes[layer - 1])

    def node_of_gate(self, gate_index):
        return self.n_inputs + int(gate_index)

    def gate_of_node(self, node):
        assert node >= self.n_inputs, f"node {node} is an input bit, not a gate"
        return int(node) - self.n_inputs

    def layer_of_node(self, node):
        """0 for an input bit, else the gate's 1-based layer index."""
        if node < self.n_inputs:
            return 0
        gi = self.gate_of_node(node)
        acc = 0
        for li, w in enumerate(self.layer_sizes, start=1):
            acc += w
            if gi < acc:
                return li
        raise AssertionError(f"node {node} out of range")  # pragma: no cover

    @property
    def class_size(self):
        """kappa -- gates per output group."""
        last = self.layer_sizes[-1]
        assert last % self.n_classes == 0, (last, self.n_classes)
        return last // self.n_classes

    def output_groups(self):
        """G_c for c = 0..C-1, as lists of global NODE ids. GroupSum splits
        the FINAL layer into C contiguous equal chunks, so every final-layer
        gate belongs to exactly one group."""
        off = self.gate_offset(self.n_layers)
        kappa = self.class_size
        return [
            [self.node_of_gate(off + c * kappa + j) for j in range(kappa)]
            for c in range(self.n_classes)
        ]

    def network_hash(self):
        """Stable content hash of the circuit -- the cache key for the
        network-level (amortizable) precomputation in clearlgn/static.py."""
        h = hashlib.blake2b(digest_size=16)
        h.update(np.asarray([self.n_inputs, self.n_classes], dtype=np.int64).tobytes())
        h.update(np.asarray(self.layer_sizes, dtype=np.int64).tobytes())
        for arr in (self.op_ids, self.pred_a, self.pred_b):
            h.update(np.ascontiguousarray(arr, dtype=np.int64).tobytes())
        return h.hexdigest()

    # -- construction ------------------------------------------------------

    @staticmethod
    def from_torch(model):
        """
        Extracts the hardened circuit from a trained
        Sequential(Flatten, LogicLayer..., GroupSum), using the SAME two
        pieces of state the z3 and Gurobi encoders read: `selected_inputs`
        for the wiring and `weights.argmax(-1)` for the hardened operator.
        """
        layer_sizes = []
        op_ids, pred_a, pred_b = [], [], []
        n_inputs = None
        n_classes = None
        prev_nodes = None       # global node ids of the previous layer's outputs
        next_node = 0

        for layer in model:
            if isinstance(layer, torch.nn.Flatten):
                continue
            if isinstance(layer, LogicLayer):
                if prev_nodes is None:
                    n_inputs = int(layer.in_dim)
                    prev_nodes = list(range(n_inputs))
                    next_node = n_inputs
                assert int(layer.in_dim) == len(prev_nodes), (
                    f"layer in_dim={int(layer.in_dim)} does not match the "
                    f"{len(prev_nodes)} outputs of the previous layer"
                )
                a_idx = layer.selected_inputs[:, 0].cpu().numpy()
                b_idx = layer.selected_inputs[:, 1].cpu().numpy()
                ops = layer.weights.argmax(dim=-1).cpu().numpy()
                width = len(a_idx)
                assert width == int(layer.out_dim) == len(ops)
                curr = []
                for g in range(width):
                    ia, ib = int(a_idx[g]), int(b_idx[g])
                    assert 0 <= ia < len(prev_nodes) and 0 <= ib < len(prev_nodes), (
                        f"gate {g} of a layer with in_dim={len(prev_nodes)} selects "
                        f"inputs ({ia}, {ib}) -- out of range"
                    )
                    pa, pb = prev_nodes[ia], prev_nodes[ib]
                    node = next_node + g
                    # Strict layering (Algorithm 1 iterates over layers and
                    # assumes it): both predecessors precede the gate.
                    assert pa < node and pb < node, (pa, pb, node)
                    pred_a.append(pa)
                    pred_b.append(pb)
                    op = int(ops[g])
                    assert 0 <= op < 16, op
                    op_ids.append(op)
                    curr.append(node)
                layer_sizes.append(width)
                prev_nodes = curr
                next_node += width
            elif isinstance(layer, GroupSum):
                n_classes = int(layer.k)

        if n_classes is None:
            raise ValueError("model has no GroupSum layer")
        if not layer_sizes:
            raise ValueError("model has no LogicLayer")
        if layer_sizes[-1] % n_classes != 0:
            raise ValueError(
                f"final layer has {layer_sizes[-1]} gates, not divisible by "
                f"C={n_classes} -- GroupSum needs equal contiguous chunks"
            )
        return GateNet(
            n_inputs=n_inputs,
            layer_sizes=tuple(layer_sizes),
            op_ids=np.asarray(op_ids, dtype=np.int64),
            pred_a=np.asarray(pred_a, dtype=np.int64),
            pred_b=np.asarray(pred_b, dtype=np.int64),
            n_classes=n_classes,
        )

    # -- evaluation --------------------------------------------------------

    def class_scores(self, X):
        """
        Batched hardened forward pass. `X` is (N, n_inputs) of 0/1 (any
        dtype); returns (N, C) integer class scores (popcounts).

        Bitwise and fully vectorized over the batch -- one numpy shift per
        LAYER, not per gate and not per candidate. The heuristic
        initializers in clearlgn/attacks.py evaluate tens of thousands of
        candidates through this, which is only free if it is done this way.
        """
        X = np.asarray(X)
        if X.ndim == 1:
            X = X[None, :]
        assert X.shape[1] == self.n_inputs, (X.shape, self.n_inputs)
        n = X.shape[0]
        # values[:, node] for every node seen so far; one flat buffer keeps
        # the global-node indexing of pred_a/pred_b directly usable. int8
        # because the entries are bits -- an int64 buffer would be 8x the
        # memory for no benefit, and the initializers push thousands of
        # candidates through networks with thousands of gates.
        values = np.empty((n, self.n_nodes), dtype=np.int8)
        values[:, : self.n_inputs] = (np.asarray(X) > 0.5)
        off = 0
        for width in self.layer_sizes:
            sl = slice(off, off + width)
            a = values[:, self.pred_a[sl]]
            b = values[:, self.pred_b[sl]]
            values[:, self.n_inputs + off: self.n_inputs + off + width] = apply_op_vec(
                self.op_ids[sl][None, :], a, b
            )
            off += width
        last_off = self.gate_offset(self.n_layers)
        final = values[:, self.n_inputs + last_off:]
        kappa = self.class_size
        # dtype=int64 on the sum, NOT on the buffer: a popcount over kappa > 127
        # gates would overflow int8 accumulation and silently produce a wrong
        # class score.
        return final.reshape(n, self.n_classes, kappa).sum(axis=2, dtype=np.int64)

    def predict(self, X):
        """argmax over class scores with ties broken toward the SMALLER
        class index -- np.argmax's own rule, matching torch.argmax and
        lgn_circuit.flip_constraint."""
        return np.argmax(self.class_scores(X), axis=1)

    def node_values(self, x):
        """Every node's value for a SINGLE input (length n_nodes). Used by
        the reduction's debug assertions and by the equivalence tests, which
        need per-gate values, not just the prediction."""
        x = np.asarray(x).reshape(1, -1)
        values = np.empty(self.n_nodes, dtype=np.int64)
        values[: self.n_inputs] = (x[0] > 0.5).astype(np.int64)
        off = 0
        for width in self.layer_sizes:
            sl = slice(off, off + width)
            a = values[self.pred_a[sl]]
            b = values[self.pred_b[sl]]
            values[self.n_inputs + off: self.n_inputs + off + width] = apply_op_vec(
                self.op_ids[sl], a, b
            )
            off += width
        return values
