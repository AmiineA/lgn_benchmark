"""
PART 1 -- static, NETWORK-LEVEL precomputation (Definition 11 + dead-gate
removal). Everything here is a function of the circuit (and, for supp(), of
the feature partition of the input bits) alone. Nothing here looks at x^0 or
at beta, so it is legitimately AMORTIZABLE across instances and is timed
separately from the per-instance reduction, as Section 4.7 requires.

cone vs supp -- these are NOT the same thing
============================================
    cone(p) = the set of INPUT BITS z_p depends on
    supp(p) = the set of FEATURES having at least one bit in cone(p)

Both are stored; neither is ever substituted for the other. The distinction
is load-bearing and the paper gives the counterexample: a gate reading
t_{f,1} and a gate reading t_{f,3} of the same thermometer block have
DISJOINT CONES, yet both depend on the single quantity v_f and cannot be
varied independently without violating the monotonicity constraint
t_{f,i+1} <= t_{f,i}. Proposition 14's splicing argument needs whole feature
BLOCKS to be independently replaceable (Lemma 10), so its hypothesis is
disjointness of SUPPORTS. Using disjoint cones there would certify pair-set
exclusions that are simply false, and the resulting radius would be wrong
while looking fine.

Representation: Python `int` as a bitset. Arbitrary precision, `|` and `&`
are single operations regardless of width, and `int.bit_count()` gives the
popcount, so the forward sweep is O(G * n / 64) machine words exactly as
the cost analysis of Section 4.8 claims.

Dead-gate removal: gates reaching no output group are deleted by backward
reachability from the groups. Reported SEPARATELY from the per-instance
reduction, because it is amortizable and because -- on the
`connections='unique'` square-layer architecture this repository trains
(models/lgn.build_lgn) -- it is empirically a no-op: measured 0 dead gates
on compas l5/k30, adult l5/k116 and wdbc l5/k300. It is implemented because
it is part of Algorithm 1 and matters for pruned or non-square circuits, not
because it contributes anything here. Folding it into the headline reduction
ratio would be inflating that number with a constant zero.
"""

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class StaticInfo:
    """Network-level precomputation, cached per (network hash, layout hash)."""
    n_inputs: int
    n_nodes: int
    layer_of: np.ndarray            # (n_nodes,) 0 for input bits, else 1..Lambda
    cone: list                      # node -> int bitset over INPUT BITS
    supp: list                      # node -> int bitset over FEATURE ordinals
    alive: np.ndarray               # (n_nodes,) bool -- reaches some output group
    dead_gate_nodes: tuple          # nodes deleted by dead-gate removal
    dead_per_layer: tuple           # count of dead gates per layer (1..Lambda)
    precompute_time_s: float = 0.0
    network_hash: str = ""
    layout_hash: str = ""

    @property
    def n_dead(self):
        return len(self.dead_gate_nodes)

    def supports_disjoint(self, p, q):
        """The hypothesis of Proposition 14 (prop:cone): supp(p) n supp(q) = 0.
        NOT `cone(p) & cone(q) == 0` -- see the module docstring."""
        return (self.supp[p] & self.supp[q]) == 0

    def cones_disjoint(self, p, q):
        """Provided for completeness and for the test that demonstrates the
        two notions differ. Never used as a substitute for
        supports_disjoint."""
        return (self.cone[p] & self.cone[q]) == 0


_CACHE = {}


def static_info(gatenet, layout, use_cache=True):
    """
    Computes (or returns the cached) StaticInfo for this circuit + feature
    partition.

    `layout` is needed only for supp(); cone() and dead-gate removal depend
    on the circuit alone. The cache key includes both hashes so a layout
    change can never silently reuse a stale supp().
    """
    key = (gatenet.network_hash(), layout.layout_hash())
    if use_cache and key in _CACHE:
        return _CACHE[key]

    t0 = time.perf_counter()
    n_inputs = gatenet.n_inputs
    if n_inputs != layout.n_bits:
        raise ValueError(
            f"circuit has {n_inputs} input bits but the feature layout describes "
            f"{layout.n_bits} -- the checkpoint and the dataset layout disagree"
        )
    n_nodes = gatenet.n_nodes

    layer_of = np.zeros(n_nodes, dtype=np.int64)
    cone = [0] * n_nodes
    supp = [0] * n_nodes
    for i in range(n_inputs):
        cone[i] = 1 << i
        supp[i] = 1 << int(layout.bit_block[i])

    # Forward bitset sweep: cone(g) = cone(a(g)) | cone(b(g)).
    # Strict layering (asserted in GateNet.from_torch) means a single pass in
    # gate order suffices -- both predecessors are already done.
    pred_a, pred_b = gatenet.pred_a, gatenet.pred_b
    gi = 0
    for li, width in enumerate(gatenet.layer_sizes, start=1):
        for _ in range(width):
            node = n_inputs + gi
            a, b = int(pred_a[gi]), int(pred_b[gi])
            layer_of[node] = li
            cone[node] = cone[a] | cone[b]
            supp[node] = supp[a] | supp[b]
            gi += 1

    # Dead-gate removal: backward reachability from the output groups.
    alive = np.zeros(n_nodes, dtype=bool)
    frontier = [node for group in gatenet.output_groups() for node in group]
    for node in frontier:
        alive[node] = True
    for node in range(n_nodes - 1, n_inputs - 1, -1):
        if alive[node]:
            g = node - n_inputs
            alive[int(pred_a[g])] = True
            alive[int(pred_b[g])] = True

    dead_nodes = tuple(
        int(node) for node in range(n_inputs, n_nodes) if not alive[node]
    )
    dead_per_layer = []
    off = n_inputs
    for width in gatenet.layer_sizes:
        dead_per_layer.append(int((~alive[off:off + width]).sum()))
        off += width

    info = StaticInfo(
        n_inputs=n_inputs,
        n_nodes=n_nodes,
        layer_of=layer_of,
        cone=cone,
        supp=supp,
        alive=alive,
        dead_gate_nodes=dead_nodes,
        dead_per_layer=tuple(dead_per_layer),
        precompute_time_s=time.perf_counter() - t0,
        network_hash=key[0],
        layout_hash=key[1],
    )
    if use_cache:
        _CACHE[key] = info
    return info


def clear_cache():
    """Test hook -- the cache is keyed by content hash, so this is only
    needed to measure precompute time honestly a second time."""
    _CACHE.clear()
