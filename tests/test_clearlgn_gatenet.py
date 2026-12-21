"""
GateNet extraction and PART 1's static precomputation.

The forward pass here is a numpy re-implementation of the hardened circuit,
and the whole reduction reasons about it -- so it is pinned against the REAL
torch model on every trained checkpoint shape, not just on a toy.
"""

import numpy as np
import pytest
import torch

from lgnrob.models.lgn import build_lgn
from lgnrob.verify.clearlgn.static import clear_cache, static_info
from lgnrob.verify.gatenet import GateNet

from _clearlgn_helpers import make_gatenet, make_layout


@pytest.mark.parametrize("in_dim,k,l,C", [
    (8, 8, 2, 2), (10, 16, 3, 2), (26, 30, 5, 3), (12, 24, 4, 4),
])
def test_numpy_forward_matches_torch(in_dim, k, l, C):
    torch.manual_seed(in_dim * 31 + k)
    model = build_lgn(in_dim=in_dim, C=C, k=k, l=l, tau=3.0)
    model.eval()
    net = GateNet.from_torch(model)
    rng = np.random.RandomState(0)
    X = (rng.rand(300, in_dim) > 0.5).astype(np.float64)
    with torch.no_grad():
        want = model(torch.tensor(X, dtype=torch.float32)).numpy()
    # GroupSum divides the popcount by tau; the popcount itself is what
    # class_scores returns.
    got = net.class_scores(X)
    assert np.allclose(want * 3.0, got, atol=1e-4)
    assert (net.predict(X) == want.argmax(1)).all()


def test_node_values_agrees_with_class_scores():
    torch.manual_seed(1)
    model = build_lgn(in_dim=8, C=2, k=8, l=3, tau=1.0)
    model.eval()
    net = GateNet.from_torch(model)
    rng = np.random.RandomState(2)
    for _ in range(20):
        x = (rng.rand(8) > 0.5).astype(np.float64)
        vals = net.node_values(x)
        scores = [sum(int(vals[n]) for n in group) for group in net.output_groups()]
        assert scores == list(net.class_scores(x[None, :])[0])


def test_layering_is_strict_on_real_checkpoints():
    torch.manual_seed(5)
    model = build_lgn(in_dim=16, C=2, k=32, l=4, tau=1.0)
    model.eval()
    net = GateNet.from_torch(model)
    for gi in range(net.n_gates):
        node = net.node_of_gate(gi)
        a, b = int(net.pred_a[gi]), int(net.pred_b[gi])
        assert a < node and b < node
        # Strictly the PREVIOUS layer, which is what ClearLGN assumes.
        assert net.layer_of_node(a) == net.layer_of_node(node) - 1
        assert net.layer_of_node(b) == net.layer_of_node(node) - 1


def test_output_groups_partition_the_final_layer():
    torch.manual_seed(6)
    model = build_lgn(in_dim=12, C=3, k=12, l=2, tau=1.0)
    model.eval()
    net = GateNet.from_torch(model)
    groups = net.output_groups()
    assert len(groups) == 3
    flat = [n for g in groups for n in g]
    assert len(flat) == len(set(flat)) == net.layer_sizes[-1]
    assert set(flat) == set(range(net.n_inputs + net.gate_offset(net.n_layers),
                                  net.n_nodes))


def test_network_hash_is_content_addressed():
    torch.manual_seed(8)
    a = GateNet.from_torch(build_lgn(in_dim=8, C=2, k=8, l=2, tau=1.0).eval())
    torch.manual_seed(8)
    b = GateNet.from_torch(build_lgn(in_dim=8, C=2, k=8, l=2, tau=1.0).eval())
    torch.manual_seed(9)
    c = GateNet.from_torch(build_lgn(in_dim=8, C=2, k=8, l=2, tau=1.0).eval())
    assert a.network_hash() == b.network_hash()
    assert a.network_hash() != c.network_hash()


# ---------------------------------------------------------------------------
# Dead-gate removal.
# ---------------------------------------------------------------------------

def test_dead_gate_removal_finds_an_unreachable_gate():
    """
    Layer 1 has three gates; layer 2 -- the output layer -- reads only two of
    them. The third reaches no output group and must be deleted.
    """
    layout, *_ = make_layout((3, 3), (), 0.5)         # 4 input bits
    net = make_gatenet(
        4,
        [[(1, 0, 1), (1, 2, 3), (6, 0, 3)],           # nodes 4, 5, 6
         [(1, 4, 5), (7, 4, 5)]],                     # nodes 7, 8 -- never read 6
        n_classes=2,
    )
    info = static_info(net, layout, use_cache=False)
    assert info.dead_gate_nodes == (6,)
    assert info.dead_per_layer == (1, 0)
    assert info.n_dead == 1
    assert info.alive[4] and info.alive[5] and not info.alive[6]


def test_dead_gate_removal_is_transitive():
    """A gate feeding only a dead gate is itself dead."""
    layout, *_ = make_layout((3, 3), (), 0.5)
    net = make_gatenet(
        4,
        [[(1, 0, 1), (1, 2, 3), (6, 0, 3)],           # 4, 5, 6
         [(1, 4, 5), (7, 4, 5), (1, 6, 6)],           # 7, 8 live; 9 reads 6
         [(1, 7, 8), (7, 7, 8)]],                     # 10, 11 -- the output layer
        n_classes=2,
    )
    info = static_info(net, layout, use_cache=False)
    assert set(info.dead_gate_nodes) == {6, 9}


def test_dead_gate_removal_is_a_no_op_on_the_trained_architecture():
    """
    Honest reporting: on this repository's `connections='unique'` square-layer
    networks, dead-gate removal deletes nothing. It is implemented because
    ClearLGN specifies it and because it matters for pruned or non-square
    circuits -- not because it contributes to the reduction ratio here, and
    the ratio must not be inflated with it.
    """
    torch.manual_seed(0)
    model = build_lgn(in_dim=16, C=2, k=32, l=4, tau=1.0)
    model.eval()
    net = GateNet.from_torch(model)
    layout, *_ = make_layout((17,), (), 0.5)          # 16 bits, one block
    info = static_info(net, layout, use_cache=False)
    assert info.n_dead == 0


def test_static_info_is_cached_per_network_and_layout():
    clear_cache()
    torch.manual_seed(3)
    model = build_lgn(in_dim=8, C=2, k=8, l=2, tau=1.0)
    model.eval()
    net = GateNet.from_torch(model)
    layout_a, *_ = make_layout((9,), (), 0.5)         # one block of 8 bits
    layout_b, *_ = make_layout((5, 5), (), 0.5)       # two blocks of 4 bits
    a1 = static_info(net, layout_a)
    a2 = static_info(net, layout_a)
    b1 = static_info(net, layout_b)
    assert a1 is a2, "the same (network, layout) must hit the cache"
    assert b1 is not a1, "a different feature partition must NOT reuse supp()"
    # cone() is layout-independent; supp() is not.
    assert a1.cone == b1.cone
    assert a1.supp != b1.supp


def test_layout_bit_count_mismatch_is_rejected():
    torch.manual_seed(3)
    net = GateNet.from_torch(build_lgn(in_dim=8, C=2, k=8, l=2, tau=1.0).eval())
    layout, *_ = make_layout((5,), (), 0.5)           # only 4 bits
    with pytest.raises(ValueError, match="input bits"):
        static_info(net, layout, use_cache=False)


def test_class_scores_do_not_overflow_a_wide_output_group():
    """
    The per-node buffer is int8 for memory; the popcount over an output group
    must still accumulate in a wider type. A group of 200 gates all outputting
    1 scores 200, which wraps to -56 in int8 -- and would then LOSE the argmax
    to the all-zero group, i.e. produce a wrong prediction, silently.

    Built by hand rather than trained: a random circuit's group popcount sits
    near kappa/2, so it would not reach the boundary and the test would prove
    nothing.
    """
    kappa = 200
    net = make_gatenet(
        2,
        [[(15, 0, 1)] * kappa + [(0, 0, 1)] * kappa],   # class 0 all TRUE, class 1 all FALSE
        n_classes=2,
    )
    assert net.class_size == kappa
    X = np.array([[0.0, 0.0], [1.0, 1.0]])
    scores = net.class_scores(X)
    assert scores.dtype == np.int64
    assert scores.tolist() == [[kappa, 0], [kappa, 0]]
    assert (net.predict(X) == 0).all()
