"""The inference objects of lgnrob.footprint predict exactly what the model
predicts, checked on EVERY input of small random models."""
import itertools
import pickle

import numpy as np
import pytest

from lgnrob import footprint as fp
from lgnrob.verify.gatenet import GateNet


def all_binary(n):
    return np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.int64)


def random_gatenet(rng, n_inputs, layer_sizes, n_classes):
    ops, pa, pb, prev = [], [], [], list(range(n_inputs))
    node = n_inputs
    for width in layer_sizes:
        ops += rng.integers(0, 16, width).tolist()
        pa += rng.choice(prev, width).tolist()
        pb += rng.choice(prev, width).tolist()
        prev = list(range(node, node + width))
        node += width
    return GateNet(n_inputs=n_inputs, layer_sizes=tuple(layer_sizes),
                   op_ids=np.array(ops), pred_a=np.array(pa), pred_b=np.array(pb),
                   n_classes=n_classes)


def test_bit_stream_round_trip():
    w = fp.BitWriter()
    w.write(5, 3); w.write_all([0, 1, 1023], 10); w.write(7, 0); w.write_float32([-1.25, 3e-8])
    r = fp.BitReader(w.to_array())
    assert r.read(3) == 5
    assert r.read_all(3, 10).tolist() == [0, 1, 1023]
    assert r.read(0) == 0
    assert r.read_float32(2).tolist() == np.float32([-1.25, 3e-8]).tolist()


@pytest.mark.parametrize("seed", range(20))
def test_lgn_exact_on_all_inputs(seed):
    rng = np.random.default_rng(seed)
    net = random_gatenet(rng, 8, [12, 10, 6], n_classes=2 + seed % 2)
    X = all_binary(8)
    assert np.array_equal(fp.predict(fp.inference_object(net), X), net.predict(X))


@pytest.mark.parametrize("seed", range(20))
def test_relu_exact_on_all_inputs(seed):
    rng = np.random.default_rng(seed)
    sizes = [8, 6, 5, 1 + seed % 3]
    W = [rng.normal(size=(a, b)) for a, b in zip(sizes, sizes[1:])]
    v = [rng.normal(size=b) for b in sizes[1:]]
    X = all_binary(8).astype(np.float64)
    h = X
    for m, x in zip(W[:-1], v[:-1]):
        h = np.maximum(h @ m + x, 0)
    out = h @ W[-1] + v[-1]
    want = (out[:, 0] > 0).astype(int) if out.shape[1] == 1 else out.argmax(axis=1)
    got = fp.predict(fp.relu_inference_object(W, v), X)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("forest", [False, True])
def test_sklearn_trees_exact_on_all_inputs(forest):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    rng = np.random.default_rng(0)
    levels = [2, 3, 5, 2]
    X = np.array(list(itertools.product(*(range(n) for n in levels))), dtype=np.float64)
    y = rng.integers(0, 3, len(X))
    model = (RandomForestClassifier(n_estimators=15, random_state=0) if forest
             else DecisionTreeClassifier(random_state=0)).fit(X, y)
    got = fp.predict(fp.inference_object(model), X)
    assert np.array_equal(got, np.searchsorted(model.classes_, model.predict(X)))


def test_lgn_size_is_4_bits_plus_two_indices_per_gate():
    net = random_gatenet(np.random.default_rng(0), 8, [12, 10, 6], n_classes=2)
    bits = sum(n * (4 + 2 * fp.bits_for(p)) for p, n in zip([8, 12, 10], [12, 10, 6]))
    assert fp.payload_bytes(fp.inference_object(net)) == -(-bits // 8)


def test_memory_footprint_is_pickle_size():
    obj = {"a": np.zeros(3, dtype=np.uint8)}
    assert fp.memory_footprint(obj) == len(pickle.dumps(obj, protocol=5))
