"""VectorLGN must predict exactly as the trained model, ties included."""

import numpy as np
import pytest
import torch

from lgnrob.models import vector_lgn
from lgnrob.models.lgn import build_lgn
from lgnrob.models.vector_lgn import GATES, VectorLGN, generate_c


def _model(n_inputs, n_classes, k, l, seed=0):
    torch.manual_seed(seed)
    return build_lgn(n_inputs, n_classes, k=k, l=l, tau=2.0, device="cpu").eval()


def _reference(model, X):
    with torch.no_grad():
        scores = model(torch.tensor(X, dtype=torch.float32)).numpy()
    return scores, scores.argmax(1)


# One neuron per class (ties everywhere) up to several; 2, 3 and 10 classes;
# odd and even depths, which end in different halves of the work space.
@pytest.mark.parametrize("gates_per_function", [2000, 3])    # one function, several
@pytest.mark.parametrize("bits", [64, 128, 256, 512])
@pytest.mark.parametrize("n_inputs,n_classes,k,l", [
    (8, 2, 4, 2), (12, 2, 12, 5), (20, 3, 51, 4), (30, 10, 70, 3), (16, 10, 10, 1)])
def test_same_classes_as_the_model(bits, n_inputs, n_classes, k, l,
                                   gates_per_function, monkeypatch):
    monkeypatch.setattr(vector_lgn, "GATES_PER_FUNCTION", gates_per_function)
    model = _model(n_inputs, n_classes, k, l)
    X = np.random.default_rng(1).integers(0, 2, (1111, n_inputs)).astype(bool)
    scores, ref = _reference(model, X)
    top = np.sort(scores, axis=1)
    assert (top[:, -1] == top[:, -2]).any()         # the case covers ties
    assert np.array_equal(VectorLGN(model, bits=bits).predict(X), ref)


@pytest.mark.parametrize("n", [0, 1, 63, 64, 65, 255, 256, 257])
def test_any_number_of_rows(n):
    model = _model(10, 2, 14, 3)
    X = np.random.default_rng(2).integers(0, 2, (n, 10)).astype(bool)
    got = VectorLGN(model).predict(X)
    assert got.shape == (n,)
    if n:
        assert np.array_equal(got, _reference(model, X)[1])


@pytest.mark.parametrize("gates_per_function", [2000, 5])
def test_every_gate(gates_per_function, monkeypatch):
    monkeypatch.setattr(vector_lgn, "GATES_PER_FUNCTION", gates_per_function)
    model = _model(16, 2, 32, 3)
    for m in model:
        if hasattr(m, "weights"):                   # gate i of 16 at neuron i
            with torch.no_grad():
                m.weights.copy_(10.0 * torch.eye(16).repeat(2, 1))
    X = np.random.default_rng(3).integers(0, 2, (600, 16)).astype(bool)
    fast = VectorLGN(model)
    assert ("layer_0_6" in fast.source) == (gates_per_function == 5)
    assert np.array_equal(fast.predict(X), _reference(model, X)[1])


def test_non_boolean_rows_are_read_as_truth_values():
    model = _model(10, 2, 14, 3)
    X = np.random.default_rng(4).integers(0, 2, (100, 10))
    fast = VectorLGN(model)
    assert np.array_equal(fast.predict(X * 2.0), fast.predict(X.astype(bool)))
    assert np.array_equal(fast.predict(X[:, ::-1]), fast.predict(X[:, ::-1].copy()))


def test_wrong_arguments():
    model = _model(10, 2, 14, 3)
    with pytest.raises(ValueError):
        VectorLGN(model, bits=100)
    with pytest.raises(ValueError):
        VectorLGN(model).predict(np.zeros((4, 9), bool))
    with pytest.raises(ValueError):
        generate_c([(np.zeros(5, int), np.zeros((5, 2), int))], 4, 2)
    assert len(GATES) == 16


def test_measure():
    fast = VectorLGN(_model(10, 2, 14, 3))
    m = fast.measure(np.ones((3, 10), bool), runs=2, min_run_s=0.001)
    assert m["ns_per_sample"] > 0 and len(m["runs_ns"]) == 2
