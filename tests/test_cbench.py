"""The compiled inference benchmarks: right predictions, on the whole protocol
but with very short runs. Times are not asserted."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from lgnrob.models import relu_cbench as RC
from lgnrob.models.relu import relu_classes, relu_forward


def _net(sizes, seed=0):
    rng = np.random.default_rng(seed)
    return ([rng.normal(size=(a, b)) for a, b in zip(sizes, sizes[1:])],
            [rng.normal(size=b) for b in sizes[1:]])


# Widths below, at and above the 6-unit panel; two classes and ten.
@pytest.mark.parametrize("sizes", [(12, 4, 1), (12, 6, 1), (30, 16, 16, 1),
                                   (44, 13, 7, 1), (50, 20, 10)])
@pytest.mark.parametrize("ctype", ["float", "double"])
def test_relu_kernel_predicts_like_numpy(sizes, ctype):
    W, B = _net(sizes)
    X = np.random.default_rng(1).integers(0, 2, (64, sizes[0])).astype(float)
    # run() itself raises if the predicted classes differ from numpy's.
    r = RC.run(W, B, X, ctype=ctype, cc="gcc", runs=2, min_run_s=0.001)
    assert len(r["runs_ns"]) == 2 and r["ns_per_sample"] > 0


def test_flushing_subnormals_keeps_predictions():
    W, B = _net((20, 8, 1))
    W[0][:, 3] = 1e-281
    W[0][:, 5] = 1e-40
    X = np.random.default_rng(2).integers(0, 2, (256, 20)).astype(float)
    F = [RC.flush_subnormals(w, np.float32) for w in W]
    assert F[0][:, 3].max() == 0 and F[0][:, 5].max() == 0
    ref = relu_classes(relu_forward(W, B, X))
    assert np.array_equal(ref, relu_classes(relu_forward(F, B, X)))


@pytest.mark.parametrize("n_classes", [2, 3])
def test_lgn_kernel_predicts_like_the_model(n_classes, monkeypatch):
    import benchmark_models as BM
    from lgnrob.models import cbench
    from lgnrob.models.lgn import build_lgn
    torch.manual_seed(0)
    model = build_lgn(16, n_classes, k=24, l=3, tau=2.0, device="cpu").eval()
    X = np.random.default_rng(3).integers(0, 2, (64, 16)).astype(bool)
    real = cbench.measure
    monkeypatch.setattr(cbench, "measure", lambda cmd: real(cmd, 2, 0.001))
    out = BM.cbench_lgn(model, X, 16, "gcc", n_classes=n_classes)
    assert not [v for v in out.values() if "error" in v], out


def test_compiled_trees_predict_like_the_library():
    pytest.importorskip("tl2cgen")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    import train_trees as TT
    rng = np.random.default_rng(4)
    X = rng.integers(0, 5, (400, 8)).astype(float)
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 6).astype(int)
    for clf in (DecisionTreeClassifier(max_depth=4), RandomForestClassifier(10, max_depth=4),
                XGBClassifier(n_estimators=10, max_depth=3)):
        TT.compiled_predictor(clf.fit(X, y), X)     # raises on disagreement


def test_reported_relu_time_is_of_the_right_network(tmp_path, monkeypatch):
    import benchmark_models as BM
    W, B = _net((20, 8, 8, 1))
    X = np.random.default_rng(5).integers(0, 2, (128, 20)).astype(float)
    monkeypatch.setattr(BM, "load_relu_npz", lambda p: (W, B))
    ref = relu_classes(relu_forward(W, B, X))
    real = BM.cbench.measure_call
    monkeypatch.setattr(BM.cbench, "measure_call", lambda f, n: real(f, n, 2, 0.001))
    r = BM.time_reported("relu", tmp_path, X, X, ref, {}, 2)
    assert r["engine"] == "PyTorch float32" and r["ns_per_sample"] > 0
    with pytest.raises(AssertionError):
        BM.time_reported("relu", tmp_path, X, X, 1 - ref, {}, 2)
