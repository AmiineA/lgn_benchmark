"""
The LGN side of the pipeline on a small network, end to end.

1. The LGN -> ReLU embedding (lgnrob/models/embed.py) reproduces the LGN's
   output exactly, so OMLT on the embedding answers the same question.
2. The plain MILP (ablation 1) and ClearLGN (ablation 5) return the same
   distance on the same points, and every counterexample is verified.

The network has random weights rather than trained ones: correctness does not
depend on training, and a random network uses all 16 gate types.
"""
import numpy as np
import pytest
import torch

from lgnrob.datasets.loaders import load_encoded
from lgnrob.models.embed import check_embedding, lgn_to_relu
from lgnrob.models.lgn import build_lgn
from lgnrob.verify.gatenet import GateNet

DATASET = "compas"


def random_lgn(in_dim, k=64, l=3, seed=0):
    torch.manual_seed(seed)
    model = build_lgn(in_dim, 2, k=k, l=l, tau=10.0, device="cpu")
    for layer in model:
        if hasattr(layer, "weights"):
            with torch.no_grad():
                layer.weights.normal_(0.0, 3.0)
    return model.eval()


@pytest.fixture(scope="module")
def data():
    return load_encoded(DATASET, seed=0)


@pytest.mark.parametrize("l", [1, 3])
def test_embedding_equals_lgn(data, l):
    gnet = GateNet.from_torch(random_lgn(data.in_dim, l=l))
    coefs, inter = lgn_to_relu(gnet)
    rng = np.random.default_rng(0)
    X = np.vstack([data.X_test[:200], rng.integers(0, 2, (300, data.in_dim))])
    assert check_embedding(gnet, coefs, inter, X.astype(np.float64)) == len(X)


def test_milp_and_clearlgn_agree(data, gurobi_reason):
    if gurobi_reason:
        pytest.skip(gurobi_reason)
    from lgnrob.verify.clearlgn.loop import ClearLgnConfig, clearlgn_solve
    from lgnrob.verify.layout_adapter import layout_for

    model = random_lgn(data.in_dim)
    gnet = GateNet.from_torch(model)
    ns, cs, w = layout_for(DATASET, seed=0)
    X = data.X_test.astype(np.float64)
    preds = gnet.predict(X)
    for i in range(5):
        out = {}
        for name, ablation in (("milp", 1), ("clearlgn", 5)):
            cfg = ClearLgnConfig(objective="l1", ablation=ablation, time_limit=60, seed=0)
            r, _ = clearlgn_solve(model, data.in_dim, X[i], int(preds[i]), 2,
                                  ns, cs, w, cfg=cfg)
            assert r.get("exact"), (i, name, r.get("status"))
            out[name] = r.get("distance")
        if out["milp"] is None:
            assert out["clearlgn"] is None
        else:
            assert out["milp"] == pytest.approx(out["clearlgn"], abs=1e-6), (i, out)
