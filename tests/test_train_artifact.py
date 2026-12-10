"""
The canonical artifact must be reproducible, self-consistent, and faithful.

"Reproducible" is not a nicety here. Every derived export (ONNX for OMLT and
alpha-beta-CROWN, weight matrices for MIPVerify, the rehydrated shell for
MACE) records the canonical artifact's `model_id` so a stale export cannot be
used. If training is not deterministic, that check is meaningless -- and it
was not, initially: lgn_benchmark's train DataLoader uses shuffle=True, so
flattening it yields rows in an order drawn from torch's GLOBAL RNG, which
changed the fitted network between processes at a fixed seed. See
models/train_relu.py::_train_arrays.
"""

import json

import numpy as np
import pytest

from conftest import ALL_DATASETS

from common.encoding import discretization_id, in_dim, is_valid, layout
from common.flip import relu_flip_constraint
from common.forward import forward_scalar_logit, logit_scale, predict, random_valid_inputs
from common.validate import check_export_matches_reference
from models.train_relu import ARTIFACT_ROOT, LADDER, OUTPUT_CONVENTION, load_artifact

SEED = 0

_TRAINED = [(ds, arch) for ds in ALL_DATASETS for arch in LADDER
            if (ARTIFACT_ROOT / ds / f"seed{SEED}" / arch / "meta.json").exists()]

pytestmark = pytest.mark.skipif(
    not _TRAINED,
    reason="no artifacts; run `python models/train_relu.py --all --seed 0` first")


@pytest.mark.parametrize("dataset,arch", _TRAINED)
def test_artifact_is_self_consistent(dataset, arch):
    coefs, intercepts, meta = load_artifact(dataset, arch, SEED)

    assert meta["output_convention"] == OUTPUT_CONVENTION
    assert meta["n_classes"] == 2
    assert coefs[-1].shape[1] == 1, "single-logit convention: exactly one output unit"
    assert len(coefs) == len(intercepts) == len(meta["hidden_layer_sizes"]) + 1

    specs = layout(dataset, SEED, meta["encoding_size"])
    assert meta["in_dim"] == in_dim(specs) == coefs[0].shape[0]
    assert meta["discretization_id"] == discretization_id(
        dataset, SEED, meta["encoding_size"])

    # Layer shapes must chain: (in, h1), (h1, h2), ..., (hk, 1).
    for a, b in zip(coefs, coefs[1:]):
        assert a.shape[1] == b.shape[0]
    for c, b in zip(coefs, intercepts):
        assert b.shape == (c.shape[1],)

    assert meta["logit_scale"] > 0
    assert 0.0 <= meta["test_accuracy"] <= 1.0


@pytest.mark.parametrize("dataset,arch", _TRAINED)
def test_npz_and_joblib_agree(dataset, arch):
    """The npz is the transport format for every backend -- including MACE,
    whose pinned sklearn 0.22 cannot unpickle a 1.7 joblib. If it disagreed
    with the fitted object, every backend would verify a different network
    from the one whose accuracy we report."""
    from joblib import load
    coefs, intercepts, meta = load_artifact(dataset, arch, SEED)
    clf = load(ARTIFACT_ROOT / dataset / f"seed{SEED}" / arch / "model.joblib")
    assert len(coefs) == len(clf.coefs_)
    for a, b in zip(coefs, clf.coefs_):
        assert a.shape == b.shape, "shape mismatch -- the transposition failure mode"
        assert np.allclose(a, b, atol=0, rtol=0)
    for a, b in zip(intercepts, clf.intercepts_):
        assert np.allclose(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("dataset,arch", _TRAINED)
def test_reference_forward_matches_sklearn_on_valid_inputs(dataset, arch):
    """The contract test, on the valid manifold.

    Random 0/1 vectors would not do: they are almost never valid thermometer
    codes, so a bug that only shows on the encoded manifold would be missed.
    """
    from joblib import load
    from scipy.special import expit

    coefs, intercepts, meta = load_artifact(dataset, arch, SEED)
    clf = load(ARTIFACT_ROOT / dataset / f"seed{SEED}" / arch / "model.joblib")
    specs = layout(dataset, SEED, meta["encoding_size"])

    X = random_valid_inputs(specs, 128, np.random.default_rng(0)).astype(np.float64)
    assert all(is_valid(row, specs) for row in X)

    ours = forward_scalar_logit(coefs, intercepts, X)
    # sklearn exposes only the post-logistic probability, so compare through it.
    check_export_matches_reference(expit(ours), clf.predict_proba(X)[:, 1],
                                   tol=1e-9, what=f"{dataset}/{arch} sklearn probability")
    assert np.array_equal(predict(coefs, intercepts, X), clf.predict(X))


@pytest.mark.parametrize("dataset,arch", _TRAINED)
def test_no_final_activation_is_baked_in(dataset, arch):
    """The exported graph must produce RAW pre-activation logits.

    A baked-in sigmoid is a silent correctness bug, not a load error: every
    backend would still solve, and every distance would still look plausible.
    The tell is that logits must take negative values -- a sigmoid output
    never does.
    """
    coefs, intercepts, meta = load_artifact(dataset, arch, SEED)
    specs = layout(dataset, SEED, meta["encoding_size"])
    X = random_valid_inputs(specs, 512, np.random.default_rng(1)).astype(np.float64)
    z = forward_scalar_logit(coefs, intercepts, X)
    assert z.min() < 0.0, "no negative logits: a final activation may be baked in"
    assert not np.all((z >= 0) & (z <= 1)), "logits confined to [0,1]: looks like a sigmoid"


@pytest.mark.parametrize("dataset,arch", _TRAINED)
def test_recorded_logit_scale_reproduces(dataset, arch):
    """The tie-break epsilon is derived from this number, so every backend
    must be able to recompute it identically from the artifact."""
    from common.datasets import load_test_split
    coefs, intercepts, meta = load_artifact(dataset, arch, SEED)
    X, _, _ = load_test_split(dataset, SEED, meta["encoding_size"])
    assert logit_scale(coefs, intercepts, X) == pytest.approx(meta["logit_scale"], rel=1e-12)

    # And the epsilon it yields must be strictly inside the model's own logit
    # range -- an epsilon larger than the smallest achievable |logit| would
    # exclude genuine flips.
    c = relu_flip_constraint(0, meta["logit_scale"], 1e-6)
    assert 0 < c.rhs < meta["logit_abs_max"]


@pytest.mark.slow
def test_training_is_deterministic(tmp_path):
    """Retrain a small rung twice and require bit-identical weights.

    This is the regression guard for the DataLoader-shuffling bug described in
    the module docstring.
    """
    from models.train_relu import train_one
    a = train_one("diabetes", "16", seed=0, out_root=tmp_path / "a", verbose=False)
    b = train_one("diabetes", "16", seed=0, out_root=tmp_path / "b", verbose=False)
    assert a["model_id"] == b["model_id"]
    assert a["train_accuracy"] == b["train_accuracy"]
    assert a["logit_scale"] == b["logit_scale"]


@pytest.mark.slow
def test_different_seeds_give_different_models(tmp_path):
    from models.train_relu import train_one
    a = train_one("diabetes", "16", seed=0, out_root=tmp_path / "a", verbose=False)
    b = train_one("diabetes", "16", seed=1, out_root=tmp_path / "b", verbose=False)
    assert a["model_id"] != b["model_id"]


def test_manifest_covers_the_whole_ladder():
    manifest_path = ARTIFACT_ROOT / f"manifest_seed{SEED}.json"
    if not manifest_path.exists():
        pytest.skip("no manifest")
    from models.train_relu import TOY_LADDER
    metas = json.loads(manifest_path.read_text())
    covered = {(m["dataset"], m["arch"]) for m in metas}
    ladder = {(ds, arch) for ds in ALL_DATASETS for arch in LADDER}
    # The LADDER must be fully covered. Anything EXTRA must be a toy rung --
    # those exist only so cross-backend agreement with MACE is establishable
    # at all (ledger B-19) and must never reach a scaling curve.
    assert ladder <= covered, f"missing rungs: {sorted(ladder - covered)}"
    extra = covered - ladder
    assert all(arch in TOY_LADDER for _, arch in extra), \
        f"manifest holds non-ladder, non-toy entries: {sorted(extra)}"
    assert len({m["model_id"] for m in metas}) == len(metas), \
        "two rungs share a model_id; the hash is not discriminating"
