"""
Export contract: every derived export, and every backend's own loaded copy of
the model, must agree with the numpy reference forward pass.

This is the transposition guard. sklearn stores `coefs_` as (n_in, n_out) and
torch's nn.Linear as (n_out, n_in). A transposed export produces a perfectly
valid network that is simply a DIFFERENT network -- it loads, it solves, and
every distance computed from it is wrong and entirely plausible. Nothing in a
solver's output reveals it.

The second thing checked here is PRECISION. A float32 ONNX export of a
float64-trained network moves the logits by up to 3.5e-5 on this ladder, which
is larger than the tie-break epsilon (1e-6 times a logit_scale of ~2-12). A
witness certified against the rounded network could sit on the wrong side of
the boundary in the canonical one. So the export is float64 and the agreement
tolerance is tight enough to catch a regression to float32.
"""

import numpy as np
import pytest

from conftest import ALL_DATASETS

from common.encoding import in_dim, is_valid, layout
from common.forward import forward_scalar_logit, random_valid_inputs
from common.validate import check_export_matches_reference
from models.export import (CanonicalArtifact, ONNX_DTYPES, build_onnx, export,
                           load_canonical, registered)
from models.train_relu import ARTIFACT_ROOT, LADDER

SEED = 0

# From config/solver.yaml via the validator's own default, so the declared
# tolerance is the one actually enforced.
from common import config  # noqa: E402
LOGIT_TOL = float(config.validation_params()["logit_tol"])

_TRAINED = [(ds, arch) for ds in ALL_DATASETS for arch in LADDER
            if (ARTIFACT_ROOT / ds / f"seed{SEED}" / arch / "meta.json").exists()]
_EXPORTED = [(ds, arch) for ds, arch in _TRAINED
             if (ARTIFACT_ROOT / ds / f"seed{SEED}" / arch / "exports" / "model.onnx").exists()]

onnxruntime = pytest.importorskip("onnxruntime")

pytestmark = pytest.mark.skipif(
    not _EXPORTED,
    reason="no ONNX exports; run `python models/export.py --all --seed 0` first")


def _session(dataset, arch):
    path = ARTIFACT_ROOT / dataset / f"seed{SEED}" / arch / "exports" / "model.onnx"
    return onnxruntime.InferenceSession(str(path))


def test_registry_is_pluggable_by_family():
    """The export layer must be keyed on (family, backend) so a BNN family can
    be added later without touching the ReLU path."""
    assert ("relu", "onnx") in registered()
    assert all(isinstance(k, tuple) and len(k) == 2 for k in registered())


@pytest.mark.parametrize("dataset,arch", _EXPORTED)
def test_onnx_matches_the_numpy_reference(dataset, arch):
    coefs, intercepts, meta = (load_canonical(dataset, arch, SEED).payload["coefs"],
                               load_canonical(dataset, arch, SEED).payload["intercepts"],
                               load_canonical(dataset, arch, SEED).meta)
    specs = layout(dataset, SEED, meta["encoding_size"])
    X = random_valid_inputs(specs, 256, np.random.default_rng(0)).astype(np.float64)
    assert all(is_valid(row, specs) for row in X), "test inputs must be on the valid manifold"

    got = _session(dataset, arch).run(None, {"input": X})[0].reshape(-1)
    ref = forward_scalar_logit(coefs, intercepts, X)
    check_export_matches_reference(got, ref, tol=LOGIT_TOL,
                                   what=f"{dataset}/{arch} onnx")


@pytest.mark.parametrize("dataset,arch", _EXPORTED[:4])
def test_onnx_is_float64(dataset, arch):
    """float32 would round the weights below the tie-break epsilon's
    resolution -- see the module docstring."""
    import onnx
    from onnx import TensorProto
    path = ARTIFACT_ROOT / dataset / f"seed{SEED}" / arch / "exports" / "model.onnx"
    model = onnx.load(path)
    assert model.graph.input[0].type.tensor_type.elem_type == TensorProto.DOUBLE
    for init in model.graph.initializer:
        assert init.data_type == TensorProto.DOUBLE, init.name


def test_float32_export_would_break_the_tolerance():
    """Justifies the float64 choice rather than asserting it on faith.

    If this ever stops holding -- a future ladder whose logits are small
    enough that float32 is harmless -- the float64 requirement can be
    revisited deliberately instead of by accident.
    """
    dataset, arch = "adult", "64x64x64"
    if (dataset, arch) not in _EXPORTED:
        pytest.skip("adult/64x64x64 not trained")
    art = load_canonical(dataset, arch, SEED)
    specs = layout(dataset, SEED, art.meta["encoding_size"])
    X = random_valid_inputs(specs, 256, np.random.default_rng(0))
    ref = forward_scalar_logit(art.payload["coefs"], art.payload["intercepts"],
                               X.astype(np.float64))

    import tempfile
    from pathlib import Path
    import onnx
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "f32.onnx"
        onnx.save(build_onnx(art.payload["coefs"], art.payload["intercepts"],
                             art.in_dim, dtype="float32"), p)
        got = onnxruntime.InferenceSession(str(p)).run(
            None, {"input": X.astype(np.float32)})[0].reshape(-1)
    err = float(np.max(np.abs(got - ref)))
    epsilon = 1e-6 * art.meta["logit_scale"]
    assert err > epsilon, (
        f"float32 error {err:.2e} no longer exceeds the tie-break epsilon "
        f"{epsilon:.2e}; the float64 requirement can be revisited")


@pytest.mark.parametrize("dataset,arch", _EXPORTED)
def test_export_record_pins_the_model_id(dataset, arch):
    """A stale export must be impossible to use: the record and the ONNX
    metadata both carry the canonical artifact's model_id, and the backend
    entrypoint refuses a mismatch."""
    import json
    import onnx
    d = ARTIFACT_ROOT / dataset / f"seed{SEED}" / arch / "exports"
    record = json.loads((d / "onnx_export.json").read_text())
    art = load_canonical(dataset, arch, SEED)
    assert record["model_id"] == art.model_id
    assert record["discretization_id"] == art.meta["discretization_id"]

    meta = {p.key: p.value for p in onnx.load(d / "model.onnx").metadata_props}
    assert meta["model_id"] == art.model_id
    assert meta["final_activation"] == "none"
    assert meta["dtype"] == "float64"


@pytest.mark.parametrize("dataset,arch", _EXPORTED[:4])
def test_onnx_input_layer_is_flat(dataset, arch):
    """A symbolic batch dimension makes OMLT see exactly in_dim scalar inputs;
    a literal 1 would give a 2-D index space and complicate every input
    constraint."""
    import onnx
    path = ARTIFACT_ROOT / dataset / f"seed{SEED}" / arch / "exports" / "model.onnx"
    dims = onnx.load(path).graph.input[0].type.tensor_type.shape.dim
    assert len(dims) == 2
    assert dims[0].dim_value == 0 and dims[0].dim_param, "batch dim must be symbolic"
    specs = layout(dataset, SEED, 10)
    assert dims[1].dim_value == in_dim(specs)


def test_build_onnx_rejects_a_transposed_artifact():
    """Constructing the graph from transposed weights must fail loudly rather
    than produce a valid-but-different network."""
    art = load_canonical(*_EXPORTED[0], SEED)
    coefs = [c.T for c in art.payload["coefs"]]
    with pytest.raises(ValueError):
        build_onnx(coefs, art.payload["intercepts"], art.in_dim)


def test_build_onnx_rejects_a_multi_output_head():
    """The single-logit convention is load-bearing (MACE cannot consume two
    logits), so the exporter must not silently accept a two-logit head."""
    rng = np.random.default_rng(0)
    coefs = [rng.normal(size=(6, 4)), rng.normal(size=(4, 2))]
    intercepts = [rng.normal(size=4), rng.normal(size=2)]
    with pytest.raises(ValueError, match="single-logit"):
        build_onnx(coefs, intercepts, 6)


def test_unknown_export_backend_raises():
    art = load_canonical(*_EXPORTED[0], SEED)
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td, pytest.raises(KeyError):
        export(art, "no_such_backend", Path(td))


def test_onnx_dtype_table_is_sane():
    assert set(ONNX_DTYPES) == {"float64", "float32"}
    assert ONNX_DTYPES["float64"][1] is np.float64
