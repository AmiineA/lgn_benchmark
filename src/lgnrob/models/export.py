"""
Derived exports: canonical artifact -> {backend-specific formats}.

There is no single serialisation all four backends accept -- OMLT and
alpha-beta-CROWN want ONNX, MACE wants a fitted scikit-learn object,
MIPVerify wants Julia-side weight matrices. The discipline is therefore ONE
canonical artifact, DETERMINISTIC derived exports, and a contract test. Never
four separately trained or hand-converted models.

PLUGGABLE BY FAMILY, not hardcoded to sklearn. Exporters are registered under
`(family, backend)`, and everything family-specific lives behind
`CanonicalArtifact.payload`. This is deliberate: the convention here will NOT
carry over to the BNNs added later -- sign activations with {-1,0,1} weights
are not sklearn objects, EEV has its own training pipeline and model format,
and the Kim-Luedtke IP formulation needs weights plus BatchNorm-derived
constants. A BNN family registers its own exporters without touching the ReLU
path.

Every export records the canonical artifact's `model_id`, so a stale export
can never be silently used against a retrained model.

ORIENTATION. sklearn stores `coefs_` as (n_in, n_out). ONNX `Gemm` with
transB=0 takes B as (K, N) = (n_in, n_out), and OMLT's `DenseLayer` indexes
`weights[input_index, output_index]` and evaluates `np.dot(x, weights)` --
also (n_in, n_out). So the ONNX path involves NO transposition at any point,
which is the safest possible arrangement given that a transposed export
produces a valid-but-different network whose distances are all wrong and all
plausible. `tests/test_export_contract.py` asserts it regardless.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

FAMILY_RELU = "relu"


@dataclass(frozen=True)
class CanonicalArtifact:
    """A trained model in its one canonical form, plus its metadata.

    `payload` is family-specific and opaque to this module's plumbing:
    for `relu` it is {"coefs": [...], "intercepts": [...]}.
    """

    family: str
    model_id: str
    meta: dict
    payload: dict

    @property
    def dataset(self) -> str:
        return self.meta["dataset"]

    @property
    def arch(self) -> str:
        return self.meta["arch"]

    @property
    def in_dim(self) -> int:
        return int(self.meta["in_dim"])


@dataclass
class ExportRecord:
    """What an exporter produced, and the artifact it came from."""

    family: str
    backend: str
    model_id: str
    discretization_id: str
    paths: list[str]
    file_sha256: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({
            "family": self.family, "backend": self.backend,
            "model_id": self.model_id, "discretization_id": self.discretization_id,
            "paths": self.paths, "file_sha256": self.file_sha256,
            "notes": self.notes,
        }, indent=2, sort_keys=True))


Exporter = Callable[[CanonicalArtifact, Path], ExportRecord]
_REGISTRY: dict[tuple[str, str], Exporter] = {}


def register(family: str, backend: str):
    def deco(fn: Exporter) -> Exporter:
        key = (family, backend)
        if key in _REGISTRY:
            raise ValueError(f"an exporter for {key} is already registered")
        _REGISTRY[key] = fn
        return fn
    return deco


def export(artifact: CanonicalArtifact, backend: str, out_dir: Path) -> ExportRecord:
    key = (artifact.family, backend)
    if key not in _REGISTRY:
        raise KeyError(
            f"no exporter registered for family={artifact.family!r} "
            f"backend={backend!r}; registered: {sorted(_REGISTRY)}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = _REGISTRY[key](artifact, out_dir)
    record.save(out_dir / f"{backend}_export.json")
    return record


def registered() -> list[tuple[str, str]]:
    return sorted(_REGISTRY)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Loading the canonical artifact
# ---------------------------------------------------------------------------

def load_canonical(dataset: str, arch: str, seed: int = 0,
                   root: Path | None = None) -> CanonicalArtifact:
    from models.train_relu import ARTIFACT_ROOT, load_artifact
    root = Path(root) if root is not None else ARTIFACT_ROOT
    coefs, intercepts, meta = load_artifact(dataset, arch, seed, out_root=root)
    return CanonicalArtifact(
        family=FAMILY_RELU, model_id=meta["model_id"], meta=meta,
        payload={"coefs": coefs, "intercepts": intercepts},
    )


# ---------------------------------------------------------------------------
# ONNX  (OMLT and alpha-beta-CROWN)
# ---------------------------------------------------------------------------

ONNX_DTYPES = {"float64": ("DOUBLE", np.float64), "float32": ("FLOAT", np.float32)}


def build_onnx(coefs, intercepts, in_dim: int, metadata: dict | None = None,
               dtype: str = "float64", n_outputs: int = 1):
    """A Gemm/Relu graph emitting RAW PRE-ACTIVATION LOGITS.

    The final activation is deliberately absent. sklearn's binary classifier
    applies a logistic inside `predict_proba`, but `coefs_`/`intercepts_`
    describe the pre-activation graph and that is what every backend reasons
    about. Exporting the sigmoid would not fail to load -- it would load and
    quietly change what "the logit" means in every constraint downstream.

    The batch dimension is a symbolic `N` rather than a literal 1. OMLT's
    parser skips dimensions whose `dim_value` is 0, so a symbolic batch yields
    a flat InputLayer of exactly `in_dim` scalars; a literal 1 would yield a
    2-D index space and complicate every input constraint for no gain.

    PRECISION IS float64 BY DEFAULT, AND THAT MATTERS. sklearn trains in
    double, so a float32 export rounds every weight and the exported network
    is not the canonical network. Measured on this ladder, a float32 round
    trip moved the logits by up to 3.5e-5 -- LARGER than the tie-break epsilon
    (relu_epsilon_rel 1e-6 times a logit_scale of ~2-12, i.e. 2e-6 to 1.2e-5).
    A witness certified against the rounded network could therefore sit on the
    wrong side of the boundary in the canonical one, and validation would
    reject a result the solver considered proven.

    OMLT reads ONNX initializers straight into Pyomo constraint coefficients
    and handles DOUBLE tensors without complaint (verified: weights round-trip
    with exactly 0.0 error), so there is no reason to accept the rounding.
    float32 remains available for backends that require it -- alpha-beta-CROWN
    is torch-based -- and any use of it is a declared precision
    non-equivalence, not a default.
    """
    from onnx import TensorProto, helper, numpy_helper

    if dtype not in ONNX_DTYPES:
        raise ValueError(f"dtype must be one of {sorted(ONNX_DTYPES)}, got {dtype!r}")
    tensor_type_name, np_dtype = ONNX_DTYPES[dtype]
    tensor_type = getattr(TensorProto, tensor_type_name)

    if coefs[0].shape[0] != in_dim:
        raise ValueError(f"first weight matrix has {coefs[0].shape[0]} rows, "
                         f"expected in_dim={in_dim}")
    # Binary models follow the single-logit convention; multi-class models
    # (the image benchmark) pass n_outputs = number of classes explicitly.
    if coefs[-1].shape[1] != n_outputs:
        raise ValueError(f"expected {n_outputs} output unit(s), "
                         f"got {coefs[-1].shape[1]}")

    nodes, initializers = [], []
    current = "input"
    n = len(coefs)
    for k, (W, b) in enumerate(zip(coefs, intercepts)):
        w_name, b_name, out_name = f"W{k}", f"b{k}", f"gemm{k}"
        # (n_in, n_out) with transB=0 -- sklearn's own orientation, no
        # transposition anywhere in this path.
        initializers.append(numpy_helper.from_array(
            np.ascontiguousarray(W, dtype=np_dtype), w_name))
        initializers.append(numpy_helper.from_array(
            np.ascontiguousarray(b, dtype=np_dtype), b_name))
        # alpha/beta/transB are all set explicitly: OMLT's _collect_attributes
        # reads them by name and a missing attribute is a KeyError at load.
        nodes.append(helper.make_node(
            "Gemm", [current, w_name, b_name], [out_name], name=f"Gemm_{k}",
            alpha=1.0, beta=1.0, transA=0, transB=0))
        if k < n - 1:
            relu_out = f"relu{k}"
            nodes.append(helper.make_node("Relu", [out_name], [relu_out],
                                          name=f"Relu_{k}"))
            current = relu_out
        else:
            current = out_name

    graph = helper.make_graph(
        nodes, "relu_logit_net",
        [helper.make_tensor_value_info("input", tensor_type, ["N", in_dim])],
        [helper.make_tensor_value_info(current, tensor_type, ["N", n_outputs])],
        initializer=initializers,
    )
    model = helper.make_model(
        graph, producer_name="lgn_against_nn/models/export.py",
        opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 8          # widely compatible; onnx2pytorch and OMLT both read it
    for key, value in (metadata or {}).items():
        entry = model.metadata_props.add()
        entry.key, entry.value = str(key), str(value)

    from onnx import checker
    checker.check_model(model)
    return model


@register(FAMILY_RELU, "onnx")
def _export_relu_onnx(artifact: CanonicalArtifact, out_dir: Path) -> ExportRecord:
    import onnx

    model = build_onnx(
        artifact.payload["coefs"], artifact.payload["intercepts"],
        artifact.in_dim,
        metadata={
            "model_id": artifact.model_id,
            "discretization_id": artifact.meta["discretization_id"],
            "dataset": artifact.dataset,
            "arch": artifact.arch,
            "output_convention": artifact.meta["output_convention"],
            "logit_scale": artifact.meta["logit_scale"],
            "final_activation": "none",
            "dtype": "float64",
        }, dtype="float64")
    onnx_path = out_dir / "model.onnx"
    onnx.save(model, onnx_path)

    # OMLT's own sidecar format (`load_onnx_neural_network_with_bounds` reads
    # `<file>.bounds.json`). Written for reproducibility; the adapter passes
    # bounds explicitly at load time instead, because big-M coefficients are
    # fixed from these bounds at build time and a future budget-based input
    # freezing must be able to narrow them BEFORE the block is built.
    bounds_path = out_dir / "model.onnx.bounds.json"
    bounds_path.write_text(json.dumps(
        {str(i): [0.0, 1.0] for i in range(artifact.in_dim)}, indent=0))

    return ExportRecord(
        family=artifact.family, backend="onnx", model_id=artifact.model_id,
        discretization_id=artifact.meta["discretization_id"],
        paths=[str(onnx_path), str(bounds_path)],
        file_sha256={str(onnx_path): _sha256(onnx_path)},
        notes=["raw pre-activation logits; no final activation",
               "Gemm transB=0, weights in sklearn (n_in, n_out) orientation",
               "symbolic batch dimension so OMLT sees a flat in_dim input layer",
               "float64: a float32 round trip moves logits by up to 3.5e-5 on "
               "this ladder, which exceeds the tie-break epsilon"],
    )


# ---------------------------------------------------------------------------
# MIPVerify  (Julia)
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    import argparse
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from common.encoding import DATASETS
    from models.train_relu import ALL_ARCHS, ARTIFACT_ROOT, LADDER

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--arch", choices=sorted(ALL_ARCHS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", default="onnx", help="registered export backend")
    p.add_argument("--all", action="store_true")
    args = p.parse_args(argv)

    pairs = ([(d, a) for d in DATASETS for a in LADDER] if args.all
             else [(args.dataset, args.arch)])
    if any(d is None or a is None for d, a in pairs):
        p.error("pass --dataset and --arch, or --all")

    for dataset, arch in pairs:
        artifact = load_canonical(dataset, arch, args.seed)
        out_dir = ARTIFACT_ROOT / dataset / f"seed{args.seed}" / arch / "exports"
        record = export(artifact, args.backend, out_dir)
        print(f"  {dataset:<14} {arch:<10} -> {record.paths[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
