"""
A trained ReLU network as an ONNX graph, for OMLT.

ORIENTATION. sklearn stores `coefs_` as (n_in, n_out). ONNX `Gemm` with
transB=0 takes B as (K, N) = (n_in, n_out), and OMLT's `DenseLayer` indexes
`weights[input_index, output_index]` and evaluates `np.dot(x, weights)` --
also (n_in, n_out). So the export involves NO transposition at any point,
which matters because a transposed export would produce a valid but
different network whose distances are all wrong and all plausible.
"""

from __future__ import annotations

import numpy as np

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
    float32 remains available, but it is not the default.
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
        graph, producer_name="lgnrob/models/export.py",
        opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 8          # widely compatible; onnx2pytorch and OMLT both read it
    for key, value in (metadata or {}).items():
        entry = model.metadata_props.add()
        entry.key, entry.value = str(key), str(value)

    from onnx import checker
    checker.check_model(model)
    return model
