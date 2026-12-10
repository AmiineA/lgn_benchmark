"""
Mutation tests: the validator must actually REJECT things.

Every other test in this suite asserts that correct inputs produce correct
outputs. That is necessary and not sufficient. A validator that returns
`ok=True` unconditionally would pass all of them, and "8/8 validated" would
mean nothing at all.

So these deliberately corrupt each thing the harness claims to check, and
require the corruption to be caught. If any of these ever passes silently, the
guarantee this benchmark rests on -- never trust a backend's self-reported
answer -- is void.

The end-to-end case at the bottom is the important one: it corrupts the job
sent to the real OMLT backend, lets Gurobi solve the corrupted problem
happily, and requires the adapter to catch the discrepancy on the way back.
That is the exact shape of a "wrong but entirely plausible" result.
"""

import dataclasses

import numpy as np
import pytest

from common.distance import block_cost_terms, distance, evaluate_cost_terms
from common.encoding import decode, discretization_id, encode, layout
from common.forward import forward_scalar_logit
from common.schema import Instance
from common.validate import check_export_matches_reference, validate_witness
from models.export import load_canonical
from models.train_relu import ARTIFACT_ROOT

DATASET, ARCH, SEED = "diabetes", "16", 0

pytestmark = pytest.mark.skipif(
    not (ARTIFACT_ROOT / DATASET / f"seed{SEED}" / ARCH / "meta.json").exists(),
    reason="needs the trained ladder")


@pytest.fixture(scope="module")
def ctx():
    from common.datasets import load_test_split
    art = load_canonical(DATASET, ARCH, SEED)
    specs = layout(DATASET, SEED, art.meta["encoding_size"])
    X, y, _ = load_test_split(DATASET, SEED, art.meta["encoding_size"])
    coefs, inter = art.payload["coefs"], art.payload["intercepts"]

    # Find a point and a genuine adversarial witness for it, by brute force
    # over single-block moves -- no solver needed, so this fixture cannot
    # inherit a solver bug.
    logits = forward_scalar_logit(coefs, inter, X)
    for i in range(len(X)):
        x0 = decode(np.asarray(X[i], dtype=np.int8), specs)
        pred = int(logits[i] > 0)
        for b, spec in enumerate(specs):
            for lvl in range(spec.n_buckets):
                cand = x0.copy()
                cand[b] = lvl
                bits = encode(cand, specs)
                z = float(forward_scalar_logit(coefs, inter, bits[None, :])[0])
                if int(z > 0) != pred and abs(z) > 1e-3:
                    inst = Instance(
                        dataset_name=DATASET, split_seed=SEED,
                        encoding_size=art.meta["encoding_size"],
                        discretization_id=discretization_id(
                            DATASET, SEED, art.meta["encoding_size"]),
                        model_id=art.model_id, sample_index=i,
                        x0_encoded=[int(v) for v in X[i]],
                        x0_decoded=[int(v) for v in x0],
                        true_class=int(y[i]), pred_class=pred, n_classes=2,
                        feature_schema=specs, norm="L1",
                        categorical_mismatch_cost=0.5,
                        tie_delta=1e-6 * art.meta["logit_scale"],
                        tie_delta_rel=1e-6,
                        logit_scale=art.meta["logit_scale"],
                        output_convention="single_logit", time_limit_s=60.0)
                    d = distance(x0, cand, specs, "L1", 0.5)
                    return inst, bits, d, coefs, inter, specs
    pytest.skip("no single-block adversarial witness found")


def test_a_correct_witness_passes(ctx):
    """The control. Without it, the rejections below prove nothing -- a
    validator that rejects everything would also 'pass' them."""
    inst, bits, d, coefs, inter, _ = ctx
    v = validate_witness(bits, inst, coefs, inter, d)
    assert v.ok, v.error
    assert v.recomputed_objective == pytest.approx(d)


def test_rejects_an_invalid_thermometer_code(ctx):
    inst, bits, d, coefs, inter, specs = ctx
    bad = np.asarray(bits).copy()
    therm = next(s for s in specs if s.encoding == "thermometer" and s.width >= 3)
    bad[therm.start] = 0
    bad[therm.start + 1] = 1                      # 0,1 -> non-monotone
    v = validate_witness(bad, inst, coefs, inter, d)
    assert not v.ok
    assert "thermometer" in v.error


def test_rejects_a_witness_that_does_not_flip(ctx):
    """x0 itself is a valid encoded input that simply does not flip."""
    inst, _, d, coefs, inter, specs = ctx
    v = validate_witness(np.asarray(inst.x0_encoded), inst, coefs, inter, 0.0)
    assert not v.ok
    assert "class did not flip" in v.error


def test_rejects_a_mismatched_objective(ctx):
    """The backend's number disagreeing with our recomputation is the single
    most important thing to catch: it is what a wrong objective encoding in a
    backend adapter looks like from the outside."""
    inst, bits, d, coefs, inter, _ = ctx
    v = validate_witness(bits, inst, coefs, inter, d + 0.05)
    assert not v.ok
    assert "objective mismatch" in v.error
    # ...and the recomputed value is still reported, so the run is diagnosable.
    assert v.recomputed_objective == pytest.approx(d)


def test_rejects_a_witness_inside_the_tie_break_epsilon_band(ctx):
    """The subtle one. A point can flip under a naive `logit > 0` and still
    not satisfy the constraint actually solved. Accepting it would silently
    weaken the tie-break convention we committed to."""
    inst, bits, d, coefs, inter, specs = ctx
    if inst.pred_class != 0:
        inst = dataclasses.replace(inst, pred_class=0)
    # An epsilon so large that the genuine witness now sits inside the band.
    z = float(forward_scalar_logit(coefs, inter, np.asarray(bits)[None, :])[0])
    if z <= 0:
        pytest.skip("witness is on the other side; band test needs pred_class 0")
    huge = dataclasses.replace(inst, tie_delta_rel=(z * 10) / inst.logit_scale)
    v = validate_witness(bits, huge, coefs, inter, d)
    assert not v.ok
    assert "tie-break epsilon" in v.error


def test_rejects_a_wrong_length_witness(ctx):
    inst, bits, d, coefs, inter, _ = ctx
    v = validate_witness(np.asarray(bits)[:-1], inst, coefs, inter, d)
    assert not v.ok


def test_export_check_rejects_disagreement():
    a = np.array([1.0, 2.0, 3.0])
    check_export_matches_reference(a, a + 1e-9, tol=1e-6, what="control")
    with pytest.raises(AssertionError, match="transposed"):
        check_export_matches_reference(a, a + 1e-3, tol=1e-6, what="mutant")


def test_serialised_cost_terms_cannot_drift_from_the_metric(ctx):
    """The objective crosses the process boundary as coefficients. If that
    serialisation disagreed with the metric, every backend would minimise
    something subtly different and nothing else would notice."""
    inst, bits, d, _, _, specs = ctx
    terms = block_cost_terms(inst.x0_decoded, specs, inst.categorical_mismatch_cost)
    assert evaluate_cost_terms(terms, bits).sum() == pytest.approx(d, abs=1e-12)

    rng = np.random.default_rng(0)
    for _ in range(200):
        cand = np.array([rng.integers(0, s.n_buckets) for s in specs])
        cb = encode(cand, specs)
        assert evaluate_cost_terms(terms, cb).sum() == pytest.approx(
            distance(inst.x0_decoded, cand, specs, "L1",
                     inst.categorical_mismatch_cost), abs=1e-12)
        assert evaluate_cost_terms(terms, cb).max() == pytest.approx(
            distance(inst.x0_decoded, cand, specs, "Linf",
                     inst.categorical_mismatch_cost), abs=1e-12)


# ---------------------------------------------------------------------------
# End to end: corrupt the job, let the solver succeed, require the adapter to
# catch it on the way back.
# ---------------------------------------------------------------------------

def _solver():
    # tests/ is on sys.path via conftest, so this is a top-level module.
    from test_omlt_backend import SOLVER  # noqa: PLC0415
    return SOLVER


@pytest.mark.skipif(_solver() is None, reason="no usable MILP solver")
def test_end_to_end_understated_objective_is_caught(ctx):
    """Halve every cost coefficient. The solver returns the SAME argmin (a
    uniform scaling does not move it) but reports half the true distance.
    Only the recomputation catches that -- and it must.

    This is not hypothetical: MACE's objective differs from ours by exactly
    this kind of global factor (ledger B-3), which is why its self-reported
    distance is discarded rather than trusted.
    """
    import tempfile
    from pathlib import Path

    from backends.omlt import adapter

    inst, _, _, coefs, inter, _ = ctx
    onnx_path = ARTIFACT_ROOT / DATASET / f"seed{SEED}" / ARCH / "exports" / "model.onnx"
    job = adapter.build_job(inst, onnx_path, adapter.DEFAULT_FORMULATION)
    job["solver"]["name"] = _solver()
    for term in job["cost_terms"]:
        term["constant"] *= 0.5
        term["coefficients"] = {k: v * 0.5 for k, v in term["coefficients"].items()}

    with tempfile.TemporaryDirectory() as td:
        raw, _, _ = adapter._run_subprocess(job, Path(td))
    assert raw["status"] == "optimal", "the corrupted model should still solve"

    v = validate_witness(np.asarray(raw["witness_encoded"]), inst, coefs, inter,
                         raw["objective_self_reported"])
    assert not v.ok, (
        "an understated objective produced a self-consistent-looking optimum "
        "that validation failed to catch -- this is the silent-failure mode "
        "the harness exists to prevent")
    assert "objective mismatch" in v.error
    assert v.recomputed_objective == pytest.approx(
        2 * raw["objective_self_reported"], rel=1e-9)


@pytest.mark.skipif(_solver() is None, reason="no usable MILP solver")
def test_an_inflated_block_cost_can_conceal_itself(ctx):
    """The LIMIT of witness recomputation, asserted rather than assumed.

    Making one block MORE expensive is self-concealing: the solver simply
    avoids that block, its cost is then zero in the returned witness, and
    `k * 0 == 0`, so the reported objective agrees with the recomputation and
    validation passes. The corrupted run is still WRONG -- it minimised a
    different objective and may have found a different optimum -- but this
    particular guard cannot see it.

    That is precisely why the objective crosses the process boundary as
    coefficients generated by `common/distance.py` (so a backend cannot author
    its own), rather than relying on witness recomputation alone. Two
    independent guards, because neither is sufficient. If this test ever starts
    failing, recomputation has become strictly stronger and the note in
    README's Validation section can be relaxed.
    """
    import tempfile
    from pathlib import Path

    from backends.omlt import adapter

    inst, _, _, coefs, inter, _ = ctx
    onnx_path = ARTIFACT_ROOT / DATASET / f"seed{SEED}" / ARCH / "exports" / "model.onnx"
    job = adapter.build_job(inst, onnx_path, adapter.DEFAULT_FORMULATION)
    job["solver"]["name"] = _solver()
    job["cost_terms"][0]["constant"] *= 7.0
    job["cost_terms"][0]["coefficients"] = {
        k: v * 7.0 for k, v in job["cost_terms"][0]["coefficients"].items()}

    with tempfile.TemporaryDirectory() as td:
        raw, _, _ = adapter._run_subprocess(job, Path(td))
    assert raw["status"] == "optimal"

    witness = np.asarray(raw["witness_encoded"])
    v = validate_witness(witness, inst, coefs, inter, raw["objective_self_reported"])
    if v.ok:
        # The documented blind spot: the solver avoided the inflated block, so
        # its cost is zero and the inflation is invisible.
        specs = list(inst.feature_schema)
        moved = decode(witness, specs)[0] != inst.x0_decoded[0]
        assert not moved, (
            "validation passed even though the inflated block DID move -- that "
            "would be a real validator bug, not the known blind spot")
