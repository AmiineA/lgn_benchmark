"""
OMLT backend, end to end.

Beyond "it runs", these assert the properties that make a result trustworthy:

  * the witness is a valid encoded input, genuinely flips the class under the
    committed tie-break, and its recomputed distance equals the objective;
  * `r*` lands on the achievable-distance grid -- an off-grid optimum would
    mean the domain constraints admit a point the encoding cannot represent;
  * relaxing integrality never INCREASES the objective (the monotonicity
    check: the relaxed feasible set is a superset, so its optimum is a lower
    bound; a larger relaxed value would prove the encoding wrong);
  * a point the model already misclassifies has r* = 0;
  * the misclassification row genuinely constrains -- removing it must let the
    objective collapse to 0.

SOLVER. These run on whichever MILP solver is usable. Gurobi is the reported
one; HiGHS is a fallback for when Gurobi's node-locked licence is unusable
(WSL2 reassigns the VM's MAC and the hostid stops matching). The CORRECTNESS
properties asserted here are solver-independent, which is why the fallback is
legitimate for testing -- but no timing produced this way is comparable to the
LGN reference numbers, which were produced by Gurobi.
"""

import numpy as np
import pytest

from common.distance import distance, reachable_levels_linf, tick_denominator
from common.encoding import is_valid
from common.flip import predicted_class_from_logit
from common.forward import forward_scalar_logit
from models.export import load_canonical
from models.train_relu import ARTIFACT_ROOT

pytest.importorskip("yaml")

from backends.omlt import adapter  # noqa: E402
from runners import instances  # noqa: E402

SEED = 0
DATASET = "diabetes"
ARCH = "16"


def _usable_solver() -> str | None:
    """gurobi if its licence works here, else highs, else None."""
    import json
    import subprocess
    probe = (
        "import json\n"
        "out={}\n"
        "try:\n"
        "    import gurobipy as gp; m=gp.Model(); m.Params.OutputFlag=0; out['gurobi']=True\n"
        "except Exception as e: out['gurobi']=False; out['gurobi_error']=str(e)\n"
        "try:\n"
        "    import pyomo.environ as pyo; out['highs']=bool(pyo.SolverFactory('appsi_highs').available())\n"
        "except Exception: out['highs']=False\n"
        "print(json.dumps(out))\n")
    if not adapter.available():
        return None
    try:
        r = subprocess.run([str(adapter.VENV_PYTHON), "-c", probe],
                           capture_output=True, text=True, timeout=180)
        info = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:                                  # noqa: BLE001
        return None
    if info.get("gurobi"):
        return "gurobi"
    if info.get("highs"):
        return "highs"
    return None


SOLVER = _usable_solver()

pytestmark = pytest.mark.skipif(
    SOLVER is None,
    reason="no usable MILP solver in the OMLT venv (run `make setup-omlt`; "
           "if Gurobi reports a HostID mismatch the licence needs re-issuing)")


@pytest.fixture(scope="module")
def setup():
    iset = instances.build(DATASET, ARCH, "L1", seed=SEED, n_samples=100)
    art = load_canonical(DATASET, ARCH, SEED)
    onnx_path = ARTIFACT_ROOT / DATASET / f"seed{SEED}" / ARCH / "exports" / "model.onnx"
    return iset, art, onnx_path


def _run(setup, instance, **kw):
    _, art, onnx_path = setup
    return adapter.run(instance, onnx_path, art.payload["coefs"],
                       art.payload["intercepts"], warmups=0, repeats=1,
                       solver_name=SOLVER, **kw)


def test_instances_are_aligned_to_the_lgn_reference(setup):
    iset, _, _ = setup
    assert iset.aligned, "no LGN reference found; per-point comparison unavailable"
    ref = iset.lgn_reference
    assert ref is not None and ref.norm == "L1"
    chosen = {i.sample_index for i in iset.instances}
    assert chosen <= set(ref.test_indices), "attacked a point the LGN did not"
    # The skipped ones are exactly those this ReLU model misclassifies.
    assert chosen.isdisjoint(iset.skipped_incorrect)
    assert len(chosen) + len(iset.skipped_incorrect) == len(ref.test_indices)


def test_solves_and_validates(setup):
    iset, _, _ = setup
    for inst in iset.instances[:3]:
        r = _run(setup, inst)
        assert r.status == "optimal", r.validation_error
        assert r.result_kind == "exact"
        assert r.input_domain == "discrete"
        assert r.validated, r.validation_error
        assert r.objective is not None
        # The authoritative objective is OUR recomputation, and it must agree
        # with the solver's own to the configured tolerance.
        assert r.objective == pytest.approx(r.objective_self_reported, abs=1e-6)


def test_witness_is_a_valid_encoded_input_that_actually_flips(setup):
    iset, art, _ = setup
    for inst in iset.instances[:3]:
        r = _run(setup, inst)
        w = np.asarray(r.witness_encoded)
        specs = list(inst.feature_schema)
        assert is_valid(w, specs), "witness is not a valid thermometer/one-hot code"

        logit = float(forward_scalar_logit(art.payload["coefs"],
                                           art.payload["intercepts"], w[None, :])[0])
        assert int(predicted_class_from_logit(np.array([logit]))[0]) != inst.pred_class
        # And it satisfies the constraint actually solved, not merely the
        # naive `logit > 0` -- a witness inside the epsilon band is not a
        # certified flip.
        if inst.pred_class == 0:
            assert logit >= inst.tie_delta - 1e-12
        else:
            assert logit <= 1e-12

        assert r.objective == pytest.approx(
            distance(inst.x0_decoded, r.witness_decoded, specs, inst.norm,
                     inst.categorical_mismatch_cost), abs=1e-9)


def test_objective_lands_on_the_achievable_grid(setup):
    """An off-grid optimum would mean the domain constraints admit a point the
    encoding cannot represent -- the encoding would be wrong even though every
    number looked plausible."""
    iset, _, _ = setup
    for inst in iset.instances[:3]:
        r = _run(setup, inst)
        specs = list(inst.feature_schema)
        L = tick_denominator(specs, inst.categorical_mismatch_cost)
        ticks = r.objective * L
        assert abs(ticks - round(ticks)) < 1e-9, (
            f"r*={r.objective} is not an integer number of 1/{L} ticks")


def test_relaxing_integrality_cannot_increase_the_objective(setup):
    """Monotonicity. The relaxed feasible set is a superset of the discrete
    one, so its optimum is a lower bound. A larger relaxed value proves the
    encoding wrong."""
    iset, art, onnx_path = setup
    import json
    import tempfile
    from pathlib import Path
    for inst in iset.instances[:3]:
        discrete = _run(setup, inst)
        job = adapter.build_job(inst, onnx_path, adapter.DEFAULT_FORMULATION,
                                relax_inputs=True)
        job["solver"]["name"] = SOLVER
        with tempfile.TemporaryDirectory() as td:
            raw, _, _ = adapter._run_subprocess(job, Path(td))
        assert raw["status"] == "optimal", raw
        relaxed = raw["objective_self_reported"]
        assert relaxed <= discrete.objective + 1e-6, (
            f"relaxed objective {relaxed} exceeds the discrete {discrete.objective}")
        # And the relaxation really did drop the input integrality.
        assert raw["model_stats"]["n_binary_vars"] < discrete.model_stats.n_binary_vars


def test_binary_count_is_input_bits_plus_relu_neurons(setup):
    """A structural check on the encoding: OMLT introduces one binary per
    ReLU neuron, and we add one per input bit."""
    iset, art, _ = setup
    r = _run(setup, iset.instances[0])
    n_relu = sum(art.meta["hidden_layer_sizes"])
    assert r.model_stats.n_binary_vars == art.meta["in_dim"] + n_relu


def test_an_already_misclassified_point_has_distance_zero(setup):
    """Edge case. Building an instance whose pred_class is the WRONG class
    means x0 itself already satisfies the flip condition, so r* must be 0."""
    import dataclasses
    iset, art, _ = setup
    inst = iset.instances[0]
    flipped = dataclasses.replace(inst, pred_class=1 - inst.pred_class)
    r = _run(setup, flipped)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(0.0, abs=1e-9)
    assert list(r.witness_encoded) == list(inst.x0_encoded)


def test_removing_the_flip_row_collapses_the_objective(setup):
    """Confirms the misclassification row is what makes the problem non-trivial
    -- i.e. that it is actually binding, not decorative."""
    import tempfile
    from pathlib import Path
    iset, _, onnx_path = setup
    inst = iset.instances[0]
    job = adapter.build_job(inst, onnx_path, adapter.DEFAULT_FORMULATION)
    job["solver"]["name"] = SOLVER
    # An unreachable-in-the-wrong-direction rhs: satisfied by x0 itself.
    job["flip_constraint"] = {"sense": "<=", "rhs": 1e12, "target_class": 0,
                              "strict_direction": False}
    with tempfile.TemporaryDirectory() as td:
        raw, _, _ = adapter._run_subprocess(job, Path(td))
    assert raw["status"] == "optimal"
    assert raw["objective_self_reported"] == pytest.approx(0.0, abs=1e-9)


def test_stale_export_is_refused(setup):
    """A derived export must never be usable against a different artifact."""
    import tempfile
    from pathlib import Path
    iset, _, onnx_path = setup
    job = adapter.build_job(iset.instances[0], onnx_path, adapter.DEFAULT_FORMULATION)
    job["solver"]["name"] = SOLVER
    job["model_id"] = "not-the-right-model-id"
    with tempfile.TemporaryDirectory() as td:
        raw, _, _ = adapter._run_subprocess(job, Path(td))
    assert raw["status"] == "error"
    assert "stale export" in raw["error"]


def test_linf_is_supported_and_never_exceeds_l1(setup):
    """Same point, both norms: max <= sum, always."""
    iset, art, onnx_path = setup
    linf_set = instances.build(DATASET, ARCH, "Linf", seed=SEED, n_samples=100,
                               align_to_lgn=False)
    by_index = {i.sample_index: i for i in linf_set.instances}
    for inst in iset.instances[:2]:
        if inst.sample_index not in by_index:
            continue
        l1 = _run(setup, inst)
        linf = _run(setup, by_index[inst.sample_index])
        assert linf.status == "optimal" and linf.validated, linf.validation_error
        assert linf.objective <= l1.objective + 1e-9
        # And the Linf optimum is on that norm's own achievable grid.
        levels = reachable_levels_linf(inst.x0_decoded, list(inst.feature_schema),
                                       inst.categorical_mismatch_cost)
        assert np.min(np.abs(levels - linf.objective)) < 1e-9


def test_result_serialises_round_trip(setup):
    from common.schema import Result
    iset, _, _ = setup
    r = _run(setup, iset.instances[0])
    assert Result.from_json(r.to_json()).to_dict() == r.to_dict()
