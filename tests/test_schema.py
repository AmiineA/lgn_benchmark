"""
The homogeneity contract itself: Instance/Result must survive a JSON round
trip unchanged, and must refuse unknown fields rather than silently dropping
them (schema drift between a backend written today and a runner changed
tomorrow is exactly how a benchmark becomes wrong-but-plausible).
"""

import json

import numpy as np
import pytest

from common.encoding import discretization_id, encode, layout
from common.schema import Instance, ModelStats, Result, SolverStats, Timings


def _instance(dataset="diabetes", seed=0, encoding_size=10):
    specs = layout(dataset, seed, encoding_size)
    levels = [0] * len(specs)
    return Instance(
        dataset_name=dataset, split_seed=seed, encoding_size=encoding_size,
        discretization_id=discretization_id(dataset, seed, encoding_size),
        model_id="deadbeef", sample_index=3,
        x0_encoded=[int(b) for b in encode(levels, specs)],
        x0_decoded=levels, true_class=1, pred_class=1, n_classes=2,
        feature_schema=specs, norm="L1", categorical_mismatch_cost=0.5,
        tie_delta=0.0, tie_delta_rel=1e-6, logit_scale=2.5,
        output_convention="single_logit", time_limit_s=600.0,
    )


def test_instance_roundtrips():
    inst = _instance()
    again = Instance.from_json(inst.to_json())
    assert again == inst
    assert again.instance_id == inst.instance_id
    assert again.feature_schema[0].__class__ is inst.feature_schema[0].__class__


def test_instance_id_is_sensitive_to_every_field_that_matters():
    base = _instance()
    import dataclasses
    for field, value in [("norm", "Linf"), ("sample_index", 4),
                         ("tie_delta", 1e-6), ("categorical_mismatch_cost", 1.0),
                         ("model_id", "cafe"), ("split_seed", 1)]:
        assert dataclasses.replace(base, **{field: value}).instance_id != base.instance_id


def test_instance_rejects_unknown_fields():
    d = _instance().to_dict()
    d["plausibility_constraints"] = True
    with pytest.raises(ValueError, match="unknown Instance fields"):
        Instance.from_dict(d)


def test_result_roundtrips_with_nested_records():
    r = Result(
        instance_id="abc", backend="omlt", backend_version="1.2.2",
        commit_hash=None, result_kind="exact", status="optimal",
        input_domain="discrete", objective=0.25, objective_self_reported=0.25,
        norm="L1", formulation="relu_bigm",
        timings=Timings(t_adapt=0.1, t_build=0.2, t_solve=1.0, t_postprocess=0.05,
                        t_wall_total=1.4, t_build_self_reported=0.19),
        model_stats=ModelStats(n_binary_vars=65, n_constraints=485,
                               stats_stage="pre_presolve"),
        solver_stats=SolverStats(n_nodes=29, n_simplex_iterations=480, n_solver_calls=1),
        validated=True, caveats=["matched_mipverify_mode"],
    )
    again = Result.from_json(r.to_json())
    assert again.to_dict() == r.to_dict()
    assert again.timings.t_solve == 1.0
    assert again.model_stats.stats_stage == "pre_presolve"
    assert again.solver_stats.n_solver_calls == 1


def test_result_keeps_the_backends_own_number_separate():
    """`objective` is always OUR recomputation; the backend's own number never
    overwrites it. The schema must carry both."""
    r = Result(instance_id="x", backend="mace", backend_version="01e6a40",
               commit_hash="01e6a40", result_kind="exact", status="optimal",
               input_domain="discrete", objective=0.5,
               objective_self_reported=0.0625)
    assert r.objective != r.objective_self_reported
    assert "objective_self_reported" in json.loads(r.to_json())


def test_result_rejects_unknown_fields():
    d = Result(instance_id="x", backend="b", backend_version="v", commit_hash=None,
               result_kind="exact", status="optimal", input_domain="discrete",
               objective=1.0).to_dict()
    d["r_star"] = 1.0
    with pytest.raises(ValueError, match="unknown Result fields"):
        Result.from_dict(d)


def test_instance_json_is_stable_across_writes(tmp_path):
    inst = _instance()
    p = tmp_path / "inst.json"
    inst.save(p)
    assert Instance.load(p) == inst
    first = p.read_text()
    inst.save(p)
    assert p.read_text() == first, "serialisation must be byte-stable for hashing"
