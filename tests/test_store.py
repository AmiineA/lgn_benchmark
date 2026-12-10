"""
The one-file-per-study layout.

The risk this file guards is HOISTING. `save_cell` writes the Instance fields
that are constant across a cell once, under `instance_common`, and only the
per-point fields per point. If that split were ever wrong -- a field that
actually varies treated as constant -- every Instance rebuilt from the file
would be subtly wrong while still looking entirely plausible, which is the
failure mode this whole harness is built to prevent.

So the round trip is asserted through `instance_id`, a hash over the WHOLE
Instance: a hoisting bug cannot survive it.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import store                                    # noqa: E402
from common.encoding import layout                          # noqa: E402
from common.schema import Instance, Result, Timings         # noqa: E402


def _instance(sample_index: int, model_id: str = "m0", **kw) -> Instance:
    specs = layout("diabetes", 0, 10)
    base = dict(
        dataset_name="diabetes", split_seed=0, encoding_size=10,
        discretization_id="d0", model_id=model_id,
        sample_index=sample_index,
        x0_encoded=[0] * specs[-1].stop, x0_decoded=[0] * len(specs),
        true_class=0, pred_class=0, n_classes=2,
        feature_schema=specs, norm="L1", categorical_mismatch_cost=0.5,
        tie_delta=1e-6, tie_delta_rel=1e-6, logit_scale=1.0,
        output_convention="single_logit", time_limit_s=600.0,
    )
    base.update(kw)
    return Instance(**base)


def _result(inst: Instance, objective: float = 0.5) -> Result:
    return Result(
        instance_id=inst.instance_id, backend="omlt", backend_version="v",
        commit_hash=None, result_kind="exact", status="optimal",
        input_domain="discrete", objective=objective, norm="L1",
        timings=Timings(t_solve=0.01), validated=True)


def _cell(tmp_path, n=3, **meta):
    insts = [_instance(i) for i in range(n)]
    results = [_result(i, objective=0.1 * (k + 1)) for k, i in enumerate(insts)]
    path = store.cell_path(tmp_path, "diabetes", 0, "omlt", "L1", "4")
    base = dict(dataset="diabetes", seed=0, backend="omlt", norm="L1", arch="4")
    base.update(meta)
    store.save_cell(path, base, results, insts)
    return path, insts, results


# ---------------------------------------------------------------------------
# round trip
# ---------------------------------------------------------------------------

def test_one_file_per_study(tmp_path):
    path, _, _ = _cell(tmp_path)
    assert path.name == "4.json"
    assert path.parent.as_posix().endswith("diabetes/seed0/omlt/L1")
    # One file for the whole study, not one per point.
    assert len(list(path.parent.glob("*.json"))) == 1


def test_round_trip_reconstructs_instances_exactly(tmp_path):
    path, insts, results = _cell(tmp_path, n=4)
    cell = store.load_cell(path)

    assert len(cell.results) == len(results)
    assert set(cell.instances) == {i.instance_id for i in insts}
    for original in insts:
        rebuilt = cell.instances[original.instance_id]
        # Not just the id: the whole dict, so a field dropped from BOTH the
        # hoist and the hash could not hide here either.
        assert rebuilt.to_dict() == original.to_dict()


def test_results_survive_the_round_trip(tmp_path):
    path, _, results = _cell(tmp_path, n=3)
    cell = store.load_cell(path)
    assert [r.objective for r in cell.results] == [r.objective for r in results]
    assert [r.timings.t_solve for r in cell.results] == [r.timings.t_solve for r in results]


def test_metadata_survives(tmp_path):
    path, _, _ = _cell(tmp_path, test_accuracy=0.81, aligned_to_lgn=True)
    cell = store.load_cell(path)
    assert cell.meta["test_accuracy"] == 0.81
    assert cell.meta["aligned_to_lgn"] is True
    assert cell.meta["n_instances"] == 3


# ---------------------------------------------------------------------------
# the hoisting contract
# ---------------------------------------------------------------------------

def test_refuses_to_hoist_a_field_that_actually_varies(tmp_path):
    """Two different models in one file would make `instance_common` a lie."""
    a, b = _instance(0, model_id="m0"), _instance(1, model_id="OTHER")
    path = store.cell_path(tmp_path, "diabetes", 0, "omlt", "L1", "4")
    with pytest.raises(ValueError, match="model_id differs within one cell"):
        store.save_cell(path, {"dataset": "diabetes", "seed": 0, "backend": "omlt",
                               "norm": "L1", "arch": "4"},
                        [_result(a), _result(b)], [a, b])


def test_a_corrupted_hoist_is_caught_on_read(tmp_path):
    """The instance_id check must FIRE, not just exist -- otherwise every test
    above would pass on a reader that ignored it."""
    path, _, _ = _cell(tmp_path)
    record = json.loads(path.read_text())
    record["instance_common"]["logit_scale"] = 99.0      # silently wrong
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="do not reconstruct the original Instance"):
        store.load_cell(path)


def test_mismatched_results_and_instances_are_refused(tmp_path):
    inst = _instance(0)
    path = store.cell_path(tmp_path, "diabetes", 0, "omlt", "L1", "4")
    with pytest.raises(ValueError, match="cannot be paired back"):
        store.save_cell(path, {}, [_result(inst), _result(inst)], [inst])


# ---------------------------------------------------------------------------
# paths and discovery
# ---------------------------------------------------------------------------

def test_lgn_k_gets_its_own_study_file(tmp_path):
    """Runs aligned to different LGN checkpoints attacked different rows and
    must not overwrite each other."""
    default = store.cell_path(tmp_path, "adult", 0, "omlt", "L1", "4")
    aligned = store.cell_path(tmp_path, "adult", 0, "omlt", "L1", "4", lgn_k=116)
    assert default != aligned
    assert aligned.parent.parent.name == "omlt_k116"


def test_iter_cells_finds_the_new_layout(tmp_path):
    _cell(tmp_path)
    found = list(store.iter_cells(tmp_path))
    assert len(found) == 1
    assert found[0].key == ("diabetes", "4", "L1", "omlt")


def test_iter_cells_still_reads_a_legacy_directory(tmp_path):
    """An interrupted campaign must never be stranded by the layout change."""
    d = tmp_path / "diabetes" / "seed0" / "4" / "L1" / "omlt"
    d.mkdir(parents=True)
    inst = _instance(7)
    _result(inst).save(d / "sample00007.json")
    inst.save(d / "sample00007.instance.json")
    (d / "summary.json").write_text(json.dumps(
        {"dataset": "diabetes", "arch": "4", "norm": "L1", "backend": "omlt",
         "seed": 0, "model_id": "m0"}))

    found = list(store.iter_cells(tmp_path))
    assert len(found) == 1
    assert len(found[0].results) == 1
    assert found[0].instances[inst.instance_id].sample_index == 7


def test_new_layout_wins_over_a_legacy_duplicate(tmp_path):
    """Mid-migration both may exist; the migrated file is authoritative and the
    stale directory must not double-count."""
    _cell(tmp_path, n=3)
    d = tmp_path / "diabetes" / "seed0" / "4" / "L1" / "omlt"
    d.mkdir(parents=True)
    inst = _instance(99)
    _result(inst).save(d / "sample00099.json")
    inst.save(d / "sample00099.instance.json")
    (d / "summary.json").write_text(json.dumps(
        {"dataset": "diabetes", "arch": "4", "norm": "L1", "backend": "omlt",
         "seed": 0}))

    found = list(store.iter_cells(tmp_path))
    assert len(found) == 1
    assert len(found[0].results) == 3          # the migrated file, not the dir
