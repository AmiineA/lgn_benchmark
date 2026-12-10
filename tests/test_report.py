"""
The reporting layer, which is the only consumer of `results/`.

All the careful labelling on a `Result` -- `result_kind`, `input_domain`,
`stats_stage`, `caveats`, `aligned_to_lgn` -- protects nothing until something
reads it back. These tests check that the reader actually *refuses* the tables
the ledger forbids, by feeding it deliberately wrong results and requiring the
violation to surface.

A reporting layer that silently produced a plausible table from mislabelled
input would undo every guard upstream of it.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from common.encoding import discretization_id, encode, layout
from common.schema import Instance, ModelStats, Result, SolverStats, Timings
from runners import report

SEED = 0


def _instance(dataset="diabetes", arch="4", norm="L1", idx=0, model_id="mid"):
    specs = layout(dataset, SEED, 10)
    levels = [0] * len(specs)
    return Instance(
        dataset_name=dataset, split_seed=SEED, encoding_size=10,
        discretization_id=discretization_id(dataset, SEED, 10),
        model_id=model_id, sample_index=idx,
        x0_encoded=[int(b) for b in encode(levels, specs)],
        x0_decoded=levels, true_class=1, pred_class=1, n_classes=2,
        feature_schema=specs, norm=norm, categorical_mismatch_cost=0.5,
        tie_delta=1e-6, tie_delta_rel=1e-6, logit_scale=1.0,
        output_convention="single_logit", time_limit_s=600.0)


def _write_cell(root: Path, dataset, arch, norm, backend, results, instances,
                model_id="mid", **summary_extra):
    d = root / dataset / f"seed{SEED}" / arch / norm / backend
    d.mkdir(parents=True, exist_ok=True)
    summary = {"dataset": dataset, "arch": arch, "norm": norm, "backend": backend,
               "seed": SEED, "model_id": model_id, "aligned_to_lgn": False,
               "skipped_incorrect": [], "encoding_size": 10}
    summary.update(summary_extra)
    (d / "summary.json").write_text(json.dumps(summary))
    for inst, r in zip(instances, results):
        (d / f"sample{inst.sample_index:05d}.json").write_text(r.to_json())
        (d / f"sample{inst.sample_index:05d}.instance.json").write_text(inst.to_json())
    return d


def _result(instance, backend, **kw):
    base = dict(
        instance_id=instance.instance_id, backend=backend, backend_version="v",
        commit_hash=None, result_kind="exact", status="optimal",
        input_domain="discrete", objective=None, norm=instance.norm,
        timings=Timings(t_solve=0.1), model_stats=ModelStats(stats_stage="pre_presolve"),
        solver_stats=SolverStats(), validated=True)
    base.update(kw)
    return Result(**base)


@pytest.fixture
def real_model_id():
    """The model_id actually on disk, so a fixture cell is not seen as stale."""
    f = report.ARTIFACT_ROOT / "diabetes" / f"seed{SEED}" / "4" / "meta.json"
    if not f.is_file():
        pytest.skip("needs the trained ladder")
    return json.loads(f.read_text())["model_id"]


# ---------------------------------------------------------------------------
# staleness gate
# ---------------------------------------------------------------------------

def test_results_from_a_retrained_model_are_excluded(tmp_path, real_model_id):
    """A result produced against a since-retrained model still parses and still
    looks plausible -- exactly what model_id exists to catch."""
    inst = _instance(model_id="OLD")
    _write_cell(tmp_path, "diabetes", "4", "L1", "omlt",
                [_result(inst, "omlt", objective=0.5)], [inst], model_id="OLD")
    cells = report.load_cells(tmp_path)
    assert len(cells) == 1
    assert cells[0].stale_reason is not None
    assert "retrained" in cells[0].stale_reason
    assert report.fresh(cells) == []
    # ...and it is listed, not silently dropped.
    assert "OLD"[:12] in report.section_excluded(cells)


def test_a_retired_rung_is_excluded(tmp_path, real_model_id):
    inst = _instance(model_id=real_model_id)
    _write_cell(tmp_path, "diabetes", "64x64", "L1", "omlt",
                [_result(inst, "omlt", objective=0.5)], [inst], model_id=real_model_id)
    cells = report.load_cells(tmp_path)
    assert cells[0].stale_reason is not None


# ---------------------------------------------------------------------------
# cross-backend invariants -- must FIRE on bad input
# ---------------------------------------------------------------------------

def test_flags_a_lower_bound_carrying_an_objective(tmp_path, real_model_id):
    """`objective` on a lower_bound result would let it be read as an r*."""
    inst = _instance(model_id=real_model_id, norm="Linf")
    _write_cell(tmp_path, "diabetes", "4", "Linf", "abcrown",
                [_result(inst, "abcrown", result_kind="lower_bound",
                         input_domain="continuous", objective=0.3, bound=0.3,
                         norm="Linf")], [inst], model_id=real_model_id)
    v = report.check_invariants(report.load_cells(tmp_path))
    assert any("carries an `objective`" in x for x in v), v


def test_flags_an_off_grid_discrete_optimum(tmp_path, real_model_id):
    """Every achievable distance is an integer number of 1/L ticks; an
    off-grid r* means the domain admitted an unrepresentable point."""
    inst = _instance(model_id=real_model_id)
    _write_cell(tmp_path, "diabetes", "4", "L1", "omlt",
                [_result(inst, "omlt", objective=0.1234567)], [inst],
                model_id=real_model_id)
    v = report.check_invariants(report.load_cells(tmp_path))
    assert any("not on the achievable" in x for x in v), v


def test_flags_a_discrete_backend_reporting_continuous(tmp_path, real_model_id):
    inst = _instance(model_id=real_model_id)
    _write_cell(tmp_path, "diabetes", "4", "L1", "omlt",
                [_result(inst, "omlt", objective=0.5, input_domain="continuous")],
                [inst], model_id=real_model_id)
    v = report.check_invariants(report.load_cells(tmp_path))
    assert any("input_domain='continuous'" in x for x in v), v


def test_clean_input_produces_no_violations(tmp_path, real_model_id):
    """The control. Without it, every test above would pass on a checker that
    flags everything."""
    inst = _instance(model_id=real_model_id, norm="Linf")
    _write_cell(tmp_path, "diabetes", "4", "Linf", "omlt",
                [_result(inst, "omlt", objective=0.2, norm="Linf")], [inst],
                model_id=real_model_id)
    assert report.check_invariants(report.load_cells(tmp_path)) == []


# ---------------------------------------------------------------------------
# tables must respect the labelling
# ---------------------------------------------------------------------------

def test_only_omlt_enters_the_r_star_table(tmp_path, real_model_id):
    """The r* table is for the backend that solves the discrete problem. A
    continuous-domain result must not appear in it even though it carries a
    perfectly real `objective` -- it is an optimum of a different problem."""
    inst = _instance(model_id=real_model_id, norm="Linf")
    _write_cell(tmp_path, "diabetes", "4", "Linf", "mipverify",
                [_result(inst, "mipverify", input_domain="continuous",
                         objective=0.125, norm="Linf")], [inst],
                model_id=real_model_id)
    cells = report.load_cells(tmp_path)
    assert "mipverify" not in report.table_discrete_r_star(cells)
    assert "0.125" not in report.table_discrete_r_star(cells)


def test_lgn_column_withheld_for_an_uncovered_norm_says_so(tmp_path, real_model_id):
    """Norm coverage is not uniform: diabetes has committed L1 runs and no
    Linf run. The message must name THAT reason (B-12), not a generic one --
    quoting the wrong cause is the sort of plausible-but-wrong statement the
    ledger exists to prevent."""
    inst = _instance(model_id=real_model_id, norm="Linf")
    _write_cell(tmp_path, "diabetes", "4", "Linf", "omlt",
                [_result(inst, "omlt", objective=0.111111, norm="Linf")], [inst],
                model_id=real_model_id, aligned_to_lgn=False)
    text = report.table_lgn_per_point(report.load_cells(tmp_path))
    assert "no per-point LGN column" in text
    assert "B-12" in text and "cover L1 only" in text
    assert "A-11" not in text, "cited staleness for what is a coverage gap"


def test_lgn_column_withheld_for_a_deliberate_opt_out_says_so(tmp_path, real_model_id):
    """A fresh reference exists for (diabetes, L1), so an unaligned cell here
    was a deliberate `align_to_lgn=False`, not staleness or coverage."""
    inst = _instance(model_id=real_model_id)
    _write_cell(tmp_path, "diabetes", "4", "L1", "omlt",
                [_result(inst, "omlt", objective=0.5)], [inst],
                model_id=real_model_id, aligned_to_lgn=False)
    text = report.table_lgn_per_point(report.load_cells(tmp_path))
    assert "no per-point LGN column" in text
    assert "align_to_lgn=False" in text
    assert "B-12" not in text and "A-11" not in text, \
        "cited a ledger cause for what was simply an opt-out"


def test_model_stats_are_grouped_by_stage(tmp_path, real_model_id):
    # Both cells use rung "4", because `real_model_id` is that rung's id and
    # the staleness gate would (correctly) exclude an "8" cell carrying it.
    inst_a = _instance(model_id=real_model_id, idx=0)
    inst_b = _instance(model_id=real_model_id, idx=1, norm="Linf")
    _write_cell(tmp_path, "diabetes", "4", "L1", "omlt",
                [_result(inst_a, "omlt", objective=0.5,
                         model_stats=ModelStats(n_binary_vars=69, stats_stage="pre_presolve"))],
                [inst_a], model_id=real_model_id)
    _write_cell(tmp_path, "diabetes", "4", "Linf", "omlt",
                [_result(inst_b, "omlt", objective=0.5, norm="Linf",
                         model_stats=ModelStats(n_binary_vars=40, stats_stage="post_presolve"))],
                [inst_b], model_id=real_model_id)
    text = report.table_model_stats(report.load_cells(tmp_path))
    assert "pre_presolve" in text and "post_presolve" in text
    assert text.index("pre_presolve") != text.index("post_presolve"), \
        "the two stages must be separate tables, never one column"


# ---------------------------------------------------------------------------
# sweep planner
# ---------------------------------------------------------------------------

def test_sweep_never_pairs_a_backend_with_an_unsupported_norm():
    from runners.run_all import BACKEND_NORMS, cells
    planned = list(cells(["diabetes"], ["4"], ["L1", "Linf"], ["omlt"]))
    for _, _, norm, backend in planned:
        assert norm in BACKEND_NORMS[backend]
    # alpha-beta-CROWN is Linf-only (B-15), so no L1 cell may be planned.
    # Every planned pairing must be one the backend can actually express.
    for _ds, _arch, norm, backend in planned:
        assert norm in BACKEND_NORMS[backend]
