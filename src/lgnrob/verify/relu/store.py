"""
How a run's results are stored: ONE file per study, not one per instance.

    results/<dataset>/seed<seed>/<backend>/<norm>/<arch>.json

A study is one (dataset, seed, backend, norm, arch) cell -- e.g. OMLT solving
adult at L1 on the 4-unit rung -- and its file holds every attacked point.

WHY THIS SHAPE. The earlier layout wrote three files per attacked point
(`sample00012.json`, `sample00012.instance.json`, plus a shared `summary.json`)
under a directory per cell. At 100 points x 20 cells that is ~4000 files to say
what 20 files can say, and it made the natural unit of work -- "the L1 OMLT run
on adult/4" -- something you had to reassemble by globbing rather than open.
It also has no counterpart on the LGN side: `lgn_benchmark` already stores one
JSON per (checkpoint, objective, seed) with a `per_sample` list inside, so the
two halves of the benchmark now store results the same way and the same
tooling reads both.

WHAT IS HOISTED, and why it is safe. Every `Instance` in a cell shares its
dataset, seed, encoding, discretization_id, model_id, feature_schema, norm,
tie-break and time limit -- by construction, since a cell IS one model at one
norm. Only the point itself differs. So the shared fields are written once
under `instance_common` and the per-point fields under `per_instance`, and
`load_cell` reconstructs byte-identical `Instance` objects from the two. The
reconstruction is checked by `instance_id`: it is a hash over the whole
Instance, so a hoisting bug cannot survive a round trip unnoticed.

Both layouts are readable. `iter_cells` finds new-format files and old-format
directories alike, so an interrupted campaign is never stranded, and
`migrate_legacy_dir` converts one into the other.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from common.encoding import FeatureSpec
from common.schema import Instance, Result

SCHEMA_VERSION = 2

# Instance fields that are identical for every point in a cell, hoisted out of
# the per-point records. Anything not listed here varies per point and stays.
_COMMON_FIELDS = (
    "dataset_name", "split_seed", "encoding_size", "discretization_id",
    "model_id", "n_classes", "norm", "categorical_mismatch_cost",
    "tie_delta", "tie_delta_rel", "logit_scale", "output_convention",
    "time_limit_s", "schema_version",
)
_PER_POINT_FIELDS = ("sample_index", "x0_encoded", "x0_decoded",
                     "true_class", "pred_class")


@dataclass
class Cell:
    """One study: every attacked point for one (dataset, seed, backend, norm,
    arch), plus the run-level metadata that used to live in `summary.json`."""

    dataset: str
    seed: int
    backend: str
    norm: str
    arch: str
    meta: dict = field(default_factory=dict)
    results: list[Result] = field(default_factory=list)
    instances: dict[str, Instance] = field(default_factory=dict)
    path: Path | None = None

    @property
    def key(self) -> tuple:
        return (self.dataset, self.arch, self.norm, self.backend)


def cell_path(root: Path, dataset: str, seed: int, backend: str, norm: str,
              arch: str, lgn_k: int | None = None) -> Path:
    """Where a study's file lives.

    `lgn_k` becomes part of the BACKEND directory, not the filename: a run
    replaying a specific LGN checkpoint's point list attacked different rows
    and is a different study, so it must not collide with the default-aligned
    one.
    """
    leaf = backend if lgn_k is None else f"{backend}_k{lgn_k}"
    return root / dataset / f"seed{seed}" / leaf / norm / f"{arch}.json"


def save_cell(path: Path, meta: dict, results: list[Result],
              instances: list[Instance]) -> Path:
    """Write one study. `instances` must be parallel to `results`."""
    if len(results) != len(instances):
        raise ValueError(
            f"{len(results)} results but {len(instances)} instances; a result "
            f"without its instance cannot be paired back to a test row")

    common, schema = {}, None
    per_instance = []
    for inst, res in zip(instances, results):
        d = inst.to_dict()
        if schema is None:
            schema = d["feature_schema"]
            common = {k: d[k] for k in _COMMON_FIELDS}
        else:
            # Hoisting is only valid if these really are constant. Checking is
            # cheap and a violation would silently corrupt every reconstructed
            # Instance in the file.
            for k in _COMMON_FIELDS:
                if d[k] != common[k]:
                    raise ValueError(
                        f"{k} differs within one cell ({d[k]!r} vs {common[k]!r}); "
                        f"this layout assumes one model at one norm per file")
        per_instance.append({
            **{k: d[k] for k in _PER_POINT_FIELDS},
            "instance_id": inst.instance_id,
            "result": res.to_dict(),
        })

    record = {
        "schema_version": SCHEMA_VERSION,
        **meta,
        "n_instances": len(results),
        "n_validated": sum(1 for r in results if r.validated),
        "n_failed": sum(1 for r in results if r.status == "error"),
        "feature_schema": schema,
        "instance_common": common,
        "per_instance": per_instance,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, sort_keys=False, default=_default))
    return path


def _default(o):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_cell(path: Path) -> Cell:
    """Read one study, reconstructing every Instance exactly."""
    record = json.loads(Path(path).read_text())
    common = record["instance_common"]
    schema = [FeatureSpec(**s) for s in record["feature_schema"]]

    results, instances = [], {}
    for entry in record["per_instance"]:
        inst = Instance(
            **{k: common[k] for k in _COMMON_FIELDS},
            **{k: entry[k] for k in _PER_POINT_FIELDS},
            feature_schema=schema,
        )
        # The id is a hash over the whole Instance, so this catches any
        # hoist/rehydrate mismatch rather than letting it through.
        if entry.get("instance_id") and inst.instance_id != entry["instance_id"]:
            raise ValueError(
                f"{path}: rebuilt instance for sample {entry['sample_index']} "
                f"hashes to {inst.instance_id[:12]}, file says "
                f"{entry['instance_id'][:12]} -- the stored fields do not "
                f"reconstruct the original Instance")
        instances[inst.instance_id] = inst
        results.append(Result.from_dict(entry["result"]))

    meta = {k: v for k, v in record.items()
            if k not in ("feature_schema", "instance_common", "per_instance",
                         "schema_version")}
    return Cell(dataset=record["dataset"], seed=int(record["seed"]),
                backend=record["backend"], norm=record["norm"],
                arch=record["arch"], meta=meta, results=results,
                instances=instances, path=Path(path))


# ---------------------------------------------------------------------------
# discovery, across both layouts
# ---------------------------------------------------------------------------

def iter_cells(root: Path) -> Iterator[Cell]:
    """Every study under `root`, new layout first then any legacy directory
    that has not been migrated. A campaign interrupted mid-migration is still
    fully readable."""
    seen: set[tuple] = set()
    for path in sorted(Path(root).glob("*/seed*/*/*/*.json")):
        if path.name == "summary.json":
            continue
        try:
            cell = load_cell(path)
        except (KeyError, ValueError, json.JSONDecodeError):
            continue
        seen.add(cell.key + (cell.seed,))
        yield cell

    for summary in sorted(Path(root).glob("*/seed*/*/*/*/summary.json")):
        cell = _load_legacy_dir(summary.parent)
        if cell is not None and cell.key + (cell.seed,) not in seen:
            yield cell


def _load_legacy_dir(d: Path) -> Cell | None:
    """The old one-file-per-instance layout:
    `<dataset>/seed<seed>/<arch>/<norm>/<backend>/sample*.json`."""
    import re
    summary_path = d / "summary.json"
    if not summary_path.is_file():
        return None
    backend = re.sub(r"_k\d+$", "", d.name)
    norm, arch = d.parent.name, d.parent.parent.name
    try:
        seed = int(d.parent.parent.parent.name.removeprefix("seed"))
    except ValueError:
        return None
    dataset = d.parent.parent.parent.parent.name

    meta = json.loads(summary_path.read_text())
    results, instances = [], {}
    for f in sorted(d.glob("sample*.json")):
        if f.name.endswith(".instance.json"):
            continue
        results.append(Result.load(f))
        inst_f = f.with_suffix("").with_suffix(".instance.json")
        if inst_f.is_file():
            inst = Instance.load(inst_f)
            instances[inst.instance_id] = inst
    meta.setdefault("dataset", dataset)
    meta.setdefault("backend", backend)
    meta.setdefault("norm", norm)
    meta.setdefault("arch", arch)
    meta.setdefault("seed", seed)
    return Cell(dataset, seed, backend, norm, arch, meta, results, instances, d)


def migrate_legacy_dir(d: Path, root: Path) -> Path | None:
    """Convert one legacy cell directory into a single study file."""
    cell = _load_legacy_dir(d)
    if cell is None or not cell.results:
        return None
    ordered = []
    for r in cell.results:
        inst = cell.instances.get(r.instance_id)
        if inst is None:
            return None            # cannot pair -- refuse rather than guess
        ordered.append(inst)
    lgn_k = cell.meta.get("lgn_k")
    out = cell_path(root, cell.dataset, cell.seed, cell.backend, cell.norm,
                    cell.arch, lgn_k)
    return save_cell(out, cell.meta, cell.results, ordered)
