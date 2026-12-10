"""
THE homogeneity contract: Instance and Result, as dataclasses with JSON
(de)serialisation. Every backend consumes an Instance JSON and emits a Result
JSON, and the runner never imports a backend's dependencies.

An Instance fully determines a query, identically for every backend and for
the LGN. If two backends are handed the same Instance and disagree on the
answer, exactly one of them has an adapter bug -- that is the property the
whole harness is built to have.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from common.encoding import FeatureSpec

ResultKind = Literal["exact", "lower_bound", "upper_bound"]
Status = Literal["optimal", "timeout", "infeasible", "unsupported", "error"]
InputDomain = Literal["discrete", "continuous"]
StatsStage = Literal["pre_presolve", "post_presolve", "mixed", "unknown"]
Norm = Literal["L1", "Linf"]

SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Instance
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Instance:
    # --- identity of the discrete problem -----------------------------------
    dataset_name: str
    split_seed: int
    encoding_size: int
    # sha256 over bucket edges + effective counts + block layout. Asserted
    # equal against every artifact this instance is run with; a mismatch is
    # fatal, never a warning.
    discretization_id: str
    # sha256 of the canonical model artifact the derived exports came from.
    model_id: str

    # --- the point ----------------------------------------------------------
    sample_index: int
    x0_encoded: list[int]
    x0_decoded: list[int]
    true_class: int
    pred_class: int
    n_classes: int

    # --- the query ----------------------------------------------------------
    feature_schema: list[FeatureSpec]
    norm: Norm
    categorical_mismatch_cost: float
    # The absolute epsilon standing in for the strict inequality, already
    # resolved from relu_epsilon_rel * logit_scale. Recorded absolutely so a
    # result can be interpreted without re-reading the model metadata.
    tie_delta: float
    tie_delta_rel: float
    logit_scale: float
    output_convention: Literal["single_logit", "two_logit"]

    time_limit_s: Optional[float] = None
    schema_version: int = SCHEMA_VERSION

    # ---- serialisation -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["feature_schema"] = [dataclasses.asdict(s) for s in self.feature_schema]
        return d

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=kwargs.pop("indent", 2), **kwargs)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Instance":
        d = dict(d)
        d["feature_schema"] = [FeatureSpec(**s) for s in d["feature_schema"]]
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown Instance fields {sorted(unknown)}; schema drift")
        return cls(**d)

    @classmethod
    def from_json(cls, text: str) -> "Instance":
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str | Path) -> "Instance":
        return cls.from_json(Path(path).read_text())

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())

    @property
    def instance_id(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class Timings:
    """Seconds, time.perf_counter. Reported separately, never summed into one
    opaque number, and never averaged across warm-up and measured runs."""

    t_adapt: float = 0.0          # our preprocessing
    t_build: float = 0.0          # encoding / model construction
    t_solve: float = 0.0          # the optimiser call
    t_postprocess: float = 0.0    # decode, revalidate, recompute distance
    t_wall_total: float = 0.0
    t_cpu_process: Optional[float] = None       # subprocess backends
    # What the tool itself claims, where it splits build/solve. Kept ALONGSIDE
    # our wall-clock rather than instead of it: the two use different
    # conventions and reconciling them silently would hide ledger entry B-7.
    t_build_self_reported: Optional[float] = None
    t_solve_self_reported: Optional[float] = None


@dataclass
class ModelStats:
    n_binary_vars: Optional[int] = None
    n_continuous_vars: Optional[int] = None
    n_constraints: Optional[int] = None
    n_nonzeros: Optional[int] = None
    # Pre- vs post-presolve is not comparable across backends. Ledger B-8.
    stats_stage: StatsStage = "unknown"


@dataclass
class SolverStats:
    n_nodes: Optional[int] = None
    n_simplex_iterations: Optional[int] = None
    n_sat_conflicts: Optional[int] = None
    n_sat_decisions: Optional[int] = None
    # Bisection wrappers (MACE, alpha-beta-CROWN) issue many solver calls per
    # instance; a single-shot MILP issues one. Reporting "solve time" without
    # this alongside would be misleading.
    n_solver_calls: Optional[int] = None
    root_relaxation_bound: Optional[float] = None
    root_simplex_iterations: Optional[int] = None
    # Gurobi's DETERMINISTIC work units. Unlike any wall clock this is
    # machine-independent and immune to the scheduling/timer noise WSL2 adds,
    # so it is the cost metric that can be compared across hosts and across
    # the LGN/ReLU sides without a "same machine" caveat.
    gurobi_work: Optional[float] = None


@dataclass
class Result:
    instance_id: str
    backend: str
    backend_version: str
    commit_hash: Optional[str]

    result_kind: ResultKind
    status: Status
    input_domain: InputDomain

    # ALWAYS recomputed from the witness with common/distance.py. The
    # backend's own number goes in objective_self_reported and is never
    # promoted. (While MIPVerify was in scope this rule had one declared
    # exception; with a single discrete-witness method it is unconditional.)
    objective: Optional[float]
    objective_self_reported: Optional[float] = None
    mip_gap: Optional[float] = None
    bound: Optional[float] = None

    witness_encoded: Optional[list[int]] = None
    witness_decoded: Optional[list[int]] = None
    flip_to_class: Optional[int] = None

    formulation: Optional[str] = None      # relu_bigm | full_space | partition | ...
    norm: Optional[Norm] = None

    timings: Timings = field(default_factory=Timings)
    repeats: int = 1
    warmups: int = 0
    timings_all: list[dict] = field(default_factory=list)   # every measured repeat
    timing_mad: Optional[dict] = None                       # median absolute deviation

    model_stats: ModelStats = field(default_factory=ModelStats)
    solver_stats: SolverStats = field(default_factory=SolverStats)

    validated: bool = False
    validation_error: Optional[str] = None

    env: dict = field(default_factory=dict)
    thread_pinning_ok: Optional[bool] = None
    gpu_clocks_locked: Optional[bool] = None
    # Free-form flags that must survive to the report, e.g. "cpu_fallback",
    # "epsilon_approximate", "matched_mipverify_mode", "patched_mace_objective".
    caveats: list[str] = field(default_factory=list)

    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Result":
        d = dict(d)
        d["timings"] = Timings(**d.get("timings", {}) or {})
        d["model_stats"] = ModelStats(**d.get("model_stats", {}) or {})
        d["solver_stats"] = SolverStats(**d.get("solver_stats", {}) or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown Result fields {sorted(unknown)}; schema drift")
        return cls(**d)

    @classmethod
    def from_json(cls, text: str) -> "Result":
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str | Path) -> "Result":
        return cls.from_json(Path(path).read_text())

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())
