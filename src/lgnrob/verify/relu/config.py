"""
config/solver.yaml, loaded once.

Every shared parameter comes from that file and from nowhere else. A backend
adapter that wants a solver setting reads it here; none of them define their
own default. That is the mechanical form of "no helpful defaults that differ
between backends" -- the one rule most likely to be broken by accident,
because each backend's own documentation suggests its own defaults.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("LGN_AGAINST_NN_CONFIG",
                                  REPO_ROOT / "config" / "solver.yaml"))


@functools.lru_cache(maxsize=4)
def load(path: str | None = None) -> dict:
    import yaml
    p = Path(path) if path else CONFIG_PATH
    if not p.is_file():
        raise FileNotFoundError(f"solver config not found at {p}")
    return yaml.safe_load(p.read_text())


def gurobi_params(time_limit_s: float | None = None) -> dict:
    """The Gurobi settings, in the shape the backend entrypoints expect.

    These are copied verbatim from lgn_benchmark's
    robustness/milp_lgn.py::MilpSearch.search. If they ever diverge, the ReLU
    MILP and the LGN MILP stop being comparable on anything time-related.
    """
    g = load()["gurobi"]
    return {
        "threads": int(g["threads"]),
        "seed": int(g["seed"]),
        "int_feas_tol": float(g["int_feas_tol"]),
        "feasibility_tol": float(g["feasibility_tol"]),
        "output_flag": int(g["output_flag"]),
        "time_limit_s": float(g["time_limit_s"]) if time_limit_s is None else time_limit_s,
    }


def problem_params() -> dict:
    return load()["problem"]


def reported_rungs(dataset: str | None = None):
    """The ReLU rungs that appear in tables, for one dataset or all of them.

    Separate from `train_relu.LADDER`, which is what was TRAINED. Extra rungs
    stay on disk and stay reproducible; they simply do not enter a table. A
    reader can therefore see that a rung was measured and set aside, rather
    than wondering whether it was ever run.
    """
    rungs = load()["problem"]["reported_rungs"]
    if dataset is None:
        return {k: list(v) for k, v in rungs.items()}
    if dataset not in rungs:
        raise KeyError(
            f"no reported rungs configured for {dataset!r}; add it to "
            f"problem.reported_rungs in config/solver.yaml rather than "
            f"defaulting, so the choice stays visible")
    return list(rungs[dataset])


def tie_break_params() -> dict:
    return load()["tie_break"]


def timing_params() -> dict:
    return load()["timing"]


def validation_params() -> dict:
    return load()["validation"]


def warmups(backend: str) -> int:
    return int(load()["timing"]["warmups"].get(backend, 0))


def repeats(backend: str | None = None) -> int:
    """Measured repeats, with an optional per-backend override.

    A bisection backend already issues many solver calls per instance, so
    repeating it multiplies an hours-long sweep for a timing that is excluded
    from headline comparisons anyway. That decision lives in the yaml
    (`timing.repeats_override`), never in an adapter -- a hardcoded
    `repeats=1` would make this file's claim to be the single source false.
    """
    t = load()["timing"]
    if backend is not None:
        override = t.get("repeats_override") or {}
        if backend in override:
            return int(override[backend])
    return int(t["repeats"])
