"""
Timing instrumentation. time.perf_counter throughout, four named phases,
warm-up runs discarded, repeats aggregated by median and MAD.

Deliberate choices, all of which are ledger-relevant:

  * MEDIAN and MAD, never mean and std. A single Gurobi licence-check stall or
    a WSL2 scheduling hiccup moves a mean and does not move a median.
  * Warm-up results are DISCARDED, not averaged in. Julia's first call is
    dominated by compilation, alpha-beta-CROWN pays CUDA context creation, and
    Gurobi pays licence/init -- averaging those into the measured runs would
    report a number that describes neither the cold nor the warm regime.
  * Both our wall-clock AND the tool's own build/solve split are kept, because
    the two use different attribution conventions (ledger B-7) and quietly
    picking one would erase the difference.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np

from common.schema import Timings

PHASES = ("t_adapt", "t_build", "t_solve", "t_postprocess")


@dataclass
class PhaseTimer:
    """Accumulates the four phases. `with timer.phase("t_solve"): ...`"""

    _acc: dict[str, float] = field(default_factory=lambda: {p: 0.0 for p in PHASES})
    _t0: float = field(default_factory=time.perf_counter)
    _cpu0: float = field(default_factory=time.process_time)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        if name not in PHASES:
            raise ValueError(f"unknown phase {name!r}; expected one of {PHASES}")
        start = time.perf_counter()
        try:
            yield
        finally:
            self._acc[name] += time.perf_counter() - start

    def finish(self, t_build_self_reported: float | None = None,
               t_solve_self_reported: float | None = None) -> Timings:
        return Timings(
            **self._acc,
            t_wall_total=time.perf_counter() - self._t0,
            t_cpu_process=time.process_time() - self._cpu0,
            t_build_self_reported=t_build_self_reported,
            t_solve_self_reported=t_solve_self_reported,
        )


def median_and_mad(values: list[float]) -> tuple[float, float]:
    """Median and median absolute deviation. MAD, not std -- with 3 repeats a
    std is noise, while a MAD at least reports the spread honestly."""
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    return med, float(np.median(np.abs(arr - med)))


def run_with_warmup(fn: Callable[[], object], warmups: int, repeats: int
                    ) -> tuple[object, list[object]]:
    """Run `fn` `warmups` times discarding the results, then `repeats` times
    keeping them. Returns (last measured result, all measured results).

    The measured results are all kept rather than only their aggregate, so a
    reviewer can see the raw spread instead of trusting our summary.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    for _ in range(max(0, warmups)):
        fn()
    measured = [fn() for _ in range(repeats)]
    return measured[-1], measured


def aggregate_timings(all_timings: list[Timings]) -> tuple[Timings, dict]:
    """Median across repeats per phase, plus the per-phase MAD."""
    if not all_timings:
        raise ValueError("no timings to aggregate")
    fields = list(PHASES) + ["t_wall_total", "t_cpu_process",
                             "t_build_self_reported", "t_solve_self_reported"]
    med_kwargs, mad = {}, {}
    for f in fields:
        vals = [getattr(t, f) for t in all_timings]
        if any(v is None for v in vals):
            med_kwargs[f] = None
            mad[f] = None
            continue
        m, d = median_and_mad(vals)
        med_kwargs[f] = m
        mad[f] = d
    return Timings(**med_kwargs), mad


# ---------------------------------------------------------------------------
# CPU pinning
# ---------------------------------------------------------------------------

def thread_pinning_env(pins: dict[str, str]) -> dict[str, str]:
    """The environment a single-threaded subprocess backend must be launched
    with. Must be applied BEFORE the child imports numpy/torch/Gurobi -- these
    variables are read once at library init, so setting them in-process after
    the fact does nothing."""
    env = dict(os.environ)
    env.update({k: str(v) for k, v in pins.items()})
    return env


def taskset_prefix(cpu: int = 0) -> list[str]:
    """`taskset -c <cpu>` if available, else an empty prefix. Whether it was
    actually applied is recorded per result (`thread_pinning_ok`) rather than
    assumed -- taskset is unavailable in some containers and under some WSL2
    configurations."""
    from shutil import which
    return ["taskset", "-c", str(cpu)] if which("taskset") else []


def pinning_available() -> bool:
    from shutil import which
    return which("taskset") is not None
