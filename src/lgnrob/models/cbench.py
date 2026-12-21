"""The inference timing protocol, the same for every model: warm-up, then the
average of RUNS runs of at least MIN_RUN_S each, on one thread.

`measure` times a compiled C program, `measure_batches` a compiled function and
`measure_call` a Python call (PyTorch, the tree libraries). The program takes its
number of timed batches as last argument and prints "Per sample: <ns> ns"; its
clock starts after its own warm-up, so neither process start, nor loading, nor
warm-up is timed. The batch count is first calibrated so that one run lasts at
least MIN_RUN_S.
"""

from __future__ import annotations

import math
import statistics
import subprocess
import time

RUNS = 10
MIN_RUN_S = 0.5
CALIBRATION_BATCHES = 2_000
BATCH = 64          # samples per batch: one 64-bit word of the packed LGN


def field(stdout: str, name: str) -> str:
    """The value printed after `name:` by the program."""
    for line in stdout.splitlines():
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError(f"no {name!r} in the benchmark output: {stdout!r}")


def measure(cmd: list[str], runs: int = RUNS, min_run_s: float = MIN_RUN_S) -> dict:
    stdout = ""

    def once(batches: int) -> float:
        nonlocal stdout
        r = subprocess.run([*cmd, str(batches)], capture_output=True, text=True,
                           timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"benchmark run failed: {r.stderr[:500]}")
        stdout = r.stdout
        return float(field(stdout, "Per sample").split()[0])

    return {**measure_batches(once, BATCH, runs, min_run_s), "stdout": stdout}


def measure_batches(once, samples_per_batch: int, runs: int = RUNS,
                    min_run_s: float = MIN_RUN_S) -> dict:
    """`once(batches)` warms up, times that many batches and returns ns per sample."""
    ns = once(CALIBRATION_BATCHES)
    batches = max(CALIBRATION_BATCHES,
                  math.ceil(1.2 * min_run_s * 1e9 / (max(ns, 1e-3) * samples_per_batch)))
    return {**_summary([once(batches) for _ in range(runs)]), "batches_per_run": batches}


def _summary(values: list[float]) -> dict:
    return {"ns_per_sample": statistics.fmean(values), "runs_ns": values,
            "sd_ns": statistics.stdev(values) if len(values) > 1 else 0.0}


def measure_call(call, n_samples: int, runs: int = RUNS,
                 min_run_s: float = MIN_RUN_S) -> dict:
    """`call` predicts n_samples samples; the time is per sample."""
    for _ in range(3):
        call()
    t0 = time.perf_counter()
    call()
    passes = max(1, math.ceil(1.2 * min_run_s / (time.perf_counter() - t0)))
    values = []
    for _ in range(runs):
        t0 = time.perf_counter()
        for _ in range(passes):
            call()
        values.append((time.perf_counter() - t0) / (passes * n_samples) * 1e9)
    return {**_summary(values), "passes_per_run": passes}
